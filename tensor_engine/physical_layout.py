"""Physical storage adapters for fixed spatial maps and packed feature axes."""
import math

from .errors import LimitRefusal
from .graph import Dim, count_value


def factors(axis):
    """A packed channel/tap axis records its row-major feature factors explicitly."""
    if isinstance(axis, tuple) and len(axis) > 1 and axis[0] == "mul" and all(isinstance(d, Dim) for d in axis[1:]):
        return axis[1:]
    return (axis,)


def holds_features(entry) -> bool:
    """Whether a layout entry is a feature axis: a dim, or a packed product of dims (`factors`)."""
    return all(isinstance(d, Dim) for d in factors(entry))


def expanded(layout):
    return tuple(d for axis in layout for d in factors(axis))


class _Runtime(Exception):
    """A runtime leaf (a graph input's axis, the sequence length, a Dim) has no fixed value."""


def fixed_extent(expr):
    """Fold concrete extent arithmetic, retaining expressions with runtime leaves; malformed ones raise."""
    def unknown(_):
        raise _Runtime

    from .defn.memo import table
    try:
        return count_value(expr, unknown, _memo=table(fixed_extent))
    except _Runtime:
        return expr


class PhysicalLayout:
    """Convert between tape coordinates and executed storage without sampling new coordinates."""

    def __init__(self, tensor, model, shape=None, sizes=()):
        self.tensor, self.model = tensor, model
        self.recorded = tensor.physical_layout
        if self.recorded is None and not shape:
            raise LimitRefusal(f"{tensor.name}: the physical layout is not recorded")
        self.shape = tuple(self.recorded if self.recorded is not None else shape)
        self.axes = expanded(self.shape)
        self.sizes = sizes
        if self.axes.count("batch") != 1 or tuple(a for a in self.axes if isinstance(a, Dim)) != tensor.dims:
            raise ValueError(f"{tensor.name}: malformed physical layout {self.shape} for {tensor.dims}")
        if shape and self.recorded is not None:
            def roles(layout):
                return tuple(a if a == "batch" or isinstance(a, Dim) else None for a in expanded(layout))

            if roles(shape) != roles(self.recorded) or any(
                    isinstance(a, int) and isinstance(b, int) and a != b for a, b in zip(shape, self.recorded)):
                raise ValueError(f"{tensor.name}: physical layout disagrees with the executed shape")

    def pack(self, value):
        sizes, start = [], 0
        for axis in self.shape:
            count = len(factors(axis))
            size = math.prod(value.shape[start:start + count])
            if isinstance(axis, int) and size != axis:
                raise ValueError(f"{self.tensor.name}: physical extent {size} disagrees with {axis}")
            sizes.append(size)
            start += count
        if start != value.ndim:
            raise ValueError(f"{self.tensor.name}: physical layout rank does not match TP coordinates")
        return value.reshape(sizes)

    def unpack(self, value):
        sizes = []
        for axis, size in zip(self.shape, value.shape):
            parts = factors(axis)
            if len(parts) == 1:
                if isinstance(parts[0], Dim) and self.model.layout.vsize(parts[0]) != size:
                    raise ValueError(f"{self.tensor.name}: physical feature extent {size} disagrees with {parts[0]}")
                sizes.append(size)
            else:
                split = [self.model.layout.vsize(d) for d in parts]
                if math.prod(split) != size:
                    raise ValueError(f"{self.tensor.name}: packed feature extent {size} does not match {split}")
                sizes.extend(split)
        if value.ndim != len(self.shape):
            raise ValueError(f"{self.tensor.name}: physical rank does not match its layout")
        return value.reshape(sizes)

    def physical(self, value):
        if self.recorded is not None:
            return self.pack(value)
        positions = [i for i, a in enumerate(self.axes) if a != "batch" and not isinstance(a, Dim)]
        if len(positions) == 1:
            counts = [value.shape[1]]
        elif len(self.sizes) == len(self.shape) and all(len(factors(a)) == 1 for a in self.shape):
            counts = [self.sizes[i] for i in positions]
        else:
            raise LimitRefusal(f"{self.tensor.name}: physical position extents are unverified")
        if math.prod(counts) != value.shape[1]:
            raise ValueError(f"{self.tensor.name}: physical positions do not match TP position count")
        features = [i for i, a in enumerate(self.axes) if isinstance(a, Dim)]
        order = [0 if a == "batch" else 1 + positions.index(i) if i in positions
                 else 1 + len(positions) + features.index(i) for i, a in enumerate(self.axes)]
        logical = value.reshape(value.shape[0], *counts, *value.shape[2:])
        return self.pack(logical.permute(order))

    def tape(self, value):
        value = self.unpack(value)
        if self.recorded is not None:
            return value
        batch = self.axes.index("batch")
        features = [i for i, a in enumerate(self.axes) if isinstance(a, Dim)]
        positions = [i for i in range(len(self.axes)) if i != batch and i not in features]
        value = value.permute(batch, *positions, *features)
        return value.reshape(value.shape[0], math.prod(value.shape[1:1 + len(positions)]),
                             *value.shape[1 + len(positions):])
