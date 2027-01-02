"""Physical storage adapters for fixed spatial maps and packed feature axes."""
import math

from .errors import LimitRefusal
from .graph import Dim, conv_extent, count_value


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


def canonical_extent(extent):
    """An extent expression with sums and products flattened, integer literals folded, a sum's equal terms combined
    (those cancelling dropped: a crop to a literal stop is that literal) and operands in a fixed order."""
    if not isinstance(extent, tuple) or extent[0] == "input":
        return extent
    kind, *operands = extent
    operands = [canonical_extent(operand) for operand in operands]
    if kind not in ("add", "mul"):
        return (kind, *operands)
    operands = [part for operand in operands
                for part in (operand[1:] if isinstance(operand, tuple) and operand[0] == kind else [operand])]
    literals = [operand for operand in operands if isinstance(operand, int)]
    rest = [operand for operand in operands if not isinstance(operand, int)]
    if kind == "add":
        rest = _combined_terms(rest)
    folded = sum(literals) if kind == "add" else math.prod(literals)
    if folded != (0 if kind == "add" else 1) or not rest:
        rest.append(folded)
    return rest[0] if len(rest) == 1 else (kind, *sorted(rest, key=repr))


def _combined_terms(terms: list) -> list:
    """A sum's canonical non-literal terms with equal ones combined: each a term times its integer coefficient."""
    coefficients = {}
    for term in terms:
        parts = term[1:] if isinstance(term, tuple) and term[0] == "mul" else (term,)
        base = tuple(factor for factor in parts if not isinstance(factor, int))
        coefficient = math.prod(factor for factor in parts if isinstance(factor, int))
        found = coefficients.setdefault(repr(base), [base, 0])
        found[1] += coefficient
    return [base[0] if len(base) == 1 and coefficient == 1 else canonical_extent(("mul", *base, coefficient))
            for base, coefficient in coefficients.values() if coefficient]


def _expanded_count(extent):
    """``extent`` with each convolution written as its add / floordiv expression (`graph.conv_extent`) and a quotient
    by 1 dropped, canonical (`canonical_extent`): two extents equal as functions of the sizes they read share it."""
    if not isinstance(extent, tuple) or extent[0] == "input":
        return extent
    kind, *operands = extent
    operands = [_expanded_count(operand) for operand in operands]
    if kind == "conv":
        return _expanded_count(conv_extent(*operands))
    if kind == "floordiv" and operands[1] == 1:
        return operands[0]
    return canonical_extent((kind, *operands))


def same_layout(a, b) -> bool:
    """Whether two recorded layouts name the same axes: equal entries, or extents equal as count expressions."""
    if a is None or b is None or len(a) != len(b):
        return a == b
    def extent(x):
        return isinstance(x, (int, tuple)) and not holds_features(x)
    return all(x == y or extent(x) and extent(y) and _expanded_count(x) == _expanded_count(y) for x, y in zip(a, b))


class _Runtime(Exception):
    """A runtime leaf (a graph input's axis, the sequence length, a Dim) has no fixed value."""


def fixed_extent(expr):
    """Fold concrete extent arithmetic, retaining expressions with runtime leaves; malformed ones raise."""
    def unknown(_):
        raise _Runtime

    try:
        return count_value(expr, unknown)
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
