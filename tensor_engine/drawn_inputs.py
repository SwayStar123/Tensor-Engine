"""An op's first step read on a draw of its inputs' stated laws, through the executed op.

Each input is the image, through the position-wise maps of known parameters the graph shows between them
(`known_chain`: activations, offsets, a zero or constant bias or gain, a parameter-free normalisation, a reshape), of
its source, drawn with Gaussian coordinates at the source's `step_constants.Stat` (`gaussian_source`): its mean along
the features, RMS and position correlation within and across sequences (`use_kernels.colouring`), its row statistic
imposed. Sequences come in groups that share the between-sequence part; the drawn tensors' position second moments
are accumulated over lanes and coordinates (`PositionMoments`).
"""
from __future__ import annotations

import math

import numpy as np

from .along import fluctuation
from .errors import FirstStepRefused
from .use_kernels import Uses, colouring


def known_chain(tensor):
    """(source, maps): the first tensor upstream of ``tensor`` not computed from one input by a position-wise map whose
    parameter is absent or of a known init value (`primitives.base.unknown_value`), and those maps in execution
    order."""
    from .primitives import of
    from .primitives.base import POSITION_WISE, unknown_value
    maps = []
    while (op := tensor.producer) is not None and len(op.inputs) == 1 \
            and of(op).position_map(op) == POSITION_WISE and of(op).added_table(op) is None \
            and (op.param is None or unknown_value(op) is None):
        maps.append(op)
        tensor = op.inputs[0]
    return tensor, tuple(reversed(maps))


def feature_shape(tensor, ctx) -> tuple[int, ...]:
    return tuple(ctx.size(d) for d in tensor.dims)


def gaussian_source(stat, tensor, sc, groups: int, seqs: int, rng: np.random.Generator):
    """``tensor`` drawn at its Stat for ``groups`` x ``seqs`` sequences: (sequences, positions, *features) float64,
    coordinates rms (m + sqrt(1 - m^2) z) with m the features' mean ratio and z Gaussian at the fluctuations' position
    correlation (`along.fluctuation`), independent across coordinates; a fixed row statistic (`Stat.row`) imposed by
    rescaling each row to the Stat's mean square."""
    import torch

    from .param_geometry import is_lookup_input
    along = stat.along
    if is_lookup_input(tensor):
        raise FirstStepRefused(f"a draw of {tensor.name}: a one-hot input is not Gaussian")
    if along is None or along.mean is None or along.cov is not None:
        raise FirstStepRefused(f"a draw of {tensor.name}: its entries' mean or covariance along its features is not "
                               "derived (`Stat.along`)")
    feats = feature_shape(tensor, sc.ctx)
    u = sc.uses_of(stat)
    m = along.mean
    z = colour(Uses(fluctuation(u.within, m), fluctuation(u.across_matrix, m)), math.prod(feats), groups, seqs, rng)
    x = stat.rms * (m + math.sqrt(max(1.0 - m * m, 0.0)) * torch.from_numpy(z).reshape(len(z), u.seq, *feats))
    row = stat.row
    if not isinstance(row, frozenset):
        return x
    if not row <= set(tensor.dims):
        raise FirstStepRefused(f"a draw of {tensor.name}: its fixed row statistic is over dims it does not have")
    axes = tuple(2 + i for i, d in enumerate(tensor.dims) if d in row)
    return x * (stat.rms / x.square().mean(dim=axes, keepdim=True).sqrt())


def colour(u: Uses, rows: int, groups: int, seqs: int, rng: np.random.Generator) -> np.ndarray:
    """(groups seqs, positions, rows) Gaussians with the position structure ``u``, each group sharing its own
    between-sequence draw."""
    c = colouring(u)
    t = u.seq
    return np.concatenate([c.sample(rows, seqs, rng).reshape(rows, seqs, t).transpose(1, 2, 0)
                           for _ in range(groups)])


def chain_image(x, maps, ctx):
    """``x`` through ``maps`` (`known_chain`), each run by its executor with its parameter at its init value."""
    import torch

    from .primitives import of
    from .primitives.base import init_value
    for op in maps:
        w = None
        if op.param is not None:
            shape = op.attrs.get("parameter_shape", op.param.shape)
            w = torch.full([ctx.size(e) if hasattr(e, "name") else e for e in shape], init_value(op, ctx),
                           dtype=x.dtype)
        x = of(op).run(op, [x], w, ctx)
    return x


class PositionMoments:
    """Running moments of a drawn tensor's lanes (lane, position, coordinate) over lanes and coordinates: the position
    second moments within one sequence (T x T, with ``matrices``) and across two sequences of one group (from each
    unit's sums over its group's sequences: a unit is a group and a lane's place within a sequence), the entries'
    mean, mean square, mean absolute value and fourth moment, and each unit's energy (`relative_se`)."""

    def __init__(self, positions: int, units: int, seqs: int, matrices: bool = True):
        self.seqs, self.matrices = seqs, matrices
        self.within = np.zeros((positions, positions)) if matrices else None
        self.sums = None                        # (units, positions, coordinates)
        self.units = np.zeros(units)
        self.count = 0
        self.total = self.square = self.abs = self.fourth = self.coherent = 0.0

    def add(self, x: np.ndarray, units: np.ndarray) -> None:
        """Lanes ``x`` (lanes, positions, coordinates) belonging to ``units``."""
        x = np.asarray(x, dtype=float)
        if self.sums is None:
            self.sums = np.zeros((len(self.units), x.shape[1], x.shape[2]))
        flat = x.transpose(1, 0, 2).reshape(x.shape[1], -1)
        if self.matrices:
            self.within += flat @ flat.T
        energy = np.square(x).sum(axis=(1, 2))
        for unit in np.unique(units):
            mine = units == unit
            self.sums[unit] += x[mine].sum(axis=0)
            self.units[unit] += energy[mine].sum()
        self.count += x.size
        self.total += float(x.sum())
        self.square += float(np.square(x).sum())
        self.abs += float(np.abs(x).sum())
        self.fourth += float(np.square(np.square(x)).sum())
        self.coherent += float(np.square(x.sum(axis=1)).sum())

    @property
    def coordinates(self) -> int:
        """Lanes x coordinates seen, per position."""
        return self.count // self.sums.shape[1]

    @property
    def ms(self) -> float:
        return self.square / self.count

    def within_cov(self) -> np.ndarray:
        return self.within / self.coordinates

    def across_cov(self) -> np.ndarray:
        """E[x_t x'_u] for two sequences of one group."""
        flat = self.sums.transpose(1, 0, 2).reshape(self.sums.shape[1], -1)
        return (flat @ flat.T - self.within) / (self.coordinates * (self.seqs - 1))

    def pair_means(self) -> tuple[float, float]:
        """(the mean off-diagonal within-sequence second moment, the mean across-sequence one), over the mean
        variance."""
        t = self.sums.shape[1]
        within = (self.coherent - self.square) / (self.coordinates * t * (t - 1)) if t > 1 else 0.0
        summed = float(np.square(self.sums.sum(axis=1)).sum())
        across = (summed - self.coherent) / (self.coordinates * (self.seqs - 1) * t * t)
        return within / self.ms, across / self.ms

    def relative_se(self) -> float:
        """The standard error of the mean square over its value, from the independent units' energies."""
        return float(np.std(self.units) / np.mean(self.units) / math.sqrt(len(self.units)))
