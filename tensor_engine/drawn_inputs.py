"""An op's first step read on one fixed-seed draw of its inputs' stated laws through the executed op (`Draw`).

Each input is the image, through the position-wise maps of known parameters the graph shows between them
(`known_chain`), of a source drawn with Gaussian coordinates at its `step_constants.Stat` (`gaussian_source`). A lane
is one slice of the op's lead dims (a head) in one sequence; sequences come in groups sharing a between-sequence
draw. The op runs on chunks of lanes; its output's and its input gradients' position moments accumulate over lanes and
coordinates (`PositionMoments`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .assumptions import DRAWN_NON_GAUSSIAN_SOURCE
from .errors import FirstStepRefused
from .use_kernels import Uses, colouring

DRAW_POSITIONS = 1 << 16        # lanes x positions a draw reads at least
DRAW_LANES = 32                 # and at least this many lanes
DRAW_SEQUENCES = 4              # sequences per group, which share a between-sequence draw
DRAW_BYTES = 1 << 31            # the cap on what a draw holds: its arrays, matrices and one chunk's autograd graph


@dataclass(frozen=True)
class Chain:
    """An input's `known_chain`: its source (a tensor, its producer's instance, None for a graph input, and its Stat)
    and the maps from it, (instance, op) in execution order."""
    source: object
    producer: int | None
    stat: object
    maps: tuple


def known_chain(sc, instance: int, index: int) -> Chain:
    """Input ``index`` of op ``instance`` followed upstream (`StepContext.producer`) through ops computing their output
    from one input by a position-wise map whose parameter is absent or of a known init value
    (`primitives.base.unknown_value`): an activation, an offset, a constant bias or gain, a parameter-free norm, a
    reshape."""
    from .primitives import of
    from .primitives.base import POSITION_WISE, unknown_value
    maps = []
    tensor = sc.upstream[instance][0].inputs[index]
    producer, stat = sc.producer(instance, index)
    while producer is not None:
        op = sc.upstream[producer][0]
        if not (len(op.inputs) == 1 and of(op).position_map(op) == POSITION_WISE and of(op).added_table(op) is None
                and (op.param is None or unknown_value(op) is None)):
            break
        maps.append((producer, op))
        tensor = op.inputs[0]
        producer, stat = sc.producer(producer, 0)
    return Chain(tensor, producer, stat, tuple(reversed(maps)))


def shared_fixed_input(sc, sources) -> tuple[float, str] | None:
    """The largest overlap f of a fixed-size input two of ``sources`` (distinct tensors) both read upstream, with its
    name: one-hot ids hold one row at two positions with the ids' collision chance (the data's unigram law), a dense
    input or map of r fixed features gives f >= 1 / r (P52: a fixed-rank input); None where none is shared. Position
    indices differ within a sequence: none."""
    from .graph import POSITION_INDEX
    from .param_geometry import is_lookup_input

    def ancestors(tensor):
        seen, todo = set(), [tensor]
        while todo:
            t = todo.pop()
            if t not in seen:
                seen.add(t)
                todo.extend(() if t.producer is None else t.producer.inputs)
        return seen
    reads = [ancestors(t) for t in sources]
    shared = {t for i, a in enumerate(reads) for b in reads[i + 1:] for t in a & b}
    overlaps = []
    for t in shared:
        n = sc.ctx.numel(t.dims)
        if is_lookup_input(t):
            if t.encoding != POSITION_INDEX:
                probs = sc.token_probs
                overlaps.append((1.0 / n if probs is None else float(np.sum(np.square(probs))), t.name))
        elif not any(d.size.powers for d in t.dims):
            overlaps.append((1.0 / n, t.name))
    return max(overlaps, default=None)


def stated_gaussian(stat) -> bool:
    """Gaussian coordinates as stated: kurtosis 3 and a Gaussian's mean absolute value (relative 1e-9: the rounding
    of moments composed through the rules)."""
    from .step_constants import sign_mean
    return math.isclose(stat.kurt, 3.0, rel_tol=1e-9) and math.isclose(stat.abs, sign_mean() * stat.rms, rel_tol=1e-9)


def law_key(sc, stat) -> tuple:
    """What a draw reads of a source's Stat."""
    along, u = stat.along, sc.uses_of(stat)
    return (stat.rms, stat.kurt, stat.abs_mean, sc.extent(stat), str(stat.row), u.within.tobytes(),
            u.across_matrix.tobytes(), None if along is None else (along.mean, along.cov is None))


def gaussian_source(stat, tensor, sc, groups: int, rng: np.random.Generator):
    """``tensor`` drawn at its Stat for ``groups`` x `DRAW_SEQUENCES` sequences: (sequences, positions, *features)
    float64, coordinates rms (m + sqrt(1 - m^2) z) with m the features' mean ratio and z Gaussian at the fluctuations'
    position correlation (`along.fluctuation`), independent across coordinates; a fixed row statistic (`Stat.row`)
    imposed by rescaling each row to the Stat's mean square."""
    import torch

    from .along import fluctuation
    from .param_geometry import is_lookup_input
    along = stat.along
    if is_lookup_input(tensor):
        raise FirstStepRefused(f"a draw of {tensor.name}: a one-hot input is not Gaussian")
    if along is None or along.mean is None:
        raise FirstStepRefused(f"a draw of {tensor.name}: its entries' mean along its features is not derived "
                               "(`Stat.along`)")
    if along.cov is not None:
        raise FirstStepRefused(f"a draw of {tensor.name}: its entries are correlated along its fixed features "
                               "(`Stat.along`), which the draw does not colour")
    feats = tuple(sc.ctx.size(d) for d in tensor.dims)
    u, m = sc.uses_of(stat), along.mean
    z = colouring(Uses(fluctuation(u.within, m), fluctuation(u.across_matrix, m))).grouped(
        math.prod(feats), DRAW_SEQUENCES, groups, rng)
    x = stat.rms * (m + math.sqrt(max(1.0 - m * m, 0.0)) * torch.from_numpy(z).reshape(len(z), u.seq, *feats))
    row = stat.row
    if not isinstance(row, frozenset):
        return x
    if not row <= set(tensor.dims):
        raise FirstStepRefused(f"a draw of {tensor.name}: its fixed row statistic is over dims it does not have")
    axes = tuple(2 + i for i, d in enumerate(tensor.dims) if d in row)
    return x * (stat.rms / x.square().mean(dim=axes, keepdim=True).sqrt())


def chain_image(x, maps, ctx):
    """``x`` through ``maps`` ((instance, op) pairs), each run by its executor with its parameter at its init value."""
    import torch

    from .primitives import of
    from .primitives.base import init_value
    for _, op in maps:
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
    block's sums over its group's sequences: a block is a group and a lane's place within a sequence), the entries'
    mean square, mean absolute value and fourth moment, and each block's energy (`relative_se`)."""

    def __init__(self, positions: int, blocks: int, matrices: bool = True):
        self.matrices = matrices
        self.within = np.zeros((positions, positions)) if matrices else None
        self.sums = None                        # (blocks, positions, coordinates)
        self.energies = np.zeros(blocks)
        self.count = 0
        self.square = self.abs = self.fourth = self.coherent = 0.0

    def add(self, x: np.ndarray, blocks: np.ndarray) -> None:
        """Lanes ``x`` (lanes, positions, coordinates) belonging to ``blocks``."""
        x = np.asarray(x, dtype=float)
        if self.sums is None:
            self.sums = np.zeros((len(self.energies), x.shape[1], x.shape[2]))
        flat = x.transpose(1, 0, 2).reshape(x.shape[1], -1)
        if self.matrices:
            self.within += flat @ flat.T
        energy = np.square(x).sum(axis=(1, 2))
        for block in np.unique(blocks):
            mine = blocks == block
            self.sums[block] += x[mine].sum(axis=0)
            self.energies[block] += energy[mine].sum()
        self.count += x.size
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
        return (flat @ flat.T - self.within) / (self.coordinates * (DRAW_SEQUENCES - 1))

    def pair_means(self) -> tuple[float, float]:
        """(the mean off-diagonal within-sequence second moment, the mean across-sequence one), over the mean
        variance."""
        t = self.sums.shape[1]
        within = (self.coherent - self.square) / (self.coordinates * t * (t - 1)) if t > 1 else 0.0
        summed = float(np.square(self.sums.sum(axis=1)).sum())
        across = (summed - self.coherent) / (self.coordinates * (DRAW_SEQUENCES - 1) * t * t)
        return within / self.ms, across / self.ms

    def relative_se(self) -> float:
        """The standard error of the mean square over its value, from the independent blocks' energies."""
        return float(np.std(self.energies) / np.mean(self.energies) / math.sqrt(len(self.energies)))


@dataclass(frozen=True)
class Gradient:
    """A drawn input gradient's moments for the signals, the loss kernel and a use-shared gradient, and its radial share
    E[(dx . x)^2] / (E|x|^2 E dx_i^2) over one lane's features."""
    signal: PositionMoments
    kernel: PositionMoments
    shared: PositionMoments
    radial: float


class Draw:
    """One op instance's draw (`assumptions.DELTA_RULE_DRAW`): its inputs drawn as lanes, the output's moments ``out``
    and, per output gradient law, each distinct input's (`gradients`), with relative standard errors ``se``.
    ``run``: the op on lanes (one tensor per input); ``lead``: the dims a lane slices (every input's leading dims);
    ``lane_bytes``: what one lane-position of a chunk's forward and backward holds; ``gates``: the input indices whose
    source must be stated Gaussian (their law is the image of that source's)."""

    @classmethod
    def of(cls, op, sc, seed: int, run, lead: tuple, lane_bytes: int, gates=()) -> Draw:
        """The draw at the instance's input laws, shared by every instance at the same ones (`StepContext.draws`)."""
        chains = [known_chain(sc, sc.instance, i) for i in range(len(op.inputs))]
        key = (id(op), seed, *(law_key(sc, c.stat) for c in chains))
        if key not in sc.draws:
            sc.draws[key] = cls(op, sc, seed, run, lead, lane_bytes, gates, chains)
        return sc.draws[key]

    def __init__(self, op, sc, seed, run, lead, lane_bytes, gates, chains):
        import torch
        self.op, self.seed, self.run, self.ctx, self.chains = op, seed, run, sc.ctx, chains
        xs = sc.upstream[sc.instance][1]
        extents = {sc.extent(x) for x in xs}
        if len(extents) != 1:
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: its inputs have position extents "
                                   f"{sorted(extents)}")
        if any(t.dims[:len(lead)] != lead or len(t.dims) > len(lead) + 1 for t in (*op.inputs, op.output)):
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: a draw's lanes slice the lead dims "
                                   "every input and the output start with")
        (t,) = extents
        self.positions, self.lead, self.heads = t, lead, self.ctx.numel(lead)
        self.distinct = tuple(dict.fromkeys(op.inputs))
        for i, c in enumerate(chains):
            if c.maps and self.ctx.unit:
                raise FirstStepRefused(f"first-step coefficients of {op.output.name}: unit scaling's output scales of "
                                       f"the maps from {c.source.name} are not applied to the draw")
            if not stated_gaussian(c.stat):
                if i in gates:
                    raise FirstStepRefused(f"first-step coefficients of {op.output.name}: its gate {op.inputs[i].name}'s "
                                           f"source {c.source.name} is not stated Gaussian (kurtosis {c.stat.kurt:g}, "
                                           "mean absolute value not a Gaussian's): the gate's law is not derived")
                sc.state(DRAWN_NON_GAUSSIAN_SOURCE)
        lanes = max(DRAW_LANES, math.ceil(DRAW_POSITIONS / t))
        self.groups = math.ceil(lanes / (DRAW_SEQUENCES * self.heads))
        free = DRAW_BYTES - self._held_bytes()
        self.chunk = max(free, 0) // (lane_bytes * t)
        if self.chunk == 0:
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: a draw at {t} positions holds "
                                   f"{self._held_bytes()} bytes and one lane's scan {lane_bytes * t}, over the cap of "
                                   f"{DRAW_BYTES}")
        sequences = self.groups * DRAW_SEQUENCES
        self.blocks = np.array([(n // DRAW_SEQUENCES) * self.heads + h for n in range(sequences)
                                for h in range(self.heads)])
        values = self._inputs(sc)
        self.out = PositionMoments(t, self.groups * self.heads)
        with torch.no_grad():
            for a, b in self._chunks():
                y = self.run([values[x][a:b] for x in op.inputs])
                self.out.add(y.reshape(b - a, t, -1).numpy(), self.blocks[a:b])
        self.se = {op.output.name: self.out.relative_se()}
        # independent sources that read one fixed-size input are not independent at any width: their scores and
        # values meet across positions with overlap f, an excess up to f (T - 1) of the memory sum (P52), refused where
        # the draw would resolve it
        overlap = shared_fixed_input(sc, list(dict.fromkeys(c.source for c in chains)))
        if overlap is not None and overlap[0] * (t - 1) > self.se[op.output.name]:
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: two of its inputs' sources read "
                                   f"the fixed-size input {overlap[1]} (overlap f = {overlap[0]:.3g}): their meeting across "
                                   f"{t} positions, up to f (T - 1) = {overlap[0] * (t - 1):.3g} of the memory sum "
                                   "(P52), is beyond the draw's resolution, which reads them independent")
        self._gradients: dict = {}

    def _held_bytes(self) -> int:
        """What the draw holds besides a chunk's scan: the drawn tensors (float64, the chains' intermediates included)
        and their lanes (float32), the three output gradient draws, the moments' per-block sums (the output's, and
        three per distinct input) and position matrices (one per sum with them, and one being formed)."""
        size, t = self.ctx.numel, self.positions
        sequences = self.groups * DRAW_SEQUENCES
        drawn = sum(size(c.source.dims) + sum(size(op.output.dims) for _, op in c.maps) for c in self.chains)
        lanes = sum(size(x.dims) for x in self.distinct)
        out = size(self.op.output.dims)
        arrays = sequences * t * (8 * drawn + 4 * lanes + 3 * 12 * out)
        sums = self.groups * t * 8 * (out + 3 * lanes)
        matrices = (2 + 2 * len(self.distinct)) * t * t * 8
        return arrays + sums + matrices

    def _chunks(self):
        lanes = len(self.blocks)
        return [(a, min(a + self.chunk, lanes)) for a in range(0, lanes, self.chunk)]

    def _inputs(self, sc) -> dict:
        """Each distinct input drawn and laid out as lanes: (lanes, positions, 1[, features]) float32."""
        import torch
        rng = np.random.default_rng([self.seed, 0])
        drawn: dict = {}

        def source(c):
            key = (c.producer, c.source)
            if key not in drawn:
                drawn[key] = gaussian_source(c.stat, c.source, sc, self.groups, rng)
            return drawn[key]
        with torch.random.fork_rng():
            torch.manual_seed(self.seed)            # a map that draws (dropout) draws reproducibly
            values = {}
            for x, c in zip(self.op.inputs, self.chains):
                if x not in values:
                    values[x] = self._lanes(chain_image(source(c), c.maps, self.ctx), x).float()
            return values

    def _lanes(self, x, tensor):
        """(sequences, positions, *lead[, features]) -> (sequences x lead slices, positions, 1[, features])."""
        n, t = x.shape[:2]
        x = x.reshape(n, t, self.heads, -1).transpose(1, 2).reshape(n * self.heads, t, 1, -1)
        return x[..., 0] if tensor.dims == self.lead else x

    def gradients(self, g, sc, profiled=()) -> dict:
        """Per distinct input, its `Gradient` for the output gradient ``g`` (drawn at its position law, at its loss
        kernel, and shared by every use of a group); inputs ``profiled`` (indices, of the output's features) are read
        divided by the root of g's profile: the variable `Stat.profile` scales. Cached per law of g."""
        key = (sc.uses_of(g).within.tobytes(), sc.uses_of(g).across_matrix.tobytes(),
               g.loss_kernel.within.tobytes(), g.loss_kernel.across_matrix.tobytes(),
               None if g.profile is None else g.profile.tobytes())
        if key not in self._gradients:
            self._gradients[key] = self._draw_gradients(g, sc, {self.op.inputs[i] for i in profiled})
        return self._gradients[key]

    def _draw_gradients(self, g, sc, profiled) -> dict:
        import torch
        t, rows = self.positions, self.ctx.numel(self.op.output.dims)
        rng = np.random.default_rng([self.seed, 1])
        signals = sc.uses_of(g)
        laws = {"signal": signals, "shared": Uses(np.ones((t, t)), 1.0)}
        same = (np.array_equal(signals.within, g.loss_kernel.within)
                and np.array_equal(signals.across_matrix, g.loss_kernel.across_matrix))
        if not same:
            laws["kernel"] = g.loss_kernel
        root = torch.ones(rows, dtype=torch.float64) if g.profile is None else torch.from_numpy(np.sqrt(g.profile))
        drawn = {kind: self._lanes(torch.from_numpy(colouring(u).grouped(rows, DRAW_SEQUENCES, self.groups, rng)) * root,
                                   self.op.output).float() for kind, u in laws.items()}
        unscale = self._lanes(root.expand(1, 1, rows).reciprocal(), self.op.output)[: self.heads].float()
        blocks = self.groups * self.heads
        moments = {(x, kind): PositionMoments(t, blocks, kind != "shared") for x in self.distinct for kind in laws}
        radial, energy = dict.fromkeys(self.distinct, 0.0), dict.fromkeys(self.distinct, 0.0)
        values = self._inputs(sc)
        for a, b in self._chunks():
            leaves = {x: values[x][a:b].clone().requires_grad_() for x in self.distinct}
            scale = unscale[torch.arange(a, b) % self.heads]
            with torch.enable_grad():
                out = self.run([leaves[x] for x in self.op.inputs])
                for kind, gk in drawn.items():
                    grads = torch.autograd.grad(out, list(leaves.values()), gk[a:b], retain_graph=True)
                    for x, dx in zip(self.distinct, grads):
                        dx = dx.detach() * scale if x in profiled else dx.detach()
                        flat = dx.reshape(b - a, t, -1)
                        moments[(x, kind)].add(flat.numpy(), self.blocks[a:b])
                        if kind == "signal":
                            forward = leaves[x].detach().reshape(b - a, t, -1)
                            radial[x] += float(torch.square((flat * forward).sum(-1)).sum())
                            energy[x] += float(torch.square(forward).sum())
        out = {}
        for x in self.distinct:
            signal = moments[(x, "signal")]
            self.se[x.name] = signal.relative_se()
            ratio = radial[x] / energy[x] / signal.ms if energy[x] > 0 and signal.ms > 0 else 1.0
            out[x] = Gradient(signal, moments[(x, "signal" if same else "kernel")], moments[(x, "shared")], ratio)
        return out
