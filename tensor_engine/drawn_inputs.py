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
# the largest relative standard error a drawn mean square is reported at: a gain reads at most its square root
# (Adam), so it stands within 5%, the order of the budgets the drawn rules are validated at
DRAW_CERTIFIED_SE = 0.1


@dataclass(frozen=True)
class Chain:
    """An input's `known_chain`: its source (a tensor, its producer's instance, None for a graph input, and its Stat)
    and the maps from it, (instance, op) in execution order."""
    source: object
    producer: int | None
    stat: object
    maps: tuple


def consumers(graph, tensor) -> list:
    return [op for op in graph.ops if tensor in op.inputs]


def absorbable(op, lead=()) -> bool:
    """A map a region reads jointly (`step_constants.Region`): one input, position-wise, no parameter (whose gradient
    would be needed) or added table, local along the lanes' ``lead`` dims."""
    from .primitives import of
    from .primitives.base import POSITION_WISE
    return (len(op.inputs) == 1 and op.param is None and of(op).position_map(op) == POSITION_WISE
            and of(op).added_table(op) is None and all(of(op).local_along(op, d, 0) is True for d in lead))


def known_chain(sc, instance: int, index: int) -> Chain:
    """Input ``index`` of op ``instance`` followed upstream (`StepContext.producer`) through `absorbable` maps whose
    output only the next op reads (an activation, an offset, a parameter-free norm, a reshape): the region's input
    side, whose source has its gradient from the region."""
    maps = []
    reader = sc.upstream[instance][0]
    tensor = reader.inputs[index]
    producer, stat = sc.producer(instance, index)
    while producer is not None:
        op = sc.upstream[producer][0]
        if not absorbable(op) or any(c is not reader for c in consumers(sc.graph, tensor)):
            break
        maps.append((producer, op))
        reader, tensor = op, op.inputs[0]
        producer, stat = sc.producer(producer, 0)
    return Chain(tensor, producer, stat, tuple(reversed(maps)))


def maps_after(sc, op, lead) -> tuple:
    """The `absorbable` maps local along ``lead`` after ``op``, each its input's only reader: the region's output
    side."""
    maps, out = [], op.output
    while out not in sc.graph.loss_inputs:
        users = consumers(sc.graph, out)
        if len(users) != 1 or not absorbable(users[0], lead):
            break
        maps.append(users[0])
        out = users[0].output
    return tuple(maps)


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
    """``x`` through ``maps`` (ops), each run by its executor."""
    from .primitives import of
    for op in maps:
        x = of(op).run(op, [x], None, ctx)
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
    """A drawn source gradient's moments for the signals, the loss kernel and a use-shared gradient, and its radial share
    E[(dx . x)^2] / (E|x|^2 E dx_i^2) over a row (a lane's features where the source has the lanes' dims)."""
    signal: PositionMoments
    kernel: PositionMoments
    shared: PositionMoments
    radial: float


class Draw:
    """One op instance's draw (`assumptions.DELTA_RULE_DRAW`) over its region (`step_constants.Region`): its inputs'
    sources drawn (`known_chain`), mapped to its inputs and laid out as lanes, the op run, then the maps after it
    (`maps_after`); the moments ``outs`` of its output and each map's, and per output gradient law each source's
    gradient moments, by the region's joint vector-Jacobian product (`gradients`), with relative standard errors ``se``.
    ``run``: the op on lanes (one tensor per input); ``lead``: the dims a lane slices (every input's and the output's
    leading dims); ``lane_bytes``: what one lane-position of a chunk's forward and backward holds; ``gates``: input
    indices whose source must be stated Gaussian (their law is the image of that source's)."""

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
        self.after = maps_after(sc, op, lead)
        xs = sc.upstream[sc.instance][1]
        extents = {sc.extent(x) for x in xs}
        if len(extents) != 1:
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: its inputs have position extents "
                                   f"{sorted(extents)}")
        if any(t.dims[:len(lead)] != lead or len(t.dims) > len(lead) + 1 for t in (*op.inputs, op.output)):
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: a draw's lanes slice the lead dims "
                                   "every input and the output start with")
        if self.ctx.unit and (self.after or any(c.maps for c in chains)):
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: unit scaling's output scales of the "
                                   "maps its draw runs are not applied to it")
        (t,) = extents
        self.positions, self.lead, self.heads = t, lead, self.ctx.numel(lead)
        self.out_shape = tuple(self.ctx.size(d) for d in op.output.dims)
        self.sources = tuple(dict.fromkeys((c.producer, c.source) for c in chains))
        for i, c in enumerate(chains):
            if not stated_gaussian(c.stat):
                if i in gates:
                    raise FirstStepRefused(f"first-step coefficients of {op.output.name}: its gate {op.inputs[i].name}'s "
                                           f"source {c.source.name} is not stated Gaussian (kurtosis {c.stat.kurt:g}, "
                                           "mean absolute value not a Gaussian's): the gate's law is not derived")
                sc.state(DRAWN_NON_GAUSSIAN_SOURCE)
        lanes = max(DRAW_LANES, math.ceil(DRAW_POSITIONS / t))
        self.groups = math.ceil(lanes / (DRAW_SEQUENCES * self.heads))
        free = DRAW_BYTES - self._held_bytes()
        self.chunk = max(free, 0) // (lane_bytes * t * self.heads)
        if self.chunk == 0:
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: a draw at {t} positions holds "
                                   f"{self._held_bytes()} bytes and one sequence's scan {lane_bytes * t * self.heads}, "
                                   f"over the cap of {DRAW_BYTES}")
        self.lane_blocks = np.array([(n // DRAW_SEQUENCES) * self.heads + h for n in range(self.sequences)
                                     for h in range(self.heads)])
        sources = self._sources(sc)
        self.outs = [PositionMoments(t, self.groups * self.heads) for _ in (op, *self.after)]
        with torch.no_grad():
            for a, b in self._chunks():
                for moments, y in zip(self.outs, self._forward({k: x[a:b] for k, x in sources.items()})):
                    moments.add(y.reshape(len(y), t, -1).numpy(), self.lane_blocks[a * self.heads:b * self.heads])
        self.se = {m.output.name: moments.relative_se() for m, moments in zip((op, *self.after), self.outs)}
        self._certified(self.se)
        # independent sources that read one fixed-size input are not independent at any width: their scores and
        # values meet across positions with overlap f, an excess up to f (T - 1) of the memory sum (P52), refused where
        # the draw would resolve it
        overlap = shared_fixed_input(sc, list(dict.fromkeys(source for _, source in self.sources)))
        if overlap is not None and overlap[0] * (t - 1) > self.se[op.output.name]:
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: two of its inputs' sources read "
                                   f"the fixed-size input {overlap[1]} (overlap f = {overlap[0]:.3g}): their meeting "
                                   f"across {t} positions, up to f (T - 1) = {overlap[0] * (t - 1):.3g} of the memory "
                                   "sum (P52), is beyond the draw's resolution, which reads them independent")
        self._gradients: dict = {}

    @property
    def sequences(self) -> int:
        return self.groups * DRAW_SEQUENCES

    def _certified(self, se: dict) -> None:
        """Refuses a quantity whose relative standard error exceeds `DRAW_CERTIFIED_SE`."""
        worst = max(se, key=se.get)
        if se[worst] > DRAW_CERTIFIED_SE:
            raise FirstStepRefused(f"first-step coefficients of {self.op.output.name}: the draw reads {worst}'s mean "
                                   f"square to a relative standard error of {se[worst]:.2g}, above "
                                   f"{DRAW_CERTIFIED_SE:g} (rare rows dominate it: a tail the draw cannot certify)")

    def _held_bytes(self) -> int:
        """What the draw holds besides a chunk's scan: the drawn sources (float64), the three output gradient draws,
        the moments' per-block sums (the outputs', and three per source) and position matrices (two per output and
        source, one being formed)."""
        size, t = self.ctx.numel, self.positions
        sources = sum(size(c.source.dims) for c in self.chains)
        out = size(self.op.output.dims)
        arrays = self.sequences * t * 8 * (sources + 3 * out)
        sums = self.groups * t * 8 * ((1 + len(self.after)) * out + 3 * sources)
        matrices = (3 + len(self.after) + 2 * len(self.chains)) * t * t * 8
        return arrays + sums + matrices

    def _chunks(self):
        return [(a, min(a + self.chunk, self.sequences)) for a in range(0, self.sequences, self.chunk)]

    def _sources(self, sc) -> dict:
        """Each source drawn: (sequences, positions, *features) float64."""
        rng = np.random.default_rng([self.seed, 0])
        stats = {(c.producer, c.source): c.stat for c in self.chains}
        return {key: gaussian_source(stats[key], key[1], sc, self.groups, rng) for key in self.sources}

    def _forward(self, sources: dict) -> list:
        """The op's output and its maps' on lanes, from a chunk of sources."""
        import torch
        with torch.random.fork_rng():
            torch.manual_seed(self.seed)            # a map that draws (dropout) draws reproducibly
            values = {}
            for x, c in zip(self.op.inputs, self.chains):
                if x not in values:
                    image = chain_image(sources[(c.producer, c.source)], [op for _, op in c.maps], self.ctx)
                    values[x] = self._lanes(image, x).float()
            outs = [self.run([values[x] for x in self.op.inputs])]
            for op in self.after:
                outs.append(chain_image(outs[-1], [op], self.ctx))
        return outs

    def _lanes(self, x, tensor):
        """(sequences, positions, *lead[, features]) -> (sequences x lead slices, positions, 1 per lead dim[,
        features])."""
        n, t = x.shape[:2]
        ones = (1,) * len(self.lead)
        x = x.reshape(n, t, self.heads, -1).transpose(1, 2).reshape(n * self.heads, t, *ones, -1)
        return x[..., 0] if tensor.dims == self.lead else x

    def _rows(self, x, tensor):
        """A source's array as rows: per lane where its dims start with the lead dims, else per sequence."""
        n, t = x.shape[:2]
        if tensor.dims[:len(self.lead)] == self.lead:
            return x.reshape(n, t, self.heads, -1).transpose(1, 2).reshape(n * self.heads, t, -1), True
        return x.reshape(n, t, -1), False

    def gradients(self, g, sc, profiled=()) -> dict:
        """Per source ((producer, tensor)), its `Gradient` for the gradient ``g`` at the region's output (drawn at its
        position law, at its loss kernel, and shared by every use of a group), by the region's joint vector-Jacobian
        product; the sources ``carried`` from inputs ``profiled`` are read divided by the root of g's profile, the
        variable `Stat.profile` scales. Cached per law of g."""
        key = (sc.uses_of(g).within.tobytes(), sc.uses_of(g).across_matrix.tobytes(),
               g.loss_kernel.within.tobytes(), g.loss_kernel.across_matrix.tobytes(),
               None if g.profile is None else g.profile.tobytes())
        if key not in self._gradients:
            self._gradients[key] = self._draw_gradients(g, sc, self.carried(profiled))
        return self._gradients[key]

    def carried(self, profiled) -> set:
        """The sources the output's coordinate profile reaches unmixed: of ``profiled`` inputs (indices) of the output's
        dims, through maps that carry a profile (`Primitive.first_step_profile`)."""
        from .primitives import of
        from .primitives.base import CARRIES
        out = set()
        for i in profiled:
            c = self.chains[i]
            maps = [op for _, op in c.maps] + list(self.after)
            if c.source.dims == self.op.output.dims and all(of(op).first_step_profile == CARRIES for op in maps):
                out.add((c.producer, c.source))
        return out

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
        drawn = {kind: (torch.from_numpy(colouring(u).grouped(rows, DRAW_SEQUENCES, self.groups, rng)) * root)
                 .reshape(self.sequences, t, *self.out_shape) for kind, u in laws.items()}
        moments, radial, energy = {}, dict.fromkeys(self.sources, 0.0), dict.fromkeys(self.sources, 0.0)
        sources = self._sources(sc)
        for a, b in self._chunks():
            leaves = {k: x[a:b].clone().requires_grad_() for k, x in sources.items()}
            with torch.enable_grad():
                out = self._forward(leaves)[-1]
                for kind, gk in drawn.items():
                    seed = self._lanes(gk[a:b], self.op.output).reshape(out.shape).to(out.dtype)
                    grads = torch.autograd.grad(out, list(leaves.values()), seed, retain_graph=True)
                    for (k, x), dx in zip(leaves.items(), grads):
                        dx = dx.detach() / root.reshape(self.out_shape) if k in profiled else dx.detach()
                        flat, per_lane = self._rows(dx, k[1])
                        blocks = (self.lane_blocks[a * self.heads:b * self.heads] if per_lane
                                  else np.arange(a, b) // DRAW_SEQUENCES)
                        if (k, kind) not in moments:
                            moments[(k, kind)] = PositionMoments(t, self.groups * (self.heads if per_lane else 1),
                                                                 kind != "shared")
                        moments[(k, kind)].add(flat.numpy(), blocks)
                        if kind == "signal":
                            value, _ = self._rows(x.detach(), k[1])
                            radial[k] += float(torch.square((flat * value).sum(-1)).sum())
                            energy[k] += float(torch.square(value).sum())
        out = {}
        for k in self.sources:
            signal = moments[(k, "signal")]
            self.se[k[1].name] = signal.relative_se()
            ratio = radial[k] / energy[k] / signal.ms if energy[k] > 0 and signal.ms > 0 else 1.0
            out[k] = Gradient(signal, moments[(k, "signal" if same else "kernel")], moments[(k, "shared")], ratio)
        self._certified({k[1].name: self.se[k[1].name] for k in self.sources})
        return out
