"""A residual stack's covariance state at a `LimitModel`'s particles, and its branch groups' first-step gain and curvature
by Gaussian readout elimination (`tp.adam_gauss`): Adam's psi never acts on a sampled readout.

One init forward of the joint (step, held-out) batch (a `LimitModel` without init slices: no K^2 table at K classes)
gives each branch's input Gram C (its pre-map's output over the particles), the pre-maps' and the final map's row scales
D (`_scale`) and the readout's entry variance. A branch's units are the connected components of its interior's
coordinate dependence (`_units`), all of one shape; they are drawn fresh from the unit law at the particles' Gram:
projections a_b ~ N(0, sigma_b^2 C) per coordinate, interior parameters from their init. Three independent draws per
branch: P's, all of its particles' units, for the adjoint sweep P_k = T_k*(U U') (each layer by `PROBES` random
cotangents; used nonlinearly, its sampling bias is O(1/V), part of the particle bias nested Richardson cancels), and
copies A and B at `COPY_VIRTUAL` (used linearly, unbiased at any unit count): a group's sources and transport come from
one copy, so gain is the copies' mean and curvature the U-statistic of the two (P118 Th 11) on one sampled label
pattern.

Units of a, b: a = lam gain, b = lam^2 curvature, lam = eta mult s N for the group's lr eta, multiplier mult, its
gradient's scale s = |factor| sqrt(Var R) (R the readout's effective entries) and N its coordinates per source (input
width x units for a matrix, units for an interior parameter), each a `Scalar` in the width ratio whose exponent must
vanish; the damping e = (eps / mult) / s by exponent: sign below the gradient's, held at it (Adam's psi_e); a dominating
eps makes the step linear in the gradient (not this path).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .. import roles
from ..errors import LimitRefusal
from ..graph import Op
from ..param_geometry import param_geometry
from ..primitives import of
from ..primitives.base import weight_std
from . import adam_gauss as ag
from .branches import Branch, Stack, site, stack
from .nested import Leading
from .program import LimitModel, keyed, transform_of
from .limits import AdamEntrywise
from .series import Scalar
from .tape import Layout

CONSISTENT = 1e-9     # relative: the interior as run here reproduces the limit's forward on its own particles
COPY_VIRTUAL = 1      # particles per unit of base size in each copy's draws (A, B): its units (sources and transports)
SCALE_DIRECTIONS = 64 # coordinates a norm's isotropic gain is read on (`_scale`)
PROBES = 16           # cotangents per unit in the adjoint sweep's sampled layers (`_Branch.adjoint`)
_TANGENTS = 32        # directions per batched JVP
_PROBE_BATCH = 4      # cotangents per batched VJP


def qualifies(model, name: str, optimizer, graph_stack: Stack | None) -> bool:
    """Whether group ``name`` is a branch site stepped by the limit's entrywise Adam (`AdamEntrywise`): a coordinatewise
    step whose first step is psi_e(G) = G / (|G| + e)."""
    if graph_stack is None or site(graph_stack, name) is None:
        return False
    p = model.graph.params[name]
    rule = transform_of(optimizer, p, param_geometry(model.graph)[name]).limit_rule()
    return isinstance(rule, AdamEntrywise)


def graph_stack(graph) -> Stack | None:
    """The residual stack the limit readout reads (`branches.stack`), or None: no limit readout (`kappa._readout`), a
    stream of repeated blocks (each layer's copy its own site: not wired), or not a stack."""
    from .kappa import _readout
    try:
        return None if roles.blocks(graph) else stack(graph, _readout(graph))
    except LimitRefusal:
        return None


# ----- reading the particles -------------------------------------------------------------------------------------------

def _value(limit: LimitModel, name: str) -> torch.Tensor:
    """A tensor's r^0 coefficient at init (zero where absent), refused unless it is the leading order."""
    node = limit.values[(name, 0)]
    if node.refused:
        raise LimitRefusal(f"{name} at init reads: {'; '.join(sorted(node.refused))}")
    if node.value.lead is not None and node.value.lead > 0:
        raise LimitRefusal(f"{name} grows at init")
    coef = node.value.coef(0)
    return torch.zeros(node.shape, dtype=limit.dtype) if coef is None else coef


def _rows(x: torch.Tensor) -> np.ndarray:
    """(B T, coordinates) of a (B, T, ...) array."""
    return x.reshape(x.shape[0] * x.shape[1], -1).numpy()


def _gram(x: torch.Tensor) -> np.ndarray:
    r = _rows(x)
    return r @ r.T / r.shape[1]


def _ctx(limit: LimitModel, op: Op, virtual: int | None = None):
    """The executor's context for ``op`` with its fused factor (its exponent zero) and, given ``virtual``, every growing
    dim at that many particles per unit of base size."""
    def factor(o):
        f = limit.factor(o)
        if f.exp != 0:
            raise LimitRefusal(f"{o.output.name}: its factor grows like r^{f.exp}: not a fixed per-unit map")
        return f.coef
    ctx = dataclasses.replace(limit.context(op), factor=factor)
    if virtual is None:
        return ctx
    return dataclasses.replace(ctx, size=lambda d: limit.layout.base[d.name] * (virtual if Layout.grows(d) else 1))


def _run(limit: LimitModel, ops, values: dict, params: dict, virtual: int | None = None) -> dict:
    """Execute ``ops`` (graph order) on arrays: the executor's run of each, as the limit's forward at r^0."""
    values = dict(values)
    for op in ops:
        w = None if op.param is None else params[op.param.name]
        values[op.output.name] = of(op).run(op, [values[t.name] for t in op.inputs], w, _ctx(limit, op, virtual))
    return values


def _param(limit: LimitModel, op: Op) -> torch.Tensor:
    """A parameter's leading (r^0) value at init; a vanishing one is zero there, a growing one refused."""
    node = limit.params[limit._param_key(op, 0)]
    if node.value.lead is not None and node.value.lead > 0:
        raise LimitRefusal(f"{op.param.name} grows at init")
    coef = node.value.coef(0)
    return torch.zeros(node.shape, dtype=limit.dtype) if coef is None else coef


def _jvp(fn, primals: list, tangents: list) -> torch.Tensor:
    """fn's directional derivatives: each tangent stacked along the batch axis with its own copy of the primals."""
    k = tangents[0].shape[0] // primals[0].shape[0]
    reps = [p.repeat(k, *[1] * (p.dim() - 1)) for p in primals]
    return torch.func.jvp(fn, tuple(reps), tuple(tangents))[1]


def _scale(limit: LimitModel, norms, x: torch.Tensor, gen: torch.Generator) -> np.ndarray:
    """D_t = (tr(J_t' J_t) / n)^1/2 per row of the norms' Jacobian at ``x`` (B, T, n): an isotropic tangent's RMS gain
    (P119 (4.8); its projection part O(1/n) of particle bias), the trace's mean read on `SCALE_DIRECTIONS` coordinates
    drawn without replacement (unbiased for D_t^2)."""
    if not norms:
        return np.ones(x.shape[0] * x.shape[1])
    params = {op.param.name: _param(limit, op) for op in norms if op.param is not None}
    fn = lambda y: _run(limit, norms, {norms[0].inputs[0].name: y}, params)[norms[-1].output.name]
    b, t, n = x.shape
    picked = torch.randperm(n, generator=gen)[:SCALE_DIRECTIONS]
    total = torch.zeros(b, t, dtype=x.dtype)
    for lo in range(0, len(picked), _TANGENTS):
        coords = picked[lo:lo + _TANGENTS]
        tangent = torch.zeros(len(coords), b, t, n, dtype=x.dtype)
        tangent[torch.arange(len(coords)), :, :, coords] = 1.0
        out = _jvp(fn, [x], [tangent.reshape(len(coords) * b, t, n)])
        total += out.reshape(len(coords), b, t, -1).pow(2).sum((0, 3))
    return (total / len(picked)).sqrt().reshape(-1).numpy()


# ----- a branch's units ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Units:
    """Each unit's coordinates: per input (projection output or interior parameter) an index array (units, slots)
    into its flattened coordinates (row-major past the batch and position axes for a projection), and its outputs
    (units, d)."""
    inputs: dict
    outputs: np.ndarray

    @property
    def count(self) -> int:
        return len(self.outputs)


class Interior:
    """A branch's interior at ``virtual`` particles per unit of base size, as the limit runs it."""

    def __init__(self, limit: LimitModel, branch: Branch, virtual: int):
        self.limit, self.branch, self.virtual = limit, branch, virtual
        self.names = [op.output.name for op in branch.projections]
        self.params = [op for op in branch.interior if op.param is not None and
                       any(map(Layout.grows, op.param.shape))]
        self.fixed = {op.param.name: _param(limit, op) for op in branch.interior
                      if op.param is not None and op not in self.params}

    def shape(self, name: str) -> tuple:
        t = self.limit.graph.tensors[name]
        return tuple(self.limit.layout.base[d.name] * (self.virtual if Layout.grows(d) else 1) for d in t.dims)

    def run(self, inputs: list, params: list) -> torch.Tensor:
        values = dict(zip(self.names, inputs))
        weights = {**self.fixed, **{op.param.name: w for op, w in zip(self.params, params)}}
        return _run(self.limit, self.branch.interior, values, weights, self.virtual)[self.branch.out.inputs[0].name]

    def fresh(self, gram_root: np.ndarray, rows: tuple, gen: torch.Generator, nest: int,
              generic: bool = False) -> tuple[list, list]:
        """Projections a_b ~ N(0, sigma_b^2 C) per coordinate, the leading particles of a draw at ``nest``, and the
        interior parameters' init draws (their leading order); ``generic``: sigma_b = 1 and standard normal
        parameters, a point off every init's structural zeros (`_units`)."""
        root = torch.from_numpy(gram_root)
        inputs = []
        for op in self.branch.projections:
            shape = self.shape(op.output.name)
            drawn = [self.limit.layout.base[d.name] * (nest if Layout.grows(d) else 1) for d in op.output.dims]
            noise = Leading.of(shape, drawn).normal(len(root), gen, root.dtype)          # (coordinates, rows)
            sd = 1.0 if generic else math.sqrt(_projection_var(self.limit, op))
            inputs.append((sd * noise @ root.T).T.reshape(*rows, *shape))
        params = []
        for op in self.params:
            init = self.limit.init[op.param.name]
            shape = tuple(self.limit.layout.base[d.name] * (self.virtual if Layout.grows(d) else 1)
                          for d in op.param.shape)
            if generic:
                params.append(torch.randn(shape, generator=gen, dtype=self.limit.dtype))
                continue
            if init is None or init.exp < 0:
                params.append(torch.zeros(shape, dtype=self.limit.dtype))
                continue
            if init.exp > 0:
                raise LimitRefusal(f"{op.param.name} grows at init")
            seed = int(torch.randint(0, 2 ** 62, (1,), generator=gen))
            params.append(self.limit._draw(op, tuple(op.param.shape), shape, init.coef, seed))
        return inputs, params


def _projection_var(limit: LimitModel, op: Op) -> float:
    """sigma_b^2: the variance of a projection's coordinates per unit of its input's mean square, (scale factor)^2."""
    w, f = limit.params[limit._param_key(op, 0)], limit.factor(op)
    if w.scale is None:
        return 0.0
    if w.scale.exp + f.exp != 0:
        raise LimitRefusal(f"{op.param.name}: its output grows like r^{w.scale.exp + f.exp} at init")
    return (w.scale.coef * f.coef) ** 2


def _input_jvp(interior: Interior, inputs: list, params: list, tangents: list) -> torch.Tensor:
    """(k, B, T, outputs): the interior's derivatives along k input directions stacked along the batch axis."""
    out = _jvp(lambda *xs: interior.run(list(xs), params), inputs, tangents)
    return out.reshape(-1, *inputs[0].shape[:2], out.shape[-1])


def _param_jvp(interior: Interior, inputs: list, params: list, j: int, tangent: torch.Tensor) -> torch.Tensor:
    """(B, T, outputs): the interior's derivative along ``tangent`` of its j-th per-unit parameter."""
    fn = lambda w: interior.run(inputs, [w if i == j else p for i, p in enumerate(params)])
    out = torch.func.jvp(fn, (params[j],), (tangent,))[1]
    return out.reshape(*inputs[0].shape[:2], out.shape[-1])


def _input_directions(x: torch.Tensor, coords: np.ndarray, positions, weights) -> list:
    """Tangents (k B, T, ...) for an input like ``x``: direction i is ``weights`` on ``coords[i]`` at ``positions[i]``
    (every sequence)."""
    b, t = x.shape[:2]
    out = torch.zeros(len(coords), b, t, x[0, 0].numel(), dtype=x.dtype)
    for i, (c, u) in enumerate(zip(coords, positions)):
        out[i, :, u, c] = weights
    return out.reshape(len(coords) * b, *x.shape[1:])


def _units(interior: Interior, inputs: list, params: list) -> Units:
    """Connected components of the interior's coordinate dependence (an input coordinate, at weights over the positions
    of one sequence, moves an output coordinate), checked alike in shape; within a unit, by coordinate."""
    first = [x[:1] for x in inputs]
    t = first[0].shape[1]
    weights = 0.5 + torch.rand(t, generator=torch.Generator().manual_seed(0), dtype=first[0].dtype)
    hits = []
    for i, x in enumerate(first):
        n = x[0, 0].numel()
        for lo in range(0, n, _TANGENTS):
            coords = np.arange(lo, min(n, lo + _TANGENTS))[:, None]
            ts = [_input_directions(y, coords, [slice(None)] * len(coords), weights[:, None]) if j == i else
                  torch.zeros(len(coords), *y.shape[1:], dtype=y.dtype) for j, y in enumerate(first)]
            hits.append(_input_jvp(interior, first, params, ts).ne(0).flatten(1, 2).any(1))
    for j, w in enumerate(params):
        for c in range(w.numel()):
            tangent = torch.zeros_like(w).reshape(-1)
            tangent[c] = 1.0
            hits.append(_param_jvp(interior, first, params, j, tangent.reshape(w.shape)).ne(0).flatten(0, 1).any(0)[None])
    hit = torch.cat(hits).numpy()
    sizes = [x[0, 0].numel() for x in first] + [w.numel() for w in params]
    n_in, n_out = hit.shape
    r, c = hit.nonzero()
    graph = coo_matrix((np.ones(len(r)), (r, n_in + c)), shape=(n_in + n_out,) * 2)
    count, label = connected_components(graph, directed=False)
    units = np.unique(label[n_in:])
    keys = interior.names + [op.param.name for op in interior.params]
    bounds = np.cumsum([0] + sizes)
    per = {key: [np.flatnonzero(label[lo:hi] == u) for u in units]
           for key, lo, hi in zip(keys, bounds[:-1], bounds[1:])}
    per["out"] = [np.flatnonzero(label[n_in:] == u) for u in units]
    if len(units) != count or any(len({len(x) for x in v}) != 1 for v in per.values()):
        raise LimitRefusal(f"{interior.branch.add.output.name}: its interior is not a per-unit map (its coordinates' "
                           "dependence components differ in shape, or one reaches no output)")
    outputs = np.stack(per.pop("out"))
    return Units({key: np.stack(v) for key, v in per.items()}, outputs)


@dataclass
class Draw:
    """One fresh draw of a branch's units: per projection its Jacobians (units, slots, B, T, T, d), per interior
    parameter its tangents (units, slots, B T, d), and the units' outputs (units, B T, d)."""
    jac: dict
    tangents: dict
    outputs: np.ndarray


def _draw(interior: Interior, units: Units, inputs: list, params: list) -> Draw:
    b, t = inputs[0].shape[:2]
    out = interior.run(inputs, params).reshape(b * t, -1)
    gather = lambda o: np.moveaxis(o[..., units.outputs], -2, 0)         # (..., outputs) -> (units, ..., d)
    jac = {}
    for i, (name, x) in enumerate(zip(interior.names, inputs)):
        slots = units.inputs[name]                                        # (units, S)
        directions = [(s, u) for s in range(slots.shape[1]) for u in range(t)]
        found = np.zeros((units.count, slots.shape[1], b, t, t, units.outputs.shape[1]))
        for lo in range(0, len(directions), _TANGENTS):
            chunk = directions[lo:lo + _TANGENTS]
            ts = [_input_directions(x, [slots[:, s] for s, _ in chunk], [u for _, u in chunk], 1.0) if j == i else
                  torch.zeros(len(chunk) * b, *y.shape[1:], dtype=y.dtype) for j, y in enumerate(inputs)]
            moved = gather(_input_jvp(interior, inputs, params, ts).numpy())      # (units, k, B, T, d)
            for k, (s, u) in enumerate(chunk):
                found[:, s, :, :, u] = moved[:, k]
        jac[name] = found
    tangents = {}
    for j, op in enumerate(interior.params):
        slots = units.inputs[op.param.name]
        found = np.zeros((units.count, slots.shape[1], b * t, units.outputs.shape[1]))
        for s in range(slots.shape[1]):
            tangent = torch.zeros_like(params[j]).reshape(-1)
            tangent[slots[:, s]] = 1.0
            found[:, s] = gather(_param_jvp(interior, inputs, params, j, tangent.reshape(params[j].shape))
                                 .reshape(b * t, -1).numpy())
        tangents[op.param.name] = found
    return Draw(jac, tangents, gather(out.numpy()))


# ----- what the init forward refuses ----------------------------------------------------------------------------------

def _downstream(ops, start: str) -> set[str]:
    """The tensors of ``ops`` (graph order) computed from ``start``, ``start`` included."""
    reached = {start}
    for op in ops:
        if any(t.name in reached for t in op.inputs):
            reached.add(op.output.name)
    return reached


def _blocked(limit: LimitModel, ops, start: str | None = None) -> str | None:
    """The first refusal a derivative through ``ops`` from ``start`` (None: from any input) reads: a refused gradient
    (`Tape.refuse_gradient`, e.g. a norm's eps-dominated tail) or a rule degenerate at init (`LimitModel.degenerate_at_
    init`) on its way."""
    names = [op.output.name for op in ops]
    if start is not None:
        names = [n for n in names if n in _downstream(ops, start)] + [start]
    for name in names:
        node = limit.values.get((name, 0))
        if node is not None and node.grad_refused:
            return "; ".join(sorted(node.grad_refused))
        if name in limit._degenerate:
            return f"{name}: {limit._degenerate[name][0]}"
    return None


# ----- one replica ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Moments:
    """One replica's a and b at its width, each with the certified error of its quadratures."""
    a: float
    b: float
    a_err: float
    b_err: float


@dataclass
class _Branch:
    """A branch's state at the particles: its interiors, units, input Gram (root), row scale, its coefficient in the
    stream alpha (squared) and alpha^2 sigma_o^2 (what one unit output injects into the stream per unit variance)."""
    branch: Branch
    gram: np.ndarray
    root: np.ndarray
    scale: np.ndarray
    alpha2: float
    out_var: float
    interiors: dict
    units: dict
    blocked: str | None

    def interior(self, limit: LimitModel, virtual: int, rows: tuple) -> tuple[Interior, Units]:
        if virtual not in self.interiors:
            self.interiors[virtual] = Interior(limit, self.branch, virtual)
            inputs, params = self.interiors[virtual].fresh(self.root, rows, torch.Generator().manual_seed(0), virtual,
                                                           generic=True)
            self.units[virtual] = _units(self.interiors[virtual], inputs, params)
            shapes = {tuple(len(v[0]) for v in u.inputs.values()) + (u.outputs.shape[1],) for u in self.units.values()}
            if len(shapes) != 1:
                raise LimitRefusal(f"{self.branch.add.output.name}: its units grow with the width: not fixed-size")
        return self.interiors[virtual], self.units[virtual]

    def draw(self, limit: LimitModel, virtual: int, rows: tuple, gen: torch.Generator, nest: int) -> Draw:
        interior, units = self.interior(limit, virtual, rows)
        inputs, params = interior.fresh(self.root, rows, gen, nest)
        return _draw(interior, units, inputs, params)

    def layer(self, draw: Draw, limit: LimitModel, rows: tuple) -> ag.Layer:
        names = [op.output.name for op in self.branch.projections]
        var = np.concatenate([np.full(draw.jac[n].shape[1], _projection_var(limit, op))
                              for n, op in zip(names, self.branch.projections)])
        units, _, _, _, _, d = draw.jac[names[0]].shape
        jacs = (np.concatenate([draw.jac[n][h] for n in names]) for h in range(units))
        return ag.layer(jacs, var * self.out_var / (units * d), self.scale, rows)

    def adjoint(self, limit: LimitModel, x: np.ndarray, virtual: int, rows: tuple, gen: torch.Generator,
                nest: int) -> np.ndarray:
        """Its layer's adjoint X -> X + alpha^2 sigma_o^2 / F D (sum_b sigma_b^2 E[g_b g_b']) D (P119 (4.9)) on a fresh
        draw of all its units at ``virtual`` (F its outputs): g = J' xi for `PROBES` cotangents xi ~ N(0, X) per output
        coordinate (sum_c J_c' X J_c in expectation), the leading particles of a draw at ``nest``."""
        interior = Interior(limit, self.branch, virtual)
        inputs, params = interior.fresh(self.root, rows, gen, nest)
        out = self.branch.out.inputs[0]
        shape = interior.shape(out.name)
        drawn = [limit.layout.base[d.name] * (nest if Layout.grows(d) else 1) for d in out.dims]
        m, n = rows[0] * rows[1], math.prod(shape)
        noise = Leading.of(shape, drawn).normal(PROBES * m, gen, limit.dtype).reshape(n, PROBES, m)
        xi = (noise @ torch.from_numpy(ag.sqrt_psd(x)).T).permute(1, 2, 0).reshape(PROBES, *rows, *shape)
        acc = np.zeros((m, m))
        for lo in range(0, PROBES, _PROBE_BATCH):
            k = len(xi[lo:lo + _PROBE_BATCH])
            reps = [y.repeat(k, *[1] * (y.dim() - 1)) for y in inputs]
            _, pull = torch.func.vjp(lambda *xs: interior.run(list(xs), params), *reps)
            for g, op in zip(pull(xi[lo:lo + _PROBE_BATCH].reshape(k * rows[0], *xi.shape[2:])),
                             self.branch.projections):
                g = g.reshape(k, m, -1).permute(1, 0, 2).reshape(m, -1).numpy()
                acc += _projection_var(limit, op) * g @ g.T
        return x + self.scale[:, None] * acc * self.scale[None, :] * self.out_var / (n * PROBES)



def _alpha(limit: LimitModel, branch: Branch) -> float:
    """The branch's coefficient in its stream: 1 for an add, a residual's factor."""
    if branch.add.kind == "add":
        return 1.0
    f = limit.factor(branch.add)
    if f.exp != 0:
        raise LimitRefusal(f"{branch.add.output.name}: its branch factor grows like r^{f.exp}")
    return f.coef


def _scalar_ratio(a: Scalar, b: Scalar) -> Scalar:
    return Scalar(a.coef / b.coef, a.exp - b.exp)


def _readout_sd(limit: LimitModel, readout: Op) -> Scalar:
    """The readout's effective entry std as a series scalar (its init and fused factor)."""
    f, init = limit.factor(readout), limit.init[readout.param.name]
    if init is None:
        return Scalar(0.0, Fraction(0))
    return Scalar(weight_std(readout, limit.ctx) * abs(f.coef), init.exp + f.exp)


def first_moments(model, names, optimizer, betas, virtual: int, nest: int, seed: int, law: torch.Tensor,
                  step_batch, held_out) -> tuple[dict, tuple]:
    """({group: its `Moments` on this replica at ``virtual``, or why not (a str)}, what the limit stated) for branch sites stepped by entrywise
    Adam (`qualifies`): the init forward of the joint batch at ``virtual`` particles (random sources the leading ones of
    a draw at ``nest``), its covariance state and Gaussian readout elimination (module docstring). "linear": the group's
    eps dominates its gradient (its step is linear in it)."""
    from ..torch_optim import DEFAULT_EPS
    from .kappa import _flat, _logits, _readout, _rms
    tokens, targets = (torch.cat(pair) for pair in zip(step_batch[:2], held_out[:2]))
    inputs = {name: torch.cat((x, held_out[2][name])) for name, x in step_batch[2].items()}
    limit = LimitModel(model.graph, model.derivation, model.rules, optimizer, dict(model.shape.base),
                       dict(model.shape.base_depth), dict(model.shape.ratios), base_lr=1.0, base_eps=DEFAULT_EPS,
                       betas=betas, virtual=virtual, sample=virtual, nest=nest, seed=seed, slices=False)
    if limit.blocks:
        raise LimitRefusal("repeated stream blocks: each layer's copy is its own site (not wired)")
    limit.forward(tokens, step=0, inputs=inputs)
    if _rms(_flat(_logits(limit))) > 0:
        raise LimitRefusal("its init logits do not vanish in the limit (`KAPPA_LIMIT_READOUT`)")
    readout_op = _readout(limit.graph)
    graph_stack = stack(limit.graph, readout_op)
    b, t = tokens.shape
    rows, held = (b, t), step_batch[0].numel()
    states = []
    for branch in graph_stack.branches:
        if any(not Layout.grows(d) for d in branch.stream.dims):
            raise LimitRefusal(f"{branch.stream.name}: a stream with a fixed dim (several streams): not wired")
        x_hat, stream = _value(limit, branch.read.name), _value(limit, branch.stream.name)
        gram = _gram(x_hat)
        alpha2 = _alpha(limit, branch) ** 2
        state = _Branch(branch, gram, ag.sqrt_psd(gram), _scale(limit, branch.pre, stream, keyed(seed, "head state D")),
                        alpha2,
                        alpha2 * _projection_var(limit, branch.out), {}, {},
                        _blocked(limit, (*branch.pre, *branch.interior)))
        interior = Interior(limit, branch, virtual)
        here = interior.run([_value(limit, n) for n in interior.names], [_param(limit, op) for op in interior.params])
        there = _value(limit, branch.out.inputs[0].name)
        if (here - there).abs().max() > CONSISTENT * there.abs().max():
            raise LimitRefusal(f"{branch.add.output.name}: its interior run here does not reproduce the limit's forward")
        states.append(state)
    last = _value(limit, graph_stack.branches[-1].add.output.name)
    final = _scale(limit, graph_stack.final, last, keyed(seed, "head state D"))
    blocked_final = _blocked(limit, graph_stack.final)
    classes = targets[:held // t].reshape(-1)
    seen = torch.unique(classes)
    readout = ag.Readout(b * t, np.arange(held), np.arange(held, b * t), np.full(held, 1 / held),
                         np.full(b * t - held, 1 / (b * t - held)), classes.numpy(),
                         np.tile(law[seen].numpy(), (b * t - held, 1)), len(law))
    sites = {name: site(graph_stack, name) for name in names}
    first = min(k for k, _ in sites.values())
    # the adjoint sweep P_k = T_k*(U U') over P's draws: every particle's unit
    adjoint, p = {}, final[:, None] * readout.seed() * final[None, :]
    blocked = blocked_final
    for k in range(len(states) - 1, first - 1, -1):
        adjoint[k] = (p, blocked)
        if k > first:
            blocked = blocked or states[k].blocked
            p = states[k].adjoint(limit, p, virtual, rows, keyed(seed, f"head state P {k}"), nest)
    copies = {}
    for copy in "AB":
        draws = {k: states[k].draw(limit, COPY_VIRTUAL, rows, keyed(seed, f"head state {copy} {k}"), COPY_VIRTUAL)
                 for k in range(first, len(states))}
        layers = {k: states[k].layer(draws[k], limit, rows) for k in draws if k > first}
        copies[copy] = draws, layers
    sd_readout = _readout_sd(limit, readout_op)
    found = {}
    for name, (k, role) in sites.items():
        state = states[k]
        p, blocked = adjoint[k]
        op = next(o for o in limit.graph.ops if o.param is not None and o.param.name == name)
        reason = blocked or (_blocked(limit, state.branch.interior, op.output.name) if role != "out" else None)
        if reason:
            found[name] = f"its gradient reads a refusal: {reason}"
            continue
        h = limit.hyper[name]
        f = Scalar(1.0, Fraction(0)) if role == "interior" else limit.factor(op)
        s = Scalar(abs(f.coef) * sd_readout.coef, f.exp + sd_readout.exp)
        units = state.units[COPY_VIRTUAL].count // COPY_VIRTUAL
        width = math.prod(limit.layout.base[d.name] for d in state.branch.stream.dims)
        count = Scalar(units, Fraction(1)) if role == "interior" else \
            Scalar(units * width, Fraction(1 + len(state.branch.stream.dims)))
        lam = Scalar(h.lr.coef * h.mult.coef * s.coef * count.coef, h.lr.exp + h.mult.exp + s.exp + count.exp)
        if s.coef == 0:
            found[name] = "the readout is zero at init: no hidden gradient at the first step"
            continue
        if lam.exp != 0:
            found[name] = ("its first step does not move the logits at leading order (a -> 0 in the limit)"
                           if lam.exp < 0 else f"its first step makes the logits grow like r^{lam.exp}")
            continue
        eps = None if h.eps is None else _scalar_ratio(_scalar_ratio(h.eps, h.mult), s)
        if eps is not None and eps.exp > 0:
            found[name] = "linear"
            continue
        units_d = state.units[COPY_VIRTUAL].outputs.shape[1]
        site_ = ag.Site(state.gram, p, state.out_var, width / units, units_d,
                        0.0 if eps is None or eps.exp < 0 else eps.coef)
        tangents, gains = [], []
        for copy in "AB":
            draws, layers = copies[copy]
            draw = draws[k]
            if role == "projection":
                sources = [ag.projection_source(jac, site_) for jac in draw.jac[op.output.name]]
            elif role == "out":
                sources = [ag.tangent_source(np.moveaxis(o, -1, 0)[:, :, None], state.alpha2, site_)
                           for o in draw.outputs]
            else:
                sources = [ag.tangent_source(tg, site_.head_var, site_) for tg in draw.tangents[name]]
            transport = ag.Transport(1.0, tuple(layers[j] for j in range(k + 1, len(states))), final)
            moved = ag.move(ag.mean(sources), transport)
            gains.append(ag.gain(moved, readout))
            tangents.append(ag.class_tangent(moved, readout))
        curv, curv_err = ag.curvature(tangents)
        found[name] = Moments(lam.coef * np.mean([g for g, _ in gains]), lam.coef ** 2 * curv,
                              lam.coef * np.mean([e for _, e in gains]), lam.coef ** 2 * curv_err)
    return found, tuple(dict.fromkeys(s for _, s in limit.stated))
