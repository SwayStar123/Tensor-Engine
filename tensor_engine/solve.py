"""Derive the maximal stable (sigma, mu) exponents for every parameter of a graph.

Desiderata, applied to every tensor the graph computes:

* stability at init:     forward scale  <= 1 (entries O(1));
* stability in training: delta scale    <= 1 (an update changes entries by O(1));
* maximality:            every sigma, mu and free multiplier as large as allowed,
                         upstream first.

The constraints are linear in the exponents, so this is a linear program, solved
separately per scaling axis. Each tensor gets auxiliary upper-bound variables for
its forward and delta scales, which keeps constraint count linear in graph size.

A tensor's change per step is tracked in three channels (see `rules.delta`): "shared"
(set directly by a parameter update), "local" (update-driven change rotated by a random
init matrix) and "prop" (inherited from a residual stream). They differ only in how
they add up over depth. A residual stream's accumulated change is a single
variable per stream that appears on both sides of its constraints (the stream feeds
its own blocks); the LP handles that directly, and evaluation iterates to the fixed
point.

Maximality is lexicographic in graph order: each op's exponents are maximised
with all earlier ones fixed. Maximising a *sum* of exponents is wrong: the graph
has reparameterisation symmetries (e.g. a norm gain feeding three projections can
shrink while all three weights grow), and a sum rewards making an upstream tensor
vanish so that downstream parameters get larger. Upstream-first means no tensor is
sacrificed for later ones, and the result is unique by construction.

The solution is then re-evaluated exactly with `Mono` arithmetic, which checks all
constraints and assumptions and computes backward (gradient) scales.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from . import rules
from .exponents import ONE, Affine, Envelope, Mono, Var, mono_max
from .graph import Graph, Op, Param, Tensor
from .rules import Assumptions, ParamScales

STREAM_OPS = ("stream", "residual")
CHANNELS = ("shared", "local", "prop")
NO_CHANGE = {c: None for c in CHANNELS}


class DerivationError(RuntimeError):
    pass


@dataclass
class ParamResult:
    param: Param
    sigma: Mono          # effective weight entries at init
    mu: Mono             # effective weight entry change per step
    grad_out: Mono       # loss-gradient scale of the op's output
    activation: Mono     # activation multiplying the parameter in its gradient
    structure: str = "aligned"   # matrix-update structure the derivation assumed

    @property
    def grad(self) -> Mono:
        """Entry scale of the gradient w.r.t. the *effective* parameter."""
        return self.grad_out + self.activation


@dataclass
class Derivation:
    graph: Graph
    assumptions: Assumptions
    params: dict[str, ParamResult]
    forward: dict[str, Mono]
    delta: dict[str, Mono | None]      # total change per step
    own: dict[str, Mono | None]        # change caused by parameter updates (shared or local channel)
    grad: dict[str, Mono | None]
    issues: list[str] = field(default_factory=list)       # violated checks after solving
    factors: dict[str, Mono] = field(default_factory=dict)  # derived free multipliers, by tensor name
    coupled: list[str] = field(default_factory=list)       # multi-axis couplings found (see derive)

    def vanishing(self) -> dict[str, Mono]:
        """Tensors that go to zero with scale at init (fine for logits, suspicious elsewhere)."""
        return {t: s for t, s in self.forward.items() if s != ONE and s.le(ONE)}

    def lazy(self) -> dict[str, Mono | None]:
        """Computed tensors that do not learn: their change per step is small relative to their
        natural scale (their init scale, capped at 1), either in total or in the part caused
        by parameter updates (the layer is then asymptotically linear in its parameters,
        CompleteP's "lazy" regime). Entries: the offending change."""
        result = {}
        for t in self.graph.tensors.values():
            if t.producer is None or t.producer.kind in STREAM_OPS:
                continue
            natural = self.forward[t.name].min(ONE)
            total, own = self.delta[t.name], self.own[t.name]
            if total is None:
                continue   # a function of the inputs only: no parameter can change it
            if not natural.le(total):
                result[t.name] = total
            elif own is not None and not natural.le(own):
                result[t.name] = own
        return result


# ----- building the linear program ------------------------------------------------------------

class _Channels:
    """Shared by both contexts: the current change channel and terms emitted to others."""
    channel = "shared"
    emitted: dict[str, list]

    def emit(self, channel: str, term) -> None:
        self.emitted[channel].append(term)


def _delta_terms(op: Op, xs: list, change: dict, live, frozen, ctx) -> dict[str, list]:
    """Delta terms of op's output in every channel; parameters are live only in "shared"."""
    ctx.emitted = {c: [] for c in CHANNELS}
    terms = {}
    for c in CHANNELS:
        ctx.channel = c
        terms[c] = rules.delta(op, xs, [change[t][c] for t in op.inputs], live if c == "shared" else frozen, ctx)
    return {c: terms[c] + ctx.emitted[c] for c in CHANNELS}


class _LPContext(_Channels):
    def __init__(self, assumptions: Assumptions, known: dict[str, Mono]):
        self.assumptions = assumptions
        self.known = known   # exact forward scales from the previous solve, by tensor name
        self.rows: list[tuple[Affine, str]] = []   # each row means: expr <= 0

    def le(self, expr, bound: Mono, why: str) -> None:
        if isinstance(expr, Mono):
            expr = Affine(expr)
        self.rows.append((expr - bound, why))

    require_le = le

    def exact(self, op: Op, x):
        # Only an upper bound is known while building the LP; use the scale found by the
        # previous solve (unit at first). derive() iterates this to a fixed point.
        return self.known.get(op.inputs[0].name, ONE)

    def factor(self, op: Op):
        fixed = op.attrs["factor"]
        return fixed if fixed is not None else Affine.var(Var("alpha", op.output.name))


def _bound_var(ctx: _LPContext, terms: list, var: Var, target_why: str):
    """An upper-bound variable for max(terms), itself required to be <= 1."""
    if not terms:
        return None
    v = Affine.var(var)
    for term in terms:
        ctx.le(term - v, ONE, f"term of {var}")
    ctx.le(v, ONE, target_why)
    return v


def _build(graph: Graph, a: Assumptions, known: dict[str, Mono], zero: set[str]):
    ctx = _LPContext(a, known)
    live = {}
    for name in graph.params:
        mu = Affine.var(Var("mu", name))
        live[name] = ParamScales(None if name in zero else Affine.var(Var("sigma", name)), mu, mu)
    frozen = {name: ParamScales(s.sigma, None, s.grown) for name, s in live.items()}
    fwd: dict[Tensor, object] = {}
    exact: dict[Tensor, object] = {}   # exact affine forward scale where every rule on the path is single-term
    change: dict[Tensor, dict] = {}
    for t in graph.tensors.values():
        if t.producer is None:
            fwd[t], exact[t], change[t] = ONE, ONE, NO_CHANGE

    for op in graph.ops:
        out = op.output
        name = op.param.name if op.param else None
        xs = [fwd[t] for t in op.inputs]
        forward_terms = rules.forward(op, xs, live.get(name), ctx)
        exact_inputs = [exact[t] for t in op.inputs]
        exact_terms = rules.forward(op, exact_inputs, live.get(name), ctx) if None not in exact_inputs else []
        exact[out] = exact_terms[0] if len(exact_terms) == 1 else None
        if out in graph.unit_tensors:
            # "Exactly unit" is also a lower bound, which upper-bound variables cannot express.
            # Use the exact expression when there is one, else the previous solve's exact scales.
            if exact[out] is None:
                fallback = rules.forward(op, [known.get(t.name, x) for t, x in zip(op.inputs, xs)], live.get(name), ctx)
                if len(fallback) != 1:
                    raise DerivationError(f"unit scale of {out.name} needs a single-term forward rule")
                ctx.le(-fallback[0], ONE, f"{out.name} is exactly unit scale at init")
            else:
                ctx.le(-exact[out], ONE, f"{out.name} is exactly unit scale at init")
        fwd[out] = _bound_var(ctx, forward_terms, Var("F", out.name), f"{out.name} is O(1) at init")
        terms = _delta_terms(op, xs, change, live.get(name), frozen.get(name), ctx)

        if op.kind in STREAM_OPS:
            stream = graph.stream_of(out).name
            S = Affine.var(Var("S", stream))
            for term in (t for c in CHANNELS for t in terms[c]):
                ctx.le(term - S, ONE, f"change of stream {stream}")
            ctx.le(S, ONE, f"stream {stream} changes by O(1) per step")
            change[out] = {**NO_CHANGE, "prop": S}
        else:
            change[out] = {c: _bound_var(ctx, terms[c], Var("D" + c, out.name), f"{out.name} changes by O(1) per step")
                           for c in CHANNELS}
    return ctx.rows


def _objective_order(graph: Graph, zero: set[str]) -> list[Var]:
    order = []
    for op in graph.ops:
        if op.param is not None:
            if Var("mu", op.param.name) not in order:      # a shared parameter is ordered at its first use
                if op.param.name not in zero:
                    order.append(Var("sigma", op.param.name))
                order.append(Var("mu", op.param.name))
        if "factor" in op.attrs and op.attrs["factor"] is None:
            order.append(Var("alpha", op.output.name))
    return order


def _solve_axis(rows, variables: list[Var], order: list[Var], axis: str | tuple[str, ...],
                pinned: dict[Var, Fraction]) -> dict[Var, Fraction]:
    """Maximise lexicographically as ``axis`` grows; a tuple of axes grows them together."""
    axes = (axis,) if isinstance(axis, str) else axis
    index = {v: i for i, v in enumerate(variables)}
    A = np.zeros((len(rows), len(variables)))
    b = np.zeros(len(rows))
    for r, (expr, _) in enumerate(rows):
        for v, c in expr.coeffs:
            A[r, index[v]] = float(c)
        b[r] = -float(sum(expr.const.get(a) for a in axes))
    bounds = [(None, None)] * len(variables)
    for v, value in pinned.items():
        if v in index:
            bounds[index[v]] = (float(value), float(value))

    solution = dict(pinned)
    for v in order:
        if v in pinned:
            continue
        c = np.zeros(len(variables))
        c[index[v]] = -1.0
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        if res.status == 3:
            raise DerivationError(f"[{axis}] {v} is unbounded: it does not affect any constrained tensor")
        if res.status != 0:
            raise DerivationError(f"[{axis}] no stable parameterization exists: {res.message}")
        value = Fraction(float(res.x[index[v]])).limit_denominator(1000)
        solution[v] = value
        bounds[index[v]] = (float(value), float(value))
    return solution


def derive_for(graph: Graph, optimizer, assumptions: Assumptions = Assumptions(),
               init_independent_of: tuple[str, ...] = ()) -> Derivation:
    """`derive` with the matrix-update structure of ``optimizer`` (e.g. flat for Muon)."""
    from dataclasses import replace
    return derive(graph, replace(assumptions, update_alignment=optimizer.update_structure), init_independent_of)


def derive(graph: Graph, assumptions: Assumptions = Assumptions(),
           init_independent_of: tuple[str, ...] = (),
           init: dict[str, Mono | str] | None = None) -> Derivation:
    """Derive the maximal stable parameterization.

    ``init_independent_of``: axes along which no effective init scale (sigma) may vary,
    e.g. ``("depth",)`` for "init variance does not depend on depth" (CompleteP's
    convention). This is a design choice, not a consequence of the desiderata: with it,
    an imposed residual scale L^-1/2 gives Depth-muP / alpha=1/2; without it, the
    engine may move depth scaling into the branch's last weight instead.

    ``init``: chosen init scales instead of the maximal ones, per parameter: a Mono (the
    effective init scale, e.g. to ask which learning rates follow from an init you already
    use) or "zero". Parameters declared ``zero_init`` in the graph are zero-initialised.
    """
    if not graph.loss_inputs:
        raise DerivationError("graph has no loss; call graph.loss(logits)")
    # Some constraints need *exact* forward scales of other tensors, not the LP's upper
    # bounds: a norm passes on its input's relative change, and "exactly unit scale" is a
    # lower bound. Solve with unit scales assumed, then re-solve with the scales found,
    # until they stop changing.
    init = dict(init or {})
    unknown = set(init) - set(graph.params)
    if unknown:
        raise DerivationError(f"init given for unknown parameters: {sorted(unknown)}")
    zero = {name for name, p in graph.params.items() if p.zero_init or init.get(name) == "zero"}
    fixed = {name: m for name, m in init.items() if isinstance(m, Mono)}
    known: dict[str, Mono] = {}
    for _ in range(MAX_FIXED_POINT_ITERATIONS):
        derivation = _solve(graph, assumptions, init_independent_of, known, zero, fixed)
        if derivation.forward == known:
            return derivation
        known = dict(derivation.forward)
    raise DerivationError(f"forward scales did not settle between solves; last issues: {derivation.issues}")


MAX_FIXED_POINT_ITERATIONS = 10


def _solve(graph: Graph, assumptions: Assumptions, init_independent_of, known, zero, fixed) -> Derivation:
    rows = _build(graph, assumptions, known, zero)
    variables = sorted({v for expr, _ in rows for v, _ in expr.coeffs}, key=lambda v: (v.kind, v.owner))
    order = _objective_order(graph, zero)
    axes = sorted({ax for expr, _ in rows for ax in expr.const.axes})

    values: dict[Var, dict[str, Fraction]] = {v: {} for v in order}
    def pins(axes_together: tuple[str, ...]) -> dict[Var, Fraction]:
        if len(axes_together) > 1:
            # growing axes together: init scales and multipliers keep their per-axis solutions, so
            # only learning rates can couple (otherwise the pair solve could move one axis's scaling
            # into an init or a multiplier restricted to the other)
            return {v: sum(values[v].get(a, Fraction(0)) for a in axes_together) for v in order
                    if v.kind in ("sigma", "alpha")}
        pinned = {v: Fraction(0) for v in order if v.kind == "sigma" and axes_together[0] in init_independent_of}
        pinned.update({Var("sigma", name): m.get(axes_together[0]) for name, m in fixed.items()})
        for op in graph.free_scales:
            free_axes = op.attrs.get("free_axes")
            if free_axes is not None and not any(a in free_axes for a in axes_together):
                pinned[Var("alpha", op.output.name)] = Fraction(0)
        return pinned

    for axis in axes:
        for v, x in _solve_axis(rows, variables, order, axis, pins((axis,))).items():
            values[v][axis] = x
    envelopes, coupled = _couplings(graph, rows, variables, order, axes, values, pins)

    solved = {}
    for name in graph.params:
        mu = Mono.from_dict(values[Var("mu", name)])
        solved[name] = ParamScales(None if name in zero else Mono.from_dict(values[Var("sigma", name)]), mu, mu)
    factors = {op.output.name: Mono.from_dict(values[Var("alpha", op.output.name)]) for op in graph.free_scales}
    derivation = evaluate(graph, solved, assumptions, factors)
    # Report envelope rules where the per-axis monomial is only a conservative product. Stability
    # was checked with the product; the envelope is at least as large on every combination of axes.
    for (kind, name), env in envelopes.items():
        if name in derivation.params:
            r = derivation.params[name]
            setattr(r, kind, env)
    derivation.coupled = coupled
    return derivation


def _couplings(graph, rows, variables, order, axes, values, pins):
    """The optimal exponent of each variable, as a function of how fast the axes grow, is concave
    and piecewise linear. Growing each axis alone gives a monomial (the product of the single-axis
    rules). Growing a pair together, with init scales and multipliers held at their per-axis
    solutions, tests the learning rates: if the pair's value equals the sum, the rule is a monomial;
    if it equals the larger single-axis value, it is min(a^v_a, b^v_b) — e.g. a quantity feeding two
    residual stacks. Other values are reported and the product is kept."""
    envelopes, notes = {}, []
    for i, a in enumerate(axes):
        for b in axes[i + 1:]:
            together = _solve_axis(rows, variables, order, (a, b), pins((a, b)))
            for v in order:
                if v.kind != "mu":
                    continue
                va, vb, vab = values[v].get(a, Fraction(0)), values[v].get(b, Fraction(0)), together[v]
                if vab == va + vb:
                    continue
                rest = {ax: x for ax, x in values[v].items() if ax not in (a, b)}
                if vab == max(va, vb) and va < 0 and vb < 0:
                    envelopes[(v.kind, v.owner)] = Envelope("min", (Mono.from_dict({**rest, a: va}),
                                                                     Mono.from_dict({**rest, b: vb})))
                    notes.append(f"{v}: min over {a}, {b} (product {a}^{va} {b}^{vb} would be conservative)")
                else:
                    notes.append(f"{v}: {a} and {b} coupled (together {vab}, separately {va} + {vb}); product kept")
    return envelopes, notes


# ----- exact evaluation of a solved (or hand-specified) parameterization ----------------------

class _EvalContext(_Channels):
    def __init__(self, assumptions: Assumptions, factors: dict[str, Mono]):
        self.assumptions = assumptions
        self.factors = factors
        self.issues: list[str] = []

    def require_le(self, expr: Mono, bound: Mono, why: str) -> None:
        if not expr.le(bound):
            self.issues.append(f"violated: {why} (scale {expr})")

    def exact(self, op: Op, x: Mono) -> Mono:
        return x

    def factor(self, op: Op) -> Mono:
        fixed = op.attrs["factor"]
        return fixed if fixed is not None else self.factors[op.output.name]


MAX_STREAM_ITERATIONS = 20


def evaluate(graph: Graph, scales: dict[str, ParamScales], assumptions: Assumptions = Assumptions(),
             factors: dict[str, Mono] | None = None) -> Derivation:
    """Propagate concrete (sigma, mu) exponents through the graph and check every desideratum.

    Also usable on a hand-written parameterization (e.g. a paper's table) to audit it.
    """
    factors = dict(factors or {})
    scales = {name: ParamScales(None if graph.params[name].zero_init else s.sigma, s.mu, s.mu)
              for name, s in scales.items()}
    missing = [op.output.name for op in graph.free_scales if op.output.name not in factors]
    if missing:
        raise DerivationError(f"free multipliers need values to evaluate: {missing}")

    # Residual streams feed their own blocks: iterate their accumulated change to a fixed point.
    streams: dict[str, Mono] = {}
    for _ in range(MAX_STREAM_ITERATIONS):
        ctx = _EvalContext(assumptions, factors)
        fwd, change, updated = _propagate(graph, scales, ctx, streams)
        if updated == streams:
            break
        streams = updated
    else:
        ctx.issues.append(f"residual stream change grows without bound over depth: {updated}")

    for t in graph.tensors.values():
        if t.producer is None or t.producer.kind in STREAM_OPS:
            continue
        for channel, value in change[t].items():
            if value is not None:
                ctx.require_le(value, ONE, f"{t.name} changes by O(1) per step ({channel})")
    for name, value in streams.items():
        ctx.require_le(value, ONE, f"stream {name} changes by O(1) per step")

    grad = _backward(graph, fwd, scales, ctx)
    params = {}
    uses: dict[str, list[Mono]] = {}   # gradient entry scale contributed by each use of a parameter
    for op in graph.ops:
        if op.param is None:
            continue
        g = grad[op.output]
        if g is not None:
            uses.setdefault(op.param.name, []).append(
                g + rules.param_activation(op, [fwd[t] for t in op.inputs], assumptions,
                                           ctx.factor(op) if "factor" in op.attrs else ONE))
    for name, param in graph.params.items():
        if name not in uses:
            ctx.issues.append(f"parameter {name} does not affect the loss")
            continue
        s = scales[name]
        # A shared parameter's gradient sums its uses; its scale is that of the largest.
        params[name] = ParamResult(param, s.sigma, s.mu, mono_max(uses[name]), ONE, assumptions.update_alignment)
    def combined(t, channels):
        return mono_max(change[t][c] for c in channels if change[t][c] is not None)

    return Derivation(graph, assumptions, params,
                      forward={t.name: v for t, v in fwd.items()},
                      delta={t.name: combined(t, CHANNELS) for t in graph.tensors.values()},
                      own={t.name: combined(t, ("shared", "local")) for t in graph.tensors.values()},
                      grad={t.name: v for t, v in grad.items()},
                      issues=ctx.issues, factors=factors)


def _propagate(graph: Graph, scales: dict[str, ParamScales], ctx: _EvalContext, streams: dict[str, Mono]):
    """One forward sweep. Returns scales per tensor and the updated stream changes."""
    frozen = {name: ParamScales(s.sigma, None, s.grown) for name, s in scales.items()}
    fwd: dict[Tensor, Mono] = {}
    change: dict[Tensor, dict] = {}
    for t in graph.tensors.values():
        if t.producer is None:
            fwd[t], change[t] = ONE, NO_CHANGE
    updated = dict(streams)
    for op in graph.ops:
        out = op.output
        name = op.param.name if op.param else None
        xs = [fwd[t] for t in op.inputs]
        fwd[out] = mono_max(rules.forward(op, xs, scales.get(name), ctx))
        ctx.require_le(fwd[out], ONE, f"{out.name} is O(1) at init")
        if out in graph.unit_tensors and fwd[out] != ONE:
            ctx.issues.append(f"violated: {out.name} is exactly unit scale at init (scale {fwd[out]})")
        terms = _delta_terms(op, xs, change, scales.get(name), frozen.get(name), ctx)
        if op.kind in STREAM_OPS:
            stream = graph.stream_of(out).name
            candidates = [t for c in CHANNELS for t in terms[c]]
            candidates += [v for v in (streams.get(stream), updated.get(stream)) if v is not None]
            updated[stream] = mono_max(candidates)
            change[out] = {**NO_CHANGE, "prop": streams.get(stream, updated[stream])}
        else:
            change[out] = {c: mono_max(terms[c]) for c in CHANNELS}
    return fwd, change, updated


def _backward(graph: Graph, fwd: dict[Tensor, Mono], scales: dict[str, ParamScales],
              ctx: _EvalContext) -> dict[Tensor, Mono | None]:
    contributions: dict[Tensor, list[Mono]] = {t: [] for t in graph.tensors.values()}
    for t in graph.loss_inputs:
        contributions[t].append(ONE)   # d(loss)/d(logits) is O(1)
    grad: dict[Tensor, Mono | None] = {}
    for op in reversed(graph.ops):
        g = mono_max(contributions[op.output])
        grad[op.output] = g
        if g is None:
            continue
        p = scales[op.param.name] if op.param else None
        factor = ctx.factor(op) if "factor" in op.attrs else None
        for t, gx in zip(op.inputs, rules.backward(op, [fwd[t] for t in op.inputs], g, p, factor, ctx.assumptions)):
            contributions[t].append(gx)
    for t in graph.tensors.values():
        if t.producer is None:
            grad[t] = mono_max(contributions[t])
    return grad
