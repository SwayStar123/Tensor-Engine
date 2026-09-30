"""Derive the maximal stable (sigma, mu) exponents for every parameter of a graph.

Desiderata, applied to every tensor the graph computes:

* stability at init:     forward scale  <= 1 (entries O(1));
* stability in training: delta scale    <= 1 (an update changes entries by O(1));
* maximality:            every sigma and mu as large as the constraints allow.

The constraints are linear in the exponents, so this is a linear program, solved
separately per scaling axis. Each tensor gets auxiliary upper-bound variables for
its forward and delta scales, which keeps constraint count linear in graph size.
The LP optimum maximises the sum of all sigma and mu; we then check that this
optimum is unique (no exponent can move without lowering the sum). If it is
not unique, we report which exponents are left undetermined.

The solution is then re-evaluated exactly with `Mono` arithmetic, which checks all
constraints and assumptions and computes backward (gradient) scales.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from . import rules
from .exponents import ONE, Affine, Mono, Var, mono_max
from .graph import Graph, Op, Param, Tensor
from .rules import Assumptions, ParamScales


class DerivationError(RuntimeError):
    pass


@dataclass
class ParamResult:
    param: Param
    sigma: Mono          # effective weight entries at init
    mu: Mono             # effective weight entry change per step
    grad_out: Mono       # loss-gradient scale of the op's output (at init)
    activation: Mono     # activation multiplying the parameter in its gradient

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
    delta: dict[str, Mono | None]
    grad: dict[str, Mono | None]
    issues: list[str] = field(default_factory=list)       # violated checks after solving
    tradeoffs: list[str] = field(default_factory=list)    # optimum not unique for these vars

    def vanishing(self) -> dict[str, Mono]:
        """Tensors that go to zero with scale at init (fine for logits, suspicious elsewhere)."""
        return {t: s for t, s in self.forward.items() if s != ONE and s.le(ONE)}

    def lazy(self) -> dict[str, Mono | None]:
        """Computed tensors whose change per step vanishes: their features do not learn."""
        return {t.name: self.delta[t.name] for t in self.graph.tensors.values()
                if t.producer is not None and (self.delta[t.name] is None or self.delta[t.name] != ONE)}


# ----- building the linear program ------------------------------------------------------------

class _LPContext:
    def __init__(self, assumptions: Assumptions):
        self.assumptions = assumptions
        self.rows: list[tuple[Affine, str]] = []   # each row means: expr <= 0

    def le(self, expr, bound: Mono, why: str) -> None:
        if isinstance(expr, Mono):
            expr = Affine(expr)
        self.rows.append((expr - bound, why))

    require_le = le

    def exact(self, expr, value: Mono, why: str):
        # Only an upper bound is known while building the LP; assume the exact value
        # and verify it when the solution is evaluated.
        return value


def _build(graph: Graph, a: Assumptions):
    ctx = _LPContext(a)
    ps = {name: ParamScales(Affine.var(Var("sigma", name)), Affine.var(Var("mu", name)))
          for name in graph.params}
    fwd: dict[Tensor, object] = {}
    dlt: dict[Tensor, object] = {}
    for t in graph.tensors.values():
        if t.producer is None:
            fwd[t], dlt[t] = ONE, None
    for op in graph.ops:
        out = op.output
        p = ps[op.param.name] if op.param else None
        xs = [fwd[t] for t in op.inputs]
        dxs = [dlt[t] for t in op.inputs]

        F = Affine.var(Var("F", out.name))
        for term in rules.forward(op, xs, p, ctx):
            ctx.le(term - F, ONE, f"forward term of {out.name}")
        ctx.le(F, ONE, f"{out.name} is O(1) at init")
        fwd[out] = F

        dterms = rules.delta(op, xs, dxs, p, ctx)
        if dterms:
            D = Affine.var(Var("D", out.name))
            for term in dterms:
                ctx.le(term - D, ONE, f"delta term of {out.name}")
            ctx.le(D, ONE, f"{out.name} changes by O(1) per step")
            dlt[out] = D
        else:
            dlt[out] = None
    return ctx.rows


def _solve_axis(rows, variables: list[Var], objective: list[Var], axis: str) -> dict[Var, Fraction]:
    index = {v: i for i, v in enumerate(variables)}
    A = np.zeros((len(rows), len(variables)))
    b = np.zeros(len(rows))
    for r, (expr, _) in enumerate(rows):
        for v, c in expr.coeffs:
            A[r, index[v]] = float(c)
        b[r] = -float(expr.const.get(axis))

    def optimise(weights: dict[Var, float], A=A, b=b):
        c = np.zeros(len(variables))
        for v, w in weights.items():
            c[index[v]] = w
        return linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * len(variables), method="highs")

    res = optimise({v: -1.0 for v in objective})
    if res.status == 3:
        raise DerivationError(f"[{axis}] exponents unbounded (does some parameter not affect any tensor?)")
    if res.status != 0:
        raise DerivationError(f"[{axis}] no stable parameterization exists: {res.message}")
    solution = {v: Fraction(float(res.x[index[v]])).limit_denominator(1000) for v in objective}

    # Uniqueness: among all optima of the summed objective, can any variable move?
    row = np.zeros((1, len(variables)))
    for v in objective:
        row[0, index[v]] = -1.0
    A_opt, b_opt = np.vstack([A, row]), np.append(b, res.fun + 1e-9)
    ranges = {}
    for v in objective:
        lo = optimise({v: 1.0}, A_opt, b_opt)
        hi = optimise({v: -1.0}, A_opt, b_opt)
        lo_v, hi_v = (Fraction(float(r.x[index[v]])).limit_denominator(1000) for r in (lo, hi))
        if lo_v != hi_v:
            ranges[v] = (lo_v, hi_v)
    return solution, ranges


def derive(graph: Graph, assumptions: Assumptions = Assumptions()) -> Derivation:
    if not graph.loss_inputs:
        raise DerivationError("graph has no loss; call graph.loss(logits)")
    rows = _build(graph, assumptions)

    variables = sorted({v for expr, _ in rows for v, _ in expr.coeffs}, key=lambda v: (v.kind, v.owner))
    objective = [v for v in variables if v.kind in ("sigma", "mu")]
    axes = sorted({ax for expr, _ in rows for ax in expr.const.axes})

    values: dict[Var, dict[str, Fraction]] = {v: {} for v in objective}
    tradeoffs = []
    for axis in axes:
        solution, trade = _solve_axis(rows, variables, objective, axis)
        for v, x in solution.items():
            values[v][axis] = x
        tradeoffs += [f"{v} [{axis}] not unique: any value in [{lo}, {hi}] is optimal"
                      for v, (lo, hi) in trade.items()]

    solved = {name: ParamScales(Mono.from_dict(values[Var("sigma", name)]),
                                Mono.from_dict(values[Var("mu", name)]))
              for name in graph.params}
    derivation = evaluate(graph, solved, assumptions)
    derivation.tradeoffs = tradeoffs
    return derivation


# ----- exact evaluation of a solved (or hand-specified) parameterization ----------------------

class _EvalContext:
    def __init__(self, assumptions: Assumptions):
        self.assumptions = assumptions
        self.issues: list[str] = []

    def require_le(self, expr: Mono, bound: Mono, why: str) -> None:
        if not expr.le(bound):
            self.issues.append(f"violated: {why} (scale {expr})")

    def exact(self, expr: Mono, value: Mono, why: str) -> Mono:
        if expr != value:
            self.issues.append(f"assumption failed: {why} (actual scale {expr})")
        return expr


def evaluate(graph: Graph, scales: dict[str, ParamScales], assumptions: Assumptions = Assumptions()) -> Derivation:
    """Propagate concrete (sigma, mu) exponents through the graph and check every desideratum.

    Also usable on a hand-written parameterization (e.g. a paper's table) to audit it.
    """
    ctx = _EvalContext(assumptions)
    fwd: dict[Tensor, Mono] = {}
    dlt: dict[Tensor, Mono | None] = {}
    for t in graph.tensors.values():
        if t.producer is None:
            fwd[t], dlt[t] = ONE, None
    for op in graph.ops:
        p = scales[op.param.name] if op.param else None
        xs = [fwd[t] for t in op.inputs]
        dxs = [dlt[t] for t in op.inputs]
        out = op.output
        fwd[out] = mono_max(rules.forward(op, xs, p, ctx))
        dlt[out] = mono_max(rules.delta(op, xs, dxs, p, ctx))
        ctx.require_le(fwd[out], ONE, f"{out.name} is O(1) at init")
        if dlt[out] is not None:
            ctx.require_le(dlt[out], ONE, f"{out.name} changes by O(1) per step")

    grad = _backward(graph, fwd, scales)

    params = {}
    for op in graph.ops:
        if op.param is None:
            continue
        g = grad[op.output]
        if g is None:
            ctx.issues.append(f"parameter {op.param.name} does not affect the loss")
            continue
        s = scales[op.param.name]
        params[op.param.name] = ParamResult(op.param, s.sigma, s.mu, g,
                                            rules.param_activation(op, [fwd[t] for t in op.inputs]))
    return Derivation(graph, assumptions, params,
                      {t.name: v for t, v in fwd.items()},
                      {t.name: v for t, v in dlt.items()},
                      {t.name: v for t, v in grad.items()},
                      issues=ctx.issues)


def _backward(graph: Graph, fwd: dict[Tensor, Mono], scales: dict[str, ParamScales]) -> dict[Tensor, Mono | None]:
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
        for t, gx in zip(op.inputs, rules.backward(op, [fwd[t] for t in op.inputs], g, p)):
            contributions[t].append(gx)
    for t in graph.tensors.values():
        if t.producer is None:
            grad[t] = mono_max(contributions[t])
    return grad
