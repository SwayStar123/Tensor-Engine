"""Planted faults of the exponent reads' and budgets', the stream and cell solves', the solver's sweeps, probes and
memo, the built parts', the reshape selection's, the structural interpreter's and a few other refusals."""
from __future__ import annotations

import contextlib
import contextvars
import itertools
import math
from fractions import Fraction
from functools import cache
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from tensor_engine import (ADAM, SGD, Mono, derive_for, exponents, fixpoint, lipschitz as L, liveness,
                           nondegeneracy, onset, provenance, rule_memo, solve, step_damping, structural)
from tensor_engine import _parametric_affine as PA
from tensor_engine.assumptions import Assumptions, GradientScale
from tensor_engine.calculus import (Chain, DecayRadius, Elementwise, Identity, Kronecker, Orthogonal, _lifted_crossings,
                                    _NoLagLift)
from tensor_engine.claims.core import claim_reads, gradient_of, read_under, regimes_read
from tensor_engine.constants import _scaled_corr
from tensor_engine.crossover import BaseCount
from tensor_engine.decay_reading import DecayRun
from tensor_engine.errors import DerivationError, OpenBranchConstants
from tensor_engine.exponents import ONE, NotUniform, SearchExhausted, mono_max
from tensor_engine.graph import Graph
from tensor_engine import lag_enclosure
from tensor_engine.lag_enclosure import LagLift, odd_polynomial_energy
from tensor_engine.linear_filter import Filter
from tensor_engine.lipschitz_growth import _affine, _NotDerived, _recurrence
from tensor_engine.model_zoo.models import mlp, prenorm_mlp_stack
from tensor_engine.parameterization import MultiplierFree, _rendered
from tensor_engine.primitives import PRIMITIVES, install, traced_functions
from tensor_engine.primitives.norm import NORM_STATISTIC_AT_MEAN
from tensor_engine.primitives.unfold import _require_layouts
from tensor_engine.rules import _PureForwardContext
from tensor_engine.sde import BaseHyperparameters
from tensor_engine.symbolic_betas import _divide
from tensor_engine.torch_model import MissingBaseDepth, Shape
from tensor_engine.update_norms import SignOrthogonal
from tensor_engine.tp import series
from tensor_engine.tp.series import Families, Origin, Saturated, Series, base_points
from tensor_engine import validate as V
from tests import scan_gaps
from tests.plants import Plant, calls, guards, raiser
from tests.plants.engine import product, vjp
from tests.test_batch_duration import ranged
from tests.plants.refusals_2 import stack_ops
from tests.plants.refusals_3 import BOX, EMPTY, A, B
from tests.test_crossovers import head
from tests.test_lint import _shifted

NOT_CHECKS = {
    "tensor_engine.errors:reraise_prefixed": "unplantable clean case: it raises on every call (`NoReturn`)",
    "tensor_engine.rules:_PureForwardContext.__setattr__": "unplantable clean case: a pure forward rule's context "
                                                          "refuses every write",
    "tensor_engine.physical_layout:fixed_extent.<locals>.unknown": "unplantable clean case: a runtime leaf's value "
                                                                   "always raises (`fixed_extent` catches it)",
}


def _in(var: contextvars.ContextVar, value, call):
    """``call()`` with ``var`` set to ``value``, in a copy of the context."""
    def run():
        var.set(value)
        return call()
    return contextvars.copy_context().run(run)


def _inside(manager, setting, check):
    """``check`` called inside ``manager(setting)`` (axes swept or free, a search budget)."""
    def run(*args):
        with manager(setting):
            return check(*args)
    return run


# ---- exponents: reads along swept axes, budgets ---------------------------------------------------------------------
N, H1, H2 = Mono.of(n=1), Mono.of(h1=1), Mono.of(h2=1)


def _ray(pivots: int | None = None):
    """`_positive_ray` of n and 1 / n (no ray: its LP's optimal basis is the certificate), uncached and with no cone
    remembered; ``pivots``: its simplex stops after that many, at a basis that certifies nothing."""
    left = iter(range(pivots or 0))

    def entering(columns, default):
        return next(columns, default) if next(left, None) is not None else default
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.dict(exponents._EMPTY_CONES, clear=True))
        stack.enter_context(mock.patch.object(exponents, "_EMPTY_CONES_HELD", 0))
        if pivots is not None:
            stack.enter_context(mock.patch.object(exponents, "next", entering, create=True))
        return exponents._positive_ray.__wrapped__((N, Mono.of(n=-1)))


EXPONENTS = {
    # two reads of n: differing by a scale free of it, or by one carrying it
    "tensor_engine.exponents:_read": guards(_inside(exponents.swept, {"n"}, exponents._read), (False, N + H1, N),
                                            [(False, N + N, N)], NotUniform),
    "tensor_engine.exponents:_unswept": guards(_inside(exponents.swept, {"n"}, exponents._unswept), (((H1,),),),
                                               [(((N,),),)], NotUniform),
    "tensor_engine.exponents:axes_carried": guards(_inside(exponents.swept, {"h1"}, exponents.axes_carried),
                                                   (mono_max([H1, H1 * 2]), "h"), [(mono_max([H1, H2]), "h")],
                                                   NotUniform),
    "tensor_engine.exponents:carries_axis": guards(_inside(exponents.swept, {"n"}, exponents.carries_axis),
                                                   (mono_max([H1, H2]), "h"), [(mono_max([H1, N]), "h")], NotUniform),
    "tensor_engine.exponents:is_mono": guards(_inside(exponents.free, {"n"}, exponents.is_mono), (H1,), [(N,)],
                                              NotUniform),
    "tensor_engine.exponents:_spend": guards(_inside(exponents.search_budget, 0, exponents._spend), (0,), [(1,)],
                                             SearchExhausted),
    "tensor_engine.exponents:_positive_ray": guards(_ray, (), [(1,)], ArithmeticError),
    # an envelope whose branches move alike, then one read without an axis, then one whose branches move apart
    "tensor_engine.exponents:joint": guards(exponents.joint, (mono_max([N, H1]), {"n": 2, "h1": 2}, "x"), [
        (mono_max([N, H1]), {"n": 2}, "x"), (mono_max([N, H1]), {"n": 2, "h1": 3}, "x")],
        (ValueError, OpenBranchConstants)),
    "tensor_engine._parametric_affine:_charge_work": guards(lambda done: _in(PA._work_budget, [done, 1], (
        PA._charge_work)), (0,), [(1,)], PA.WorkBudgetExceeded),
}


# ---- claims, constants, lag lifts, small helpers --------------------------------------------------------------------
def _read_under(inputs: int, index: int | None):
    with regimes_read(inputs), gradient_of(index) if index is not None else contextlib.nullcontext():
        return read_under(NORM_STATISTIC_AT_MEAN, over=N)


FAN = BaseCount("fan_in", "fan", Mono.of(width=Fraction(5, 4)), 2 ** 12)
SAME = BaseCount("fan_in", "fan", Mono.of(width=1), 64)


def _lift(transform, uses=2 ** 20, fan=FAN):
    """Uncached (a cached call runs no lift), R = ``uses`` n against ``fan``."""
    counts = (BaseCount("uses", "uses", Mono.of(width=1), uses), fan)
    return _lifted_crossings.__wrapped__("width", fan.size.get("width"), counts, transform, 1)


def _held_at_base(found) -> list:
    """The crossings below which the derived term holds from the base ratio on: it holds nowhere."""
    return [crossing for crossing, _ in found if (crossing.holds, crossing.ratio) == ("below", 1.0)]


def _meet(case: str):
    """Muon's R = 16 n against 64 n^2, or a lift whose energy vanishes at u = 0 (A = u^2: d log L / d log q
    unbounded), one whose range below q = 2^-40 is unbounded, a cell budget of two, a shrinking R with no end, or a
    flat one (its one meeting in closed form)."""
    lift = {"vanishing energy": LagLift(Filter.ema(0.9), lambda u: odd_polynomial_energy((0.0, 1.0), 1, u)),
            "unbounded range": SimpleNamespace(constant=False, settled=lambda q: (1.0, math.inf))}.get(case,
                                                                                               Orthogonal().lag_lift)
    with mock.patch.object(lag_enclosure, "_CELLS", 2 if case == "cell budget" else lag_enclosure._CELLS):
        return lag_enclosure.meetings(lift, True, 16, Fraction({"shrinking": -1, "flat": 0}.get(case, 1)), 64,
                                      Fraction(2), None)


def _tangent(fan):
    """`scan_gaps`' lifted R = n against fan n^2: two meetings at 6399, a double root at 6400."""
    return lag_enclosure.meetings(scan_gaps.Lifted.lag_lift, True, Fraction(1), Fraction(1), Fraction(fan),
                                  Fraction(2), None)


def _tangent_crossings(fan, derived: int = 1):
    """Its crossings, the ``derived`` term R (exponent 1) or the fan (2), which the lifted R stays below at 7000."""
    counts = (BaseCount("uses", "uses", Mono.of(width=1), 1), BaseCount("fan", "fan", Mono.of(width=2), fan))
    return _lifted_crossings.__wrapped__("width", Fraction(derived), counts, scan_gaps.Lifted(), 1)


def _tied(fan):
    """`scan_gaps`' lifted R = n, a fan n of R's exponent and a cap 10000: R ties the fan's meeting with the cap at
    nextafter(8000, 0), not at 7000."""
    n = Mono.of(width=1)
    counts = (BaseCount("uses", "uses", n, 1), BaseCount("fan_in", "fan", n, fan), BaseCount("cap", "cap", ONE, 10000))
    return _lifted_crossings.__wrapped__("width", Fraction(0), counts, scan_gaps.Lifted(), 1)


def _pure_context(attribute: str):
    return getattr(_PureForwardContext(mlp().ops[0], "a planted theorem"), attribute)


def _traced(twice: bool):
    with mock.patch.dict(PRIMITIVES, {"rope again": PRIMITIVES["rope"]} if twice else {}):
        return traced_functions()


@cache
def _response_args():
    """`_response_degree`'s (parameter, geometry) in the MLP's damping under Adam."""
    (args, _), *_ = calls(step_damping, "_response_degree", lambda: step_damping.damping(derive_for(mlp(), ADAM), ADAM))
    return args[1:]


SHAPE = Shape({}, {}, {"h": 2})

HELPERS = {
    "tensor_engine.claims.core:read_under": (*guards(_read_under, (1, None), [(2, None)], RuntimeError),
                                              *guards(_read_under, (1, 0), [(1, 3)], IndexError)),
    "tensor_engine.constants:_scaled_corr": guards(lambda f: _scaled_corr("planted", "f", (), f, 1.0, 0.5, 0.8, 1.0),
                                                   (np.tanh,), [(lambda x: math.inf,)], RuntimeError),
    "tensor_engine.lag_enclosure:meetings": guards(_meet, ("clean",), {
        ("vanishing energy",): DerivationError, ("unbounded range",): DerivationError,
        ("cell budget",): DerivationError}) + guards(_meet, ("flat",), [("shrinking",)]) + (
        Plant(lambda: _tangent(6400), lambda: _tangent(6399), lambda found: [m.isolated for m in found] == [False],
              lambda found: [m.isolated for m in found] == [True, True]),),
    "tensor_engine.calculus:_lifted_crossings": guards(
        _lift, (Orthogonal(),), {(Identity(),): _NoLagLift, (SignOrthogonal(momentum=0),): _NoLagLift,
                                 (Orthogonal(), 0.5): _NoLagLift, (Orthogonal(), 1e300): DerivationError}) + guards(
        # a fan of R's exponent: nothing crosses
        _lift, (Orthogonal(), 16, SAME), [(Orthogonal(), math.inf, SAME)], DerivationError) + guards(
        _tangent_crossings, (6399,), [(6400,)], DerivationError) + (
        Plant(lambda: _tangent_crossings(7000, 2), lambda: _tangent_crossings(6399, 2),
              lambda found: len(_held_at_base(found)) == len(found) == 1,
              lambda found: len(found) == 2 and not _held_at_base(found)),
        Plant(lambda: _tied(Fraction(math.nextafter(8000, 0))), lambda: _tied(7000),
              lambda found: [constant for _, constant in found] == [None],
              lambda found: [constant for _, constant in found] == [1.0]),),
    "tensor_engine.rules:_PureForwardContext.__getattribute__": guards(_pure_context, ("message",), [("graph",)],
                                                                       RuntimeError),
    "tensor_engine.torch_model:Shape.base_blocks": guards(SHAPE.base_blocks, ("h",), [("missing",)],
                                                          MissingBaseDepth),
    "tensor_engine.primitives:install": guards(lambda attrs: install(type("Built", (), attrs)), ({},),
                                               [({"linear": None},)], RuntimeError),
    "tensor_engine.primitives:traced_functions": guards(_traced, (False,), [(True,)], RuntimeError),
    "tensor_engine.symbolic_betas:_divide": guards(_divide, ({(1,): 2.0}, {(1,): 1.0}), [({(0,): 1.0}, {(1,): 1.0})],
                                                   ArithmeticError),
    "tensor_engine.step_damping:_response_degree": guards(lambda optimizer: step_damping._response_degree(
        optimizer, *_response_args()), (ADAM,), [(Chain(Kronecker(Fraction(1, 4), Fraction(1, 4), block=2), "blocked shampoo"),)],
        RuntimeError),
    "tensor_engine.primitives.unfold:_require_layouts": guards(lambda layout: _require_layouts(
        SimpleNamespace(output=SimpleNamespace(name="u")), ("batch",), layout), (("batch",),), [(None,)],
        DerivationError),
}


# ---- the stream and cell solves, the Lipschitz recurrence ------------------------------------------------------------
def _arrangement() -> fixpoint._Cells:
    """The cells of the arrangement of a - b and a - 2b."""
    cells = fixpoint._Cells(["a", "b"], [Mono.of(a=1, b=-1), Mono.of(a=1, b=-2)])
    while cells.more():
        pass
    return cells


def _cell_ray(empty: bool, outside: bool):
    """The first cell's ray; ``empty``: of signs no point has (a < b and a > 2b), ``outside``: the LP's point lies
    off the cell."""
    cells = _arrangement()
    if empty:
        cells.signs[0] = (-1, 1)
    with contextlib.ExitStack() as stack:
        if outside:
            stack.enter_context(mock.patch.object(fixpoint._Margin, "add", lambda *_: ((Fraction(2), Fraction(-1)), [])))
        return cells.ray(0)


def _edge_jump(jump: bool, infinite: bool = False):
    """`jumps_on_edges` of a value constant off a = b (the first key zero); ``jump``: it differs there, ``infinite``:
    it is +oo off it."""
    def value(sign):
        if sign[0] == 0:
            return Mono.of(a=1, b=-2) if jump else Mono()
        return None if infinite else Mono()
    return _arrangement().jumps_on_edges(value)


def _stream_solve(term, again: bool = False):
    """x's least fixed point of max(1, ``term``), through the stream solves' memo; ``again``: a second time, the
    first's outcome replayed."""
    system = {"x": mono_max([ONE, term])}
    with fixpoint.memoized():
        if again:
            with contextlib.suppress(fixpoint.Diverges):
                fixpoint._stream_solve(system, {})
        return fixpoint._stream_solve(system, {})


STREAM = L.symbol(L.STREAM)
MEASURED = L.Measured("rms", STREAM, L.const(1.0))


def _stack(exit: L.Measured):
    return _recurrence(L.Stack("s", Mono.of(depth=1), 4, MEASURED, exit, frozenset(), {"size": "s_size"}))


SOLVES = {
    "tensor_engine.fixpoint:_Cells.ray": guards(_cell_ray, (False, False), [(True, False), (False, True)],
                                                RuntimeError),
    "tensor_engine.fixpoint:_Cells.jumps_on_edges": (
        Plant(lambda: _edge_jump(True), lambda: _edge_jump(False)),
        Plant(lambda: _edge_jump(False, True), lambda: _edge_jump(False), raises=RuntimeError)),
    "tensor_engine.fixpoint:_stream_solve": guards(_stream_solve, (Mono.of(width=1), True), [
        (Mono.of(x=1, width=1),), (Mono.of(x=1, width=1), True)], fixpoint.Diverges),
    "tensor_engine.lipschitz_growth:_affine": guards(_affine, (STREAM * L.const(2.0) + L.const(1.0),),
                                                     [(STREAM * STREAM,)], _NotDerived),
    "tensor_engine.lipschitz_growth:_recurrence": guards(_stack, (MEASURED,), [
        (L.Measured("max", STREAM, L.const(1.0)),),
        (L.Measured("rms", STREAM, L.const(1.0), sources={L.LAYER: STREAM}),)], _NotDerived),
}


# ---- the solver: its memo, sweeps, probes and the derivation --------------------------------------------------------
def _conflict(find):
    return solve.Infeasible("planted", "width", find).conflict


def _memo_axis(rows, again: bool):
    """`_solve_axis_unlogged` of ``rows`` in a fresh memo; ``again``: a second time, the first's outcome remembered."""
    token = solve._solve_memo.set({})
    try:
        if again:
            with contextlib.suppress(solve.Infeasible):
                solve._solve_axis_unlogged(rows, [A, B], [A], "width", {})
        return solve._solve_axis_unlogged(rows, [A, B], [A], "width", {})
    finally:
        solve._solve_memo.reset(token)


def _grow(state):
    return {"x": state["x"] + Mono.of(width=1)}


def _jump(run):
    """`_jump` at step 1 of a sweep growing x by width each step, ``run`` the capped run's step."""
    return solve._jump(run, _grow, {"x": Mono.of(width=1)}, {"x": Mono.of(width=2)}, 1, 10)


@cache
def _head():
    """The head graph and its derivation under Adam."""
    g = head()
    return g, derive_for(g, ADAM)


def _crossovers(given: bool):
    """`_crossovers` of the head's sweep; ``given``: one at the derivation's forward scales, so no forward rule ran."""
    g, d = _head()
    ctx, fwd, _, _ = solve._sweep(g, d.scales, d.assumptions, d.evaluated_factors, forward=d.forward if given else None)
    return solve._crossovers(g, ctx, d.assumptions, fwd)


def _reach(misread: bool):
    """`_reach` of the head along width, the unprobed re-run's rows given one the derivation lacks if ``misread``."""
    real = solve._probed_rows

    def probed(along, probe, *args):
        rows, settled = real(along, probe, *args)
        return (rows | {("forward", "planted"): Fraction(7)} if misread and probe is None else rows), settled
    with mock.patch.object(solve, "_probed_rows", probed):
        return solve._reach(_head()[1], "width")


def _fixed_point(moved: bool):
    """`_fixed_point` of the stack on the width ray; ``moved``: its hop returns the stream's propagated scale grown
    by the width."""
    real = solve._hop

    def hop(along, start, ctx):
        streams, *rest = real(along, start, ctx)
        return {**streams, "stream": {**streams["stream"], "prop": Mono.of(width=1)}}, *rest
    with mock.patch.object(solve, "_hop", hop) if moved else contextlib.nullcontext():
        return solve._fixed_point(provenance.along_ray(derive_for(prenorm_mlp_stack(), ADAM), {"width": Fraction(1)}))


def _recorded(name: str):
    """The first call's arguments of solve's ``name`` in the stack's derivation under Adam (fresh: a call unsettles its
    context)."""
    return calls(solve, name, lambda: derive_for(prenorm_mlp_stack(), ADAM))[0][0]


def _in_solve(call, patches):
    """``call()`` with ``patches`` ((attribute, value) of solve) planted."""
    with contextlib.ExitStack() as stack:
        for attribute, value in patches:
            stack.enter_context(mock.patch.object(solve, attribute, value))
        return call()


def _in_proof(name: str, *patches, proof: bool = True):
    """Solve's ``name`` at its recorded arguments, ``patches`` planted, inside a swept ``proof`` (whose map the solve
    does not certify)."""
    args = _recorded(name)
    with exponents.swept({"planted"}) if proof else contextlib.nullcontext():
        return _in_solve(lambda: getattr(solve, name)(*args), patches)


def _backward(capped_from: int):
    """`_backward` at its recorded arguments, its sweeps from the ``capped_from``-th on past the scale cap (held to
    no monomial): the first refuses, a later one is noted."""
    args, real, sweeps = _recorded("_backward"), solve._backward_sweep, itertools.count()

    def sweep(*args, **kwargs):
        with exponents.budget(0) if next(sweeps) >= capped_from else contextlib.nullcontext():
            return real(*args, **kwargs)
    with mock.patch.object(solve, "_backward_sweep", sweep):
        return solve._backward(*args)


def _derived_stack(proof: bool):
    """The stack derived under Adam, its streams solved after one sweep, inside a swept ``proof`` or outside any."""
    with exponents.swept({"planted"}) if proof else contextlib.nullcontext():
        return _in_solve(lambda: derive_for(prenorm_mlp_stack(), ADAM), [("SOLVE_AFTER", 1)])


AT_ONCE = ("SOLVE_AFTER", 0)


@cache
def _uncertified_args():
    """`derive_uncertified`'s arguments for the MLP under SGD, its steps sized at the init-scale gradient."""
    return calls(solve, "derive_uncertified", lambda: derive_for(mlp(), SGD, Assumptions(gradient_scale="init")))[0][0]


def _training_refused(real):
    """`evaluate_resolved` refusing the training-scale gradient."""
    def evaluate(graph, scales, assumptions, *args, **kwargs):
        if assumptions.gradient_scale == GradientScale.TRAINING:
            raise DerivationError("planted: the training-scale gradient is not derived")
        return real(graph, scales, assumptions, *args, **kwargs)
    return evaluate


def _uncertified(*patches):
    return _in_solve(lambda: solve.derive_uncertified(*_uncertified_args()), patches)


SOLVER = {
    "tensor_engine.solve:Infeasible.conflict": guards(_conflict, (lambda: solve.Conflict(("planted",)),), [
        (raiser(solve.CertificateValidationError("a planted witness fails")),)], solve.CertificateValidationError),
    "tensor_engine.solve:_solve_axis_unlogged": (
        *guards(_memo_axis, (BOX, False), [(EMPTY, False)], solve.Infeasible),
        *guards(_memo_axis, (BOX, True), [(EMPTY, True)], solve.Infeasible)),
    "tensor_engine.solve:_jump": guards(_jump, (lambda state: (_grow(state),),), [(lambda state: (state,),)],
                                        RuntimeError),
    "tensor_engine.solve:_crossovers": guards(_crossovers, (False,), [(True,)], RuntimeError),
    "tensor_engine.solve:_reach": guards(_reach, (False,), [(True,)], RuntimeError),
    "tensor_engine.solve:_fixed_point": guards(_fixed_point, (False,), [(True,)], RuntimeError),
    "tensor_engine.solve:_backward": (
        *guards(_backward, (1,), [(0,)], solve.ScaleTooComplex),
        Plant(lambda: _in_proof("_backward", AT_ONCE), lambda: _in_proof("_backward", AT_ONCE, proof=False),
              raises=NotUniform)),
    "tensor_engine.solve:_sweep_changes.<locals>.solved": guards(_derived_stack, (False,), [(True,)], NotUniform),
    "tensor_engine.solve:derive_uncertified": guards(_uncertified, (), [
        (("evaluate_resolved", _training_refused(solve.evaluate_resolved)),)], DerivationError),
}


# ---- built parts, the rule memo, onset sweeps, liveness, witnesses, rendering ----------------------------------------
def _outgrown(budget):
    raise solve.ScaleTooComplex(f"planted: {budget} monomials")


def _coarsened(read):
    return provenance._coarsened(read, lambda key, value: value, "whole", start=4)


def _built_sweep():
    """The first use's `built_sweep` in the MLP's built parts under Adam, nothing swept yet, and its first (key, scales)
    (every `_coarsened` refused unrun, so each use is read at its bound)."""
    found = []

    def unrun(read, run, whole, start, refused):
        found.append((run, read(start)))
        raise solve.ScaleTooComplex("planted: not run")
    with mock.patch.object(provenance, "_coarsened", unrun):
        provenance.built_parts(_adam_mlp())
    run, (key, scaled) = found[0]
    return lambda *patches: _in_solve(lambda: run(key, scaled), patches)


def _swept_twice():
    """A sweep refused past the scale cap, then the same scales swept again: the first refusal raised."""
    sweep = _built_sweep()
    with contextlib.suppress(solve.ScaleTooComplex):
        sweep(OUTGROWN)
    return sweep()


OUTGROWN = ("_sweep", raiser(solve.ScaleTooComplex("planted: past the scale cap")))


def _replay(reading: bool):
    """A computation's logs recorded outside `claim_reads`, replayed inside one if ``reading``."""
    with claim_reads() if reading else contextlib.nullcontext():
        return rule_memo.Logs((), None, frozenset()).replay()


def _flipped(real):
    """`_blocks` whose stream starts never repeat: one more block, every tensor's zero flag flipped."""
    def blocks(graph, pzero, every_step=False):
        found = real(graph, pzero, every_step)
        zero, copies = found.states[-1]
        return found._replace(states=(*found.states, ({t: not z for t, z in zero.items()}, copies)))
    return blocks


def _invariant_layers(blocks=None):
    with mock.patch.object(onset, "_blocks", blocks(onset._blocks)) if blocks else contextlib.nullcontext():
        return onset.invariant_layers(prenorm_mlp_stack())


def _forward_sweep(rule):
    return onset.forward_sweep(mlp(), rule, lambda name: False, lambda value, previous, op, ops: value)


def _concats(kind: str) -> Graph:
    """Concatenations fixing c = a + b ("clean"), and also c = a + a ("conflict": b is not a's size), or c = a + d and
    d = a + c ("cycle")."""
    g = Graph()
    a, b, c, d = g.dim("a"), g.dim("b"), g.dim("c"), g.dim("d")
    x = g.input("x", (a,), encoding="dense")
    if kind == "cycle":
        g.loss(g.concat([x, g.input("w", (d,), encoding="dense")], (c,), "cd"))
        g.loss(g.concat([x, g.input("v", (c,), encoding="dense")], (d,), "dc"))
        return g
    g.loss(g.concat([x, g.input("y", (b,), encoding="dense")], (c,), "ab"))
    if kind == "conflict":
        g.loss(g.concat([x, x], (c,), "aa"))
    return g


def _held_buffer(wide: bool):
    """`liveness.executed` of a trace holding its buffer at the base width, run at a width of 8 if ``wide``."""
    traced = _shifted()
    (name, (value, extents)), = traced.buffers.items()
    sizes = {**traced.base_sizes, **({extents[0]: 8} if wide else {})}
    return liveness.executed(traced.graph, sizes, buffers={name: (value, extents)})


def _witnesses(dual=None):
    """`witnesses` of the MLP under Adam, ``dual`` replacing every preferred dual."""
    with mock.patch.object(nondegeneracy, "_preferred_dual", dual) if dual else contextlib.nullcontext():
        return nondegeneracy.witnesses(lambda: derive_for(mlp(), ADAM))


@cache
def _adam_mlp():
    return derive_for(mlp(), ADAM)


REST = {
    "tensor_engine.provenance:_coarsened": guards(_coarsened, (lambda budget: ("key", budget),), [(_outgrown,)],
                                                  solve.ScaleTooComplex),
    "tensor_engine.provenance:_built_parts.<locals>.built_sweep": (
        Plant(lambda: _built_sweep()(OUTGROWN), lambda: _built_sweep()(), raises=solve.ScaleTooComplex),
        Plant(_swept_twice, lambda: _built_sweep()(), raises=solve.ScaleTooComplex)),
    "tensor_engine.rule_memo:Logs.replay": guards(_replay, (False,), [(True,)], RuntimeError),
    # a list: in a tuple, in a value dataclass's field, bare (its clean twin an identity-compared object)
    "tensor_engine.rule_memo:_exact": tuple(
        Plant(lambda fault=fault: rule_memo._exact(fault), lambda clean=clean: rule_memo._exact(clean),
              raises=rule_memo._Unkeyable)
        for fault, clean in ((("planted", ["a list"]), ("planted", 1)),
                             (solve.Conflict(["planted"]), solve.Conflict(("planted",))), (["planted"], object()))),
    "tensor_engine.onset:forward_sweep": guards(_forward_sweep, (lambda op, flags: False,), [
        (lambda op, flags: not flags.get(op.output.name, False),)], RuntimeError),
    "tensor_engine.onset:invariant_layers.<locals>.compute": guards(_invariant_layers, (), [(_flipped,)],
                                                                    RuntimeError),
    "tensor_engine.liveness:executed": guards(lambda kind: liveness.executed(_concats(kind), {"b": 3}), ("clean",), [
        ("conflict",), ("cycle",)], liveness.Unexecuted) + (
        Plant(lambda: _held_buffer(True), lambda: _held_buffer(False), raises=liveness.Unexecuted),),
    "tensor_engine.nondegeneracy:witnesses": guards(_witnesses, (), [(lambda *args: {},)], RuntimeError),
    "tensor_engine.parameterization:_rendered": guards(
        lambda optimizer, radius=DecayRadius.UPDATE, run=None, training=None, base=None: _rendered(
            _adam_mlp(), optimizer, MultiplierFree(), training, radius, run, base), (ADAM,), [
            (Chain(Elementwise(), "adam with coupled l2", gradient_coupled_l2=True),),
            (ADAM, DecayRadius.INIT, DecayRun(1e-2, 0.1, 40)),
            (ADAM, DecayRadius.UPDATE, DecayRun(1e-2, 0.1, 40), ranged(Mono.of(tokens="-1/2"))),
            (ADAM, DecayRadius.UPDATE, None, None, BaseHyperparameters((0.9, 0.999), 1e-8))]),
}


# ---- the structural interpreter, the series' Taylor coefficients -----------------------------------
def _coefficients(fn):
    correction = (Fraction(-1), 0, torch.ones(2, dtype=torch.float64), {}, Families(), Origin.ALGEBRAIC)
    return series._directional_coefficients(fn, [torch.ones(2, dtype=torch.float64)], [correction], [1], ["smooth"],
                                            1, "planted")


def _guarded(read):
    """``read`` of a varying tensor under the interpreter and its autograd guard."""
    ip = structural._Interpreter()
    x = torch.ones(2, dtype=torch.float64)
    ip.set(x, torch.ones(2, dtype=torch.bool))
    with structural._Guard(ip, True), ip:
        return read(x)


INTERPRETED = {
    "tensor_engine.structural:_Guard.__torch_function__": guards(_guarded, (lambda x: x * 2,), [
        (lambda x: x.sum().item(),)], structural.Refused),
    "tensor_engine.structural:_Interpreter.__torch_dispatch__": guards(vjp, (product,), [
        (lambda xs, w: xs[0] * torch.nonzero(xs[1]).sum(),),
        (lambda xs, w: torch.nested.as_nested_tensor([xs[0], xs[1]]).to_padded_tensor(0.0)[0],),
        (lambda xs, w: xs[0] * torch.ops.aten.is_same_size(xs[0], xs[1]),)], structural.Refused),
    "tensor_engine.structural:_storage": guards(structural._storage, (torch.zeros(2),), [
        (torch.zeros(2).to_sparse(),)], structural.Refused),
    "tensor_engine.tp.series:base_points": guards(lambda exponent: base_points(
        [Series.of(torch.ones(2), exponent)], [None]), (0,), [(1,)], Saturated),
    "tensor_engine.tp.series:_directional_coefficients": guards(_coefficients, (lambda x: x * x,), [
        (lambda x: torch.as_tensor(x.numpy()),)], RuntimeError),
}


# ---- validate: held top-k selections, lead entries, the eps margin ---------------------------------------------------
def _passes(*counts):
    """A `HeldSelection` making ``counts`` top-k selections in successive passes, each pass rewound."""
    held = V.HeldSelection()
    for count in counts:
        for _ in range(count):
            held.mask(lambda: torch.ones(2, dtype=torch.bool))
        held.rewind()
    return held


@cache
def _leaf():
    """`_lead_entries`' leaf counter for an input laid out (batch * its first axis, a)."""
    g = Graph()
    x = g.input("x", (g.dim("a", base_size=2),), encoding="dense")
    x.layout = (("mul", "batch", ("input", "x", 0)), x.dims[0])
    found = {}
    with mock.patch("tensor_engine.graph.count_value", lambda axis, leaf: found.setdefault("leaf", leaf) and 1):
        V._lead_entries(g, x, 2, 3)
    return found["leaf"]


def _smallest_ratio(plain: bool, x0):
    """The eps margin of the stack's renormalised residual, or of a ``plain`` one (which states none), at ``x0``."""
    op = next(op for op in prenorm_mlp_stack().ops if op.kind == "residual") if plain else stack_ops()[0]
    params = torch.full((4,), 0.1)
    return V._smallest_ratio(op, [([x0, torch.randn(2, 4)], params, SimpleNamespace(factor=lambda op: 0.5))])


VALIDATE = {
    # clean: the first pass, whose last selection is drawn fresh
    "tensor_engine.validate:HeldSelection.mask": guards(_passes, (1,), [(1, 2)], RuntimeError),
    "tensor_engine.validate:HeldSelection.rewind": guards(_passes, (1, 1), [(1, 0)], RuntimeError),
    "tensor_engine.validate:_lead_entries.<locals>.leaf": guards(lambda atom: _leaf()(atom), ("batch",), [
        (("input", "x", 0),)], V._Uncounted),
    "tensor_engine.validate:_smallest_ratio": guards(_smallest_ratio, (False, torch.randn(2, 4)), [
        (True, torch.randn(2, 4)), (False, torch.full((2, 4), math.inf))],
        (AssertionError, FloatingPointError)),
}

PLANTS = {**EXPONENTS, **HELPERS, **SOLVES, **SOLVER, **REST, **INTERPRETED, **VALIDATE}
