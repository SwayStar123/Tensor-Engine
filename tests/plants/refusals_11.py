"""Planted faults of the exponent reads' and budgets', the stream and cell solves', the solver's sweeps, probes and
memo, the built parts', the reshape selection's, the structural interpreter's and a few other refusals."""
from __future__ import annotations

import contextlib
import contextvars
import math
from fractions import Fraction
from functools import cache
from types import SimpleNamespace
from unittest import mock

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
from tests.plants import Refusal, calls, raiser, refusals
from tests.plants.engine import vjp
from tests.test_batch_duration import ranged
from tests.plants.refusals_2 import stack_ops
from tests.plants.refusals_3 import EMPTY, A, B
from tests.test_crossovers import head
from tests.test_lint import _shifted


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


def _ray(lies: bool):
    """`_positive_ray` of n, uncached; ``lies``: every row read as not positive on its LP's ray, the answer
    contradicted."""
    with mock.patch.object(exponents, "_positive_on", lambda rows, ray: False) if lies else contextlib.nullcontext():
        return exponents._positive_ray.__wrapped__((N,))


EXPONENTS = {
    "tensor_engine.exponents:_read": refusals(_inside(exponents.swept, {"n"}, exponents._read),
                                              [(False, N)], NotUniform),
    "tensor_engine.exponents:_unswept": refusals(_inside(exponents.swept, {"n"}, exponents._unswept),
                                                 [(((N,),),)], NotUniform),
    "tensor_engine.exponents:axes_carried": refusals(_inside(exponents.swept, {"h1"}, exponents.axes_carried),
                                                     [(mono_max([H1, H2]), "h")],
                                                     NotUniform),
    "tensor_engine.exponents:carries_axis": refusals(_inside(exponents.swept, {"n"}, exponents.carries_axis),
                                                     [(mono_max([H1, N]), "h")], NotUniform),
    "tensor_engine.exponents:is_mono": refusals(_inside(exponents.free, {"n"}, exponents.is_mono), [(N,)], NotUniform),
    "tensor_engine.exponents:_spend": refusals(_inside(exponents.search_budget, 0, exponents._spend), [(1,)],
                                               SearchExhausted),
    "tensor_engine.exponents:_positive_ray": refusals(_ray, [(True,)], ArithmeticError),
    # an envelope whose branches move alike, then one read without an axis, then one whose branches move apart
    "tensor_engine.exponents:joint": refusals(exponents.joint, [
        (mono_max([N, H1]), {"n": 2}, "x"), (mono_max([N, H1]), {"n": 2, "h1": 3}, "x")],
        (ValueError, OpenBranchConstants)),
    "tensor_engine._parametric_affine:_charge_work": refusals(lambda done: _in(PA._work_budget, [done, 1], (
        PA._charge_work)), [(1,)], PA.WorkBudgetExceeded),
}


# ---- claims, constants, lag lifts, small helpers --------------------------------------------------------------------
def _read_under(inputs: int, index: int | None):
    with regimes_read(inputs), gradient_of(index) if index is not None else contextlib.nullcontext():
        return read_under(NORM_STATISTIC_AT_MEAN, over=N)


FAN = BaseCount("fan_in", "fan", Mono.of(width=Fraction(5, 4)), 2 ** 12)


def _lift(transform, uses=2 ** 20):
    """Uncached (a cached call runs no lift), R = ``uses`` n against `FAN`."""
    counts = (BaseCount("uses", "uses", Mono.of(width=1), uses), FAN)
    return _lifted_crossings.__wrapped__("width", Fraction(5, 4), counts, transform, 1)


def _meet(case: str):
    """Muon's R = 16 n against 64 n^2, or a lift whose energy vanishes at u = 0 (A = u^2: d log L / d log q
    unbounded), one whose range below q = 2^-40 is unbounded, a cell budget of two, or a shrinking R with no end."""
    lift = {"vanishing energy": LagLift(Filter.ema(0.9), lambda u: odd_polynomial_energy((0.0, 1.0), 1, u)),
            "unbounded range": SimpleNamespace(constant=False, settled=lambda q: (1.0, math.inf))}.get(case,
                                                                                               Orthogonal().lag_lift)
    with mock.patch.object(lag_enclosure, "_CELLS", 2 if case == "cell budget" else lag_enclosure._CELLS):
        return lag_enclosure.meetings(lift, True, 16, Fraction(-1 if case == "shrinking" else 1), 64, Fraction(2), None)


def _tangent(fan):
    """`scan_gaps`' lifted R = n against fan n^2: two meetings at 6399, a double root at 6400."""
    return lag_enclosure.meetings(scan_gaps.Lifted.lag_lift, True, Fraction(1), Fraction(1), Fraction(fan),
                                  Fraction(2), None)


def _tangent_crossings(fan):
    counts = (BaseCount("uses", "uses", Mono.of(width=1), 1), BaseCount("fan", "fan", Mono.of(width=2), fan))
    return _lifted_crossings.__wrapped__("width", Fraction(1), counts, scan_gaps.Lifted(), 1)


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
    "tensor_engine.claims.core:read_under": refusals(_read_under, [(2, None), (1, 3)], (RuntimeError, IndexError)),
    "tensor_engine.constants:_scaled_corr": refusals(lambda f: _scaled_corr("planted", "f", (), f, 1.0, 0.5, 0.8, 1.0),
                                                     [(lambda x: math.inf,)], RuntimeError),
    "tensor_engine.lag_enclosure:meetings": refusals(_meet, {
        ("vanishing energy",): DerivationError, ("unbounded range",): DerivationError,
        ("cell budget",): DerivationError, ("shrinking",): ValueError}) + (
        Refusal(lambda: _tangent(6400), fired=lambda found: not any(m.isolated for m in found)),),
    "tensor_engine.calculus:_lifted_crossings": refusals(
        _lift, {(Identity(),): _NoLagLift, (SignOrthogonal(momentum=0),): _NoLagLift,
                                 (Orthogonal(), 0.5): _NoLagLift, (Orthogonal(), math.inf): DerivationError,
                                 (Orthogonal(), 1e300): DerivationError}) + refusals(
        _tangent_crossings, [(6400,)], DerivationError) + (
        Refusal(lambda: _tied(Fraction(math.nextafter(8000, 0))),
                fired=lambda found: any(constant is None for _, constant in found)),),
    "tensor_engine.rules:_PureForwardContext.__getattribute__": refusals(_pure_context, [("graph",)], RuntimeError),
    "tensor_engine.torch_model:Shape.base_blocks": refusals(SHAPE.base_blocks, [("missing",)], MissingBaseDepth),
    "tensor_engine.primitives:install": refusals(lambda attrs: install(type("Built", (), attrs)),
                                                 [({"linear": None},)], RuntimeError),
    "tensor_engine.primitives:traced_functions": refusals(_traced, [(True,)], RuntimeError),
    "tensor_engine.symbolic_betas:_divide": refusals(_divide, [({(0,): 1.0}, {(1,): 1.0})], ArithmeticError),
    "tensor_engine.step_damping:_response_degree": refusals(lambda optimizer: step_damping._response_degree(
        optimizer, *_response_args()), [(Chain(Kronecker(Fraction(1, 4), Fraction(1, 4), block=2),
                                               "blocked shampoo"),)],
        RuntimeError),
    "tensor_engine.primitives.unfold:_require_layouts": refusals(lambda layout: _require_layouts(
        SimpleNamespace(output=SimpleNamespace(name="u")), ("batch",), layout), [(None,)],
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
            stack.enter_context(mock.patch.object(fixpoint._Margin, "add", lambda *_: ((Fraction(2), Fraction(-1)),
                                                                                       [])))
        return cells.ray(0)


def _edge_jump(jump: bool, infinite: bool = False):
    """`jumps_on_edges` of a value constant off a = b (the first key zero); ``jump``: it differs there, ``infinite``:
    it is +oo off it."""
    def value(sign):
        if sign[0] == 0:
            return Mono.of(a=1, b=-2) if jump else Mono()
        return None if infinite else Mono()
    return _arrangement().jumps_on_edges(value)


def _stream_solve(term):
    """x's least fixed point of max(1, ``term``), through the stream solves' memo."""
    with fixpoint.memoized():
        return fixpoint._stream_solve({"x": mono_max([ONE, term])}, {})


STREAM = L.symbol(L.STREAM)
MEASURED = L.Measured("rms", STREAM, L.const(1.0))


def _stack(exit: L.Measured):
    return _recurrence(L.Stack("s", Mono.of(depth=1), 4, MEASURED, exit, frozenset(), {"size": "s_size"}))


SOLVES = {
    "tensor_engine.fixpoint:_Cells.ray": refusals(_cell_ray, [(True, False), (False, True)], RuntimeError),
    "tensor_engine.fixpoint:_Cells.jumps_on_edges": (
        Refusal(lambda: _edge_jump(True)),
        Refusal(lambda: _edge_jump(False, True), raises=RuntimeError)),
    "tensor_engine.fixpoint:_stream_solve": refusals(_stream_solve, [(Mono.of(x=1, width=1),)], fixpoint.Diverges),
    "tensor_engine.lipschitz_growth:_affine": refusals(_affine, [(STREAM * STREAM,)], _NotDerived),
    "tensor_engine.lipschitz_growth:_recurrence": refusals(_stack, [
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


def _fixed_point(hop=None):
    """`_fixed_point` of the head on the width ray, ``hop`` (if given) replacing `_hop`."""
    with mock.patch.object(solve, "_hop", hop) if hop else contextlib.nullcontext():
        return solve._fixed_point(provenance.along_ray(_head()[1], {"width": Fraction(1)}))


@cache
def _recorded(name: str):
    """The first call's arguments of solve's ``name`` in the stack's derivation under Adam."""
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
    with exponents.swept({"planted"}) if proof else contextlib.nullcontext():
        return _in_solve(lambda: getattr(solve, name)(*_recorded(name)), patches)


AT_ONCE, ONE_SWEEP = ("SOLVE_AFTER", 0), ("SOLVE_AFTER", 1)


def _swept_backward():
    """`_backward` solved at once inside a swept proof, at arguments recorded outside it (whose derivation the swept
    sweep refuses before `_backward`)."""
    args = _recorded("_backward")
    with exponents.swept({"planted"}):
        return _in_solve(lambda: solve._backward(*args), (AT_ONCE,))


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
    "tensor_engine.solve:Infeasible.conflict": refusals(_conflict, [
        (raiser(solve.CertificateValidationError("a planted witness fails")),)], solve.CertificateValidationError),
    "tensor_engine.solve:_solve_axis_unlogged": refusals(_memo_axis, [(EMPTY, False), (EMPTY, True)], solve.Infeasible),
    "tensor_engine.solve:_jump": refusals(_jump, [(lambda state: (state,),)], RuntimeError),
    "tensor_engine.solve:_crossovers": refusals(_crossovers, [(True,)], RuntimeError),
    "tensor_engine.solve:_reach": refusals(_reach, [(True,)], RuntimeError),
    "tensor_engine.solve:_fixed_point": refusals(_fixed_point, [(lambda along, start, ctx: (None, None, None),)],
                                                 RuntimeError),
    "tensor_engine.solve:_backward": (
        Refusal(lambda: _in_proof("_backward", ("_backward_sweep", raiser(solve.ScaleTooComplex("planted"))),
                                  proof=False), raises=solve.ScaleTooComplex),
        Refusal(_swept_backward, raises=NotUniform)),
    "tensor_engine.solve:_sweep_changes.<locals>.solved": Refusal(
        lambda: _in_proof("_sweep_changes", ONE_SWEEP),
        raises=NotUniform),
    "tensor_engine.solve:derive_uncertified": refusals(_uncertified, [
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
    "tensor_engine.provenance:_coarsened": refusals(_coarsened, [(_outgrown,)], solve.ScaleTooComplex),
    "tensor_engine.provenance:_built_parts.<locals>.built_sweep": (
        Refusal(lambda: _built_sweep()(OUTGROWN), raises=solve.ScaleTooComplex),
        Refusal(_swept_twice, raises=solve.ScaleTooComplex)),
    "tensor_engine.rule_memo:Logs.replay": refusals(_replay, [(True,)], RuntimeError),
    "tensor_engine.rule_memo:_exact": refusals(rule_memo._exact, [
        (("planted", ["a list"]),), (solve.Conflict(["planted"]),), (["planted"],)], rule_memo._Unkeyable),
    "tensor_engine.onset:forward_sweep": refusals(_forward_sweep, [
        (lambda op, flags: not flags.get(op.output.name, False),)], RuntimeError),
    "tensor_engine.onset:invariant_layers.<locals>.compute": refusals(_invariant_layers, [(_flipped,)], RuntimeError),
    "tensor_engine.liveness:executed": refusals(lambda kind: liveness.executed(_concats(kind), {"b": 3}), [
        ("conflict",), ("cycle",)], liveness.Unexecuted) + (
        Refusal(lambda: _held_buffer(True), raises=liveness.Unexecuted),),
    "tensor_engine.nondegeneracy:witnesses": refusals(_witnesses, [(lambda *args: {},)], RuntimeError),
    "tensor_engine.parameterization:_rendered": refusals(
        lambda optimizer, radius=DecayRadius.UPDATE, run=None, training=None, base=None: _rendered(
            _adam_mlp(), optimizer, MultiplierFree(), training, radius, run, base), [
            (Chain(Elementwise(), "adam with coupled l2", gradient_coupled_l2=True),),
            (ADAM, DecayRadius.INIT, DecayRun(1e-2, 0.1, 40)),
            (ADAM, DecayRadius.UPDATE, DecayRun(1e-2, 0.1, 40), ranged(Mono.of(tokens="-1/2"))),
            (ADAM, DecayRadius.UPDATE, None, None, BaseHyperparameters((0.9, 0.999), 1e-8))]),
}


# ---- the structural interpreter, the series' shape kernels and Taylor coefficients -----------------------------------
def _destroyed(library):
    library._destroy()
    return library


def _shape_kernels(*patches):
    with contextlib.ExitStack() as stack:
        for owner, name, value in patches:
            stack.enter_context(mock.patch.object(owner, name, value))
        return _destroyed(series._register_shape_kernels())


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


ADD = torch.ops.aten.add.Tensor
INTERPRETED = {
    "tensor_engine.structural:_Guard.__torch_function__": refusals(_guarded, [
        (lambda x: x.sum().item(),)], structural.Refused),
    "tensor_engine.structural:_Interpreter.__torch_dispatch__": refusals(vjp, [
        (lambda xs, w: xs[0] * torch.nonzero(xs[1]).sum(),),
        (lambda xs, w: torch.nested.as_nested_tensor([xs[0], xs[1]]).to_padded_tensor(0.0)[0],),
        (lambda xs, w: xs[0] * torch.ops.aten.is_same_size(xs[0], xs[1]),)], structural.Refused),
    "tensor_engine.structural:_storage": refusals(structural._storage, [
        (torch.zeros(2).to_sparse(),)], structural.Refused),
    "tensor_engine.tp.series:base_points": refusals(lambda exponent: base_points(
        [Series.of(torch.ones(2), exponent)], [None]), [(1,)], Saturated),
    "tensor_engine.tp.series:_register_shape_kernels": refusals(_shape_kernels, [
        ((ADD, "py_kernels", {}),), ((series, "_shape_kernel", raiser(RuntimeError("planted: a kernel not made"))),)],
        RuntimeError),
    "tensor_engine.tp.series:_directional_coefficients": refusals(_coefficients, [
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
    "tensor_engine.validate:HeldSelection.mask": refusals(_passes, [(1, 2)], RuntimeError),
    "tensor_engine.validate:HeldSelection.rewind": refusals(_passes, [(1, 0)], RuntimeError),
    "tensor_engine.validate:_lead_entries.<locals>.leaf": refusals(lambda atom: _leaf()(atom), [
        (("input", "x", 0),)], V._Uncounted),
    "tensor_engine.validate:_smallest_ratio": refusals(_smallest_ratio, [
        (True, torch.randn(2, 4)), (False, torch.full((2, 4), math.inf))],
        (AssertionError, FloatingPointError)),
}

CASES = {**EXPONENTS, **HELPERS, **SOLVES, **SOLVER, **REST, **INTERPRETED, **VALIDATE}
