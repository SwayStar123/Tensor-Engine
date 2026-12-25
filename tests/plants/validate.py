"""Plants of `tensor_engine.validate` and `tensor_engine.verification`: a check list's judges on single powered checks,
the producers on a corrupted measurement or a mutated rule, the assumption checks on the models their own tests
refute."""
from __future__ import annotations

import copy
import math
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from fractions import Fraction
from functools import cache
from unittest import mock

import pytest
import torch

from tensor_engine import ADAM, SGD, derive_for, exponents, parameterize, validate, verification
from tensor_engine.assumptions import DENSE_GRADIENT_SUPPORT, DataLaw, GradientScale
from tensor_engine.bounds import UNDETERMINED, Bound
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace
from tensor_engine.fused_reference import sdpa
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.errors import DerivationError, UnsupportedMeasurementError
from tensor_engine.graph import DENSE, ONE_HOT, POSITION_INDEX, Graph
from tensor_engine.liveness import Liveness
from tensor_engine.sde import Undetermined
from tensor_engine.solve import Derivation, RayLimit, _domain_refusal
from tensor_engine.validate import (ERROR_RATE, LOWER, UPPER, Check, CheckReading, ConformanceCase, Deviation, Finding,
                                    ShippedModel, _checks, _contradicted, _zero_inputs, bounded_radial_share,
                                    conformance, dense_gradient_support, expect, expected_quantities, gate, law_free,
                                    measured, misses, module_conformance, norm_eps_dominance, off, own_bounded,
                                    SweepRun, _row_hits, fixed_id_law, row_step_hits, spread_attention, stale,
                                    use_sum_noncancellation)
from tensor_engine.verification import (Level, Verification, _follows_one, credited, failed, follows, statuses,
                                        verified)
from tests import test_gradient_checks as gradient, test_norm_eps_dominance as eps, test_id_law_premises as ids
from tests.derivation_grid import BASE
from tests.joint_router import joint_router
from tests.plants import Plant
from tests.test_conformance import MLP, MLP_KWARGS, MLP_SIZES, _shifted_rule
from tests.test_own_rows import FORKS, Unrebuilt, failing_fork, held, reading, watchdog
from tests.test_module_conformance import MODULE_SIZES, SDPA_EXAMPLE, SharedHeadsAttention, _wrong_reference_on_check
from tests.test_bounds_rank import _fed, _measured
from tests.test_spread_attention_check import Replayed
from tests.test_use_sum_noncancellation import _module

AT = Check("forward", "h", 0.0, 0.01, 0.01, 8)      # within the allowance, powered
OFF = replace(AT, measured=1.0)                     # a slope off by 1
NOISY = replace(AT, measured=0.0, se=1.0)           # its spread hides a deviation the allowance admits
BELOW = Deviation("forward", "h", UPPER, "a known deviation below the exponent")
FLOORED = replace(AT, bound=Bound(UPPER, "a derived bound"), floor=0.0)        # its attained part gated from below
CEILED = replace(AT, bound=Bound(LOWER, "a derived bound"), ceiling=0.0)       # its far edge gated from above
# (failing check, its passing twin, what `Check.failure` adds to the check's text)
FAILURES = ((OFF, AT, ""), (replace(AT, undetermined="no exponent"), AT, ""),
            (replace(AT, measured=math.nan), AT, ": NaN slope"),
            (replace(FLOORED, measured=-1.0), FLOORED, ": below its attained floor +0.00"),
            (replace(CEILED, measured=1.0), CEILED, ": above its ceiling +0.00"))
# (check, the side of `gate`'s pair it lands on alone: 0 failing, 1 unresolved; what that entry adds to its text)
GATED = ((OFF, 0, ""), (replace(AT, refuted="a premise its run refutes"), 0, ""),
         (replace(AT, undetermined="no exponent"), 1, ""), (NOISY, 1, ": underpowered"),
         (replace(AT, unmeasured="units at roundoff"), 1, ""))


def _lands(check: Check, side: int, added: str):
    """Whether `gate`'s pair holds ``check`` alone, on ``side``, its entry the check's text then ``added``."""
    def reads(found) -> bool:
        return not found[1 - side] and len(found[side]) == 1 and found[side][0].startswith(f"{check}{added}")
    return reads


def _stale(measured: float) -> list:
    return stale([expect([replace(AT, measured=measured)], [BELOW], "width")], [BELOW], MODULE_SIZES)


def _mlp_fired(checks) -> bool:
    return bool(validate.fired(checks, MLP_SIZES))


def _clean(allowance: float, graph):
    """A clean reading of checks: every expected quantity of ``graph()`` measured (first-step rows included), and `gate`
    neither failing nor underpowered at ``allowance``."""
    return lambda checks: (bool(checks) and measured(checks) == expected_quantities(graph(), first_step=True)
                           and gate(checks, allowance) == ([], []))


MLP_CLEAN = _clean(MLP_SIZES, M.mlp)


def _gated(checks) -> bool:
    return gate(checks, MODULE_SIZES) != ([], [])


def _measure(kwargs: dict) -> tuple:
    """`validate.measure` of the MLP width run at ``kwargs``: (d, rules, data, executed)."""
    kwargs = dict(kwargs)
    return validate.measure(M.mlp(), ADAM, "width", kwargs.pop("ratios"), kwargs.pop("base"), {}, step=1, **kwargs)


@cache
def _mlp_measured() -> tuple:
    return _measure(MLP_KWARGS)


@cache
def _mlp_mutated() -> tuple:
    """`_mlp_measured` with `_shifted`'s rule (called under it)."""
    return _measure(MLP_KWARGS)


@cache
def _cheap() -> tuple:
    """The two-seed run: what a guard reads before any slope is gated."""
    return _measure(MLP)


H0 = ("forward", "h0")


def _h0(edit):
    """Data with H0's seeds at the i-th ratio replaced by ``edit(i, r, seeds)`` (None: not measured there)."""
    def edited(data):
        return {r: {k: v for k, v in {**found, H0: edit(i, r, found[H0])}.items() if v is not None}
                for i, (r, found) in enumerate(data.items())}
    return edited


STEEPER = _h0(lambda i, r, v: tuple(x * r ** 0.5 for x in v))       # a slope 1/2 steeper: a wrong executor
DROPPED = _h0(lambda i, r, v: None)                                   # never measured
# what a broken executor hands `_checks`, and what it raises
BROKEN = ((_h0(lambda i, r, v: None if i == 0 else v), ValueError),                  # not measured at one ratio
          (_h0(lambda i, r, v: v[:1] if i == 0 else v), ValueError),                 # fewer seeds at one ratio
          (_h0(lambda i, r, v: (float("nan"),) * len(v)), UnsupportedMeasurementError),
          (_h0(lambda i, r, v: (0.0, *v[1:])), UnsupportedMeasurementError),         # one seed's zero: no log-slope
          (lambda data: {r: {**found, ("grad", "ghost"): found[H0]} for r, found in data.items()}, ValueError),
          (lambda data: {r: {k: v for k, v in found.items() if k != ("damped", "W_in")}      # W_in's eps unmeasured
                         for r, found in data.items()}, ValueError))
ZERO = _h0(lambda i, r, v: (0.0,) * len(v))                         # an unpredicted zero RMS at every ratio
LONE = _h0(lambda i, r, v: (v[0], *(0.0,) * (len(v) - 1)) if i == 0 else v)     # one nonzero seed: no jackknife


def _fitted(edit=lambda data: data, measured=_mlp_measured, varying=frozenset(), **executed_fields) -> list[Check]:
    """`_checks` of ``measured``'s data through ``edit``, the rows ``varying`` read as pooling a varying copy count, its
    `Executed` with ``executed_fields`` replaced."""
    d, rules, data, executed = measured()
    data = edit(data)
    return _checks(d.graph, d, rules, "width", tuple(data), data, GradientScale.TRAINING,
                   replace(executed, varying=executed.varying | varying, **executed_fields), step=1)


# a growth limit along width the executed graph adds beyond the derived one (no shipped graph is known to)
GROWN = RayLimit("h0", Mono.of(width=1), "its count grows along width in the executed graph alone")


def _grown(target: str, measured=_cheap) -> list[Check]:
    """`_checks` with validate's ``target`` re-deriving a reading that carries `GROWN`."""
    real = getattr(validate, target)

    def grown(*args, **kwargs):
        return tuple(replace(x, ray_limits=(*x.ray_limits, GROWN)) if isinstance(x, Derivation) else x
                     for x in real(*args, **kwargs))
    with mock.patch.object(validate, target, grown):
        return _fitted(measured=measured)


class _Unsound(Derivation):
    """A gradient reading admitted along every ray whose unsound rows are read outside `GROWN`'s domain (only a
    nondeterministic `ray_refusal` would give one)."""

    def unsound_along(self, rates):
        return _domain_refusal((GROWN,), rates)


def _unsound_gradients() -> list[Check]:
    """`_checks` whose gradient reading refuses its unsound rows alone."""
    real = validate.gradient_reading

    def unsound(*args, **kwargs):
        grads, *rest = real(*args, **kwargs)
        grads = copy.copy(grads)
        grads.__class__ = _Unsound
        return grads, *rest
    with mock.patch.object(validate, "gradient_reading", unsound):
        return _fitted(measured=_cheap)


def _unexpected_zero(checks) -> bool:
    return any(isinstance(c, Finding) and c.unexpected_zero and c.failed for c in checks)


def _own(side: str) -> tuple:
    """`own_bounded` of the MLP's input weight, its one use's bound injected on ``side`` (no shipped model is known
    whose leading use is one-sided without a first step, or undetermined)."""
    d, _, data, _ = _cheap()
    (use,) = (op.output.name for op in validate.param_uses(d.graph, "W_in"))
    real = validate.bounds
    with mock.patch.object(validate, "bounds", lambda *args: {**real(*args), ("delta", use): Bound(side, "planted")}):
        return own_bounded(d, "W_in", "width", tuple(data), None, executed=validate.Executed((), None, True))


@contextmanager
def _shifted(mutated: bool, edit=lambda data: data):
    """`validate.measure` replaced by the MLP width run (`MLP_KWARGS`, cached), its data through
    ``edit``; with ``mutated``, act's forward rule raised by width^1/2 throughout."""
    with pytest.MonkeyPatch.context() as patch:
        if mutated:
            _shifted_rule(patch, PRIMITIVES["act"], "forward", Mono.of(width=Fraction(1, 2)))
        d, rules, data, executed = _mlp_mutated() if mutated else _mlp_measured()
        patch.setattr(validate, "measure", lambda *args, **kwargs: (d, rules, edit(data), executed))
        yield


def _mlp_conformance(mutated: bool) -> list[Check]:
    with _shifted(mutated):
        return conformance(M.mlp(), ADAM, "width", **MLP_KWARGS)


# `joint_router(-1)` projected on a ray (axis t): off its rule domain at width^2 experts (`solve.excluded_axis`)
OFF_DOMAIN, ON_DOMAIN = {"width": Fraction(2), "experts": Fraction(1)}, {"width": Fraction(1), "experts": Fraction(1)}
ROUTER = dict(ratios=(2, 4, 8), base={"members": 4, "vocab": 8, "source": 8}, batch=1, seq=1, seeds=2)
DOMAIN = "outside the rule domain"


def _domain(checks) -> bool:
    return bool(checks) and all(DOMAIN in (c.undetermined or "") for c in checks)


def _in_domain(checks) -> bool:
    return bool(checks) and not any(DOMAIN in (c.undetermined or "") for c in checks)


def _unread(why: str):
    """A reading's fired-reader: every site unmeasured for ``why``."""
    return lambda reading: (bool(reading.unmeasured) and not reading.margins
                            and all(why in found for found in reading.unmeasured.values()))


def _hits(runs: tuple, per_step: bool) -> CheckReading:
    return ids._memory(ids.ZIPF, runs, check=lambda model, found: _row_hits(model, found, per_step))


@cache
def _router_measured() -> tuple:
    """`validate.measure` of the in-domain router: (d, rules, data, executed)."""
    kwargs = dict(ROUTER)
    return validate.measure(joint_router(-1).along(ON_DOMAIN), ADAM, "t", kwargs.pop("ratios"), kwargs.pop("base"), {},
                            step=1, **kwargs)


def _router_rows(ray: dict) -> tuple:
    """The in-domain router's measured rows, against the derivation of ``ray``'s projection: (d, rules, data,
    executed)."""
    d, rules, data, executed = _router_measured()
    return (d if ray == ON_DOMAIN else derive_for(joint_router(-1).along(ray), ADAM)), rules, data, executed


def _router_checks(ray: dict) -> list[Check]:
    d, rules, data, executed = _router_rows(ray)
    return _checks(d.graph, d, rules, "t", ROUTER["ratios"], data, GradientScale.TRAINING, executed, step=1)


def _case_measure(mutated: bool = False, edit=lambda data: data, graph=M.mlp) -> list[Check]:
    with _shifted(mutated, edit):
        return ConformanceCase(graph, MLP_SIZES, kwargs=tuple(MLP_KWARGS.items())).measure("width", ADAM)


def _bare_loss() -> Graph:
    """A loss on an input: nothing to measure."""
    g = Graph()
    g.loss(g.input("x", g.dim("in", width=1)))
    return g


def _sdpa_run(detached: bool):
    """One seed of `SharedHeadsAttention`'s module run; with ``detached``, its SDPA reference's key carries no gradient
    in the first check: the fused op's value, another vector-Jacobian product (any other refusal is not the fault)."""
    traced = trace(SharedHeadsAttention, SDPA_EXAMPLE, (16, 32), {"x": "BTF"})
    d = derive_for(traced.graph, ADAM)

    def wrong(query, key, *args, **kwargs):
        return sdpa(query, key.detach(), *args, **kwargs)
    with pytest.MonkeyPatch.context() as patch:
        if detached:
            _wrong_reference_on_check(patch, wrong, 0)
        try:
            return module_conformance(SharedHeadsAttention, SDPA_EXAMPLE, traced, d, parameterize(d, ADAM), ADAM,
                                      seeds=1)
        except AssertionError as error:
            if "reference path's vector-Jacobian product differs" not in str(error):
                raise RuntimeError("the reference check refused something else") from error
            raise


@cache
def _transformer():
    return ShippedModel(derive_for(M.transformer(), ADAM), ADAM, BASE, {})


def _op(model, name: str):
    """``model``'s op writing ``name``."""
    return next(op for op in model.derivation.graph.ops if op.output.name == name)


def _law_free(*encodings: str) -> str | None:
    """`law_free` of the sum of one linear read per input, the inputs encoded as ``encodings``."""
    g = Graph()
    n = g.dim("hidden", base_size=8, width=1)
    reads = [g.linear(g.input(f"x{i}", g.dim(f"in{i}", base_size=4), encoding=encoding), n, f"W{i}")
             for i, encoding in enumerate(encodings)]
    total = reads[0]
    for i, read in enumerate(reads[1:]):
        total = g.add(total, read, f"sum{i}")
    return law_free(g, total.producer)


def _mixing(name: str) -> str | None:
    """`law_free` of the transformer's op writing ``name`` (its one input ids)."""
    return law_free(_transformer().derivation.graph, _op(_transformer(), name))


def _undeclared(inputs_are_data: bool) -> str | None:
    """`ShippedModel.undeclared` of the transformer's first attention weights, which mix positions of its ids."""
    model = replace(_transformer(), inputs_are_data=inputs_are_data)
    return model.undeclared(_op(model, "probs0"))


def _says(part: str) -> dict:
    """The readers of a ``str | None`` verdict: fired by a reason holding ``part``, silent on None alone."""
    return {"fired": lambda why: why is not None and part in why, "silent": lambda why: why is None}


@cache
def _sgd_mlp():
    d = derive_for(M.mlp(2), SGD)
    return d, parameterize(d, SGD)


def _credited():
    """`_sgd_mlp` with every link proved: credited claims only, nothing stated, assumed or unresolved."""
    d, rules = _sgd_mlp()
    return (replace(d, claims_read=frozenset(filter(verification.credited, d.claims_read)), stated=(),
                    param_stated={}, issues=[]),
            {name: replace(rule, assumes=()) for name, rule in rules.items()})


def _verified(**weakened) -> Verification:
    """`verified` of `_credited`'s derivation with the fields ``weakened`` replaced."""
    return verified(replace(_credited()[0], **weakened))


def _proved(found: Verification) -> bool:
    return found == Verification(Level.PROVED)


def _uncredited() -> str:
    """A claim the SGD MLP reads without Lean credit."""
    return next(claim for claim in sorted(_sgd_mlp()[0].claims_read) if not credited(claim))


def _statuses(**changed) -> dict:
    """`statuses` of `_credited` with W_out's rule fields ``changed`` replaced."""
    d, rules = _credited()
    return statuses(d, {**rules, "W_out": replace(rules["W_out"], **changed)}, ())


def _levels(found: dict) -> set:
    """The (parameter, coefficient)s of `statuses`' reading that are not proved, each with its level."""
    return {(name, c, v.level) for name, per in found.items() for c, v in per.items() if v.level is not Level.PROVED}


def _contradicting() -> object:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(validate, "_live", gradient.claims_one_dead)
        return dense_gradient_support(gradient._shipped(gradient._dense_mlp(), gradient.MLP,
                                                        edit=gradient._zero_hidden_unit), seeds=gradient.SEEDS)


def _follows(upgraded: bool) -> bool:
    """Whether W_out's verification with a miss applied (``upgraded``: and claimed proved) follows its rendered one."""
    rule = _sgd_mlp()[1]["W_out"]
    rendered = rule.verification
    given = failed({"W_out": rule}, ["param W_out: off"])["W_out"].verification
    if upgraded:
        given = {c: replace(v, level=Level.PROVED) for c, v in given.items()}
    return follows(given, rendered)


DOWN = replace(AT, measured=-1.0, stated=(DENSE_GRADIENT_SUPPORT,))     # a slope 1 below, powered: BELOW's deviation
SEEN = replace(DOWN, expected=BELOW)
UP = replace(SEEN, measured=1.0, expected=replace(BELOW, side=LOWER))
RESTING = replace(BELOW, axis="width", rests_on=DENSE_GRADIENT_SUPPORT)
DERIVED = replace(BELOW, offset=-0.5, derived=True, premises=(DENSE_GRADIENT_SUPPORT,))     # an offset DOWN states


def _expected(deviation: Deviation, check: Check = DOWN) -> list[Check]:
    return expect([check], [deviation], "width")


def _seen(check: Check) -> bool:
    return check.seen(MODULE_SIZES, ERROR_RATE)


def _confirmed(margins: dict, unmeasured: dict | None = None, partial: dict | None = None) -> bool:
    return CheckReading(margins, unmeasured or {}, partial or {}).confirmed


# a copy's second coordinate proved dead
LIVE = Liveness(tensors={}, params={"W": torch.tensor([True, False])}, dims={"W": ("hidden",)}, reasons={},
                invariant={"W": torch.zeros(2, dtype=torch.bool)}, local={})


def _witnessed(reads: list[int], zeros: list[int]) -> bool:
    """`_contradicted` of `LIVE` with the copy's coordinates read at ``reads`` seeds, zero at ``zeros`` of them."""
    return _contradicted(LIVE, {"W": (torch.tensor(reads), torch.tensor(zeros))}, 1, 0, False)


def _counted(dead: int, missing: int, lookup: bool) -> bool:
    """`_contradicted` by count: a module's labels, none a liveness key."""
    return _contradicted(LIVE, {"up.weight": (torch.tensor([3]), torch.tensor([0]))}, dead, missing, lookup)


def _zeros(runs) -> str | None:
    """`_zero_inputs` of the mlp's first op, reading its first input in ``runs`` (a list of executions, or why none)."""
    op = M.mlp().ops[0]
    return _zero_inputs({op: runs}, {op: [0]})


NOTED = Verification(Level.STATED, stated=("an assumption",))
MISSED = replace(NOTED, level=Level.CONFORMANCE_FAILED, misses=("param W: off",))


@cache
def _use_count_args(zero_writes: bool):
    """The arguments of `_verify_use_counts` at the first step of a looped block whose tied W reads the stream
    (`tests.test_bounds_rank._fed`), its writes zero at init (every layer then reads the stream's start) or not."""
    with mock.patch.object(validate, "_verify_use_counts", wraps=validate._verify_use_counts) as spy:
        # the zero writes' shortfall is refused after the count returned it
        with pytest.raises(UnsupportedMeasurementError) if zero_writes else nullcontext():
            _measured(_fed(lambda g, c: c, zero_writes=zero_writes), 4, 8)
    return spy.call_args.args, spy.call_args.kwargs


def _use_counts(zero_writes: bool = False):
    args, kwargs = _use_count_args(zero_writes)
    return validate._verify_use_counts(*args, **kwargs)


USE = torch.ones(3, 4)


def _count(graph=None, expected=None, values=lambda t: [USE]):
    """`_verify_use_counts` on x (4 features) read by W (`_single`): ``values`` records every tensor, 3 rows of x."""
    graph = graph or _single()
    return validate._verify_use_counts(graph, expected or {"W": 3}, values, lambda dim: dim.base_size, first=True)


def _single(bias: bool = False) -> Graph:
    g = Graph()
    h = g.linear(g.input("x", g.dim("in", base_size=4)), g.dim("hidden", width=1, base_size=4), "W")
    g.loss(g.bias(h, "b") if bias else h)
    return g


def _unplaced(crossed: bool):
    """`validate._unplaced` on the rows the default sweep crosses of `_narrow`'s reads (declared so it crosses three
    meetings); without ``crossed``, the same rows naming no crossing."""
    from tests.test_conformance_coverage import _crossed, _narrow_declared
    _, d = _narrow_declared(up=128.0, head=128.0, down=30.0)
    rows = _crossed(d, validate.DEFAULT_RATIOS)
    return validate._unplaced(rows if crossed else [replace(row, crossings=()) for row in rows])


def _read_ahead(*names: str, fork_fails: int = 0, lock=None):
    """`_own_rows` over ``names`` in two workers (`tests.test_own_rows.reading`), fork ``fork_fails`` failing, ``lock``
    held by another thread throughout (a half-second budget)."""
    with (watchdog(120), reading([]), failing_fork(fork_fails) if fork_fails else nullcontext(),
          held(lock) if lock else nullcontext()):
        return validate._own_rows(list(names), budget=0.5 if lock else None)


OWN_ROWS = {"tensor_engine.validate:_own_rows": (
                Plant(lambda: _read_ahead("a", "raises", "c"), lambda: _read_ahead("a", "b", "c"), raises=ValueError),
                Plant(lambda: _read_ahead("a", "b", "c", fork_fails=2), lambda: _read_ahead("a", "b", "c"),
                      raises=OSError),
                Plant(lambda: validate._own_rows(["a", "b"], budget=math.inf), lambda: _read_ahead("a", "b"),
                      raises=ValueError),
                Plant(lambda: _read_ahead("a", "b", lock=validate._FORKING), lambda: _read_ahead("a", "b"),
                      raises=TimeoutError),
                Plant(lambda: _read_ahead("a", "b", lock=exponents._EMPTY_CONES_LOCK), lambda: _read_ahead("a", "b"),
                      raises=TimeoutError))}


def _fewest_deciding(required: int, missing: int, rate: float) -> int:
    """The fewest seeds at which as many as ``missing`` of ``required`` coordinates zero at every seed by chance at
    ``rate`` is below ERROR_RATE: the binomial tail in closed form."""
    def tail(seeds):
        p = rate ** seeds
        return 1 - sum(math.comb(required, k) * p ** k * (1 - p) ** (required - k) for k in range(missing))
    return next(seeds for seeds in range(1, 100) if tail(seeds) < ERROR_RATE)


PLANTS = {
    "tensor_engine.validate:_decides": tuple(
        Plant(lambda m=missing: validate._decides(500, m, 0.5, ERROR_RATE, _fewest_deciding(500, m, 0.5) - 1),
              lambda m=missing: validate._decides(500, m, 0.5, ERROR_RATE, _fewest_deciding(500, m, 0.5)))
        for missing in (1, 2)),
    "tensor_engine.validate:_unplaced": Plant(lambda: _unplaced(True), lambda: _unplaced(False),
                                              **_says("along width past ")),
    "tensor_engine.validate:_decoded": Plant(
        lambda: validate._decoded(bytes(validate.ForkingPickler.dumps(("row", Unrebuilt(1, 2)))), "a"),
        lambda: validate._decoded(bytes(validate.ForkingPickler.dumps(("row", 1))), "a"), raises=validate.Undecoded),
    "tensor_engine.validate:Check.failure": tuple(
        Plant(lambda c=fault: c.failure(MODULE_SIZES, ERROR_RATE), lambda c=clean: c.failure(MODULE_SIZES, ERROR_RATE),
              fired=lambda why, said=f"{fault}{added}": why == said, silent=lambda why: why is None)
        for fault, clean, added in FAILURES),
    "tensor_engine.validate:gate": tuple(
        Plant(lambda c=check: gate([c], MODULE_SIZES), lambda: gate([AT], MODULE_SIZES),
              fired=_lands(check, side, added), silent=lambda found: found == ([], []))
        for check, side, added in GATED),
    "tensor_engine.validate:off": Plant(lambda: off([NOISY], MODULE_SIZES), lambda: off([AT], MODULE_SIZES)),
    "tensor_engine.validate:misses": Plant(lambda: misses([NOISY], MODULE_SIZES), lambda: misses([AT], MODULE_SIZES)),
    # a failure only: noise that hides a deviation (`off` fires on it) stays silent
    "tensor_engine.validate:fired": Plant(lambda: validate.fired([OFF], MODULE_SIZES),
                                          lambda: validate.fired([NOISY], MODULE_SIZES),
                                          fired=lambda found: found == [str(OFF)],
                                          silent=lambda found: found == []),
    "tensor_engine.validate:expect": (
        Plant(lambda: _expected(replace(RESTING, axis="depth")), lambda: _expected(RESTING), fired=_gated),
        Plant(lambda: _expected(RESTING, replace(DOWN, stated=())), lambda: _expected(RESTING), fired=_gated),
        Plant(lambda: expect([AT], [replace(BELOW, name="misspelt")], "width"),
              lambda: expect([AT], [BELOW], "width"), raises=ValueError),
        Plant(lambda: expect([replace(AT, bound=Bound(UPPER, "a derived bound"))], [BELOW], "width"),
              lambda: expect([AT], [BELOW], "width"), raises=ValueError),
        Plant(lambda: _expected(DERIVED, AT), lambda: _expected(DERIVED), raises=ValueError)),
    "tensor_engine.validate:stale": Plant(lambda: _stale(0.0), lambda: _stale(-1.0), fired=bool),
    "tensor_engine.validate:Check.seen": (
        Plant(lambda: _seen(SEEN), lambda: _seen(replace(SEEN, se=1.0))),            # underpowered
        Plant(lambda: _seen(SEEN), lambda: _seen(replace(SEEN, measured=-0.1))),     # within the allowance
        Plant(lambda: _seen(SEEN), lambda: _seen(DOWN)),                             # no deviation
        Plant(lambda: _seen(UP), lambda: _seen(replace(SEEN, measured=1.0)))),       # beyond on the closed side
    "tensor_engine.validate:CheckReading.confirmed": (
        Plant(lambda: _confirmed({}), lambda: _confirmed({"a": (2.0,)})),
        Plant(lambda: _confirmed({"a": (0.5,)}), lambda: _confirmed({"a": (2.0,)})),
        Plant(lambda: _confirmed({"a": (2.0,)}, {"b": "unread"}), lambda: _confirmed({"a": (2.0,)})),
        Plant(lambda: _confirmed({"a": (2.0,)}, partial={"a": "rows unread"}), lambda: _confirmed({"a": (2.0,)}))),
    "tensor_engine.validate:_contradicted": (
        Plant(lambda: _witnessed([3, 3], [0, 0]), lambda: _witnessed([3, 0], [0, 0])),     # only the live one read
        Plant(lambda: _witnessed([3, 3], [0, 0]), lambda: _witnessed([3, 3], [0, 3])),     # zero at every seed
        Plant(lambda: _counted(2, 1, False), lambda: _counted(2, 1, True)),
        Plant(lambda: _counted(2, 1, False), lambda: _counted(1, 1, False))),
    "tensor_engine.validate:_zero_inputs": (
        Plant(lambda: _zeros("not executed"), lambda: _zeros([((torch.ones(2),), None, None)])),
        Plant(lambda: _zeros([((torch.ones(2),), None, None), ((torch.tensor([1.0, 0.0]),), None, None)]),
              lambda: _zeros([((torch.ones(2),), None, None)]))),
    "tensor_engine.validate:ConformanceCase.__post_init__": Plant(
        lambda: ConformanceCase(M.mlp, 0.75), lambda: ConformanceCase(M.mlp, MLP_SIZES), raises=ValueError),
    "tensor_engine.validate:ConformanceCase.measure": (
        Plant(lambda: _case_measure(True), _case_measure, fired=_mlp_fired, silent=MLP_CLEAN),
        Plant(lambda: _case_measure(edit=DROPPED), _case_measure, raises=ValueError),
        Plant(lambda: _case_measure(graph=_bare_loss), _case_measure, raises=ValueError)),
    "tensor_engine.validate:conformance": (
        Plant(lambda: _mlp_conformance(True), lambda: _mlp_conformance(False), fired=_mlp_fired, silent=MLP_CLEAN),
        Plant(*(lambda ray=ray: conformance(joint_router(-1).along(ray), ADAM, "t", **ROUTER)
                for ray in (OFF_DOMAIN, ON_DOMAIN)), fired=_domain, silent=_in_domain)),
    "tensor_engine.validate:_checks": (
        Plant(lambda: _fitted(STEEPER), _fitted, fired=_mlp_fired, silent=MLP_CLEAN),
        Plant(lambda: _router_checks(OFF_DOMAIN), lambda: _router_checks(ON_DOMAIN), fired=_domain, silent=_in_domain),
        # a re-derived reading outside the domain the derivation itself is admitted on
        *(Plant(lambda target=target: _grown(target), lambda: _fitted(measured=_cheap), fired=_domain,
                silent=_in_domain) for target in ("gradient_reading", "first_step_reading")),
        Plant(_unsound_gradients, lambda: _fitted(measured=_cheap), fired=_domain, silent=_in_domain),
        *(Plant(lambda edit=edit: _fitted(edit, _cheap), lambda: _fitted(measured=_cheap), raises=error)
          for edit, error in BROKEN),
        Plant(lambda: _fitted(ZERO, _cheap), lambda: _fitted(measured=_cheap), fired=_unexpected_zero,
              silent=lambda checks: not _unexpected_zero(checks)),
        Plant(lambda: _fitted(LONE, _cheap, frozenset({H0})), lambda: _fitted(measured=_cheap),
              raises=UnsupportedMeasurementError),
        Plant(lambda: _fitted(measured=_cheap, optimizer=None), lambda: _fitted(measured=_cheap), raises=ValueError),
        # measured at an earliest copy the compared reading does not select
        Plant(lambda: _fitted(measured=_cheap, earliest=frozenset({"W_in"})), lambda: _fitted(measured=_cheap),
              raises=ValueError)),
    "tensor_engine.validate:own_bounded": Plant(lambda: _own(UNDETERMINED), lambda: _own(UPPER),
                                                raises=DerivationError),
    "tensor_engine.validate:_ModuleRecorder.check_reference": Plant(lambda: _sdpa_run(True), lambda: _sdpa_run(False),
                                                                    raises=AssertionError),
    "tensor_engine.validate:law_free": (
        Plant(lambda: _law_free(DENSE), lambda: _law_free(ONE_HOT), **_says("reads dense input x0")),
        Plant(lambda: _law_free(ONE_HOT, POSITION_INDEX), lambda: _law_free(ONE_HOT),
              **_says("reads inputs x0, x1 together")),
        Plant(lambda: _mixing("probs0"), lambda: _mixing("embed"), **_says("mixes positions of ids tokens"))),
    "tensor_engine.validate:ShippedModel.undeclared": Plant(lambda: _undeclared(False), lambda: _undeclared(True),
                                                            **_says("mixes positions of ids tokens")),
    "tensor_engine.validate:norm_eps_dominance": Plant(
        *(lambda e=e: norm_eps_dominance(eps._shipped(eps._norm_mlp("rms", e), eps.NORM_MLP, batch=4, seq=4),
                                         seeds=eps.SEEDS) for e in (1e3, 1e-12))),
    "tensor_engine.validate:dense_gradient_support": (
        Plant(lambda: dense_gradient_support(gradient._shipped(gradient.fused_attention_graph(), gradient.FUSED_SIZES),
                                             seeds=gradient.SEEDS),
              lambda: dense_gradient_support(gradient._shipped(gradient._dense_mlp(), gradient.MLP),
                                             seeds=gradient.SEEDS)),
        Plant(_contradicting, lambda: dense_gradient_support(gradient._shipped(gradient._dense_mlp(), gradient.MLP,
                                                                              edit=gradient._zero_hidden_unit),
                                                            seeds=gradient.SEEDS), raises=AssertionError)),
    "tensor_engine.validate:bounded_radial_share": Plant(
        *(lambda edit=edit: bounded_radial_share(gradient._shipped(gradient._dense_mlp(radial=True), gradient.MLP,
                                                                   edit=edit), seeds=gradient.SEEDS)
          for edit in (gradient._columns_equal, lambda model: None))),
    "tensor_engine.validate:fixed_id_law": (
        Plant(lambda: fixed_id_law(ids._transformer(), {"base": ids.ZIPF, "wide": ids.UNIFORM}),
              lambda: fixed_id_law(ids._transformer(), {"base": ids.ZIPF, "wide": ids.ZIPF})),
        Plant(lambda: fixed_id_law(ids._transformer(), {"base": ids.ZIPF}),
              lambda: fixed_id_law(ids._transformer(), {"base": ids.ZIPF, "wide": ids.ZIPF}), raises=ValueError),
        Plant(lambda: fixed_id_law(ids._transformer()),
              lambda: fixed_id_law(ids._transformer(), {"base": ids.ZIPF, "wide": ids.ZIPF}),
              fired=_unread("the sweep's token laws are not declared")),
        Plant(lambda: fixed_id_law(ids._transformer(), {"base": ids.ZIPF, "wide": DataLaw()}),
              lambda: fixed_id_law(ids._transformer(), {"base": ids.ZIPF, "wide": ids.ZIPF}),
              fired=_unread("no token law declared at wide"))),
    "tensor_engine.validate:row_memory": (
        Plant(lambda: ids._memory(ids.ZIPF, (SweepRun(8, 0.5, 10 ** 6),)),
              lambda: ids._memory(ids.ZIPF, (SweepRun(512, 0.95, 10 ** 6),))),
        Plant(lambda: ids._memory(ids.ZIPF, (SweepRun(512, 0.95, 16),)),
              lambda: ids._memory(ids.ZIPF, (SweepRun(512, 0.95, 10 ** 6),)))),
    "tensor_engine.validate:_row_hits": (
        # one step at 64 tokens misses the rarest row; v's memory at beta2 0.999 holds it
        Plant(*(lambda per_step=per_step: _hits((SweepRun(64, 0.999, 10 ** 9),), per_step)
                for per_step in (True, False))),
        Plant(lambda: _hits((), True), lambda: _hits((SweepRun(4096, 0.999, 10 ** 9),), True),
              fired=_unread("no run declared"))),
    "tensor_engine.validate:row_step_hits": (
        Plant(lambda: ids._memory(ids.ZIPF, (SweepRun(64, 0.999, 10 ** 9),), check=row_step_hits),
              lambda: ids._memory(ids.ZIPF, (SweepRun(4096, 0.999, 10 ** 9),), check=row_step_hits)),),
    "tensor_engine.validate:_verify_use_counts": (
        Plant(lambda: _use_counts(True), _use_counts, fired=bool),
        Plant(lambda: _count(expected={"W": 4}), _count, raises=ValueError),
        Plant(lambda: _count(_single(bias=True), {"W": 3, "b": 1}), lambda: _count(_single(bias=True)),
              raises=UnsupportedMeasurementError),
        Plant(lambda: _count(values=lambda t: {}[t.name]), _count, raises=UnsupportedMeasurementError),
        Plant(lambda: _count(values=lambda t: [USE.long()]), _count, raises=UnsupportedMeasurementError),
        Plant(lambda: _count(values=lambda t: [USE, USE[:2]]), _count, raises=UnsupportedMeasurementError)),
    "tensor_engine.validate:_repeats": Plant(lambda: validate._repeats(USE, [USE[:2], USE.clone()]),
                                             lambda: validate._repeats(USE, [USE[:2], 2 * USE])),
    "tensor_engine.validate:_repeats.<locals>.same": tuple(
        Plant(lambda: validate._repeats((USE, USE), [(USE.clone(), USE.clone())]),
              lambda other=other: validate._repeats((USE, USE), [other]))
        for other in ((USE,), (USE, 2 * USE), (USE, USE.reshape(1, 3, 4)))) + (
        Plant(lambda: validate._repeats(USE, [USE.clone()]), lambda: validate._repeats(USE, [USE.reshape(1, 3, 4)])),),
    "tensor_engine.validate:spread_attention": (
        Plant(*(lambda factor=factor: spread_attention(Replayed(_transformer().derivation, 0.7, factor=factor,
                                                                rising=True)) for factor in (3.0, 1.0))),
        Plant(*(lambda seeds=seeds: spread_attention(Replayed(_transformer().derivation, 0.7), seeds=seeds)
                for seeds in (1, 2)), raises=ValueError)),
    "tensor_engine.validate:use_sum_noncancellation": (
        Plant(lambda: use_sum_noncancellation(_module("alternating")),
              lambda: use_sum_noncancellation(_module("repeated"))),
        Plant(*(lambda seeds=seeds: use_sum_noncancellation(_module("repeated"), seeds=seeds) for seeds in (0, 1)),
              raises=ValueError)),
    # one weak link each: an assumption, an unresolved issue, a claim without Lean credit
    "tensor_engine.verification:verified": (
        Plant(lambda: _verified(stated=(DENSE_GRADIENT_SUPPORT,)), _verified, silent=_proved,
              fired=lambda v: (v.level, v.stated) == (Level.STATED, (DENSE_GRADIENT_SUPPORT.name,))),
        Plant(lambda: _verified(issues=["an unresolved issue"]), _verified, silent=_proved,
              fired=lambda v: (v.level, v.issues) == (Level.STATED, ("an unresolved issue",))),
        Plant(lambda: _verified(claims_read=_credited()[0].claims_read | {_uncredited()}), _verified, silent=_proved,
              fired=lambda v: (v.level, v.uncredited) == (Level.DERIVED, (_uncredited(),)))),
    # its own links: a coefficient the theory leaves open, an assumption a rendered rule adds
    "tensor_engine.verification:statuses": (
        Plant(lambda: _statuses(lr=Undetermined("left open")), _statuses,
              fired=lambda found: _levels(found) == {("W_out", "lr", Level.UNDETERMINED)},
              silent=lambda found: bool(found) and not _levels(found)),
        Plant(lambda: _statuses(assumes=(DENSE_GRADIENT_SUPPORT,)), _statuses,
              fired=lambda found: {level for *_, level in _levels(found)} == {Level.STATED} and all(
                  v.stated == (DENSE_GRADIENT_SUPPORT.name,) for per in found.values() for v in per.values()),
              silent=lambda found: bool(found) and not _levels(found))),
    "tensor_engine.verification:follows": Plant(lambda: _follows(True), lambda: _follows(False)),
    "tensor_engine.verification:_follows_one": (
        Plant(lambda: _follows_one(replace(NOTED, level=Level.PROVED), NOTED), lambda: _follows_one(NOTED, NOTED)),
        Plant(lambda: _follows_one(replace(NOTED, misses=MISSED.misses), NOTED), lambda: _follows_one(MISSED, NOTED)),
        Plant(lambda: _follows_one(replace(NOTED, stated=()), NOTED), lambda: _follows_one(NOTED, NOTED)),
        Plant(lambda: _follows_one(replace(MISSED, misses=("param V: off", *MISSED.misses)), MISSED),
              lambda: _follows_one(replace(MISSED, misses=(*MISSED.misses, "param V: off")), MISSED))),
} | (OWN_ROWS if FORKS else {})

NOT_CHECKS = {
    "tensor_engine.validate:_domain_checks": "formats the refusal already decided by the graph-wide domain",
    "tensor_engine.validate:CheckReading.__deepcopy__": "a read-only reading's copy is itself",
    "tensor_engine.validate:Deviation.bounded": "whether an offset or a cap is set, a label of the deviation",
    "tensor_engine.validate:counted_uses.<locals>.reads_uses": "whether a rank reading has a uses term, a lookup",
    "tensor_engine.verification:credited": "a claim's credit lookup (`claims.credit.BRIDGES`)",
} | ({} if FORKS else dict.fromkeys(OWN_ROWS, "without fork no row is read ahead: nothing is re-raised or unpickled"))
