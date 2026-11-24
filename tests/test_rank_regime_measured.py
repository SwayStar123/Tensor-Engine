"""Measured gradient-rank regime of Muon / Dual / Shampoo / SOAP through the shipped path (`GraphModel`,
`param_groups`, `EngineOptimizer` steps, float64): the width slope of RMS(dW_h) / lr on both sides of the engine's
rank crossover (`expected_slopes`) and where the two sides' lines meet, for a dense-input case (R = 64 outer products)
and a vocab case (V = 64 caps the rank), at step one; past it, the lag lift moving a crossover (to R lifted by
the partial L_t at the measured step), the executed lift's magnitude against L_t, and the input-set cap with fixed or
drifting inputs.

Per side the decision accepts the derived slope s iff the seed-mean local slope is significantly closer to s than to the
other side's s' (equivalence t against the Student quantile at ALPHA / FAMILY). Its false-alarm and miss rates are
measured on seed-bootstrap replicas recentred on s and on s'; the replicas carry seed noise only (a finite-width offset
from s is absorbed by the margin D/2). Mutants of the engine's rank reading (`calculus.read_rank`), re-derived, are
rejected on the side they misread. The location decision is the same test on the lines' meeting point.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import islice

import numpy as np
import pytest
import torch
from scipy.stats import t as student

from tensor_engine import Graph, Mono, calculus, derive_for, parameterize
from tensor_engine.calculus import MUON, RANK_READING, SHAMPOO, SOAP, Chain, lag_bounds
from tensor_engine.dual import DUAL
from tensor_engine.param_geometry import param_geometry
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.tp.nulltest import ALPHA
from tests.rank_counts import with_base_counts
from tests.test_lag_count import horizon

D = torch.float64
BASE_WIDTH = 16          # below the crossover (R dense, V vocab): the trace widths straddle it, the reading does not
OUT = 8
PRESETS = {"muon": MUON, "dual": DUAL, "shampoo": SHAMPOO, "soap": SOAP}
SIDES = ("below", "above")
REPLICAS = 4000
FAST, SLOW = {"below": 16, "above": 8}, {"below": 64, "above": 16}      # seeds per side (the narrow widths are cheap)


@dataclass(frozen=True)
class Case:
    name: str
    inputs: str                   # "dense" or "vocab"
    base: dict
    batch: int
    seq: int

    def graph(self) -> Graph:
        g = Graph()
        n = g.dim("hidden", width=1)
        if self.inputs == "dense":
            x = g.input("x", g.dim("in"), encoding="dense")
        else:
            x = g.input("tok", g.dim("vocab"))
        h = g.act(g.linear(x, n, "W_in"), "tanh", name="h0")
        h = g.act(g.linear(h, n, "W_h"), "tanh", name="h1")
        g.loss(g.linear(h, g.dim("out"), "W_out"))
        return g

    def declared(self) -> Graph:
        """The graph with its base counts: the dims' base sizes and R = batch x positions uses per step."""
        return with_base_counts(self.graph(), self.base, self.batch * self.seq)

    def forward(self, model: GraphModel, gen: torch.Generator):
        if self.inputs == "dense":
            x = torch.randn(self.batch, self.seq, self.base["in"], generator=gen, dtype=D)
            return model(None, inputs={"x": x})
        return model(torch.randint(0, self.base["vocab"], (self.batch, self.seq), generator=gen))


CASES = {
    "dense": Case("dense", "dense", {"in": 128, "hidden": BASE_WIDTH, "out": OUT}, batch=8, seq=8),
    "vocab": Case("vocab", "vocab", {"vocab": 64, "hidden": BASE_WIDTH, "out": OUT}, batch=64, seq=64),
}
FAMILY = len(CASES) * len(PRESETS) * len(SIDES)
# The lag lift's magnitude case (`test_the_executed_frobenius_lift_is_the_partial_lag_count`).
LIFT = Case("lift", "dense", {"in": 512, "hidden": BASE_WIDTH, "out": OUT}, batch=4, seq=8)
BUILDS = {**CASES, LIFT.name: LIFT}


# ----- the derivation's prediction (the one place that reads the rank regime) -----------------------------------------

def _mu_slope(graph: Graph, optimizer: Chain) -> float:
    return float(derive_for(graph, optimizer).params["W_h"].mu.get("width"))


def _at_rank(name: str, rank) -> Chain:
    """The preset with its rank reading fixed to ``rank`` ("auto": read off the declared base counts)."""
    preset = PRESETS[name]
    return Chain(replace(preset.transform, rank=rank), preset.name)


def regimes(case_name: str, name: str) -> tuple[float, float, float]:
    """(below, above, crossover width) of W_h's mu width slope, from the "auto" derivation on the declared base
    counts: above is the derived exponent (the limit's), below that of the rank exponent the crossover recorded for
    W_h's use along width gives before it at step one (the measured step), the crossover its ratio times the base
    width. A reading without a width crossover: one regime, (s, s, inf)."""
    graph = CASES[case_name].declared()
    derivation = derive_for(graph, _at_rank(name, "auto"))
    derived = float(derivation.params["W_h"].mu.get("width"))
    crossings = [c for c in derivation.crossovers.get(("delta", "W_h"), ())
                 if c.claim == RANK_READING.name and c.tensor == "W_h" and c.axis == "width" and c.applies(1)]
    if not crossings:
        return derived, derived, math.inf
    (crossing,) = crossings
    assert crossing.holds == "above", "the limit's exponent must hold past the crossover, the base below it"
    before = Mono.from_dict({"width": crossing.dropped})      # without the base counts, whose reading refuses a rank one
    return _mu_slope(CASES[case_name].graph(), _at_rank(name, before)), derived, crossing.crossover * BASE_WIDTH


@lru_cache(maxsize=None)
def expected_slopes(case_name: str, name: str) -> tuple[float, float, float]:
    """The shipped engine's `regimes`."""
    return regimes(case_name, name)


# ----- the measurement ------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _derived(case_name: str, name: str):
    optimizer = PRESETS[name]          # the shipped preset, as a user runs it
    derivation = derive_for(BUILDS[case_name].graph(), optimizer)
    return derivation, parameterize(derivation, optimizer)


def updates(case_name: str, name: str, trained: tuple[str, ...], measured: str, width: int, seed: int, steps: int,
            base_lr: float = 1e-3):
    """d(measured) / lr at each of ``steps`` `EngineOptimizer` steps from the engine's init and groups, a fresh batch
    per step; only the ``trained`` parameters receive gradients and step."""
    case = BUILDS[case_name]
    derivation, rules = _derived(case_name, name)
    torch.manual_seed(seed)
    model = GraphModel(case.graph(), derivation, rules, Shape(case.base, {"width": width / BASE_WIDTH}, {})).double()
    groups = param_groups(model, base_lr, 1e-12, optimizer=PRESETS[name], base_betas=(0.9, 0.99))
    stepped = [g for g in groups if g["name"].rsplit("__", 1)[0] in trained]
    optimizer = EngineOptimizer(stepped)
    params = [p for g in stepped for p in g["params"]]
    (group,) = (g for g in groups if g["name"] == f"{measured}__0")
    weight = model.params[f"{measured}__0"]
    gen = torch.Generator().manual_seed(1000 + seed)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        (logits,), _ = case.forward(model, gen)
        loss_fn([logits], torch.randint(0, OUT, (case.batch, case.seq), generator=gen)).backward(inputs=params)
        before = weight.detach().clone()
        optimizer.step()
        yield (before - weight.detach()) / group["lr"]


_LOG_RMS_PREFIXES = {}


@pytest.fixture(scope="module", autouse=True)
def _clear_log_rms_prefixes():
    yield
    _LOG_RMS_PREFIXES.clear()


def _log_rms(case_name: str, name: str, param: str, width: int, seed: int, steps: int) -> tuple[float, ...]:
    """log RMS(d param) / lr at steps 1..steps, with only ``param`` trained at the default learning rate."""
    key = case_name, name, param, width, seed
    prefix = _LOG_RMS_PREFIXES.get(key, ())
    if len(prefix) < steps:
        run = updates(case_name, name, (param,), param, width, seed, steps)
        prefix += tuple(math.log(u.square().mean().sqrt().item()) for u in islice(run, len(prefix), None))
        _LOG_RMS_PREFIXES[key] = prefix
    return prefix[:steps]


def side_widths(low: float, high: float | None = None) -> dict[str, list[int]]:
    """Powers of two a factor 4 to 16 below the crossover ``low`` and above ``high`` (default ``low``)."""
    lo, hi = int(round(low)), int(round(low if high is None else high))
    return {"below": [lo // 16, lo // 8, lo // 4], "above": [4 * hi, 8 * hi, 16 * hi]}


def logs_at(case_name: str, name: str, param: str, widths: dict, seeds: dict, steps: int = 1,
            at: int = 1) -> dict[str, np.ndarray]:
    """Per side, the (seeds, widths) log RMS at step ``at`` of a ``steps``-step run."""
    return {side: np.array([[_log_rms(case_name, name, param, w, s, steps)[at - 1] for w in widths[side]]
                            for s in range(seeds[side])]) for side in SIDES}


def measured(case_name: str, name: str, seeds: dict) -> dict[str, np.ndarray]:
    """Per side, W_h's (seeds, widths) log RMS at step one."""
    return logs_at(case_name, name, "W_h", side_widths(expected_slopes(case_name, name)[2]), seeds, 1)


def seed_slopes(case_name: str, name: str, seeds: dict) -> dict[str, np.ndarray]:
    widths = side_widths(expected_slopes(case_name, name)[2])
    return {side: np.polyfit(np.log(widths[side]), logs.T, 1)[0]
            for side, logs in measured(case_name, name, seeds).items()}


# ----- the decisions and their calibration ----------------------------------------------------------------------------

@lru_cache(maxsize=None)
def threshold(seeds: int, family: int = FAMILY) -> float:
    return float(student.ppf(1 - ALPHA / family, seeds - 1))


def closer_t(values: np.ndarray, expected: float, other: float) -> np.ndarray:
    """(D/2 - |mean - expected|) / se over the last axis (seeds): how far, in standard errors, the measured mean is on
    expected's side of the midpoint between the two hypotheses (+-inf without seed noise)."""
    margin = abs(expected - other) / 2 - np.abs(values.mean(axis=-1) - expected)
    se = values.std(axis=-1, ddof=1) / math.sqrt(values.shape[-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(se > 0, margin / se, np.copysign(np.inf, margin))


def accepts(values: np.ndarray, expected: float, other: float, family: int = FAMILY) -> np.ndarray:
    return closer_t(values, expected, other) > threshold(values.shape[-1], family)


def replica_rate(values: np.ndarray, centre: float, expected: float, other: float, family: int = FAMILY,
                 seed: int = 0) -> float:
    """The rate at which the decision for ``expected`` errs on null replicas: the per-seed values recentred on
    ``centre`` and resampled. centre = expected: its false-alarm rate (rejecting a true hypothesis); centre = other:
    its miss rate (accepting the wrong one)."""
    rng = np.random.default_rng(seed)
    replicas = rng.choice(values - values.mean() + centre, size=(REPLICAS, len(values)))
    verdicts = accepts(replicas, expected, other, family)
    return float((~verdicts).mean() if centre == expected else verdicts.mean())


# The crossover's location: per seed, each side's line of log RMS on log width; the lines' seed means meet at log
# width m. A hypothesised crossover C against an alternative C' is accepted iff m is significantly closer to log C
# than to log C': (|log C - log C'| / 2 - |m - log C|) / se above the Student quantile at ALPHA / family, se the delta
# method's (each side's seed spread of its line at m, over the slope gap). Calibrated like the slopes, on seed
# bootstrap replicas whose lines are moved to meet at the hypothesis (the above side shifted).

def side_lines(logs: dict[str, np.ndarray], widths: dict[str, list[int]]) -> dict[str, np.ndarray]:
    """Per side, the (2, seeds) per-seed (slope, intercept) of log RMS on log width."""
    return {side: np.polyfit(np.log(widths[side]), logs[side].T, 1) for side in SIDES}


def log_meeting(below: np.ndarray, above: np.ndarray) -> np.ndarray:
    """m over the last axis (seeds) of (..., 2, seeds) lines."""
    (b_lo, a_lo), (b_hi, a_hi) = np.moveaxis(below.mean(-1), -1, 0), np.moveaxis(above.mean(-1), -1, 0)
    return (a_hi - a_lo) / (b_lo - b_hi)


def location_t(below: np.ndarray, above: np.ndarray, expected: float, other: float) -> np.ndarray:
    m = log_meeting(below, above)
    gap = np.abs(below[..., 0, :].mean(-1) - above[..., 0, :].mean(-1))
    var = sum(np.var(lines[..., 1, :] + m[..., None] * lines[..., 0, :], axis=-1, ddof=1) / lines.shape[-1]
              for lines in (below, above))
    margin = abs(expected - other) / 2 - np.abs(m - expected)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(var > 0, margin * gap / np.sqrt(var), np.copysign(np.inf, margin))


def location_accepts(lines: dict, crossover: float, other: float, family: int) -> np.ndarray:
    """The decision for ``crossover`` against ``other`` (widths)."""
    seeds = min(lines[side].shape[-1] for side in SIDES)
    return location_t(lines["below"], lines["above"], math.log(crossover), math.log(other)) > threshold(seeds, family)


def location_replica_rate(lines: dict, truth: float, crossover: float, other: float, family: int,
                          seed: int = 0) -> float:
    """The rate at which the decision for ``crossover`` errs on replicas whose lines meet at ``truth``: its false-alarm
    rate at truth = crossover, its miss rate at truth = other."""
    rng = np.random.default_rng(seed)
    below, above = lines["below"], lines["above"].copy()
    gap = below[0].mean() - above[0].mean()
    above[1] += (math.log(truth) - log_meeting(below, above)) * gap
    replicas = {side: np.moveaxis(lines[:, rng.integers(0, lines.shape[-1], (REPLICAS, lines.shape[-1]))], 0, 1)
                for side, lines in (("below", below), ("above", above))}
    verdicts = location_accepts(replicas, crossover, other, family)
    return float((~verdicts).mean() if truth == crossover else verdicts.mean())


def location_checked(lines: dict, crossover: float, other: float, family: int) -> None:
    """``crossover`` accepted against ``other``, ``other`` rejected against it, both rates within ALPHA / family."""
    assert location_accepts(lines, crossover, other, family), (math.exp(log_meeting(lines["below"], lines["above"])),
                                                               crossover, other)
    assert not location_accepts(lines, other, crossover, family)
    assert location_replica_rate(lines, crossover, crossover, other, family) <= ALPHA / family      # false alarm
    assert location_replica_rate(lines, other, crossover, other, family) <= ALPHA / family          # miss


# ----- tests ----------------------------------------------------------------------------------------------------------

COMBOS = [(c, n) for c in CASES for n in PRESETS]
# The misplacement factor the location decision resolves: Shampoo and SOAP execute U V^T (share 1 on both sides, the
# lines meet at the crossover); Muon / Dual's lines meet at the crossover times the quintic's share ratio, which the
# engine does not derive (0.85-0.9 measured: a readout spike, findings 2026-11-04), so only a 4x misplacement is checked.
RESOLUTION = {"muon": 4, "dual": 4, "shampoo": 2, "soap": 2}
LOCATIONS = 2 * len(COMBOS) + 2         # the location decisions: two per combo, two of the lift


def _check(case_name: str, name: str, seeds: dict) -> None:
    below, above, crossover = expected_slopes(case_name, name)
    assert below != above, "the measured quantity must depend on the rank regime"
    slopes = seed_slopes(case_name, name, seeds)
    for side, expected, other in (("below", below, above), ("above", above, below)):
        assert accepts(slopes[side], expected, other), (side, slopes[side], expected, other)
        assert replica_rate(slopes[side], expected, expected, other) <= ALPHA / FAMILY, side      # false alarm
        assert replica_rate(slopes[side], other, expected, other) <= ALPHA / FAMILY, side         # miss
    lines = side_lines(measured(case_name, name, seeds), side_widths(crossover))
    for misplaced in (crossover * RESOLUTION[name], crossover / RESOLUTION[name]):      # the mutant crossovers fail
        location_checked(lines, crossover, misplaced, LOCATIONS)


@pytest.mark.parametrize("case_name,name", COMBOS)
def test_each_side_follows_its_derived_regime(case_name, name):
    _check(case_name, name, FAST)


_READ_RANK = calculus.read_rank
MUTANTS = {         # the engine's one rank reading, misread
    "one": lambda geometry, lifted_by: replace(_READ_RANK(geometry, lifted_by), rank="one", crossings=(), derived=()),
    "full": lambda geometry, lifted_by: replace(_READ_RANK(geometry, lifted_by), rank="full", crossings=(), derived=()),
    "uncapped": lambda geometry, lifted_by: _READ_RANK(replace(geometry, input_sets=None), lifted_by),  # no input cap
}
MUTANT_COMBOS = [(c, n, m) for c, n in COMBOS for m in MUTANTS if m != "uncapped" or CASES[c].inputs == "vocab"]


def _regime_at(slopes: tuple[float, float, float], widths: list[int]) -> float:
    below, above, crossover = slopes
    assert max(widths) < crossover or min(widths) > crossover, "a fit range straddles the mutant's crossover"
    return below if max(widths) < crossover else above


@pytest.mark.parametrize("case_name,name,mutant", MUTANT_COMBOS)
def test_a_misread_rank_is_rejected_where_it_misreads(monkeypatch, case_name, name, mutant):
    """`calculus.read_rank` mutated ("one" or "full" everywhere, or the vocab's distinct-input cap dropped), the
    slopes re-derived through the engine: the measured decision rejects the mutant's slope on each side it misreads
    and accepts it where it reads right."""
    truth = expected_slopes(case_name, name)
    slopes = seed_slopes(case_name, name, FAST)         # measured on the shipped engine
    monkeypatch.setattr(calculus, "read_rank", MUTANTS[mutant])
    predicted = regimes(case_name, name)
    widths = side_widths(truth[2])
    misread = []
    for side, right, wrong in (("below", *truth[:2]), ("above", *truth[1::-1])):
        slope = _regime_at(predicted, widths[side])
        assert slope in (right, wrong), (side, slope, right, wrong)
        assert accepts(slopes[side], slope, wrong if slope == right else right) == (slope == right), (side, slope)
        if slope != right:
            misread.append(side)
    assert misread, "the mutant must misread a side"


@pytest.mark.slow
@pytest.mark.parametrize("case_name,name", COMBOS)
def test_each_side_follows_its_derived_regime_at_more_seeds(case_name, name):
    _check(case_name, name, SLOW)


# ----- past step one: the lag lift moves a crossover ------------------------------------------------------------------

LIFTED = ("dense", "muon")
LIFT_SEEDS = {"below": 64, "above": 8}      # the narrow widths' lines are the noisy ones, and cheap
LIFT_REACH = 2      # the widest step-t / step-one location ratio whose widths the check executes (W_h's ~3.6x at step
                    # 3 would execute 3712-wide square updates)


@lru_cache(maxsize=None)
def _auto(case_name: str, name: str):
    return derive_for(BUILDS[case_name].declared(), _at_rank(name, "auto"))


def rank_crossovers(case_name: str, name: str, param: str, step: int) -> set[float]:
    """The widths of ``param``'s rank-reading crossovers along width that bound optimizer step ``step``."""
    return {c.crossover * BASE_WIDTH for c in _auto(case_name, name).crossovers.get(("delta", param), ())
            if c.claim == RANK_READING.name and c.tensor == param and c.axis == "width" and c.applies(step)}


def _reading(case_name: str, name: str, param: str):
    graph = BUILDS[case_name].declared()
    return _at_rank(name, "auto").rank_reading(graph.params[param], param_geometry(graph)[param])


def partial_lift(case_name: str, name: str, param: str, step: int) -> float:
    """L_t = sum_k a_k(t)^2 / a_0(1)^2 at t = ``step`` (`LAG_LIFT`), from the `lag_response` of the transform the
    engine's reading is lifted by, at the reading's base R; it lies in the engine's lift interval (`lag_bounds`)."""
    reading = _reading(case_name, name, param)
    response, uses = reading.lifted_by.lag_response, reading.terms[0].base
    lift = float(np.sum(response(step, uses) ** 2) / response(1, uses)[0] ** 2)
    low, high = lag_bounds(reading.lifted_by, uses)
    assert low <= lift <= high, (lift, low, high)
    return lift


def lifted_location(case_name: str, name: str, param: str, lift: float) -> float:
    """The width where ``param``'s derived exponent starts holding with R lifted to ``lift`` R (R constant along width,
    the limit's term): where the last term of larger width exponent passes the smallest fixed one (lifted R, or a
    fixed fan below it), from the reading's base counts."""
    reading = _reading(case_name, name, param)
    uses, derived = reading.terms[0], dict(reading.derived)["width"]
    assert uses.size.get("width") == 0 == derived, "the partial lift is read at the base R, the limit's fixed term"
    fixed = min(term.base * (lift if term is uses else 1.0) for term in reading.terms if term.size.get("width") == 0)
    return BASE_WIDTH * max((fixed / term.base) ** (1 / float(term.size.get("width")))
                            for term in reading.terms if term.size.get("width") > 0 and term.base < fixed)


def lift_steps(slow: bool) -> int:
    """3 (fast), or past the momentum's horizon at the per-step uses (slow)."""
    case, transform = CASES[LIFTED[0]], PRESETS[LIFTED[1]].transform
    return horizon(transform, case.batch * case.seq) if slow else 3


def _check_lift(steps: int, seeds: dict) -> None:
    """Each parameter whose step-``steps`` location (R lifted by the partial L_t, `partial_lift`) differs from its
    step-one crossover within `LIFT_REACH`, trained alone through ``steps`` steps: at step 1 the lines meet at the
    step-one crossover, at step ``steps`` at the lifted location, each against the other (the mutant L = 1 at step
    ``steps`` fails). Here the lifted R passes W_in's fan-in, which caps the location: this checks L_t R >= fan_in, not
    L_t's magnitude (`test_the_executed_frobenius_lift_is_the_partial_lag_count` does)."""
    case_name, name = LIFTED
    moved = {}
    for param in CASES[case_name].graph().params:
        for one in rank_crossovers(case_name, name, param, 1):
            past = lifted_location(case_name, name, param, partial_lift(case_name, name, param, steps))
            if one < past <= LIFT_REACH * one:
                moved[param] = one, past
    assert moved, "the lag lift must move a crossover"
    for param, (one, past) in moved.items():
        assert max(rank_crossovers(case_name, name, param, steps)) >= past      # the reported bound: at or after it
        widths = side_widths(one, past)
        for at, crossover, other in ((1, one, past), (steps, past, one)):
            lines = side_lines(logs_at(case_name, name, param, widths, seeds, steps, at), widths)
            location_checked(lines, crossover, other, LOCATIONS)


@pytest.mark.slow
def test_past_the_horizon_the_lines_meet_at_the_lifted_crossover():
    _check_lift(lift_steps(slow=True), LIFT_SEEDS)


def test_past_step_one_the_lines_meet_at_the_lifted_crossover():
    _check_lift(lift_steps(slow=False), LIFT_SEEDS)


# The lift's magnitude: few uses (R = 32) and wide dense inputs (512), so at width 4 L_3 R neither fan caps R lifted
# by L_3 ~ 3.3, and the executed Frobenius ratio of W_in's update over its step one measures L_t directly.
FROBENIUS_STEP = 3
FROBENIUS_SEEDS = 8
FROBENIUS_FAMILY = 6        # L_t against each of three mutants and each mutant against it
LIFT_MUTANTS = {"none": lambda lift: 1.0, "tripled": lambda lift: 3 * lift, "huge": lambda lift: 1e6}


def _check_frobenius(multiples: tuple[int, ...], seeds: int) -> None:
    """The ratio at ``multiples`` of the lifted location (4 and up: neither fan caps the lifted R there)."""
    case_name, name, param = LIFT.name, "muon", "W_in"
    lift = partial_lift(case_name, name, param, FROBENIUS_STEP)
    reading = _reading(case_name, name, param)
    low, high = lag_bounds(reading.lifted_by, reading.terms[0].base)
    for width in (multiple * round(lifted_location(case_name, name, param, lift)) for multiple in multiples):
        ratios = np.array([2 * (logs[-1] - logs[0]) for logs in
                           (_log_rms(case_name, name, param, width, s, FROBENIUS_STEP) for s in range(seeds))])
        assert np.all((math.log(low) <= ratios) & (ratios <= math.log(high))), (width, np.exp(ratios), low, high)
        for mutant in LIFT_MUTANTS.values():
            expected, other = math.log(lift), math.log(mutant(lift))
            assert accepts(ratios, expected, other, FROBENIUS_FAMILY), (width, np.exp(ratios), lift, mutant(lift))
            assert not accepts(ratios, other, expected, FROBENIUS_FAMILY)
            assert replica_rate(ratios, expected, expected, other, FROBENIUS_FAMILY) <= ALPHA / FROBENIUS_FAMILY
            assert replica_rate(ratios, other, expected, other, FROBENIUS_FAMILY) <= ALPHA / FROBENIUS_FAMILY


def test_the_executed_frobenius_lift_is_the_partial_lag_count():
    """||O_t||_F^2 / ||O_1||_F^2 of the executed Muon update O_t of W_in (trained alone) at t = `FROBENIUS_STEP`, real
    gradients: each seed's ratio lies in the engine's lift interval (`lag_bounds`), and the seed mean of its log is
    significantly closer to log L_t (`partial_lift`) than to each mutant's (L = 1, 3 L_t, 1e6), each mutant rejected,
    the decisions' false-alarm and miss rates within ALPHA / family on seed replicas. Real lags are not the fresh
    equal-amplitude ones L_t is derived on (their ratio drifts with width, 0.97-1.15 L_t from 4x to 16x the location),
    so this checks L_t to within the mutants' factor 3, not exactly."""
    _check_frobenius((4,), FROBENIUS_SEEDS)


@pytest.mark.slow
def test_the_executed_frobenius_lift_is_the_partial_lag_count_at_wider_widths():
    _check_frobenius((8, 16), 2 * FROBENIUS_SEEDS)


# ----- past step one: the input-set cap -------------------------------------------------------------------------------

FROZEN, TRAINED = ("W_h",), ("W_in", "W_h")     # W_h's inputs tanh(W_in E[tok]): fixed per token, or drifting


def input_cap() -> int:
    """The vocab case's distinct-input cap on W_h's rank, read off its derived crossover's counts."""
    (cap,) = {count.base for c in _auto("vocab", "muon").crossovers[("delta", "W_h")] if c.tensor == "W_h"
              for count in c.base if count.input == "input_set"}
    return cap


def _tail_ratios(trained: tuple[str, ...], seed: int, steps: int) -> list[float]:
    """sigma_(V+1) / sigma_1 of Muon's W_h update at steps 1..steps, V the input cap (width 2V)."""
    cap = input_cap()
    singular = [torch.linalg.svdvals(u) for u in updates("vocab", "muon", trained, "W_h", 2 * cap, seed, steps)]
    return [(s[cap] / s[0]).item() for s in singular]


def test_a_fixed_input_set_caps_the_rank_past_step_one():
    """The input-set cap holds past step one on fixed inputs, and drifting ones make it undetermined there
    (`calculus.INPUT_SET_DRIFT`, `input_set.drifting`): with W_in frozen W_h's inputs
    take V values, so its update keeps rank V at every step (sigma_(V+1) / sigma_1 at roundoff, the null: step one,
    where both arms read the same inputs); with W_in trained they drift across the momentum window and the
    detector fires."""
    steps, seeds = 3, 4
    ratios = {arm: [_tail_ratios(arm, s, steps) for s in range(seeds)] for arm in (FROZEN, TRAINED)}
    tolerance = 10 * max(run[0] for runs in ratios.values() for run in runs)
    assert all(r <= tolerance for run in ratios[FROZEN] for r in run), (ratios[FROZEN], tolerance)
    assert all(run[-1] > 100 * tolerance for run in ratios[TRAINED]), (ratios[TRAINED], tolerance)


CAP_FAMILY = 2


def cap_lifts(base_lr: float, seeds: int, steps: int, width: int) -> np.ndarray:
    """Per seed, log ||O_t||_F^2 (W_in trained) / ||O_t||_F^2 (frozen) of Muon's W_h update O_t at t = steps."""
    def frobenius(trained, seed):
        (last,) = deque(updates("vocab", "muon", trained, "W_h", width, seed, steps, base_lr), maxlen=1)
        return last.square().sum().item()
    return np.array([math.log(frobenius(TRAINED, s) / frobenius(FROZEN, s)) for s in range(seeds)])


@pytest.mark.slow
def test_a_drifting_input_set_lifts_the_cap_with_the_learning_rate():
    """Past the momentum's horizon (its uses' `horizon`), at width 4V: the Frobenius lift of W_h's Muon update by
    W_in's drift is significantly closer to none than to 2x (the location decisions' resolution) at the base lr 1e-3,
    and significantly past their midpoint at base lr 0.1 (one-sided: it may exceed 2x). The unlifted cap is exact for
    fixed inputs only; a drift lifts it, more with lr. Each arm's decision is calibrated at its own seed noise."""
    case = CASES["vocab"]
    steps, width = horizon(PRESETS["muon"].transform, case.batch * case.seq), 4 * input_cap()
    none, doubled = 0.0, math.log(2)
    for base_lr, lifted in ((1e-3, False), (1e-1, True)):
        lifts = cap_lifts(base_lr, 8, steps, width)
        t = closer_t(lifts, none, doubled)
        assert (t < -threshold(len(lifts), CAP_FAMILY)) if lifted else accepts(lifts, none, doubled, CAP_FAMILY), \
            (base_lr, np.exp(lifts))
        assert replica_rate(lifts, none, none, doubled, CAP_FAMILY) <= ALPHA / CAP_FAMILY        # false alarm
        assert replica_rate(lifts, doubled, none, doubled, CAP_FAMILY) <= ALPHA / CAP_FAMILY     # miss
