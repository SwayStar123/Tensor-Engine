"""Measured gradient-rank regime of Muon / Dual / Shampoo / SOAP through the shipped path (`GraphModel`,
`param_groups`, one `EngineOptimizer` step, float64): the width slope of RMS(dW_h) / lr on both sides of the engine's
rank crossover (`expected_slopes`), for a dense-input case (R = 64 outer products) and a vocab case (V = 64 caps the
rank).

Per side the decision accepts the derived slope s iff the seed-mean local slope is significantly closer to s than to the
other side's s' (equivalence t against the Student quantile at ALPHA / FAMILY). Its false-alarm and miss rates are
measured on seed-bootstrap replicas recentred on s and on s'; the replicas carry seed noise only (a finite-width offset
from s is absorbed by the margin D/2). Mutants of the engine's rank reading (`calculus.read_rank`), re-derived, are
rejected on the side they misread. First step only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import pytest
import torch
from scipy.stats import t as student

from tensor_engine import Graph, Mono, calculus, derive_for, parameterize
from tensor_engine.calculus import MUON, RANK_READING, SHAMPOO, SOAP, Chain
from tensor_engine.dual import DUAL
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.tp.nulltest import ALPHA
from tests.rank_counts import with_base_counts

D = torch.float64
BASE_WIDTH = 16          # below the crossover (R dense, V vocab), so the base reading is unambiguous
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


# ----- the derivation's prediction (the one place that reads the rank regime) -----------------------------------------

def _mu_slope(graph: Graph, optimizer: Chain) -> float:
    return float(derive_for(graph, optimizer).params["W_h"].mu.get("width"))


def _at_rank(name: str, rank) -> Chain:
    """The preset with its rank reading fixed to ``rank`` ("auto": read off the declared base counts)."""
    preset = PRESETS[name]
    return Chain(replace(preset.transform, rank=rank), preset.name)


def regimes(case_name: str, name: str) -> tuple[float, float, float]:
    """(below, above, crossover width) of W_h's mu width slope, from the "auto" derivation on the declared base
    counts: below is the derived exponent, above that of the rank exponent the crossover recorded for W_h's use along
    width gives past it at step one (the measured step), the crossover its ratio times the base width. A reading
    without a width crossover: one regime, (s, s, inf)."""
    graph = CASES[case_name].declared()
    derivation = derive_for(graph, _at_rank(name, "auto"))
    derived = float(derivation.params["W_h"].mu.get("width"))
    crossings = [c for c in derivation.crossovers.get(("delta", "W_h"), ())
                 if c.claim == RANK_READING.name and c.tensor == "W_h" and c.axis == "width" and c.applies(1)]
    if not crossings:
        return derived, derived, math.inf
    (crossing,) = crossings
    assert crossing.holds == "below", "the base width must sit below the crossover, on the derived exponent's side"
    past = Mono.from_dict({"width": crossing.dropped})
    return derived, _mu_slope(graph, _at_rank(name, past)), crossing.crossover * BASE_WIDTH


@lru_cache(maxsize=None)
def expected_slopes(case_name: str, name: str) -> tuple[float, float, float]:
    """The shipped engine's `regimes`."""
    return regimes(case_name, name)


# ----- the measurement ------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _derived(case_name: str, name: str):
    optimizer = PRESETS[name]          # the shipped preset, as a user runs it
    derivation = derive_for(CASES[case_name].graph(), optimizer)
    return derivation, parameterize(derivation, optimizer)


def _update_rms(case: Case, name: str, width: int, seed: int) -> float:
    """RMS(dW_h) / lr after one `EngineOptimizer` step from the engine's init and groups."""
    derivation, rules = _derived(case.name, name)
    torch.manual_seed(seed)
    model = GraphModel(case.graph(), derivation, rules, Shape(case.base, {"width": width / BASE_WIDTH}, {})).double()
    groups = param_groups(model, 1e-3, 1e-12, optimizer=PRESETS[name], base_betas=(0.9, 0.99))
    gen = torch.Generator().manual_seed(1000 + seed)
    (logits,), _ = case.forward(model, gen)
    loss_fn([logits], torch.randint(0, OUT, (case.batch, case.seq), generator=gen)).backward()
    weight = model.params["W_h__0"]
    before = weight.detach().clone()
    (group,) = (g for g in groups if g["name"] == "W_h__0")     # the groups step independently: only W_h's is read
    EngineOptimizer([group]).step()
    lr = group["lr"]
    return ((before - weight.detach()) / lr).square().mean().sqrt().item()


def side_widths(crossover: float) -> dict[str, list[int]]:
    """Powers of two a factor 4 to 16 below and above the crossover."""
    c = int(round(crossover))
    return {"below": [c // 16, c // 8, c // 4], "above": [4 * c, 8 * c, 16 * c]}


@lru_cache(maxsize=None)
def _log_rms(case_name: str, name: str, width: int, seed: int) -> float:
    """Per seed, so the slow tier's seeds reuse the fast tier's (its first ones)."""
    return math.log(_update_rms(CASES[case_name], name, width, seed))


def _measured(case_name: str, name: str, side: str, seeds: int) -> np.ndarray:
    widths = side_widths(expected_slopes(case_name, name)[2])[side]
    return np.array([[_log_rms(case_name, name, w, s) for w in widths] for s in range(seeds)])


def measured(case_name: str, name: str, seeds: dict) -> dict[str, np.ndarray]:
    """Per side, the (seeds, widths) log RMS."""
    return {side: _measured(case_name, name, side, seeds[side]) for side in SIDES}


def seed_slopes(case_name: str, name: str, seeds: dict) -> dict[str, np.ndarray]:
    widths = side_widths(expected_slopes(case_name, name)[2])
    return {side: np.polyfit(np.log(widths[side]), logs.T, 1)[0]
            for side, logs in measured(case_name, name, seeds).items()}


# ----- the decision and its calibration -------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def threshold(seeds: int) -> float:
    return float(student.ppf(1 - ALPHA / FAMILY, seeds - 1))


def closer_t(slopes: np.ndarray, expected: float, other: float) -> np.ndarray:
    """(D/2 - |mean - expected|) / se over the last axis (seeds): how far, in standard errors, the measured slope is on
    expected's side of the midpoint between the two regimes (+-inf without seed noise)."""
    margin = abs(expected - other) / 2 - np.abs(slopes.mean(axis=-1) - expected)
    se = slopes.std(axis=-1, ddof=1) / math.sqrt(slopes.shape[-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(se > 0, margin / se, np.copysign(np.inf, margin))


def accepts(slopes: np.ndarray, expected: float, other: float) -> np.ndarray:
    return closer_t(slopes, expected, other) > threshold(slopes.shape[-1])


def replica_rate(slopes: np.ndarray, centre: float, expected: float, other: float, seed: int = 0) -> float:
    """The rate at which the decision for ``expected`` errs on null replicas: the per-seed slopes recentred on
    ``centre`` and resampled. centre = expected: its false-alarm rate (rejecting a true regime); centre = other: its
    miss rate (accepting the wrong one)."""
    rng = np.random.default_rng(seed)
    replicas = rng.choice(slopes - slopes.mean() + centre, size=(REPLICAS, len(slopes)))
    verdicts = accepts(replicas, expected, other)
    return float((~verdicts).mean() if centre == expected else verdicts.mean())


def measured_crossover(case_name: str, name: str, seeds: dict) -> float:
    """Where the two sides' seed-mean fitted lines meet."""
    widths = side_widths(expected_slopes(case_name, name)[2])
    lines = {side: np.polyfit(np.log(widths[side]), logs.mean(axis=0), 1)
             for side, logs in measured(case_name, name, seeds).items()}
    (b_lo, a_lo), (b_hi, a_hi) = lines["below"], lines["above"]
    return math.exp((a_hi - a_lo) / (b_lo - b_hi))


# ----- tests ----------------------------------------------------------------------------------------------------------

COMBOS = [(c, n) for c in CASES for n in PRESETS]


def _check(case_name: str, name: str, seeds: dict) -> None:
    below, above, crossover = expected_slopes(case_name, name)
    assert below != above, "the measured quantity must depend on the rank regime"
    slopes = seed_slopes(case_name, name, seeds)
    for side, expected, other in (("below", below, above), ("above", above, below)):
        assert accepts(slopes[side], expected, other), (side, slopes[side], expected, other)
        assert replica_rate(slopes[side], expected, expected, other) <= ALPHA / FAMILY, side      # false alarm
        assert replica_rate(slopes[side], other, expected, other) <= ALPHA / FAMILY, side         # miss
    widths = side_widths(crossover)
    assert widths["below"][-1] < measured_crossover(case_name, name, seeds) < widths["above"][0]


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
