"""The gradient-rank regime of every executable rank-reading transform, measured through the shipped path: a
`GraphModel` of a hand-built graph, one `EngineOptimizer` step with the engine's own groups (`param_groups`), float64 on
CPU. The quantity is the executed direction's entry RMS on the hidden matrix W_h (both fans grow), RMS(dW) / lr,
whose width exponent is the derivation's stored update size mu: sqrt(r / (fan_in fan_out)) with r = min(R, fans).

* dense: W_h reads tanh(W_in x), x continuous (128 features), R = batch x positions = 64 outer products per step;
* vocab: W_h reads tanh(E[token]) position-wise, V = 64 tokens, R = 4096 >> V: the input set caps the rank at V,
  which the use count alone does not see (it reads full rank at every width here).

Each case is fitted on two sub-ranges a factor 4 to 16 away from its crossover width c (`expected_slopes`): below,
widths c/16..c/4; above, 4c..16c. The expected slopes and c come from `expected_slopes` alone.

The decision on each side is between the two derived regimes, slopes s (expected) and s' (the other side's), gap
D = |s - s'|. Per seed the local slope b is a least-squares fit of log RMS on log width; over S seeds the procedure
accepts s iff the equivalence statistic t = (D/2 - |mean b - s|) / se exceeds T = Student's t quantile at
ALPHA / FAMILY (ALPHA = `nulltest.ALPHA`, Bonferroni over the FAMILY of side decisions), S - 1 dof: the data must
place the slope significantly closer to s than to s'. Its false-alarm rate at the operating point is measured on
null replicas, the per-seed slopes recentred on s and resampled (seed bootstrap, `REPLICAS`), and its miss rate on
replicas recentred on s'. The seed noise is all they hold: a finite-width offset of the slope from s is absorbed by
the margin D/2 and reported below.

Measured at the slow test's seeds (64 below, 16 above; mean local slope, per-seed sd, the statistic t against
T = 2.83 below / 3.18 above; S = 16 / 4 in the fast test: T = 3.18 / 6.90, smallest t 10.8):

    case   transform       below: predicted  measured (sd)       t   above: predicted  measured (sd)      t
    dense  muon, dual             -0.500     -0.492 (7e-2)      27          -1.000     -0.986 (6e-3)    163
    dense  shampoo                -0.500     -0.500 (2e-5)   1e+05          -1.000     -1.000 (7e-11)  1e+10
    dense  soap                   -0.500     -0.500 (3e-7)   8e+06          -1.000     -1.000 (2e-5)   4e+04
    vocab  muon, dual             -0.500     -0.488 (6e-2)      31          -1.000     -0.975 (7e-3)    123
    vocab  shampoo                -0.500     -0.500 (7e-6)   3e+05          -1.000     -1.000 (4e-9)   3e+08
    vocab  soap                   -0.500     -0.500 (5e-7)   4e+06          -1.000     -1.000 (2e-6)   4e+05

False alarms and misses: 0 of REPLICAS on every side, fast and slow (the margin is 10 to 10^10 standard errors). The
lines' meeting point (`measured_crossover`): 64.0 for Shampoo and SOAP in both cases, 61 (dense) and 58 (vocab) for
Muon / Dual, against c = 64. Shampoo and SOAP execute U V^T exactly at the first step (bias-corrected statistics,
eps far below the singular values and far above the roundoff), so ||dW / lr||_F^2 = rank G = min(R, fans): their
slopes are exact. Muon's quintic (and Dual's spectral step, the same executor at fan_out / fan_in = 1) lifts ~0.85 of
the counted directions, a share that drifts slowly with width: above, the slope sits 0.014 (dense) and 0.025 (vocab)
off the derived -1, many standard errors but a tenth of the margin.

Only the first step is checked: R counts one step's outer products. Later steps differ (findings_log): Muon's
momentum lifts a few steps' directions (r ~ k* R, the crossover moves up by that constant), and Shampoo / SOAP between
refreshes apply the first step's preconditioner to new directions outside its range.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import pytest
import torch
from scipy.stats import t as student

from tensor_engine import Graph, Mono, derive_for, parameterize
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
FAST, SLOW = {"below": 16, "above": 4}, {"below": 64, "above": 16}      # seeds per side (the narrow widths are cheap)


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


@lru_cache(maxsize=None)
def expected_slopes(case_name: str, name: str) -> tuple[float, float, float]:
    """(below, above, crossover width) of W_h's mu width slope, from the "auto" derivation on the declared base
    counts: below is the derived exponent, above that of the rank exponent the crossover recorded for W_h's use along
    width gives past it, the crossover its ratio times the base width."""
    case = CASES[case_name]
    graph = case.declared()
    derivation = derive_for(graph, _at_rank(name, "auto"))
    (crossing,) = (c for c in derivation.crossovers[("delta", "W_h")]
                   if c.claim == RANK_READING.name and c.tensor == "W_h"
                   and c.axis == "width")
    assert crossing.holds == "below", "the base width must sit below the crossover, on the derived exponent's side"
    past = Mono.from_dict({"width": crossing.dropped})
    above = _mu_slope(graph, _at_rank(name, past))
    return float(derivation.params["W_h"].mu.get("width")), above, crossing.crossover * BASE_WIDTH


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
    EngineOptimizer(groups).step()
    lr = next(g["lr"] for g in groups if g["name"] == "W_h__0")
    return ((before - weight.detach()) / lr).square().mean().sqrt().item()


def side_widths(crossover: float) -> dict[str, list[int]]:
    """Powers of two a factor 4 to 16 below and above the crossover."""
    c = int(round(crossover))
    return {"below": [c // 16, c // 8, c // 4], "above": [4 * c, 8 * c, 16 * c]}


@lru_cache(maxsize=None)
def _measured(case_name: str, name: str, side: str, seeds: int) -> np.ndarray:
    widths = side_widths(expected_slopes(case_name, name)[2])[side]
    return np.log([[_update_rms(CASES[case_name], name, w, s) for w in widths] for s in range(seeds)])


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
    ``centre`` and resampled. centre = expected: its false-alarm rate (rejecting a true regime); centre = other: its miss
    rate (accepting the wrong one)."""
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


def report(seeds: dict = SLOW) -> list[str]:
    """The measured-vs-predicted table."""
    rows = []
    for case_name in CASES:
        for name in PRESETS:
            below, above, crossover = expected_slopes(case_name, name)
            slopes = seed_slopes(case_name, name, seeds)
            for side, expected, other in (("below", below, above), ("above", above, below)):
                b = slopes[side]
                rows.append(f"{case_name:6} {name:8} {side:6} {expected:+.3f}  {b.mean():+.4f} ({b.std(ddof=1):.1e})  "
                            f"t={float(closer_t(b, expected, other)):9.3g}  fa={replica_rate(b, expected, expected, other):.4f}"
                            f"  miss={replica_rate(b, other, expected, other):.4f}")
            rows.append(f"{case_name:6} {name:8} crossover {crossover:g}, measured "
                        f"{measured_crossover(case_name, name, seeds):.4g}")
    return rows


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


@pytest.mark.parametrize("case_name,name", COMBOS)
def test_one_reading_on_both_sides_is_rejected(case_name, name):
    """Mutants, their slopes derived at a fixed rank: "full" everywhere (no crossover) fails above; "one" everywhere
    fails below."""
    graph = CASES[case_name].declared()
    full, one = (_mu_slope(graph, _at_rank(name, rank)) for rank in ("full", "one"))
    slopes = seed_slopes(case_name, name, FAST)
    assert not accepts(slopes["above"], full, one)
    assert not accepts(slopes["below"], one, full)


@pytest.mark.slow
@pytest.mark.parametrize("case_name,name", COMBOS)
def test_each_side_follows_its_derived_regime_at_more_seeds(case_name, name):
    _check(case_name, name, SLOW)
