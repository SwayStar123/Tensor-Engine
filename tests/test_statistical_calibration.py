"""Each statistical premise check calibrated on the shipped path of a default model stating it, at its real level and
default seeds: over independent trials (disjoint seed ranges) its false rate is within a binomial bound of its level
and each trial reads exactly its sites, powered; its planted violation fires at least at `POWER`. Every bound is a
binomial quantile at confidence 1 - ERROR_RATE / (the tests here), this file's own family. Each premise is read where
it is stated: at init, or over the first steps (`common_copy_part`). A check with several statistics calibrates each:
the dense inputs' law (`premise_checks.LAW_TESTS`) each statistic's null on its own and its alternative on the shipped
path. Each seed-statistic test's size is simulated at its check's default seeds: `mean_test` under skewed zero-mean
laws within its bounds, the sign-flip test under the symmetric laws its premise states, the row-scale test
on chi^2 rows."""
import math
import zlib
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine import ADAM, ADAM_MINI, premise_checks
from tensor_engine.assumptions import DataLaw
from tensor_engine.graph import Graph
from tensor_engine.model_zoo import models as M
from tensor_engine.premise_checks import (ALTERNATIVE, COSINE, EXCESS_OVER_ONE, LAW_TESTS, POWER,
                                          block_second_moment, coherence_bounds, dense_gradient_support,
                                          excess_bounds, gaussian_inputs, law_test, mean_test, scatter_bounds,
                                          sign_flip_test, spread_attention, uncorrelated_coordinates,
                                          uncorrelated_copy_gradients, uncorrelated_writes, uniform_ids,
                                          use_sum_noncancellation)
from tensor_engine.primitives import of
from tensor_engine.validate import BATCH, ERROR_RATE, SEQ, CheckReading, Outcome, ShippedModel
from tests import test_assumption_checks as planted
from tests import test_init_uncorrelated_check as uncorrelated
from tests import test_uncorrelated_terms_check as terms
from tests import test_use_sum_noncancellation as use_sum
from tests.derivation_grid import BASE, STACK
from tests.premise_fixtures import MLP, Drawn, dense_mlp, shipped, trial_refuted

NULL_TRIALS, POWER_TRIALS = 60, 20
GATED = {"vocab": 8, "d": 16, "d_ff": 32}
GAINS = {"in": 16, "hidden": 128, "out": 8}


def _scaled_init(monkeypatch, model, name: str, factor: float):
    """Parameter ``name`` drawn ``factor`` times its rule's init (the derivation still predicts the rule's)."""
    linear = type(of(next(op for op in model.derivation.graph.ops if op.param is not None and op.param.name == name)))
    init = linear.init
    monkeypatch.setattr(linear, "init", lambda self, op, shape, scale, ctx:
                        init(self, op, shape, scale, ctx) * (factor if op.param.name == name else 1.0))
    return model


def _skewed_ids() -> DataLaw:
    """`premise_checks.collision_test`'s alternative: half the ids weighted 1 + a, half 1 - a, a^2 = ALTERNATIVE - 1."""
    a = math.sqrt(ALTERNATIVE - 1)
    law = np.where(np.arange(BASE["vocab"]) < BASE["vocab"] // 2, 1 + a, 1 - a)
    return DataLaw(tokens=tuple(map(float, law / law.sum())))


def _transformer(data=None) -> ShippedModel:
    return shipped(M.transformer(), BASE, {}, data=data, inputs_are_data=True)


def _alternative(statistic: str) -> Callable:
    """Drawn inputs replaced by `LAW_TESTS`' alternative for ``statistic`` at their shape, seeded by each seed's own."""
    def law(name, x):
        rng = np.random.default_rng(zlib.crc32(x.numpy().tobytes()))
        drawn = LAW_TESTS[statistic].alternative(rng, (1, 1, *x.shape)).reshape(x.shape)
        return torch.from_numpy(drawn).to(x.dtype)
    return law


def _drawn(law) -> ShippedModel:
    """The dense MLP on declared data of ``law`` (`Drawn`): the drawn inputs, or a statistic's alternative."""
    return Drawn(shipped(dense_mlp(), MLP).derivation, ADAM, MLP, inputs_are_data=True, law=law)


def _deep_modern() -> ShippedModel:
    return shipped(M.deep_transformer(modern=True), BASE, STACK, inputs_are_data=True)


def relu_gains() -> Graph:
    """Frozen x -> W_in -> relu, then a learned per-feature gain -> frozen W_out, read one example at a time: each
    gain's gradient is zero at a seed exactly where its unit is off, independently across units and seeds at one rate
    (1/2): `_dense_support`'s null of chance zeros."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in, encoding="dense"), n, "W_in"), "relu", name="h")
    g.loss(g.linear(g.gain(h, "gain", dims=(n,)), d_out, "W_out"))
    g.freeze("W_in", "W_out")
    return g


def _off_units(model):
    """A quarter of the units' input rows zeroed: their gains' gradients zero at every seed, which liveness (on the
    unedited build) does not prove."""
    for key, p in model.params.items():
        if key.rsplit("__", 1)[0] == "W_in":
            p[:p.shape[0] // 4] = 0


def _gains(optimizer, edit=None) -> ShippedModel:
    return shipped(relu_gains(), GAINS, optimizer=optimizer, batch=1, seq=1, edit=edit)


def _sites(check, model) -> set[str]:
    """The sites ``check`` binds on ``model``, as the engine states them (`test_assumption_checks.BINDINGS`)."""
    (_, stating), *_ = planted.BINDINGS[check.check]
    return set(stating(model, check.check))


def _shown(reading: CheckReading, sites: set[str]) -> bool:
    """Whether a check that shows its premise (its null is the failure) fired: held; each site read to its test's
    outcome, never inconclusive or unread."""
    assert set(reading.premises) == sites and sites
    assert set(reading.outcomes.values()) <= {Outcome.HELD, Outcome.PARTIAL}, dict(reading.inconclusive)
    return any(outcome is Outcome.HELD for outcome in reading.outcomes.values())


def _beyond_chance(reading: CheckReading, sites: set[str]) -> bool:
    """Whether a dense support's chance tail fired: coordinates zero at every seed beyond chance (partial, not proved
    dead); each site read, none proved dead here."""
    assert set(reading.premises) == sites and sites
    assert set(reading.outcomes.values()) <= {Outcome.HELD, Outcome.PARTIAL}, dict(reading.unmeasured)
    return any("within chance" not in why for why in reading.partial.values())


@dataclass(frozen=True)
class Case:
    """A check's null model (a default model the premise holds on; for a check that shows its premise, one where it
    fails) and its planted violation (for that check, one where it holds), each monkeypatch -> model; ``fired``:
    whether a trial's reading fired at its sites; ``null_trials``: its null's trials."""
    check: Callable
    null: Callable
    planted: Callable
    fired: Callable = trial_refuted
    null_trials: int = NULL_TRIALS


CASES = {
    "spread_attention": Case(spread_attention, lambda mp: _transformer(),
                             lambda mp: _scaled_init(mp, _transformer(), "W_q0", 2.0)),
    # a pool's random logits at their rule's init; drawn at twice it
    "spread_pooling": Case(spread_attention, lambda mp: planted.pooled(mp, 1.0), lambda mp: planted.pooled(mp, 2.0)),
    "uniform_ids": Case(uniform_ids, lambda mp: _transformer(), lambda mp: _transformer(_skewed_ids())),
    "use_sum_noncancellation": Case(use_sum_noncancellation, lambda mp: use_sum._shipped("tanh"),
                                    lambda mp: use_sum._shipped("relu"), _shown),
    "uncorrelated_coordinates": Case(
        uncorrelated_coordinates,
        lambda mp: _deep_modern(),
        lambda mp: shipped(uncorrelated._copied_along_two(), {"vocab": 32, "d": 16, "half": 8, "two": 2}, {},
                           inputs_are_data=True)),
    "uncorrelated_writes": Case(uncorrelated_writes, lambda mp: uncorrelated.normalized_stack(),
                                uncorrelated.identity_writes),
    "uncorrelated_copy_gradients": Case(uncorrelated_copy_gradients, lambda mp: _deep_modern(),
                                        uncorrelated.tied_copies_model),
    "uncorrelated_terms": Case(premise_checks.uncorrelated_terms, lambda mp: terms._shipped("position_reduce"),
                               terms.tied_members_model),
    # two blocks of independent weights; the second a copy of the first
    "writes_across_blocks": Case(premise_checks.writes_across_blocks, lambda mp: planted.two_block_streams(),
                                 lambda mp: planted.two_block_streams(planted.copied_blocks)),
    # relu6 on a sign-symmetric map's output; silu on it shifted by -1
    "symmetric_act_input": Case(premise_checks.symmetric_act_input, lambda mp: planted.paired_act(0.0),
                                lambda mp: planted.paired_act(-1.0)),
    # a vocabulary far above a seed's positions: the selector's per-token imbalance averages out (a P / V excess)
    "balanced_exposure": Case(premise_checks.balanced_exposure, lambda mp: planted.routed(),
                              lambda mp: planted.routed(planted.shared_mean_tokens)),
    # a gate broadcast over the features: its copies' gradients f_j dL/dy_j share no part; a positive gate per copy does
    "common_copy_part": Case(premise_checks.common_copy_part,
                             lambda mp: shipped(M.gated_residual(broadcast=True), GATED, STACK, inputs_are_data=True),
                             lambda mp: shipped(planted.gated_copies(), planted.GATED_COPIES, inputs_are_data=True),
                             _shown),
    # the anisotropy's alternative; the other statistics' below
    "gaussian_inputs": Case(gaussian_inputs, lambda mp: _drawn(lambda name, x: x),
                            lambda mp: _drawn(_alternative("anisotropy"))),
    # units off at chance; a quarter of them off at every seed. Its rate is estimated, so its null is read on enough
    # trials to resolve a rate twice the level (the rate plugged in as known fired 38 of 400)
    "dense_gradient_support": Case(dense_gradient_support, lambda mp: _gains(ADAM),
                                   lambda mp: _gains(ADAM, _off_units), _beyond_chance, 400),
    "block_second_moment": Case(block_second_moment, lambda mp: _gains(ADAM_MINI),
                                lambda mp: _gains(ADAM_MINI, _off_units), _beyond_chance, 400),
    # copies read from independent targets; copies a 2-tap convolution reads opposed
    "selection_noncancellation": Case(premise_checks.selection_noncancellation, lambda mp: planted.selection(False),
                                      lambda mp: planted.selection(True)),
    # a head at its init over 50 classes; a saturated one over 2
    "cotangent_sign_independence": Case(premise_checks.cotangent_sign_independence, lambda mp: planted.signed(False),
                          lambda mp: planted.signed(True)),
    # the declared u at the executed gradient's rms; u declared twice it
    "declared_damping": Case(premise_checks.declared_damping, lambda mp: planted.damped(0.5),
                             lambda mp: planted.damped(1.0)),
}
POWERED = [statistic for statistic in LAW_TESTS if statistic != "anisotropy"]     # anisotropy's is `CASES`'
# per check reading its seeds by `mean_test`: its sides and a seed's bounds as the check forms them (a copy excess's
# at two executions of two copies, a coherence's at 16 units per example, a scatter's at one execution of the clean
# control's 3 output positions, multiplicity 2)
TWO_BY_TWO, SIXTEEN = [np.eye(2)] * 2, [np.eye(16)]
MEAN_SITES = {"uncorrelated_writes": (2, COSINE), "writes_across_blocks": (2, COSINE),
              "uncorrelated_copy_gradients": (2, excess_bounds(TWO_BY_TWO)),
              "common_copy_part": (1, excess_bounds(TWO_BY_TWO)),
              "use_sum_noncancellation": (1, coherence_bounds(SIXTEEN)),
              "spread_attention": (1, EXCESS_OVER_ONE), "balanced_exposure": (1, EXCESS_OVER_ONE),
              "uncorrelated_coordinates": (2, COSINE), "uncorrelated_terms": (2, COSINE),
              "selection_noncancellation": (1, scatter_bounds([np.eye(3)], 2)),
              "cotangent_sign_independence": (1, COSINE), "declared_damping": (1, EXCESS_OVER_ONE)}
# zero-mean laws on [-0.9, 0.9], in units of a seed's lower bound: a two-point one (+0.1 w.p. 0.9, -0.9 otherwise),
# a centred Beta(2, 5), and their mirrors
SKEWED = {"two-point": lambda rng, shape: np.where(rng.random(shape) < 0.9, 0.1, -0.9),
          "mirrored two-point": lambda rng, shape: np.where(rng.random(shape) < 0.9, -0.1, 0.9),
          "beta": lambda rng, shape: rng.beta(2, 5, shape) - 2 / 7,
          "mirrored beta": lambda rng, shape: 2 / 7 - rng.beta(2, 5, shape)}
SYMMETRIC = {"rademacher": lambda rng, shape: rng.choice((-1.0, 1.0), shape),
             "two-point mixture": lambda rng, shape: rng.choice((-0.9, -0.1, 0.1, 0.9), shape,
                                                                p=(0.05, 0.45, 0.45, 0.05)),
             "laplace": lambda rng, shape: rng.laplace(size=shape)}
SIZE_LEVELS = (ERROR_RATE, ERROR_RATE / 4)
SIZE_TRIALS = 4000
CONFIDENCE = 1 - ERROR_RATE / (2 * len(CASES) + len(LAW_TESTS) + len(POWERED)
                               + len(SIZE_LEVELS) * (len(MEAN_SITES) * (len(SKEWED) + 3) + len(SYMMETRIC) + 1))


def _trials(case: Case, model, trials: int) -> int:
    seeds = case.check.__kwdefaults__["seeds"]
    sites = _sites(case.check, model)
    return sum(case.fired(case.check(model, first_seed=seeds * t), sites) for t in range(trials))


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_the_null_fires_within_the_level(name, monkeypatch):
    case = CASES[name]
    fired = _trials(case, case.null(monkeypatch), case.null_trials)
    assert fired <= stats.binom.ppf(CONFIDENCE, case.null_trials, ERROR_RATE)


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_the_planted_violation_fires_at_the_power(name, monkeypatch):
    case = CASES[name]
    fired = _trials(case, case.planted(monkeypatch), POWER_TRIALS)
    assert fired >= stats.binom.ppf(1 - CONFIDENCE, POWER_TRIALS, POWER)


@pytest.mark.slow
@pytest.mark.parametrize("statistic", LAW_TESTS)
def test_each_input_law_statistic_rejects_its_null_within_its_level(statistic):
    """Each statistic on i.i.d. standard normal samples of the dense MLP's sample shape (its default seeds' distinct
    batches), at its level in the family of the five."""
    seeds = gaussian_inputs.__kwdefaults__["seeds"]
    shape = (seeds, BATCH, SEQ, MLP["in"])
    level = ERROR_RATE / len(LAW_TESTS)
    rng = np.random.default_rng(0)
    fired = sum(law_test(rng.standard_normal(shape), statistic).p_value(level) < level for _ in range(NULL_TRIALS))
    assert fired <= stats.binom.ppf(CONFIDENCE, NULL_TRIALS, level)


@pytest.mark.parametrize("site, law", [(site, law) for site in MEAN_SITES for law in SKEWED])
def test_each_mean_test_keeps_its_level_under_skewed_zero_mean_seeds(site, law):
    """`mean_test` at its check's default seeds on i.i.d. zero-mean seeds within its bounds: fired at most within
    the binomial bound of each level."""
    sides, (lower, upper) = MEAN_SITES[site]
    seeds = getattr(premise_checks, site).__kwdefaults__["seeds"]
    rng = np.random.default_rng(zlib.crc32(f"{site} {law}".encode()))
    for level in SIZE_LEVELS:
        drawn = -lower * SKEWED[law](rng, (SIZE_TRIALS, seeds))
        fired = sum(mean_test(v, [(lower, upper)] * seeds, [0.0] * seeds, sides).p_value(level) < level
                    for v in drawn)
        assert fired <= stats.binom.ppf(CONFIDENCE, SIZE_TRIALS, level)


def _extremal(sides, lower, upper, seeds, level) -> float:
    """The value v a constant sample of which `mean_test` just rejects at ``level`` (bisected on the test itself): the
    zero-mean two-point law on {lower, v} draws such a sample with the largest chance a valid test allows."""
    lo, hi = 0.0, min(upper, 1e6 * -lower)
    for _ in range(60):
        v = (lo + hi) / 2
        rejected = mean_test([v] * seeds, [(lower, upper)] * seeds, [0.0] * seeds, sides).p_value(level) < level
        lo, hi = (lo, v) if rejected else (v, hi)
    return hi


@pytest.mark.parametrize("site", MEAN_SITES)
def test_each_mean_test_is_tight_at_its_extremal_law_and_fires_at_its_alternative(site):
    """On the two-point law {lower, v} that maximises its size (`_extremal`): fired within the binomial band of the
    chance of an all-v sample (the test is valid and not trivially conservative there); and a sample with no spread
    at its alternative rejects."""
    sides, (lower, upper) = MEAN_SITES[site]
    seeds = getattr(premise_checks, site).__kwdefaults__["seeds"]
    rng = np.random.default_rng(zlib.crc32(site.encode()))
    for level in SIZE_LEVELS:
        v = _extremal(sides, lower, upper, seeds, level)
        top = -lower / (v - lower)                      # P(v): zero mean on {lower, v}
        drawn = np.where(rng.random((SIZE_TRIALS, seeds)) < top, v, lower)
        fired = sum(mean_test(x, [(lower, upper)] * seeds, [0.0] * seeds, sides).p_value(level) < level
                    for x in drawn)
        assert stats.binom.ppf(1 - CONFIDENCE, SIZE_TRIALS, top ** seeds) <= fired
        assert fired <= stats.binom.ppf(CONFIDENCE, SIZE_TRIALS, level)
        alternative = [-lower * (ALTERNATIVE - 1)] * seeds
        assert mean_test(alternative, [(lower, upper)] * seeds, [0.0] * seeds, sides).p_value(level) < level


def test_the_damping_mean_test_keeps_its_level_on_heteroscedastic_rows():
    """`declared_damping`'s test at its default seeds on rows of Gaussian entries whose variances are a scale mixture
    (chi^2_4 / 4 times the declared one, 64 rows of 32 entries a seed), the pooled mean square's mean the declared
    variance: fired at most within the binomial bound of each level."""
    seeds = premise_checks.declared_damping.__kwdefaults__["seeds"]
    rng = np.random.default_rng(0)
    for level in SIZE_LEVELS:
        squares = (rng.chisquare(4, (SIZE_TRIALS, seeds, 64)) / 4 * rng.chisquare(32, (SIZE_TRIALS, seeds, 64)) / 32)
        fired = sum(mean_test(x, [EXCESS_OVER_ONE] * seeds, [0.0] * seeds, 1).p_value(level) < level
                    for x in squares.mean(-1) - 1)
        assert fired <= stats.binom.ppf(CONFIDENCE, SIZE_TRIALS, level)


@pytest.mark.slow
@pytest.mark.parametrize("law", SYMMETRIC)
def test_the_sign_flip_test_keeps_its_level_under_the_symmetric_laws_its_premise_states(law):
    """`symmetric_act_input`'s two-sided sign-flip test at its default seeds on i.i.d. symmetric seeds."""
    seeds = premise_checks.symmetric_act_input.__kwdefaults__["seeds"]
    rng = np.random.default_rng(zlib.crc32(law.encode()))
    for level in SIZE_LEVELS:
        drawn = SYMMETRIC[law](rng, (SIZE_TRIALS, seeds))
        fired = sum(sign_flip_test(v, [0.0] * seeds, 2).p_value(level) < level for v in drawn)
        assert fired <= stats.binom.ppf(CONFIDENCE, SIZE_TRIALS, level)


@pytest.mark.slow
@pytest.mark.parametrize("statistic", POWERED)
def test_each_input_law_statistic_fires_on_its_alternative_at_the_power(statistic):
    seeds = gaussian_inputs.__kwdefaults__["seeds"]
    model = _drawn(_alternative(statistic))
    sites = _sites(gaussian_inputs, model)
    fired = sum(trial_refuted(gaussian_inputs(model, first_seed=seeds * t), sites) for t in range(POWER_TRIALS))
    assert fired >= stats.binom.ppf(1 - CONFIDENCE, POWER_TRIALS, POWER)
