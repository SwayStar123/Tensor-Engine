"""Each statistical premise check calibrated on the shipped path of a default model stating it, at its real level and
default seeds: over independent trials (disjoint seed ranges) its false rate is within a binomial bound of its level
and each trial reads exactly its sites, powered; its planted violation fires at least at `POWER`. Every bound is a
binomial quantile at confidence 1 - ERROR_RATE / (the tests here), this file's own family. Each premise is read where
it is stated: at init, or over the first steps (`common_copy_part`)."""
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest
from scipy import stats

from tensor_engine import ADAM, premise_checks
from tensor_engine.assumptions import SYMMETRIC_ACT_INPUT, DataLaw
from tensor_engine.model_zoo import models as M
from tensor_engine.premise_checks import (ALTERNATIVE, POWER, _input_laws, _op_premises, _param_premises,
                                          _sum_premises, _term_sites, gaussian_inputs, spread_attention,
                                          uncorrelated_coordinates, uncorrelated_copy_gradients, uncorrelated_writes,
                                          uniform_ids, use_sum_noncancellation)
from tensor_engine.primitives import of
from tensor_engine.solve import COPY_COMMON_PREFIX
from tensor_engine.validate import ERROR_RATE, CheckReading, Outcome, ShippedModel
from tests import test_assumption_checks as planted
from tests import test_init_uncorrelated_check as uncorrelated
from tests import test_uncorrelated_terms_check as terms
from tests import test_use_sum_noncancellation as use_sum
from tests.derivation_grid import BASE, STACK
from tests.premise_fixtures import MLP, Drawn, anisotropic, dense_mlp, shipped, trial_refuted

NULL_TRIALS, POWER_TRIALS = 60, 20
GATED = {"vocab": 8, "d": 16, "d_ff": 32}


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


def _drawn(law) -> ShippedModel:
    """The dense MLP on declared data of ``law`` (`Drawn`): the drawn inputs, or the check's alternative."""
    return Drawn(shipped(dense_mlp(), MLP).derivation, ADAM, MLP, inputs_are_data=True, law=law)


def _deep_modern() -> ShippedModel:
    return shipped(M.deep_transformer(modern=True), BASE, STACK, inputs_are_data=True)


def _sites(check, model) -> set[str]:
    """The sites ``check`` binds on ``model``, as the engine states them."""
    d = model.derivation
    if check is gaussian_inputs:
        return set(_input_laws(model)) | {op.output.name for op in _op_premises(d, check.check)}
    if check in (spread_attention, uniform_ids):
        return {op.output.name for op in _op_premises(d, check.check)}
    if check is use_sum_noncancellation:
        return set(_param_premises(d, check.check))
    if check is premise_checks.uncorrelated_terms:
        return {op.output.name for op in _term_sites(d)}
    if check is premise_checks.writes_across_blocks:
        return {op.output.name for op in [*_op_premises(d, check.check), *_sum_premises(d, check.check)]}
    if check is premise_checks.symmetric_act_input:
        return planted.reading_sites(d, SYMMETRIC_ACT_INPUT.name)
    if check is premise_checks.balanced_exposure:
        return {op.output.name for op in _op_premises(d, check.check)} | set(_param_premises(d, check.check))
    if check is premise_checks.common_copy_part:
        return {s.name[len(COPY_COMMON_PREFIX):] for s in d.stated if s.check == check.check}
    return uncorrelated._sites(d, check)


@dataclass(frozen=True)
class Case:
    """A check's null model (a default model the premise holds on; for a check that shows its premise, one where it
    fails) and its planted violation (for that check, one where it holds), each monkeypatch -> model."""
    check: Callable
    null: Callable
    planted: Callable
    shows: bool = False     # the check shows its premise (its null is the failure): it fires by holding


CASES = {
    "spread_attention": Case(spread_attention, lambda mp: _transformer(),
                             lambda mp: _scaled_init(mp, _transformer(), "W_q0", 2.0)),
    "uniform_ids": Case(uniform_ids, lambda mp: _transformer(), lambda mp: _transformer(_skewed_ids())),
    "use_sum_noncancellation": Case(use_sum_noncancellation, lambda mp: use_sum._shipped("tanh"),
                                    lambda mp: use_sum._shipped("relu"), shows=True),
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
                             shows=True),
    "gaussian_inputs": Case(gaussian_inputs, lambda mp: _drawn(lambda name, x: x), lambda mp: _drawn(anisotropic)),
}
CONFIDENCE = 1 - ERROR_RATE / (2 * len(CASES))


def _fired(case: Case, reading: CheckReading, sites: set[str]) -> bool:
    """Whether a trial fired: refuted (`trial_refuted`), or for a check that shows its premise, held; each site read
    to its test's outcome, never inconclusive or unread."""
    if not case.shows:
        return trial_refuted(reading, sites)
    assert set(reading.premises) == sites and sites
    assert set(reading.outcomes.values()) <= {Outcome.HELD, Outcome.PARTIAL}, dict(reading.inconclusive)
    return any(outcome is Outcome.HELD for outcome in reading.outcomes.values())


def _trials(case: Case, model, trials: int) -> int:
    seeds = case.check.__kwdefaults__["seeds"]
    sites = _sites(case.check, model)
    return sum(_fired(case, case.check(model, first_seed=seeds * t), sites) for t in range(trials))


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_the_null_fires_within_the_level(name, monkeypatch):
    case = CASES[name]
    fired = _trials(case, case.null(monkeypatch), NULL_TRIALS)
    assert fired <= stats.binom.ppf(CONFIDENCE, NULL_TRIALS, ERROR_RATE)


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_the_planted_violation_fires_at_the_power(name, monkeypatch):
    case = CASES[name]
    fired = _trials(case, case.planted(monkeypatch), POWER_TRIALS)
    assert fired >= stats.binom.ppf(1 - CONFIDENCE, POWER_TRIALS, POWER)
