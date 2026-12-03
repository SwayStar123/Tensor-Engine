"""The two-class score-row law (`softmax.RowLaw`: Gaussian keys and constant keys, one score RMS per row) under `ScoreRows`
and `attend`'s transports, against Monte Carlo of the shipped softmax and its backward under the stated law."""
import dataclasses
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT
from tensor_engine.errors import QuadratureRefused
from tensor_engine.float_intervals import TINY
from tensor_engine.primitives.attend import (ATTEND_DEGREE, attend_between_sequence_covariance,
                                             attend_output_correlation, attend_value_covariance, weight_moments)
from tensor_engine.primitives.key_law import fixed
from tensor_engine.primitives.keymask import Visibility
from tensor_engine.primitives.sink_softmax import sink_softmax
from tensor_engine.primitives.softmax import ScoreClasses, build_score_rows, classified, row_law, softmax
from tests import bands
from tests.cached import cache
from tests.known_misses import listed
from tests.slope_null import expected_miss
from tests.step_constants_cases import _attention_graph, _correlated_rows

SAMPLES = 200000
# (visible keys, constant keys): a zero slot appended to causal rows (add_zero_attn), two constant keys among unmasked
# ones (zero-initialised bias_k), a sliding window with a zero slot
CASES = {
    "causal_zero_slot": (np.c_[Visibility("causal").mask(4, 4), np.ones(4, dtype=bool)], np.arange(5) == 4),
    "two_constant": (np.ones((3, 6), dtype=bool), np.isin(np.arange(6), (1, 4))),
    "window_zero_slot": (np.c_[Visibility("window", count=2).mask(5, 5), np.ones(5, dtype=bool)], np.arange(6) == 5),
}


def _softmax_op():
    return next(op for op in _attention_graph(mask="none").ops if op.kind == "softmax")


def _weights(visible, constant, score_rms, gen, sink=None):
    """Softmax weights (samples, queries, keys) under the row law, as a leaf for autograd through the scores."""
    queries, keys = visible.shape
    scores = torch.tensor(score_rms)[:, None] * torch.randn(SAMPLES, queries, keys, generator=gen, dtype=torch.float64)
    scores = scores.masked_fill(torch.tensor(constant), 0.0).requires_grad_()
    masked = scores.masked_fill(~torch.tensor(visible), float("-inf"))
    if sink is not None:
        return scores, sink_softmax(masked, torch.tensor(sink, dtype=torch.float64))
    return scores, softmax(masked.unsqueeze(-1), "none").squeeze(-1)


def _correlated(factor, gen, *shape):
    """Gaussian draws over positions with covariance ``factor`` ``factor``^T."""
    z = torch.randn(SAMPLES, len(factor), *shape, generator=gen, dtype=torch.float64)
    return torch.einsum("tu,nu...->nt...", torch.tensor(factor), z)


def _assert_close(predicted, measured, tolerance=0.03):
    """Diagonal and off-diagonal parts within ``tolerance`` of their own norms."""
    off = ~np.eye(len(measured), dtype=bool)
    for name, part in (("diagonal", ~off), ("off-diagonal", off)):
        error = np.linalg.norm(predicted[part] - measured[part]) / np.linalg.norm(measured[part])
        assert error <= tolerance, f"{name} part {error:.3f} off: {predicted} against {measured}"


def _gram(x):
    """Per-entry second moments over the samples and trailing features: (positions, positions)."""
    return (torch.einsum("np...,nq...->pq", x, x) / (x.shape[0] * x[0, 0].numel())).numpy()


def _rounding(samples, keys):
    """The relative rounding of the mean over ``samples`` of a row's sum of ``keys`` squared weights, each computed to
    a few ulps: all a row without spread (one visible key, score RMS 0) has."""
    return (samples + keys + 2) * np.finfo(float).eps


def _within(predicted, measured, rtol):
    """Each entry of ``predicted`` within its own ``rtol`` of ``measured``."""
    excess = np.abs(predicted - measured) / (rtol * np.abs(measured))
    assert np.all(excess <= 1), f"{np.max(excess):.3g} bands off at {np.argmax(excess)}"


def _energy_rtol(weights, tests):
    """Per-query rtol of the mean over the independent samples of ``weights`` (samples, queries, keys) of E Sum p^2, against
    the row law's exact moments."""
    rows = (weights ** 2).sum(-1)
    spread = [bands.mean_rel(column, column.mean(), tests) for column in rows.T]
    return np.array(spread) + _rounding(*weights.shape[::2])


def _overlap_rtol(weights, tests):
    """rtol of every off-diagonal entry of ``mean @ mean.T`` (the means over the samples of ``weights``): rows t != u are
    independent, so the entry's draw is linear in the samples to first order, Sum_k p_tk m_uk + m_tk p_uk, whose mean is
    twice the entry."""
    mean = weights.mean(0)
    linear = np.einsum("ntk,uk->ntu", weights, mean) + np.einsum("tk,nuk->ntu", mean, weights)
    queries = weights.shape[1]
    rtol = np.zeros((queries, queries))
    for t, u in zip(*np.nonzero(~np.eye(queries, dtype=bool))):
        rtol[t, u] = 2 * bands.mean_rel(linear[:, t, u], linear[:, t, u].mean(), tests)
    return rtol + _rounding(*weights.shape[::2])


def _sampled_tests(queries):
    """The mean energies of the queries and the overlaps of their distinct pairs: each one banded assertion."""
    return queries + queries * (queries - 1) // 2


@pytest.mark.parametrize("name", CASES)
def test_score_rows_with_constant_keys_match_the_softmax_backward(name):
    """The query gradient Sum_s dS_ts k_s (keys and values independent across positions, zero key variance at the constant
    keys, one zero value) has `ScoreRows.query`'s covariance and the key gradient Sum_t dS_ts q_t (correlated queries, a
    non-exchangeable values' covariance with a zero value's row) `ScoreRows.source`'s, with one score RMS per row (0, a
    zero-energy query, to 3); the constant keys get gradient on the key side."""
    visible, constant = CASES[name]
    queries, keys = visible.shape
    score_rms = np.linspace(3.0, 0.0, queries)
    gen = torch.Generator().manual_seed(0)
    lam = _correlated_rows(np.linspace(1.1, 0.7, queries))
    value_factor = np.linalg.cholesky(_correlated_rows(np.linspace(1.4, 0.4, keys)))
    value_factor[np.flatnonzero(constant)[0]] = 0.0                    # a zero value: V's row and column vanish
    values = value_factor @ value_factor.T
    value_variance = np.diag(values)
    key_variance = np.where(constant, 0.0, np.linspace(0.6, 1.4, keys))
    query_cov = 0.7 * np.eye(queries) + 0.3
    d, c = 8, 4

    def score_gradient(value_factor):
        scores, p = _weights(visible, constant, score_rms, gen)
        readout = _correlated(np.linalg.cholesky(lam), gen, d)
        d_probs = torch.einsum("ntd,nsd->nts", readout, _correlated(value_factor, gen, d))
        (p * d_probs / d ** 0.5).sum().backward()
        return scores.grad

    rows = build_score_rows(visible, score_rms, SOFTMAX_BACKWARD_SECOND_MOMENT.formula, constant)
    keys_drawn = torch.tensor(np.sqrt(key_variance))[:, None] * torch.randn(SAMPLES, keys, c, generator=gen,
                                                                           dtype=torch.float64)
    dq = torch.einsum("nts,nsc->ntc", score_gradient(np.diag(np.sqrt(value_variance))), keys_drawn)
    independent = ScoreClasses(np.ones(queries), constant, np.diag(key_variance))
    _assert_close(dataclasses.replace(rows, classes=independent, values=np.diag(value_variance)).query(lam), _gram(dq))
    gradient = score_gradient(value_factor)
    dk = torch.einsum("nts,ntc->nsc", gradient, _correlated(np.linalg.cholesky(query_cov), gen, c))
    valued = dataclasses.replace(rows, values=values)
    # the score gradient's row energy at the values' covariance, per unit readout variance
    energies = ((gradient ** 2).sum(-1).numpy() / np.diag(lam)).mean(-1)         # per sample, over the queries
    assert valued.energy == pytest.approx(energies.mean(), rel=bands.mean_rel(energies, energies.mean()))
    predicted = valued.source(lam * query_cov)
    assert np.abs(predicted[np.flatnonzero(constant)]).sum() > 0
    _assert_close(predicted, _gram(dk))


@pytest.mark.parametrize("mask", ["causal", "none"])
def test_a_part_shared_by_every_key_cancels(mask):
    """Keys sharing a part (k_s = sqrt(rho) c + sqrt(1 - rho) e_s, e.g. a random key bias: K = (1 - rho) I + rho 11^T) under
    orthonormal queries of norm sigma: a row's scores are sigma (sqrt(rho) z_t + sqrt(1 - rho) w_ts), whose common z_t the
    softmax drops, and Sum_s dS_ts k_s never sees c (dS_t sums to zero). `classified` reads the rows at sigma sqrt(1 - rho)
    and `ScoreRows.query` the keys at their centred share: the weights' E Sum p^2 and the query gradient's covariance
    match the executed softmax; the uncentred law (sigma, the keys' full energy) does not."""
    visible = Visibility(mask).mask(4, 4)
    queries, keys = visible.shape
    rho, sigma, c = 0.6, 2.5, 4
    gen = torch.Generator().manual_seed(3)
    shared = torch.randn(SAMPLES, queries, 1, generator=gen, dtype=torch.float64)
    scores = sigma * (rho ** 0.5 * shared + (1 - rho) ** 0.5 * torch.randn(SAMPLES, queries, keys, generator=gen,
                                                                             dtype=torch.float64))
    scores = scores.requires_grad_()
    p = softmax(scores.masked_fill(~torch.tensor(visible), float("-inf")).unsqueeze(-1), "none").squeeze(-1)
    lam = _correlated_rows(np.linspace(1.1, 0.7, queries))
    readout = _correlated(np.linalg.cholesky(lam), gen, 8)
    values = torch.randn(SAMPLES, keys, 8, generator=gen, dtype=torch.float64)
    (p * torch.einsum("ntd,nsd->nts", readout, values) / 8 ** 0.5).sum().backward()
    key_draw = (rho ** 0.5 * torch.randn(SAMPLES, 1, c, generator=gen, dtype=torch.float64)
                + (1 - rho) ** 0.5 * torch.randn(SAMPLES, keys, c, generator=gen, dtype=torch.float64))
    dq = _gram(torch.einsum("nts,nsc->ntc", scores.grad, key_draw))
    classes = ScoreClasses(np.ones(queries), np.zeros(keys, dtype=bool), (1 - rho) * np.eye(keys) + rho)
    row_rms, constant = classified(_softmax_op(), classes, sigma, visible)
    np.testing.assert_allclose(row_rms[visible.sum(axis=1) > 1], sigma * (1 - rho) ** 0.5, rtol=1e-12)
    centred = dataclasses.replace(build_score_rows(visible, row_rms, SOFTMAX_BACKWARD_SECOND_MOMENT.formula, constant),
                                  classes=classes)
    weights = p.detach().numpy()
    energy = (weights ** 2).sum(-1).mean(0)
    _within(weight_moments(fixed(visible), row_rms)[0], energy, _energy_rtol(weights, queries))
    _assert_close(centred.query(lam), dq)
    uncentred = build_score_rows(visible, sigma, SOFTMAX_BACKWARD_SECOND_MOMENT.formula)
    assert not np.allclose(weight_moments(fixed(visible), sigma)[0], energy, rtol=0.05)
    with pytest.raises(AssertionError, match=r"^(off-)?diagonal part [0-9.]+ off"):
        _assert_close(uncentred.query(lam), dq)


@pytest.mark.parametrize("name", CASES)
def test_attend_transports_with_constant_keys_match_the_executed_weights(name):
    """`attend`'s moments under the two-class law against the executed weights: the output correlation of Sum_s p_ts v_s,
    the value gradient's covariance Sum_t p_ts g_t within a sequence and between two (independent weights), E Sum p^2
    and the cross-row overlaps (per-row score RMS 0 to 3; a constant key's mean weight differs from a Gaussian key's)."""
    visible, constant = CASES[name]
    queries, keys = visible.shape
    score_rms = np.linspace(3.0, 0.0, queries)
    gen = torch.Generator().manual_seed(1)
    lam = _correlated_rows(np.linspace(1.1, 0.7, queries))
    value_corr = _correlated_rows(np.linspace(1.4, 0.4, keys))
    with torch.no_grad():
        p, p2 = (_weights(visible, constant, score_rms, gen)[1] for _ in range(2))
        lam_factor = np.linalg.cholesky(lam)
        g = _correlated(lam_factor, gen, 2)
        g2 = 0.5 * g + np.sqrt(0.75) * _correlated(lam_factor, gen, 2)     # E[g g2^T] = Lambda / 2
        out = torch.einsum("nts,nsc->ntc", p, _correlated(np.linalg.cholesky(value_corr), gen, 2))
        measured = _gram(out)
        law = row_law(visible, score_rms, ATTEND_DEGREE, constant)
        _assert_close(attend_output_correlation(law, value_corr)[0],
                      measured / np.sqrt(np.outer(np.diag(measured), np.diag(measured))))
        _assert_close(attend_value_covariance(law, lam), _gram(torch.einsum("nts,ntc->nsc", p, g)))
        between = torch.einsum("nsc,nqc->sq", torch.einsum("nts,ntc->nsc", p, g), torch.einsum("nts,ntc->nsc", p2, g2))
        _assert_close(attend_between_sequence_covariance(law, lam / 2),
                      between.numpy() / (2 * SAMPLES))
        energy, overlap, _ = weight_moments(fixed(visible, constant), score_rms)
        weights, tests = p.numpy(), _sampled_tests(queries)
        _within(energy, (weights ** 2).sum(-1).mean(0), _energy_rtol(weights, tests))
        mean = weights.mean(0)
        off = ~np.eye(queries, dtype=bool)
        _within(overlap[off], (mean @ mean.T)[off], _overlap_rtol(weights, tests)[off])


def test_a_sink_is_a_dropped_constant_slot():
    """`weight_moments` with a sink logit reads the same moment tables (a constant slot of logit c whose weight is
    dropped): E Sum p^2 and the overlaps of the visible weights against the executed sink softmax."""
    visible = Visibility("causal").mask(4, 4)
    score_rms = np.full(4, 1.5)
    with torch.no_grad():
        p = _weights(visible, np.zeros(4, dtype=bool), score_rms, torch.Generator().manual_seed(2), sink=0.7)[1]
    energy, overlap, _ = weight_moments(fixed(visible), score_rms, sink=0.7)
    weights, tests = p.numpy(), _sampled_tests(4)
    _within(energy, (weights ** 2).sum(-1).mean(0), _energy_rtol(weights, tests))
    mean = weights.mean(0)
    off = ~np.eye(4, dtype=bool)
    _within(overlap[off], (mean @ mean.T)[off], _overlap_rtol(weights, tests)[off])


def test_contract_classifies_operand_positions_by_their_variance():
    """A zero key is a constant key, a zero query a row of score RMS 0; the predicted score RMS averages over every position
    pair, so a row's Gaussian keys sit at sqrt(query share x the nonzero keys' share) of it (here sqrt(4/3 x 5/4), the zero
    query's 0). Equal variances of independent keys note nothing, correlated ones their covariance (one law: their
    key-centred part is `classified`'s); unequal nonzero key variances are one law for the independent rows but reject
    where the softmax law reads them."""
    from tensor_engine.primitives.base import UnsupportedFirstStepError
    from tensor_engine.primitives.contract import _score_classes

    classes = _score_classes(np.array([0.0, 4 / 3, 4 / 3, 4 / 3]), np.diag([1.25, 1.25, 1.25, 1.25, 0.0]))
    np.testing.assert_allclose(classes.row_scale, [0.0, *[np.sqrt(4 / 3 * 1.25)] * 3], rtol=1e-12)
    assert classes.constant.tolist() == [False] * 4 + [True] and not classes.one_law
    assert _score_classes(np.ones(4), np.eye(5)) is None
    correlated = 0.7 * np.eye(5) + 0.3
    shared = _score_classes(np.ones(4), correlated)
    assert shared.one_law and shared.keys is correlated
    unequal = _score_classes(np.ones(4), np.diag([0.5, 1.5, 1.25, 1.25, 0.5]))
    assert unequal.one_law
    with pytest.raises(UnsupportedFirstStepError, match=r"heterogeneous nonzero per-position variances of the keys "
                                                        r"\(\[0\.5, 1\.5, 1\.25, 1\.25, 0\.5\] of their mean\): per-key "
                                                        "score scales are not exchangeable"):
        classified(_softmax_op(), unequal, 1.0, np.ones((4, 5), dtype=bool))


def test_zero_keys_with_correlated_keys_reject():
    """Against a zero key's score 0 the correlated keys' common score part does not cancel (scores relative to it:
    i.i.d. centred parts plus a random common offset), which the two-class law has no class for: `classified` rejects a
    row that sees zero keys and two correlated nonzero keys, but not a row with one nonzero key, a zero query's row or
    correlated keys without zero keys; end to end, a random key bias with an appended zero slot rejects."""
    from tensor_engine import ADAM
    from tensor_engine.primitives.base import UnsupportedFirstStepError
    from tests.step_constants_cases import ATTENTION_BASE, predict

    op, constant = _softmax_op(), np.arange(5) == 4
    keys = np.where(np.outer(~constant, ~constant), 0.4 + 0.6 * np.eye(5), 0.0)
    visible = np.c_[Visibility("causal").mask(4, 4), np.ones(4, dtype=bool)]
    one_key = ScoreClasses(np.r_[1.0, np.zeros(3)], constant, keys)        # only row 0 (one nonzero key) has scores
    assert classified(op, one_key, 2.0, visible)[0][0] == pytest.approx(2.0, rel=1e-12)
    unslotted = ScoreClasses(np.ones(4), np.zeros(5, dtype=bool), 0.4 + 0.6 * np.eye(5))
    np.testing.assert_allclose(classified(op, unslotted, 2.0, visible)[0], 2.0 * 0.6 ** 0.5, rtol=1e-12)
    with pytest.raises(UnsupportedFirstStepError, match=r"query row 1 sees zero keys and correlated nonzero keys"):
        classified(op, ScoreClasses(np.ones(4), constant, keys), 2.0, visible)
    with pytest.raises(UnsupportedFirstStepError, match=r"sees zero keys and correlated nonzero keys"):
        predict(_attention_graph(mask="none", zero_slot=True, key_bias=True), ADAM, ATTENTION_BASE, {}, 4, 4)


def test_independent_rows_take_unequal_key_variances():
    """Without a softmax (linear attention: the score gradient carries no row moments) the contraction's operand
    gradients take the stated independent rows, which unequal nonzero key variances do not break (only the softmax law
    rejects them)."""
    from tensor_engine.primitives import of
    from tensor_engine.primitives.contract import INDEPENDENT_ROWS
    from tensor_engine.step_constants import Stat, StepContext
    from tensor_engine.torch_ops import Context
    from tensor_engine.use_kernels import Uses

    op = next(op for op in _attention_graph(mask="none").ops if op.kind == "contract")
    ctx = Context(size=lambda d: 1, base_size=None, factor=lambda op: 1.0, init_scale=None, multiplier=None,
                  base_residuals=None, base_std={}, seq_len=4, ratios={}, position_extents={})
    sc = StepContext(ctx, 2, 4, tracked=frozenset())
    keys = Stat(1.0, positions=4, uses=Uses(np.diag([0.5, 1.5, 1.0, 1.0]), 0.0))
    rule = of(op).first_step(op, [Stat(1.0, positions=4), keys], None, sc)
    assert rule.classes is not None and rule.classes.one_law
    dq, dk = rule.backward(Stat(1.0, positions=4))
    assert INDEPENDENT_ROWS in sc.stated
    np.testing.assert_allclose(dq.uses.within, np.eye(4), atol=0.0)
    np.testing.assert_allclose(dk.uses.within, np.eye(4), atol=0.0)


def test_a_single_query_row_has_the_declared_single_row_correlation():
    """`attend_overlap` of one row: its weights' overlap with no other row is 0; `attend_out` of one row: 1."""
    from tensor_engine.primitives.attend import attend_out, attend_overlap
    assert attend_overlap(row_law(np.ones((1, 4), dtype=bool), 1.0, ATTEND_DEGREE)) == 0.0
    assert attend_out(1, 4, 1.0, 1.0, 0.5, Visibility("none"))[1] == 1.0


@pytest.mark.parametrize("sink", [True, False], ids=["sink", "no_sink"])
def test_a_query_row_seeing_no_key_is_predicted_only_with_a_sink(sink):
    """Block causality leaves the first block's queries without a key (`attend.weight_moments`): with a sink their
    weight is all on it, a defined row with no key energy or mass, so the forward prediction reads them (its values:
    `test_attend_output_with_a_sink_reads_each_rows_mass`); without one the row is undefined and the prediction raises
    the engine's error."""
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.errors import DerivationError
    from tensor_engine.primitives.attend import attend_moments
    from tensor_engine.torch_model import GraphModel, Shape
    from tests.test_coefficient_certificates import _attention_graph as attention

    def probs(g, scores):
        masked = g.keymask(scores, "masked", "blocks", block=g.dim("block"))
        return (g.sink_softmax if sink else g.softmax)(masked, "probs", mask="none")
    graph = attention(probs)
    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(
        {"vocab": 11, "d_model": 16, "heads": 2, "head_dim": 8, "block": 2}, {"width": 1.0}, {}))
    if not sink:
        with pytest.raises(DerivationError, match="query row 0 sees no key and no sink"):
            model.predicted_rms(8)
        return
    (rms,) = model.predicted_rms(8)["attn"]
    assert np.isfinite(rms) and rms > 0
    energy, _, mass = attend_moments(8, 4, 1.0, Visibility("blocks", block=2, sink=0.0))
    assert (energy[:2] == 0).all() and (energy[2:] > 0).all()
    assert (np.diag(mass)[:2] == 0).all() and (np.diag(mass)[2:] < 1).all()       # the sink keeps part of each row


_VALUE_RHOS = (0.0, 0.09, 0.5, 1.0)
SINK_POOL_MISSES = listed("score row law sink pool")      # value_rho -> its known miss: xfails, fails once it passes
SINK_BATCHES = 10


@cache
def _measured_sink_outputs(mask):
    """Measure RMS, correlation and the RMS of the rows' mean (a uniform pool of them) for each value law on the same
    scores and Gaussian draws, with their spread over `SINK_BATCHES` batches."""
    visible = mask.mask(8, 4)
    gen = torch.Generator().manual_seed(4)
    with torch.no_grad():
        p = _weights(visible, np.zeros(4, dtype=bool), np.ones(8), gen, sink=mask.sink)[1]
    common = torch.randn(SAMPLES, 1, generator=gen, dtype=torch.float64)
    independent = torch.randn(SAMPLES, 4, generator=gen, dtype=torch.float64)

    def statistics(o):
        cov = o.T @ o / len(o)
        power = np.diag(cov)
        live = np.flatnonzero(power > 0)          # a keyless row's output is exactly 0: no direction
        cos = cov[np.ix_(live, live)] / np.sqrt(np.outer(power[live], power[live]))
        return np.array([np.sqrt(power.mean()), (cos.sum() - np.trace(cos)) / (len(live) * (len(power) - 1)),
                         np.sqrt(cov.mean())])

    measurements = {}
    for rho in _VALUE_RHOS:
        values = rho ** 0.5 * common + (1 - rho) ** 0.5 * independent
        out = torch.einsum("ntk,nk->nt", p, values).numpy()
        measured = statistics(out)
        spread = np.std([statistics(o) for o in np.split(out, SINK_BATCHES)], axis=0, ddof=1)
        measurements[rho] = measured, spread
    return measurements


@pytest.mark.parametrize("value_rho", _VALUE_RHOS)
def test_attend_output_with_a_sink_reads_each_rows_mass(value_rho):
    """With a sink a row's key weights sum to m_t < 1 (0 on a keyless row), so values with a common part of share rho
    give power (1 - rho) E Sum p^2 + rho E m_t^2 and cross terms rho E[m_t m_u] (`weight_moments`' row masses):
    `attend_out`'s RMS and correlation against the shipped sink softmax, the latter the quantity it states: the mean
    cosine over distinct live rows, times (L - 1) / (T - 1) for L live rows of T. Band: the batch-means t band of the
    measurement (the rule draws nothing), its SE from the spread of its `SINK_BATCHES` batches."""
    from tensor_engine.primitives.attend import attend_out
    mask = Visibility("blocks", block=2, sink=0.0)
    measurements = _measured_sink_outputs(mask)
    measured, spread = measurements[value_rho]
    predicted = np.array(attend_out(8, 4, 1.0, 1.0, value_rho, mask))
    band = bands.t(SINK_BATCHES - 1, tests=2) * spread[:2] / np.sqrt(SINK_BATCHES)
    assert (np.abs(predicted - measured[:2]) <= band).all(), (predicted, measured, band)


def test_a_uniform_pool_after_a_sink_attend_reads_its_power():
    """A uniform pool of the sink attend's 8 rows (one block of 8 slots, zero logits): `Pool.predict` reads the attend's
    correlation as a covariance ratio, E|mean_t y_t|^2 = rms^2 ((1 - rho) / 8 + rho), exact for equal row powers. The
    attend states the live rows' mean cosine (what a norm downstream reads), so at the sink's unequal powers the
    pool's power misses where the common part leads (listed). Band: as the attend's, over the four value laws."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.primitives import PRIMITIVES
    from tensor_engine.primitives.attend import attend_out
    from tensor_engine.torch_model import GraphModel, Shape
    from tests.test_first_step_pool import BASE, pool_graph
    mask = Visibility("blocks", block=2, sink=0.0)
    graph = pool_graph(zero_logits=True)
    d = derive_for(graph, SGD)
    ctx = GraphModel(graph, d, parameterize(d, SGD), Shape(dict(BASE, block=8), {"width": 1.0}, {})).ctx
    op = next(op for op in graph.ops if op.kind == "pool")
    missed = []
    for value_rho in _VALUE_RHOS:
        measured, spread = _measured_sink_outputs(mask)[value_rho]
        rms, _ = PRIMITIVES["pool"].predict(op, [attend_out(8, 4, 1.0, 1.0, value_rho, mask), (0.0, 0.0)], ctx)
        band = bands.t(SINK_BATCHES - 1, tests=len(_VALUE_RHOS)) * spread[2] / np.sqrt(SINK_BATCHES)
        if abs(rms - measured[2]) > band:
            missed.append((value_rho, rms, measured[2], band))
    assert [m for m in missed if m[0] not in SINK_POOL_MISSES] == []
    if SINK_POOL_MISSES:
        expected_miss([m for m in missed if m[0] in SINK_POOL_MISSES], "score row law sink pool (known_misses.py)")


@pytest.mark.parametrize("value_rho", [0.0, 1.0])
def test_attend_output_with_one_live_row_is_uncorrelated(value_rho):
    """Rows 0, 1 keyless, row 2 sees one key: the zero rows share no covariance with it, so the correlation is 0."""
    from tensor_engine.primitives.attend import attend_out
    assert attend_out(3, 2, 1.0, 1.0, value_rho, Visibility("blocks", block=2, sink=0.0))[1] == 0.0


def test_attend_output_with_no_live_row_raises():
    """Every row keyless (a sink takes all their weight): the outputs are exactly zero, their correlation undefined."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.primitives.attend import attend_out
    with pytest.raises(DerivationError, match="every query row's output is exactly zero"):
        attend_out(2, 4, 1.0, 1.0, 0.0, Visibility("blocks", block=2, sink=0.0))


@pytest.mark.parametrize("operand", ([1.0, 1e17, -1e17], [TINY] * 3))
def test_the_row_law_bounds_its_own_rounding_and_underflow(operand):
    """`RowLaw.enclose`'s bound holds the contraction's rounding (terms cancelling in float) and underflow, not only the
    tables' widths, so `expect` refuses: three keys at zero score RMS weigh exactly 1/3 each."""
    law = row_law(np.ones((1, 3), dtype=bool), 0.0, 1)
    value, error = law.enclose((("t", "a"),), [(np.array(operand), "a")], "t")[:2]
    assert abs(Fraction(value.item()) - sum(map(Fraction, operand)) / 3) <= Fraction(error.item())
    with pytest.raises(QuadratureRefused):
        law.expect((("t", "a"),), [(np.array(operand), "a")], "t")
