"""The two-class score-row law (`softmax.RowLaw`: Gaussian keys and constant keys, one score RMS per row) under `ScoreRows`
and `attend`'s transports, against Monte Carlo of the shipped softmax and its backward under the stated law."""
import dataclasses

import numpy as np
import pytest
import torch

from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT
from tensor_engine.primitives.attend import (attend_between_sequence_covariance, attend_output_correlation,
                                             attend_value_covariance, weight_moments)
from tensor_engine.primitives.keymask import Visibility
from tensor_engine.primitives.sink_softmax import sink_softmax
from tensor_engine.primitives.softmax import build_score_rows, softmax
from tests.step_constants_cases import _correlated_rows

SAMPLES = 200000
# (visible keys, constant keys): a zero slot appended to causal rows (add_zero_attn), two constant keys among unmasked
# ones (zero-initialised bias_k), a sliding window with a zero slot
CASES = {
    "causal_zero_slot": (np.c_[Visibility("causal").mask(4, 4), np.ones(4, dtype=bool)], np.arange(5) == 4),
    "two_constant": (np.ones((3, 6), dtype=bool), np.isin(np.arange(6), (1, 4))),
    "window_zero_slot": (np.c_[Visibility("window", count=2).mask(5, 5), np.ones(5, dtype=bool)], np.arange(6) == 5),
}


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
    for part in (~off, off):
        assert np.linalg.norm(predicted[part] - measured[part]) <= tolerance * np.linalg.norm(measured[part]), (
            predicted, measured)


def _gram(x):
    """Per-entry second moments over the samples and trailing features: (positions, positions)."""
    return (torch.einsum("np...,nq...->pq", x, x) / (x.shape[0] * x[0, 0].numel())).numpy()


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
    _assert_close(rows.query(lam, key_variance, value_variance), _gram(dq))
    dk = torch.einsum("nts,ntc->nsc", score_gradient(value_factor), _correlated(np.linalg.cholesky(query_cov), gen, c))
    predicted = dataclasses.replace(rows, values=values).source(lam * query_cov)
    assert np.abs(predicted[np.flatnonzero(constant)]).sum() > 0
    _assert_close(predicted, _gram(dk))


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
        _assert_close(attend_output_correlation(visible, score_rms, value_corr, constant),
                      measured / np.sqrt(np.outer(np.diag(measured), np.diag(measured))))
        _assert_close(attend_value_covariance(visible, score_rms, lam, constant), _gram(torch.einsum("nts,ntc->nsc", p, g)))
        between = torch.einsum("nsc,nqc->sq", torch.einsum("nts,ntc->nsc", p, g), torch.einsum("nts,ntc->nsc", p2, g2))
        _assert_close(attend_between_sequence_covariance(visible, score_rms, lam / 2, constant),
                      between.numpy() / (2 * SAMPLES))
        energy, overlap = weight_moments(visible, score_rms, constant=constant)
        np.testing.assert_allclose(energy, (p ** 2).sum(-1).mean(0).numpy(), rtol=0.01)
        mean = p.mean(0).numpy()
        np.testing.assert_allclose(overlap[~np.eye(queries, dtype=bool)], (mean @ mean.T)[~np.eye(queries, dtype=bool)],
                                   rtol=0.01)


def test_a_sink_is_a_dropped_constant_slot():
    """`weight_moments` with a sink logit reads the same moment tables (a constant slot of logit c whose weight is
    dropped): E Sum p^2 and the overlaps of the visible weights against the executed sink softmax."""
    visible = Visibility("causal").mask(4, 4)
    score_rms = np.full(4, 1.5)
    with torch.no_grad():
        p = _weights(visible, np.zeros(4, dtype=bool), score_rms, torch.Generator().manual_seed(2), sink=0.7)[1]
    energy, overlap = weight_moments(visible, score_rms, sink=0.7)
    np.testing.assert_allclose(energy, (p ** 2).sum(-1).mean(0).numpy(), rtol=0.01)
    mean = p.mean(0).numpy()
    off = ~np.eye(4, dtype=bool)
    np.testing.assert_allclose(overlap[off], (mean @ mean.T)[off], rtol=0.01)


def test_contract_classifies_operand_positions_by_their_variance():
    """A zero key is a constant key, a zero query a row of score RMS 0; the predicted score RMS averages over every position
    pair, so a row's Gaussian keys sit at sqrt(query share x the nonzero keys' share) of it (here sqrt(4/3 x 5/4), the zero
    query's 0). Equal variances note nothing; unequal nonzero key variances reject."""
    from tensor_engine.primitives.base import UnsupportedFirstStepError
    from tensor_engine.primitives.contract import _score_classes
    from tests.step_constants_cases import _attention_graph

    op = next(op for op in _attention_graph(mask="none", zero_slot=True).ops if op.kind == "contract")
    classes = _score_classes(op, np.array([0.0, 4 / 3, 4 / 3, 4 / 3]), np.array([1.25, 1.25, 1.25, 1.25, 0.0]))
    np.testing.assert_allclose(classes.row_scale, [0.0, *[np.sqrt(4 / 3 * 1.25)] * 3], rtol=1e-12)
    assert classes.constant.tolist() == [False] * 4 + [True]
    assert _score_classes(op, np.ones(4), np.ones(5)) is None
    with pytest.raises(UnsupportedFirstStepError, match=r"heterogeneous nonzero per-position variances of the keys "
                                                        r"\(\[0\.5, 1\.5, 1\.25, 1\.25, 0\.5\] of their mean\): per-key "
                                                        "score scales are not exchangeable"):
        _score_classes(op, np.ones(4), np.array([0.5, 1.5, 1.25, 1.25, 0.5]))
