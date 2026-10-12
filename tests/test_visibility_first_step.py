import numpy as np
import pytest

from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT
from tensor_engine.primitives.attend import (attend_across, attend_moments, attend_out, attend_output_correlation,
                                             attend_overlap, attend_value_covariance)
from tensor_engine.primitives.keymask import Visibility
from tensor_engine.primitives.sink_softmax import visible_weight_moments
from tensor_engine.primitives.softmax import softmax_backward_energy, softmax_forward_energy


def test_restricted_softmax_energies_use_each_rows_visible_keys():
    visibility = Visibility("window", count=2)
    # At zero scores the four rows see 1, 2, 2, 2 keys.
    assert softmax_forward_energy(4, 0.0, visibility) == pytest.approx((1.0 + 3 / 2) / 4)
    assert softmax_backward_energy(4, 0.0, SOFTMAX_BACKWARD_SECOND_MOMENT.formula, visibility) == pytest.approx(3 / 16)


def test_sink_energy_includes_the_dropped_denominator_slot():
    visibility = Visibility("none").with_sink(0.0)
    energy, overlap = attend_moments(3, 0.0, visibility)
    assert energy == pytest.approx(np.full(3, 3 / 16))
    assert overlap == pytest.approx(np.full((3, 3), 3 / 16))
    assert softmax_backward_energy(3, 0.0, SOFTMAX_BACKWARD_SECOND_MOMENT.formula, visibility) == pytest.approx(33 / 256)


def test_visibility_attention_correlations_match_zero_score_reference():
    visibility = Visibility("window", count=2)
    weights = np.array([[1, 0, 0, 0], [1 / 2, 1 / 2, 0, 0], [0, 1 / 2, 1 / 2, 0],
                        [0, 0, 1 / 2, 1 / 2]])
    covariance = weights @ weights.T
    expected = covariance / np.sqrt(np.outer(np.diag(covariance), np.diag(covariance)))
    corr = attend_output_correlation(4, 0.0, np.eye(4), visibility)
    assert corr == pytest.approx(expected)
    assert corr == pytest.approx(corr.T)
    assert np.linalg.eigvalsh(corr).min() >= -1e-12
    assert np.abs(corr).max() <= 1.0 + 1e-12


def test_sink_attention_covariances_use_visible_weight_mass():
    visibility = Visibility("none").with_sink(0.0)
    corr = attend_output_correlation(3, 0.0, np.eye(3), visibility)
    assert corr == pytest.approx(np.ones((3, 3)))
    assert corr == pytest.approx(corr.T)
    assert np.linalg.eigvalsh(corr).min() >= -1e-12
    assert np.abs(corr).max() <= 1.0 + 1e-12
    assert attend_value_covariance(3, 0.0, np.eye(3), visibility) == pytest.approx(np.full((3, 3), 3 / 16))


def test_block_empty_rows_are_sink_only_or_explicitly_unsupported():
    visibility = Visibility("blocks", block=2)
    with pytest.raises(ValueError, match="empty row without a sink"):
        softmax_forward_energy(4, 0.0, visibility)
    with pytest.raises(ValueError, match="empty row without a sink"):
        softmax_backward_energy(4, 0.0, SOFTMAX_BACKWARD_SECOND_MOMENT.formula, visibility)
    with pytest.raises(ValueError, match="empty row without a sink"):
        attend_output_correlation(4, 0.0, np.eye(2), visibility)

    sink = visibility.with_sink(0.0)
    assert softmax_forward_energy(4, 0.0, sink) == pytest.approx(1 / 8)
    assert softmax_backward_energy(4, 0.0, SOFTMAX_BACKWARD_SECOND_MOMENT.formula, sink) == pytest.approx(1 / 32)
    expected_corr = np.zeros((4, 4))
    expected_corr[2:, 2:] = 1.0
    assert attend_output_correlation(4, 0.0, np.eye(2), sink) == pytest.approx(expected_corr)
    assert attend_value_covariance(4, 0.0, np.eye(4), sink) == pytest.approx(np.array([[1 / 2, 0], [0, 0]]))
    assert attend_overlap(4, 0.0, sink) == pytest.approx(1 / 6)


def test_sink_only_block_rows_have_defined_zero_correlations():
    visibility = Visibility("blocks", block=2).with_sink(0.0)
    rms, rho = attend_out(4, 0.0, 1.0, 0.0, visibility)
    assert rms == pytest.approx(1 / np.sqrt(8))
    assert rho == pytest.approx(1 / 6)
    assert attend_across(4, 0.0, 0.0, visibility) == 0.0
    assert np.isfinite((rms, rho, attend_across(4, 0.0, 0.0, visibility))).all()


def test_sink_shared_values_use_exact_visible_mass_at_zero_scores():
    visibility = Visibility("none").with_sink(0.0)
    rms, rho = attend_out(3, 0.0, 1.0, 0.5, visibility)
    assert rms == pytest.approx(np.sqrt(3 / 8))
    assert rho == pytest.approx(1.0)
    assert attend_across(3, 0.0, 0.5, visibility) == pytest.approx(0.75)


def test_sink_shared_value_moments_match_nonzero_score_monte_carlo():
    samples, seq_len, score_rms, value_rho = 150_000, 3, 0.7, 0.4
    rng = np.random.default_rng(12)

    def weights():
        scores = rng.normal(scale=score_rms, size=(samples, seq_len, seq_len))
        exp = np.exp(scores)
        return exp / (exp.sum(axis=-1, keepdims=True) + 1.0)

    common = rng.normal(size=(samples, 1))
    values_a = np.sqrt(value_rho) * common + np.sqrt(1 - value_rho) * rng.normal(size=(samples, seq_len))
    values_b = np.sqrt(value_rho) * common + np.sqrt(1 - value_rho) * rng.normal(size=(samples, seq_len))
    out_a = np.einsum("ntk,nk->nt", weights(), values_a)
    out_b = np.einsum("ntk,nk->nt", weights(), values_b)

    expected_rms, expected_rho = attend_out(seq_len, score_rms, 1.0, value_rho,
                                            Visibility("none").with_sink(0.0))
    actual_rms = np.sqrt(np.mean(out_a ** 2))
    within = np.corrcoef(out_a, rowvar=False)
    actual_rho = (within.sum() - np.trace(within)) / (seq_len * (seq_len - 1))
    scale_a = np.sqrt(np.mean(out_a ** 2, axis=0))
    scale_b = np.sqrt(np.mean(out_b ** 2, axis=0))
    across = (out_a.T @ out_b / samples) / np.outer(scale_a, scale_b)

    assert actual_rms == pytest.approx(expected_rms, abs=0.006)
    assert actual_rho == pytest.approx(expected_rho, abs=0.006)
    assert across.mean() == pytest.approx(
        attend_across(seq_len, score_rms, value_rho, Visibility("none").with_sink(0.0)), abs=0.006)


def test_visible_weight_moments_include_sink_mass():
    energy, mean, pair = visible_weight_moments(2, 0.0, 0.0)
    assert energy == pytest.approx(2 / 9)
    assert mean == pytest.approx(1 / 3)
    assert pair == pytest.approx(1 / 9)


def test_step_constants_propagates_window_value_gradient_kernel():
    from tensor_engine import ADAM, Graph
    from tests.test_step_constants import predict

    graph = Graph()
    width = graph.dim("width", width=1)
    head = graph.dim("head")
    classes = graph.dim("classes")
    h = graph.linear(graph.input("x", graph.dim("features"), encoding="dense"), width, "W_in")
    q = graph.linear(h, head, "W_q")
    k = graph.linear(h, head, "W_k")
    values = graph.linear(h, head, "W_v")
    scores = graph.contract(q, k, over=head, name="scores")
    masked = graph.keymask(scores, "masked", "window", count=2)
    probs = graph.softmax(masked, "probs", mask="none")
    attended = graph.attend(probs, values, "attended")
    graph.loss(graph.linear(attended, classes, "out"))

    constants = predict(graph, ADAM, {"features": 4, "width": 8, "head": 4, "classes": 3},
                        {"width": 1}, batch=2, seq=4)
    loss_uses = constants.params[("out", 0)].law.delta.uses
    score_rms = constants.forward["masked"][0].rms
    covariance = attend_value_covariance(4, score_rms, loss_uses.within, Visibility("window", count=2))
    scale = np.sqrt(np.diag(covariance))
    expected = np.divide(covariance, np.outer(scale, scale), out=np.zeros_like(covariance),
                         where=np.outer(scale, scale) > 0)
    actual = constants.params[("W_v", 0)].law.delta.uses.within
    assert actual == pytest.approx(expected)
    assert actual != pytest.approx(loss_uses.within)
