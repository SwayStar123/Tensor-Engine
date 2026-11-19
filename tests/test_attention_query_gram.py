"""The uniform query Gram pairing under its row law and in the executed backward pass."""
import numpy as np
import pytest

from tensor_engine import ADAM
from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT
from tensor_engine.primitives import contract, softmax
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.keymask import Visibility
from tensor_engine.validate import measure_signals_batched
from tests.step_constants_cases import SIGNAL_CASES, SKEWED_TARGETS, _attention_graph, hashed_seeds, predict, sampling_sds


def test_uniform_gram_pairs_include_disjoint_rows_and_zero_singletons():
    visible = Visibility("window", count=3).mask(8, 8)
    rows = softmax.build_score_rows(visible, 0.0, SOFTMAX_BACKWARD_SECOND_MOMENT.formula)
    p = visible / visible.sum(axis=1, keepdims=True)
    j = np.array([np.diag(row) - np.outer(row, row) for row in p])
    a, b = 1.125, 0.25
    trace = j.trace(axis1=1, axis2=2)
    expected = (a + b) * np.einsum("tij,uji->tu", j, j) + b * np.outer(trace, trace)
    gram = rows.uniform_query_traces(a, b)
    np.testing.assert_allclose(gram, expected, rtol=1e-14, atol=0.0)
    assert not gram[0].any() and gram[2, 5] > 0 and not (visible[2] & visible[5]).any()


def test_rounded_zero_score_rms_does_not_select_the_uniform_law():
    visible = Visibility("causal").mask(2, 2)
    rows = softmax.build_score_rows(visible, [0.0, 1e-4], SOFTMAX_BACKWARD_SECOND_MOMENT.formula)
    assert rows.law.score_rms == (0.0, 0.0) and not rows.uniform


@pytest.mark.parametrize("options,applies", [({"zero_query": True}, True), ({}, False),
                                           ({"zero_query": True, "lookup": True}, False)])
def test_uniform_query_gram_is_stated_only_on_its_law(options, applies):
    _, base, seq = SIGNAL_CASES["T4"]
    result = predict(_attention_graph(**options), ADAM, {**base, "vocab": 4}, {}, 4, seq)
    assert (softmax.QUERY_SHARED_INPUT in result.stated) == applies


def test_uniform_query_gram_refuses_between_sequence_cotangent_covariance():
    _, base, seq = SIGNAL_CASES["T4"]
    with pytest.raises(UnsupportedFirstStepError, match="uniform query Gram pairing requires zero "
                       "between-sequence cotangent covariance"):
        predict(_attention_graph(zero_query=True), ADAM, base, {}, 4, seq, data=SKEWED_TARGETS)


@pytest.mark.slow
@pytest.mark.parametrize("case", ["T4", "T8", "window3_T8"])
@pytest.mark.parametrize("width", [8, 32])
def test_uniform_query_gram_matches_executed_output_gradient(case, width, monkeypatch):
    options, base, seq = SIGNAL_CASES[case]
    base = {**base, "width": width}
    graph = _attention_graph(**options, zero_query=True, readout_scale=1 / 256)
    batch = 4
    prediction = predict(graph, ADAM, base, {}, batch, seq)
    assert softmax.QUERY_SHARED_INPUT in prediction.stated
    predicted = prediction.backward["W_q"][-1]

    seeds = hashed_seeds(10_000, 18)
    signals = measure_signals_batched(graph, ADAM, base, {}, batch=batch, seq=seq, seeds=seeds)["W_q"][0]
    executed = (signals ** 2).mean(axis=(1, 2, 3))
    mean = executed.mean()
    margin = sampling_sds(len(seeds), 6) * executed.std(ddof=1) / np.sqrt(len(seeds))

    c, d = base["classes"], base["head"]
    visible = Visibility("window", count=options["window"]) if "window" in options else Visibility("causal")
    m = visible.mask(seq, seq).sum(axis=1)
    logits_ms = prediction.forward[graph.loss_inputs[0].name][-1].rms ** 2
    # For m >= 2, the population/target-noise ratio is bounded by c/(4m) times the energy-weighted squared Frobenius
    # norm of the composed readout and value maps. The input mean is independent of its centred Gram, softmax is
    # 1/2-Lipschitz, and weighting by the target-noise energy adds 2 to each map's Frobenius chi-square degrees of freedom.
    population_bound = c * (c * d + 2) * (d * width + 2) * logits_ms / (8 * d * width * np.mean(1 / m))
    noise_ms = (c - 1) / (c * prediction.loss_rows) ** 2
    noise_fraction = noise_ms / prediction.loss_gradient_ms
    # Both the predicted and executed population terms add nonnegative energy to the exact target-noise term.
    allowance = predicted * max(1 - noise_fraction, noise_fraction * population_bound)

    def check(value):
        assert abs(value - mean) <= margin + allowance, (value / mean, margin / mean, allowance / mean)

    check(predicted)
    monkeypatch.setattr(contract, "shared_map_input", lambda *args: None)
    mutant = predict(graph, ADAM, base, {}, batch, seq).backward["W_q"][-1]
    assert mutant < mean
    with pytest.raises(AssertionError):
        check(mutant)
