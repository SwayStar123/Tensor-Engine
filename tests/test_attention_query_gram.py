"""The uniform query Gram pairing under its row law and in the executed backward pass."""
from dataclasses import replace

import numpy as np
import pytest

from tensor_engine import ADAM
from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT
from tensor_engine.primitives import contract, softmax
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.gaussian_input import covariance_moments
from tensor_engine.primitives.keymask import Visibility
from tensor_engine.step_constants import Stat, _total
from tensor_engine.validate import measure_signals_batched
from tests.step_constants_cases import SIGNAL_CASES, SKEWED_TARGETS, _attention_graph, hashed_seeds, predict, sampling_sds


GRAM_CASES = [((24,), None), ((5, 9), None), ((8, 12, 4), 3), ((32, 16), 2)]


@pytest.mark.parametrize("widths,window", GRAM_CASES)
def test_uniform_gram_traces_match_sampled_gaussian_chains(widths, window):
    seq, draws = 8, 16_384
    mask = Visibility("causal") if window is None else Visibility("window", count=window)
    visible = mask.mask(seq, seq)
    rows = softmax.build_score_rows(visible, 0.0, SOFTMAX_BACKWARD_SECOND_MOMENT.formula)
    m = visible.sum(axis=1)
    p = visible / m[:, None]
    j = np.array([np.diag(row) - np.outer(row, row) for row in p])
    rng = np.random.default_rng(602)
    sampled = []
    for _ in range(draws // 256):
        h = rng.standard_normal((256, seq, widths[0])) / np.sqrt(widths[0])
        for n, width in zip(widths, widths[1:]):
            h = h @ rng.standard_normal((256, n, width)) / np.sqrt(width)
        gram = h @ h.swapaxes(-1, -2)
        jr = j @ gram[:, None]
        sampled.append(np.einsum("dtij,duji->dtu", jr, jr))
    sampled = np.concatenate(sampled)

    a, b = covariance_moments(widths)
    expected = rows.uniform_query_traces(a, b)
    singleton = (m == 1)[:, None] | (m == 1)
    assert singleton.any() and not expected[singleton].any() and not sampled[:, singleton].any()
    active = np.triu(~singleton)
    mean = sampled.mean(axis=0)
    comparisons = len(GRAM_CASES) * seq * (seq + 1) // 2
    margin = sampling_sds(draws, comparisons) * sampled.std(axis=0, ddof=1) / np.sqrt(draws)
    np.testing.assert_array_less(np.abs(expected - mean)[active], margin[active])

    trace = j.trace(axis1=1, axis2=2)
    mutant = expected + b * (np.outer(trace / m, trace / m) - np.outer(trace, trace))
    assert np.any(np.abs(mutant - mean)[active] > margin[active])


def test_query_value_source_is_dropped_with_its_key_covariance():
    value = _attention_graph().tensors["x"]
    covariance = np.eye(2)
    g = Stat(1.0, key_uses=covariance, key_source=(value, False))
    visible = Visibility("causal").mask(2, 2)
    rows = softmax.build_score_rows(visible, 0.0, SOFTMAX_BACKWARD_SECOND_MOMENT.formula)
    valued = replace(rows, values=replace(g, rms=2.0).key_uses)
    assert valued.value_source == (value, False)
    assert replace(valued, values=None).value_source is None
    assert replace(rows, values=replace(g, key_uses=covariance).key_uses).value_source is None
    assert replace(rows, values=_total([g, g]).key_uses).value_source is None


def test_rounded_zero_score_rms_does_not_select_the_uniform_law():
    visible = Visibility("causal").mask(2, 2)
    rows = softmax.build_score_rows(visible, [0.0, 1e-4], SOFTMAX_BACKWARD_SECOND_MOMENT.formula)
    assert rows.law.score_rms == (0.0, 0.0) and not rows.uniform


@pytest.mark.parametrize("options,reason", [
    ({"zero_query": True}, None),
    ({}, "rows lack uniform sink-free weights"),
    ({"zero_query": True, "lookup": True}, "lack distinct Gaussian maps of a Gaussian chain"),
    ({"zero_query": True, "zero_slot": True, "mask": "none"}, "rows see constant keys"),
])
def test_query_gram_states_its_law_or_the_reason_for_dropping_the_term(options, reason):
    _, base, seq = SIGNAL_CASES["T4"]
    result = predict(_attention_graph(**options), ADAM, {**base, "vocab": 4}, {}, 4, seq)
    assert (softmax.QUERY_SHARED_INPUT in result.stated) == (reason is None)
    omissions = [s.statement for s in result.stated if "drops the shared-input Gram term because" in s.statement]
    if reason is None:
        assert not omissions
    else:
        assert len(omissions) == 1 and reason in omissions[0]


def test_uniform_query_gram_refuses_between_sequence_cotangent_covariance():
    _, base, seq = SIGNAL_CASES["T4"]
    """The refusal is confined to the uses whose gradients pass the scores (`StepConstants.refused`)."""
    constants = predict(_attention_graph(zero_query=True), ADAM, base, {}, 4, seq, data=SKEWED_TARGETS)
    assert set(constants.refused) == {("W_q", 0), ("W_k", 0)} and set(constants.params) == {("W_v", 0), ("W_out", 0)}
    assert all(isinstance(why, UnsupportedFirstStepError) and "uniform query Gram pairing requires zero "
               "between-sequence cotangent covariance" in str(why) for why in constants.refused.values())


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
