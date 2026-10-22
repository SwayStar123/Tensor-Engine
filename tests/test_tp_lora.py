"""LoRA in the Tensor Programs limit: a fixed-dimension CLT output (A x, rank fixed) is a random variable of the limit.

A's init makes A x an O(1) Gaussian fluctuation whose LLN limit is 0. Dropping it (the LLN-only limit, `fluctuations=False`)
freezes every adapter: B's first gradient and A's vanish. Keeping it (the default) makes the adapters train in the limit;
the sampled fluctuation is checked against explicit finite-width computations, and the engine's rules against the limit."""
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.onset import orders
from tensor_engine.tp.compare import STEP_QUANTITIES, compare, width_exp
from tensor_engine.tp.finite import finite_trace, rms
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.subleading import SubleadingUndefined, finite_width_rms, transient_weight
from tensor_engine.tp.series import Series

from .tp_models import lora_block, lora_stack

BASE = {"in": 8, "hidden": 16, "rank": 8, "out": 8}
TOKENS = torch.arange(8)[:, None]
TARGETS = torch.tensor([[1], [2], [4], [7], [0], [3], [5], [6]])


def _block():
    g = lora_block()
    d = derive_for(g, ADAM)
    return g, d, parameterize(d, ADAM)


def test_the_lln_only_limit_never_moves_the_adapters():
    g, d, rules = _block()
    trace = LimitModel(g, d, rules, ADAM, BASE, base_lr=0.02, base_eps=None, virtual=64, fluctuations=False) \
        .train(TOKENS, TARGETS, 3)
    assert all(v is None for step in trace.updates for v in step.values())
    assert trace.values[3][("B", 0)].is_zero


def test_the_adapters_move_in_the_limit():
    """A's CLT init n^-1/2 times the n-term sum is O(1); B's first step is Theta(1) (sign-like), A's first step is
    exactly zero (B = 0) and from the second step A moves by the engine's n^-1."""
    g, d, rules = _block()
    trace = LimitModel(g, d, rules, ADAM, BASE, base_lr=0.02, base_eps=None, virtual=64, sample=256) \
        .train(TOKENS, TARGETS, 3)
    assert trace.values[0][("A", 0)].lead == 0 and trace.values[1][("B", 0)].lead == 0
    assert trace.updates[0]["A__0"] is None and trace.updates[0]["B__0"][0] == 0
    assert trace.updates[1]["A__0"][0] == Fraction(-1) and trace.updates[1]["B__0"][0] == 0


def test_subleading_prediction_requires_a_computed_clt_term():
    with pytest.raises(SubleadingUndefined, match=r"no n\^-1/2 correction"):
        finite_width_rms(Series.of(torch.ones(3), 0), (4, 16))


@pytest.mark.slow
def test_step_two_to_four_finite_width_curve_uses_the_decaying_transient():
    """Pre-registered: the represented CLT transient is ~1/k and is needed for the shipped finite-width path."""
    g = lora_stack()
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    base = {"vocab": 8, "d_model": 16, "rank": 2}
    widths = (4, 8, 16)
    corrected_errors, leading_errors, weights = [], [], {2: [], 3: [], 4: []}
    actual_by_point = {(width, step): [] for width in widths for step in range(2, 5)}
    predicted_by_point = {(width, step): [] for width in widths for step in range(2, 5)}
    leading_by_point = {(width, step): [] for width in widths for step in range(2, 5)}
    for seed in range(3):
        limit = LimitModel(g, d, rules, ADAM, base, {"stream": 2}, base_lr=0.02, base_eps=None,
                           virtual=64, sample=256, seed=seed).train(TOKENS[:4], TARGETS[:4], 4)
        finite = {width: finite_trace(g, d, rules, ADAM, base, {"width": width}, TOKENS[:4], TARGETS[:4], 4,
                                      base_depth={"stream": 2}, base_lr=0.02, base_eps=None, seed=seed)
                  for width in widths}
        for step in range(2, 5):
            delta = limit.values[step][("W_up_B", 1)] - limit.values[step - 1][("W_up_B", 1)]
            weights[step].append(transient_weight(delta))
            corrected = finite_width_rms(delta, widths)
            leading = finite_width_rms(delta, widths, corrected=False)
            for width, corrected_value, leading_value in zip(widths, corrected, leading):
                actual = rms(finite[width]["values"][step][("W_up_B", 1)] -
                             finite[width]["values"][step - 1][("W_up_B", 1)])
                actual_by_point[width, step].append(actual)
                predicted_by_point[width, step].append(corrected_value)
                leading_by_point[width, step].append(leading_value)
    for point, actual in actual_by_point.items():
        spread = np.std(actual, ddof=1)
        assert spread > 0, point
        corrected_error = abs(np.mean(predicted_by_point[point]) - np.mean(actual))
        leading_error = abs(np.mean(leading_by_point[point]) - np.mean(actual))
        corrected_errors.append(corrected_error / spread)
        leading_errors.append(leading_error / spread)
    scaled = {step: step * np.mean(value) for step, value in weights.items()}
    assert max(scaled.values()) / min(scaled.values()) < 1.45, scaled
    assert np.mean(corrected_errors) < 2.5, corrected_errors
    assert np.mean(leading_errors) > 1.5
    assert np.mean(corrected_errors) < np.mean(leading_errors)


@pytest.mark.slow
def test_scale_epsilon_exposes_zero_init_adapter_stack_eps_dominated_steps():
    """With scale-aware epsilon, B's first gradient and A's later gradient remain visible below the damping order."""
    g = lora_stack()
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    trace = LimitModel(g, d, rules, ADAM, {"vocab": 8, "d_model": 16, "rank": 2}, {"stream": 2},
                       base_lr=0.02, base_eps=1.0, virtual=64, sample=64).train(TOKENS[:4], TARGETS[:4], 2)
    for name in ("W_up", "W_down"):
        assert trace.updates[0][f"{name}_A__0"] is None
        assert trace.updates[0][f"{name}_B__0"][0] == Fraction(-1, 2)
        assert trace.updates[1][f"{name}_A__0"][0] == Fraction(-3, 2)


@pytest.fixture(scope="module")
def second_moments():
    """{(tensor, step): (limit's squares over seeds, finite width's)} of RMS^2: the limit with its sampled fixed-dimension
    Gaussian against explicit width-512 training."""
    g, d, rules = _block()
    steps, out = 3, {}
    for seed in range(20):
        trace = LimitModel(g, d, rules, ADAM, BASE, base_lr=0.02, base_eps=None, virtual=64, sample=256, seed=seed) \
            .train(TOKENS, TARGETS, steps)
        finite = finite_trace(g, d, rules, ADAM, BASE, {"width": 32.0}, TOKENS, TARGETS, steps, base_lr=0.02,
                              base_eps=None, seed=seed)
        for name in ("A", "B", "y"):
            for t in range(1, steps + 1):
                lim, fin = out.setdefault((name, t), ([], []))
                lim.append(trace.values[t][(name, 0)].value_rms(32) ** 2)
                fin.append(rms(finite["values"][t][(name, 0)]) ** 2)
    return {k: (np.array(a), np.array(b)) for k, (a, b) in out.items()}


@pytest.mark.parametrize("name", ["A", "B", "y"])
def test_the_sampled_fluctuation_matches_finite_width(second_moments, name):
    """Second moments of A's output, the adapter's output B(A x) and the block's output, averaged over seeds (a rank-8 x
    8-example Gaussian is shared by every coordinate, so the seeds are what average): within 4 standard errors."""
    for t in (1, 2, 3):
        a, b = second_moments[(name, t)]
        sem = (a.var() / len(a) + b.var() / len(b)) ** 0.5
        assert abs(a.mean() - b.mean()) < 4 * sem + 0.03 * b.mean(), (name, t, a.mean(), b.mean(), sem)


def _stack_rows(opt, steps, lr):
    """Limit rows paired with their step-specific engine predictions."""
    g = lora_stack()
    d = derive_for(g, opt)
    assert d.issues == [] and d.params["W_up_A"].sigma.get("width") == -1
    ahead = orders(d, opt, damping=False)
    rows = compare(g, d, parameterize(d, opt), opt, {"vocab": 8, "d_model": 16, "rank": 2}, TOKENS[:4], TARGETS[:4],
                   steps, base_depth={"stream": 2}, base_lr=lr, base_eps=None, virtual=64, sample=256)
    checked, excluded = [], []
    for r in rows:
        if r.quantity in STEP_QUANTITIES:
            quantity, shift = STEP_QUANTITIES[r.quantity]
            pair = (r, width_exp(ahead.at(quantity, r.name, r.step - shift)))
            (excluded if r.name in ("tokens", "stream") else checked).append(pair)
    return ahead, checked, excluded


def _assert_representative_stream_exclusions(excluded):
    """Pin the rows omitted because ``stream`` records the frozen layer-0 embedding, not a typical stack layer."""
    assert all(r.name in ("tokens", "stream") for r, _ in excluded)
    assert all(r.verdict == "agree" for r, _ in excluded if r.name == "tokens")
    assert all(r.verdict == "agree" for r, _ in excluded if r.quantity != "delta")
    stream_delta = [(r, predicted) for r, predicted in excluded if r.name == "stream" and r.quantity == "delta"]
    assert stream_delta
    assert all(r.tp is None and r.coef == 0 and "exactly zero" in r.verdict for r, _ in stream_delta)
    assert all(predicted is not None for _, predicted in stream_delta)


def test_engine_agrees_with_the_limit_on_a_lora_stack():
    """Adam limit rows match step-specific onset orders."""
    ahead, rows, excluded = _stack_rows(ADAM, 4, 0.02)
    _assert_representative_stream_exclusions(excluded)
    assert [str(r) for r, predicted in rows if r.tp != predicted] == []
    assert {r.step for r, _ in rows if r.verdict != "agree"} == {1}
    assert {ahead.first("delta", t) for t in ("W_up_B", "W_down_B", "W_up_A", "W_down_A", "unembed")} == {2}
    assert width_exp(ahead.at("delta", "unembed", 1)) == Fraction(-1, 2)
    assert width_exp(ahead.at("delta", "W_up_A", 1)) == -1


def test_sgd_stack_stays_at_its_saddle_deficit():
    """SGD LoRA orders retain their fixed-step saddle deficit."""
    ahead, rows, excluded = _stack_rows(SGD, 6, 0.5)
    _assert_representative_stream_exclusions(excluded)
    assert [str(r) for r, predicted in rows if r.tp != predicted] == []
    assert all(ahead.first("update", p) is None for p in ("W_up_A", "W_up_B", "W_down_A", "W_down_B"))
    updates = sorted((r.step, r.tp, r.coef) for r, _ in rows if r.quantity == "update" and r.name == "W_up_B")
    assert {tp for _, tp, _ in updates} == {Fraction(-1, 2)}
    coefs = [c for _, _, c in updates]
    assert all(b > a for a, b in zip(coefs, coefs[1:])), coefs
