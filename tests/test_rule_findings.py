"""Decisions on the open rule findings (todo P2.13-15), each with a numeric check on the shipped path (CPU, float64,
fixed seeds); verdicts and numbers in docs/findings_log.md, 2026-10-29. Sections: 1 softmax / sharp attention,
2 contract backward at init, 3 norm radial share, 4 gain / lerp grown terms (the derivation grid:
`test_rule_findings_grid.py`), 5 positions sum and batch noise, 6 batch / token eps, 7 concat part sizes.
"""
import functools
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import (ADAM, MUON, SGD, EngineOptimizer, Graph, Mono, TrainingScale, calculus, derive_for,
                           parameterize, rules as R, solve, torch_ops, validate)
from tensor_engine.assumptions import (CONTRACTED_CONCAT_AXIS, INPUT_PROPORTIONAL_UPDATE, PER_TOKEN_POSITIONS,
                                       REPRESENTATIVE_SELECTION, Assumptions, GradientScale, NotMaximal)
from tensor_engine.errors import DerivationError
from tensor_engine.onset import orders
from tensor_engine.calculus import Elementwise, transform_rule_data
from tensor_engine.claims import CONTRACT_BACKWARD_KEYS, GAIN_DELTA, LERP_DELTA, SDE_MOMENT_CANDIDATE
from tensor_engine.claims.core import gradient_of
from tensor_engine.exponents import mono_max, mono_min
from tensor_engine.grades import MARK
from tensor_engine.graph import Dim, Tensor, total_size
from tensor_engine.param_geometry import param_geometry
from tensor_engine.model_zoo.models import attention_block, deep_transformer, mlp
from tensor_engine.primitives.attend import attend
from tensor_engine.primitives.contract import Contract
from tensor_engine.primitives.gain import Gain
from tensor_engine.primitives.lerp import Lerp
from tensor_engine.primitives.softmax import Softmax, causal_softmax, softmax
from tensor_engine.sde import matched_horizon, schedule
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.validate import conformance, fired, off, powered_seeds
from tests import bands
from tests import references as ref
from tests.cached import copied
from tests.known_misses import listed
from tests.plants.engine import read_mean_zero
from tests.slope_null import LEVEL, SETS, Mean, alone, fresh, log_slope, misses, predicted

pytestmark = pytest.mark.usefixtures("one_thread")


DT = torch.float64


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _rms(t: torch.Tensor) -> float:
    return float(t.pow(2).mean().sqrt())


@copied
def _derived(make, optimizer, args: tuple = (), training: TrainingScale | None = None,
             assumptions: Assumptions = Assumptions(), init_independent_of: tuple[str, ...] = ()):
    """(graph, derivation, rules) of ``make(*args)``, a fresh copy per call. Under a monkeypatched rule call
    ``_derived.__wrapped__`` (the cache would return the unpatched derivation)."""
    graph = make(*args)
    d = derive_for(graph, optimizer, assumptions, init_independent_of)
    return graph, d, parameterize(d, optimizer, training=training)


# ----- 1. softmax derivative (and under sharp attention) --------------------------------------------------------------

def _attention_op(kind: str):
    (op,) = [op for op in attention_block().ops if op.kind == kind]
    return op


def _softmax_gain() -> float:
    """The softmax rule's backward gain along its keys (`attention_block`'s scores; rule: v - keys)."""
    (gain,) = R.backward(_attention_op("softmax"), [Mono()], Mono(), None, None, Assumptions())
    return float(gain.get("seq"))


def _softmax_vjp(s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Backward map of causal_softmax for one batch of rows (torch autograd), (T, T) -> (T, T)."""
    s = s.clone().view(1, *s.shape).requires_grad_(True)
    (ds,) = torch.autograd.grad(causal_softmax(s), s, v.view(1, *v.shape))
    return ds[0]


def test_softmax_derivative_bounded_by_largest_weight_for_any_scores():
    """sum dS^2 <= (max p)^2 sum v^2 and >= (min p)^2 sum (v - mean v)^2 over each row's unmasked keys, for
    scores of any size (including sharp rows): the stronger, provable form of softmax_derivative."""
    T = 48
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    for seed, scale in enumerate([0.0, 1.0, 3.0, 10.0]):
        g = _gen(seed)
        s = torch.randn(T, T, generator=g, dtype=DT) * scale
        v = torch.randn(T, T, generator=g, dtype=DT) * mask
        ds = _softmax_vjp(s, v)
        p = causal_softmax(s.view(1, T, T))[0]
        count = mask.sum(1)
        total = ds.pow(2).sum(1)
        p_max = p.max(1).values
        p_min = p.masked_fill(~mask, math.inf).min(1).values
        centred = (v - v.sum(1, keepdim=True) / count[:, None]) * mask
        assert bool((total <= p_max ** 2 * v.pow(2).sum(1) * (1 + 1e-12)).all())
        assert bool((total >= p_min ** 2 * centred.pow(2).sum(1) * (1 - 1e-12)).all())
        assert float(ds[~mask].abs().sum()) == 0.0   # masked keys get no gradient


def test_softmax_derivative_scale_is_inverse_keys_for_bounded_scores():
    """Scores bounded in [-M, M] (any v): RMS(J v) / RMS(v) at the softmax rule's gain (v - keys), within e^{2M}."""
    Ks, M = [64, 256, 1024, 4096], 1.0
    measured = {}
    for v_kind in ("random", "top"):
        slopes = []
        for k in range(SETS):
            ys = []
            for K in Ks:
                g = _gen(K + 7919 * k)
                s = (torch.rand(K, generator=g, dtype=DT) * 2 - 1) * M
                p = torch.softmax(s, 0)
                v = torch.randn(K, generator=g, dtype=DT) if v_kind == "random" else (p == p.max()).to(DT)
                jv = p * (v - (p * v).sum())
                ys.append(float(jv.pow(2).mean().sqrt() / v.pow(2).mean().sqrt()))
            assert all(math.exp(-4 * M) / 2 <= y * K <= math.exp(2 * M) for y, K in zip(ys, Ks)), ys
            slopes.append(log_slope(Ks, ys))
        measured[v_kind] = Mean.of(slopes)
    assert not misses(measured, dict.fromkeys(measured, _softmax_gain()))


def test_sharp_attention_breaks_inverse_keys():
    """A score range growing like log K (one key boosted by log K: p_top = K / (2K - 1) = Theta(1)) is what makes the
    derivative O(v) for v on the top key: exactly p_top sqrt((1 - p_top)^2 + (K - 1) / (2K - 1)^2), which tends to 1/4
    (K^0), where the rule reads K^-1. Exponents of the scores cannot see this (log K = K^0)."""
    for K in [64, 256, 1024, 4096]:
        s = torch.zeros(K, dtype=DT)
        s[0] = math.log(K)
        p = torch.softmax(s, 0)
        v = torch.zeros(K, dtype=DT)
        v[0] = 1.0
        jv = p * (v - (p * v).sum())
        top = K / (2 * K - 1)
        exact = top * math.sqrt((1 - top) ** 2 + (K - 1) / (2 * K - 1) ** 2)
        assert float(jv.pow(2).mean().sqrt() / v.pow(2).mean().sqrt()) == pytest.approx(exact, rel=1e-12), K
    assert _softmax_gain() != 0             # the rule's K^-1, not the limit's K^0


def _quadratic_form_rel(p: torch.Tensor, samples: int, tests: int) -> float:
    """Relative half-width of the mean over ``samples`` i.i.d. N(0, I) draws v of |J v|^2, J = diag(p) - p p^T: a
    quadratic form v^T J^2 v of mean tr J^2, variance 2 tr J^4 and third cumulant 8 tr J^6."""
    jac = torch.diag(p) - torch.outer(p, p)
    square = jac @ jac
    trace = float(jac.pow(2).sum())
    kurtosis = 1 + 2 * float(square.pow(2).sum()) / trace ** 2
    sixth = 8 * float(torch.trace(square @ square @ square)) / trace ** 3 + 3 * kurtosis - 2
    return bands.second_moment_rel(samples, kurtosis, tests, sixth=sixth)


def test_softmax_derivative_gain_is_set_by_effective_keys():
    """sum_k (J v)_k^2 = sum_k p_k^2 (v_k - <p, v>)^2, so for v with i.i.d. entries of variance 1 independent of p,
    E sum (J v)^2 = S2 - 2 S3 + S2^2 (S_n = sum p^n): the per-entry gain RMS(J v) / RMS(v) is ~ (S2 / K)^(1/2). The
    measured slope follows it: spread (S2 ~ 1/K), the formula's limit being the rule's gain; a Theta(1) top weight
    (S2 = Theta(1)) rejecting the rule."""
    Ks, samples, gaps = [64, 256, 1024], 4000, (0.0, 1.0)
    tests = len(gaps) * len(Ks) * SETS       # one band per (gap, K, seed set)
    rule = _softmax_gain()
    for gap in gaps:       # top key's score lead: gap * ln K (p_top -> 1/2 at gap 1)
        slopes, formula = [], []
        for k in range(SETS):
            ys = []
            for K in Ks:
                s = torch.zeros(samples, 1, K, dtype=DT)
                s[..., 0] = gap * math.log(K)
                s.requires_grad_(True)
                p = softmax(s, "none")                                     # the executed softmax, every key visible
                v = torch.randn(samples, 1, K, generator=_gen(K + 7919 * k), dtype=DT)
                (jv,) = torch.autograd.grad(p, s, v)
                s2, s3 = p.detach()[0, 0].pow(2).sum(), p.detach()[0, 0].pow(3).sum()
                measured = float(jv.pow(2).sum(2).mean())
                assert abs(measured / float(s2 - 2 * s3 + s2 ** 2) - 1) < _quadratic_form_rel(p.detach()[0, 0], samples,
                                                                                            tests), (gap, K)
                ys.append(math.sqrt(measured / K))
                formula.append(math.sqrt(float(s2 - 2 * s3 + s2 ** 2) / K))
            slopes.append(log_slope(Ks, ys))
        expected = log_slope(Ks, formula[:len(Ks)])                       # p, so the formula, is the same in every set
        mean = Mean.of(slopes)
        assert mean.conforms(expected), (gap, mean, expected)
        if gap == 0:            # spread: the formula's limit (its 1 / K terms gone) is the rule's gain
            large = (10 ** 6, 10 ** 7, 10 ** 8)
            limit = log_slope(large, [math.sqrt((1 / K - 1 / K ** 2) / K) for K in large])
            assert limit == pytest.approx(rule, abs=1 / large[0]), (limit, rule)
        else:
            assert mean.rejects(rule, at=expected), (gap, mean)


def _incoherent_step(d, name: str, optimizer, axis: str) -> dict:
    """`slope_null.predicted` along ``axis`` for one step of ``name`` alone on a gradient whose sums of independent
    terms cancel (random targets): the engine's step-1 gradient (`onset.orders`), the step growing with it as g^e
    (`Optimizer.noise_powers`) from the gradient its lr is sized at (`Optimizer.step_gradient`)."""
    r = d.params[name]
    e = optimizer.noise_powers(r.param, r.geometry)[0]
    mu = d.scales[name].mu + (orders(d, optimizer).at("grad", name, 1) - optimizer.step_gradient(r)) * e
    return predicted(d, {**alone(d, name), name: replace(d.scales[name], mu=mu, grown=mu)}, axis)


def _sharpen(monkeypatch, gap: float) -> None:
    """Offset key 0's score by gap * ln(visible keys) in every row of every executed softmax (scores laid out
    (batch, queries, keys, ...)). The offset is a constant, not a function of any parameter: it moves p, not the
    gradients' paths."""
    run = Softmax.run

    def offset(self, op, xs, w, ctx):
        s = xs[0]
        bias = torch.zeros(s.shape[1:3], dtype=s.dtype)
        bias[:, 0] = gap * torch.log(torch.arange(1, s.shape[1] + 1, dtype=s.dtype))
        return run(self, op, [s + bias.view(1, *bias.shape, *[1] * (s.dim() - 3))], w, ctx)
    monkeypatch.setattr(Softmax, "run", offset)


_SCORE_PARAMS = ("W_q", "W_k")


def _score_steps(T: int, seed: int, optimizer) -> np.ndarray:
    """Per parameter of `_SCORE_PARAMS`, one step of it alone at its derived lr from the same state and gradient on the
    executed `attention_block` (causal, T positions), over the queries with >= T/2 visible keys: (RMS change of the
    probabilities, RMS change of the attention output, mean sum_k p_k^2)."""
    graph, d, rules = _derived(attention_block, optimizer)
    torch.manual_seed(seed)
    base = {"vocab": 64, "d_model": 16, "heads": 2, "head_dim": 8}
    model = GraphModel(graph, d, rules, Shape(base, {"seq": T / 16, "width": 1}, {})).double()
    groups = param_groups(model, 1e-2, 1e-12, optimizer=optimizer, base_betas=(0.9, 0.99))
    tokens, targets = torch.randint(0, 64, (1, T)), torch.randint(0, 64, (1, T))
    (y,), before = model(tokens, record=True)
    loss_fn([y], targets).backward()
    start = {key: w.detach().clone() for key, w in model.params.items()}
    p, rows = before["probs"][0], slice(T // 2, T)
    visible = torch.ones(T, T, dtype=torch.bool).tril().view(1, T, T, 1).expand_as(p)[:, rows]
    energy = float(p[:, rows].pow(2).sum(2).mean())
    out = []
    for name in _SCORE_PARAMS:
        EngineOptimizer([g for g in groups if g["name"].startswith(name)]).step()
        with torch.no_grad():
            _, after = model(tokens, record=True)
            for key, w in model.params.items():
                w.copy_(start[key])
        out.append((_rms((after["probs"][0] - p)[:, rows][visible]),
                    _rms((after["attn"][0] - before["attn"][0])[:, rows]), energy))
    return np.array(out)


def _regime(optimizer, gap: float, monkeypatch, seeds: int, first: int = 0) -> np.ndarray:
    """`_score_steps` per T in `_TS` and seed (seeds first .. first + seeds - 1, paired across gaps): (T, seed,
    parameter, (dp, dout, sum p^2))."""
    _sharpen(monkeypatch, gap)
    r = np.array([[_score_steps(T, 1000 * seed + T, optimizer) for seed in range(first, first + seeds)] for T in _TS])
    monkeypatch.undo()
    return r


_TS = [32, 64, 128, 256, 512, 1024]


# spread slopes off the engine's beyond their band, measured on held-out seeds (`_regime(ADAM, 0.0, monkeypatch, 12,
# 12)`): `tests/known_misses.py`
SCORE_OFFSETS = listed("rule findings score offsets")


@pytest.mark.parametrize("optimizer, offsets", [(ADAM, SCORE_OFFSETS), (SGD, {})], ids=["adam", "sgd"])
def test_sharp_attention_keeps_the_score_lrs(optimizer, offsets, monkeypatch):
    """Score offsets of 0, 1, 3 ln T on key 0 (spread; sharp; saturated). Delta out_i = Cov_p(Delta s_i, v)
    <= (Var_p Delta s_i Var_p v)^1/2, and a row's gradient mass sum_k |dL/ds_ik| = E_p|g_i . (v_k - out_i)| does not
    grow with sharpness, so neither W_q's nor W_k's step (key 0's self term q_i q_i^T included) exceeds the aligned
    reading the lr is derived from: sharp/spread output slope 0. The alternative (Delta s independent of v) is the
    softmax gain sqrt(S2 ratio), slope ~1/2 from the measured S2: the measured ratio lies below it and rejects it.
    The probabilities' change grows (the per-entry rule under-estimates); saturated falls (lazy). The spread slope is
    the engine's for a step on gradients incoherent over the positions (random targets, `_incoherent_step`: the
    use-mean step's cross-position term, item 5). W_v reads no softmax derivative: not a case."""
    _, d, rules = _derived(attention_block, optimizer)
    assert "spread attention" in {s.name for s in d.stated}
    spread, sharp = (_regime(optimizer, gap, monkeypatch, 12) for gap in (0.0, 1.0))
    saturated = _regime(optimizer, 3.0, monkeypatch, 3).mean(1)
    for i, name in enumerate(_SCORE_PARAMS):
        assert rules[name].lr.get("seq") == 0, name
        spread_i, sharp_i, saturated_i = spread[:, :, i], sharp[:, :, i], saturated[:, i]
        assert spread_i[-1, :, 2].mean() < 0.01 and sharp_i[:, :, 2].min() > 0.1 and saturated_i[:, 2].min() > 0.99
        mean_spread, mean_sharp = spread_i.mean(1), sharp_i.mean(1)
        assert log_slope(_TS, mean_sharp[:, 0] / mean_spread[:, 0]) > 0.3, name
        alternative = log_slope(_TS, np.sqrt(mean_sharp[:, 2] / mean_spread[:, 2]))
        ratio = Mean.of([log_slope(_TS, sharp_i[:, s, 1] / spread_i[:, s, 1]) for s in range(spread_i.shape[1])])
        engine = _incoherent_step(d, name, optimizer, "seq")["delta", "attn"]
        same = 0.0          # the derivation reads no sharpness: sharp and spread share its exponent
        assert ratio.value < alternative, (name, ratio, alternative)
        assert ratio.rejects(alternative, at=same), (name, ratio, alternative)
        assert log_slope(_TS, saturated_i[:, 1] / mean_spread[:, 1]) < -1.25, name
        spread_slope = Mean.of([log_slope(_TS, spread_i[:, s, 1]) for s in range(spread_i.shape[1])])
        assert not misses({name: spread_slope}, {name: engine}, {name: offsets[name]} if name in offsets else {})


# ----- 2. contract backward at init -----------------------------------------------------------------------------------

def _uniform_ds(g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Score gradient at constant scores (uniform causal attention) for output gradient g, values v."""
    T, D = v.shape
    s = torch.zeros(1, T, T, dtype=DT, requires_grad=True)
    out = attend(causal_softmax(s), v.view(1, T, D))
    (ds,) = torch.autograd.grad(out, s, g.view(1, T, D))
    return ds[0]


def test_common_part_constant_over_keys_is_annihilated():
    """softmax rows sum to 0, so a key part m shared by all keys contributes exactly 0 to da_q = sum_k dS_qk b_k:
    keys b_k = m + xi_k give the same da as xi_k alone (the rule's beta < 1 init term over-estimates this case)."""
    T, D = 64, 16
    g = _gen(0)
    grad, v, xi = (torch.randn(T, D, generator=g, dtype=DT) for _ in range(3))
    m = 5 * torch.randn(D, generator=g, dtype=DT)
    ds = _uniform_ds(grad, v)
    assert torch.allclose(ds @ (m + xi), ds @ xi, rtol=0, atol=1e-11)


def _da_ratio(T: int, beta: float, seed: int, D: int = 32) -> float:
    """RMS(da) / (RMS(dP) RMS(b)) over mid rows, tokens uniform over T^beta types (repeated content), keys and values
    from separate tables."""
    g = _gen(seed)
    V = round(T ** beta)
    tok = torch.randint(0, V, (T,), generator=g)
    x = torch.randn(V, D, generator=g, dtype=DT)[tok]
    xv = torch.randn(V, D, generator=g, dtype=DT)[tok]
    wk, wv = (torch.randn(D, D, generator=g, dtype=DT) / D ** 0.5 for _ in range(2))
    b, v = x @ wk, xv @ wv
    grad = torch.randn(T, D, generator=g, dtype=DT)
    da = _uniform_ds(grad, v) @ b
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    mid = slice(T // 4, 3 * T // 4)
    return _rms(da[mid]) / _rms((grad @ v.T)[mask]) / _rms(b)


def _da_gain(beta: Fraction) -> float:
    """da / (dP b) along the keys from the softmax and contract rules at init with the values' coherence ``beta``
    (`Assumptions.value_independence`)."""
    a = Assumptions(gradient_scale=GradientScale.INIT, value_independence=beta)
    (ds,) = R.backward(_attention_op("softmax"), [Mono()], Mono(), None, None, a)
    da, _ = R.backward(_attention_op("contract"), [Mono(), Mono()], ds, None, Mono(), a)
    return float(da.get("seq"))


def test_repeated_content_matches_beta_model():
    """Repeated tokens (K_eff = T^beta, beta = 1/2) with keys and values from separate tables: da relative to dP b at
    the rules' init reading with that beta, rejecting independent positions (beta = 1)."""
    Ts, beta = [64, 256, 1024], Fraction(1, 2)
    mean = Mean.of([log_slope(Ts, [_da_ratio(T, float(beta), seed) for T in Ts]) for seed in range(SETS)])
    assert not misses({"da": mean}, {"da": _da_gain(beta)})
    assert mean.rejects(_da_gain(Fraction(1)), at=_da_gain(beta)), mean


def _attention_query_grad(T: int, D: int, n: int, shared: bool, seed: int, batch: int = 4):
    """dq of one head through the executed ops (q, k, v = x W, contract with factor 1/n, causal softmax, attend), the
    keys' and values' input x (B, T, D), the weights, probabilities and output gradient; ``shared``: v reads x
    (real attention), else an independent table (the null: no key-value correlation)."""
    g = _gen(seed)
    x = torch.randn(batch, T, D, generator=g, dtype=DT)
    xv = x if shared else torch.randn(batch, T, D, generator=g, dtype=DT)
    wq, wk, wv = (torch.randn(D, n, generator=g, dtype=DT) / D ** 0.5 for _ in range(3))
    q = (x @ wq).requires_grad_(True)
    p = causal_softmax(torch_ops.contract(q, x @ wk, 1, 1 / n))
    out = attend(p, xv @ wv)
    grad = torch.randn(out.shape, generator=g, dtype=DT)
    (dq,) = torch.autograd.grad(out, q, grad)
    return dq, x, xv, wk, wv, p.detach(), grad


def test_query_gradient_is_the_attended_cross_covariance():
    """Exact on the executed ops: dq_t = f W_k^T Cov_p_t(x, x_v) W_v g_t, the covariance under row t's weights, for keys
    and values read from one input (x_v = x) and from independent tables (the null)."""
    for shared in (True, False):
        dq, x, xv, wk, wv, p, grad = _attention_query_grad(40, 12, 4, shared, 0, batch=2)
        mean, mean_v = p @ x, p @ xv
        cov = torch.einsum("btk,bki,bkj->btij", p, x, xv) - mean[..., :, None] * mean_v[..., None, :]
        expected = torch.einsum("in,btij,jm,btm->btn", wk, cov, wv, grad) / 4
        assert torch.allclose(dq, expected, rtol=0, atol=1e-12)


def _excess_draws(T: int, D: int, n: int, shared: bool, seeds: range = range(24)) -> tuple[np.ndarray, ...]:
    """Per seed: ms(dq), ms(dq of the null) and T_eff, over the rows past T/2, T_eff = (1 - sum p^2)^2 / sum p^2."""
    rows = slice(T // 2, None)
    ms, null, t_eff = [], [], []
    for seed in seeds:
        dq, *_, p, _ = _attention_query_grad(T, D, n, shared, seed)
        ms.append(float(dq[:, rows].pow(2).mean()))
        null.append(float(_attention_query_grad(T, D, n, False, 1000 + seed)[0][:, rows].pow(2).mean()))
        energy = p[:, rows].pow(2).sum(-1)
        t_eff.append(float(((1 - energy) ** 2 / energy).mean()))
    return np.array(ms), np.array(null), np.array(t_eff)


def _excess(T: int, D: int, n: int, shared: bool) -> tuple[float, float]:
    """(ms(dq) / ms(dq of the null) - 1, mean T_eff / D)."""
    ms, null, t_eff = _excess_draws(T, D, n, shared)
    return ms.mean() / null.mean() - 1, t_eff.mean() / D


@pytest.mark.parametrize("D, T, n", [(16, 64, 8), (16, 256, 8), (32, 256, 8), (16, 128, 4), (16, 128, 16)])
def test_shared_input_excess_is_effective_keys_over_fan_in(D, T, n):
    """Mean square of W_k^T Cov_p(x) W_v g: coherent (1 - sum p^2)^2 |W_k^T W_v g|^2 ~ n/D against the independent
    reading's sum p^2 n (per |g|^2; Var(g.(v_k - vbar)) = (1 - 2 p_k + sum p^2) |g|^2 taken as |g|^2, near-uniform
    rows), so ms(dq) = reading x (1 + T_eff / D): the crossover is T_eff ~ D, the keys' and values' fan-in, whatever
    the head dim n. Band: +-25%, holding the measured spread over these cases."""
    excess, predicted = _excess(T, D, n, True)
    assert predicted > 2 and 0.75 < excess / predicted < 1.25, (excess, predicted)


def test_independent_tables_add_no_excess():
    """The null: values from an independent table; its excess over another null draw (24 seeds each at D = 16,
    T = 128) is within the ratio's seed-spread band."""
    ms, null, _ = _excess_draws(128, 16, 8, False)
    assert abs(ms.mean() / null.mean() - 1) < bands.ratio(ms, null, 1.0), ms.mean() / null.mean() - 1


def _with_shared_input_term(monkeypatch):
    """Contract's backward to the queries also carrying the shared-input term: keys' mean part of relative size D^-1/2,
    D the width of the input the keys are read from (`_attention_query_grad`)."""
    real = Contract.backward

    def backward(self, op, xs, g, p, factor, a):
        dq, dk = real(self, op, xs, g, p, factor, a)
        width = total_size(op.inputs[1].producer.inputs[0].dims)
        with gradient_of(0):                                    # the term is part of the queries' gradient
            term = CONTRACT_BACKWARD_KEYS.exponent(grad=g, factor=factor, count=op.attrs["keys"],
                                                   mean=xs[1] - width * Fraction(1, 2), noise=xs[1])
        return [mono_max([dq, *term]), dk]
    monkeypatch.setattr(Contract, "backward", backward)


FIELDS = ("multiplier", "init_std", "lr", "eps")


@pytest.mark.parametrize("name, read", [("SGD", "lr"), ("ADAM", "eps"), ("MUON", "eps"), ("LION", None)])
def test_shared_input_term_reaches_rules_only_through_the_init_reading(monkeypatch, name, read):
    """Every emitted multiplier, init, lr and eps of attention_block with and without the missed term. The aligned
    reading bounds the term, so it reaches a rule only where the rule reads the init gradient: SGD's lr under
    `gradient_scale=INIT` (under the training reading it enters only through `ParamResult.grad_peak`, the max of the
    two), eps at either scale (sized at the smaller of the two, `solve.eps_readings`). There the coefficient of W_q
    and of the norm gain feeding it moves by (T / D)^(1/2) once T > D: SGD's lr is overstated (unsafe), Adam's and
    Muon's eps understated; Lion reads no gradient scale."""
    optimizer = getattr(calculus, name)
    plain = {s: _derived(attention_block, optimizer, assumptions=Assumptions(gradient_scale=s))[2]
             for s in GradientScale}
    _with_shared_input_term(monkeypatch)
    shift = Mono.of(seq=Fraction(1, 2), width=Fraction(-1, 2))
    for scale in GradientScale:
        patched = _derived.__wrapped__(attention_block, optimizer, assumptions=Assumptions(gradient_scale=scale))[2]
        changed = {(p, f): (getattr(r, f), getattr(patched[p], f)) for p, r in plain[scale].items() for f in FIELDS
                   if getattr(r, f) != getattr(patched[p], f)}
        expected = {("W_q", read), ("ln", read)} if read == "eps" or scale == GradientScale.INIT and read else set()
        assert set(changed) == expected, (scale, changed)
        for old, new in changed.values():
            assert new == (old.min(old - shift) if read == "lr" else old.max(old + shift)), (old, new)


# ----- 3. norm backward: radial fraction ------------------------------------------------------------------------------

def _exact_and_bound(u: torch.Tensor, x: torch.Tensor, eps: float = 1e-12) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row, rms_norm_backward's exact mean(dx^2) and the rule's bound mean(u^2) / (ms + eps)."""
    n = x.shape[-1]
    ms = x.pow(2).mean(-1) + eps
    bound = u.pow(2).mean(-1) / ms
    return bound - (u * x).sum(-1) ** 2 * (2 - (ms - eps) / ms) / (n ** 2 * ms ** 2), bound


def _exact_over_bound(u: torch.Tensor, x: torch.Tensor, eps: float = 1e-12) -> float:
    """The exact over the bound, summed over rows."""
    exact, bound = _exact_and_bound(u, x, eps)
    return float(exact.sum() / bound.sum())


def test_norm_backward_exact_formula_is_autograd():
    g = _gen(0)
    x = torch.randn(8, 40, generator=g, dtype=DT).requires_grad_(True)
    u = torch.randn(8, 40, generator=g, dtype=DT)
    u = u + 3 * x.detach()                              # a large radial part, so the deficit is visible
    (dx,) = torch.autograd.grad(torch_ops.norm(x, (-1,)), x, u)
    ms = x.detach().pow(2).mean(-1) + 1e-12
    ratio = float(dx.pow(2).mean(-1).sum() / (u.pow(2).mean(-1) / ms).sum())
    assert abs(ratio - _exact_over_bound(u, x.detach())) < 1e-12


def _independent_share() -> float:
    """cos^2(u, x) of independent u, x along their size n: the square of a mean of n independent centred terms
    (claims.SDE_MOMENT_CANDIDATE)."""
    (cos,) = SDE_MOMENT_CANDIDATE.exponent(source=Mono(), axis=Mono.of(width=1))
    return 2 * float(cos.get("width"))


def test_random_gradient_radial_fraction_is_inverse_width():
    """A gradient independent of x's direction (init): 1 - exact/bound = cos^2(u, x) at the independent share, so the
    bound the rule reads is exact in exponent."""
    ns = [32, 128, 512, 2048]
    slopes = []
    for k in range(SETS):
        fr = []
        for n in ns:
            g = _gen(n + 7919 * k)
            x, u = torch.randn(256, n, generator=g, dtype=DT), torch.randn(256, n, generator=g, dtype=DT)
            fr.append(1 - _exact_over_bound(u, x))
        slopes.append(log_slope(ns, fr))
    assert not misses({"cos2": Mean.of(slopes)}, {"cos2": _independent_share()})


def test_radial_part_lowers_by_a_constant_only():
    """u = t + lambda x with a tangential part t of comparable size: the ratio is the tangential share
    |t|^2 / |u|^2, a width-independent constant; it is only small when the tangential part (the gradient that
    reaches everything before the norm) is lower order. Per row the exact over the bound is r / (r + 1) with
    r = |t|^2 / |x|^2 of mean (n - 1) / (n - 2), so the ratio of row sums sits at (n - 1) / (2 n - 3), above 1/2 by
    1 / (2 (2 n - 3)), within the rows' sampling band."""
    sizes = (64, 1024)
    for n in sizes:
        g = _gen(n)
        x = torch.randn(64, n, generator=g, dtype=DT)
        t = torch.randn(64, n, generator=g, dtype=DT)
        t = t - (t * x).sum(-1, keepdim=True) / x.pow(2).sum(-1, keepdim=True) * x   # exactly tangential
        u = t + 1.0 * x
        exact, bound = _exact_and_bound(u, x)
        band = bands.ratio(exact, bound, 0.5, tests=len(sizes)) + 1 / (2 * (2 * n - 3))
        assert abs(float(exact.sum() / bound.sum()) - 0.5) < band


def _radial_shares(model, tokens, loss) -> dict[str, float]:
    """cos^2(u, x) of every norm (u = gain * output gradient), |u|^2-weighted over its rows, on the shipped
    GraphModel."""
    model.tape = []
    model.zero_grad()
    outs, _ = model(tokens)
    norms = [(op, layer, xs[0].detach(), out) for op, layer, xs, out in model.tape if op.kind == "norm"]
    model.tape = None
    for *_, out in norms:
        out.retain_grad()
    loss(outs).backward()
    shares = {}
    for op, layer, x, out in norms:
        assert op.attrs["over"].axes is None     # a trailing reduction: its statistic's axes are the last ones
        axes = tuple(range(-len(op.attrs["over"].extents), 0))
        u = out.grad if op.param is None else out.grad * model.used_parameter(op, layer).detach()
        radial = (u * x).sum(axes) ** 2 / x.pow(2).sum(axes)     # rows without gradient drop out of the weighting
        shares[f"{op.output.name}@{layer}"] = float(radial.sum() / u.pow(2).sum())
    return shares


def _qk_transformer(stream: str) -> Graph:
    return deep_transformer(stream=stream, qk_norm=True)


def _trained_transformer_shares(stream: str, widths=(64, 128, 256), steps: int = 30,
                                seed: int = 0) -> dict[int, dict[str, float]]:
    """Radial share of every norm (in execution order) of the zoo transformer (qk-norm) after engine-Adam steps on a
    learnable task (next token = token + 1)."""
    graph, d, rules = _derived(_qk_transformer, ADAM, (stream,), init_independent_of=("depth",))
    base = {"vocab": 16, "d_model": widths[0], "heads": widths[0] // 8, "head_dim": 8, "d_ff": 2 * widths[0]}
    result = {}
    for n in widths:
        torch.manual_seed(seed)
        model = GraphModel(graph, d, rules, Shape(base, {"width": n / widths[0], "depth": 1.0}, {"stream": 2})).to(DT)
        opt = EngineOptimizer(param_groups(model, 1e-2, 1e-8, optimizer=ADAM, base_betas=(0.9, 0.99)))
        g = _gen(100 + seed)
        for _ in range(steps):
            tokens = torch.randint(0, 16, (4, 8), generator=g)
            opt.zero_grad()
            loss_fn(model(tokens)[0], (tokens + 1) % 16).backward()
            opt.step()
        probe = torch.randint(0, 16, (8, 8), generator=g)
        result[n] = _radial_shares(model, probe, lambda outs: loss_fn(outs, (probe + 1) % 16))
    return result


@pytest.mark.slow
def test_trained_tangential_share_excludes_the_inverse_width_rate():
    """Pre-norm and normalised-stream (nGPT stream, not the Sphere optimizer) zoo transformers after engine-Adam
    training, widths 64-256, one seed per seed set. Every norm's tangential share 1 - cos^2 (= exact / bound) excludes,
    from above, the rate at which the bound over-estimates in exponent (the independent share's, the radial loss
    head's: `test_radial_loss_head_makes_the_engine_over_estimate`) and every faster collapse: its band rejects that
    rate with power and lies above it. The final norm before the readout may carry a small exponent (open,
    claims.RMS_NORM_BACKWARD): its slope is at most 0 within its one-sided band.
    Every other norm is flat (the rule's reading, exact in exponent: slope 0 within its band) with a small radial share:
    seed-mean cos^2 <= 0.3 at each width."""
    for stream in ("prenorm", "normalized"):
        runs = [_trained_transformer_shares(stream, seed=seed) for seed in range(SETS)]
        ws = sorted(runs[0])
        *inner, final = runs[0][ws[0]]
        for name in (*inner, final):
            cos2 = np.array([[run[n][name] for n in ws] for run in runs])
            slopes = Mean.of([log_slope(ws, 1 - c) for c in cos2])
            collapse = _independent_share()
            assert slopes.rejects(collapse, at=0) and slopes.value > collapse, (stream, name, slopes)
            if name == final:          # one-sided band: no finite-size allowance
                assert slopes.value <= stats.t.ppf(LEVEL, slopes.df) * slopes.se, (stream, slopes)
            else:
                assert cos2.mean(0).max() <= 0.3, (stream, name, cos2)
                assert slopes.conforms(0), (stream, name, slopes)


def _radial_head_graph(radial: bool) -> Graph:
    """input -> W_in (width) -> norm (gain) -> readout; with ``radial`` the norm output also feeds a loss itself."""
    g = Graph()
    n = g.dim("hidden", width=1)
    y = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), n, "W_in"), "ln")
    if radial:
        g.loss(y, CROSS_ENTROPY)
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    return g


def _radial_head_slopes(radial: bool, seed: int, widths=(64, 128, 256, 512, 1024)):
    """At init, with a linear loss on the readout (an O(1) output gradient) and 1/2 |y|^2 on a radial head: the
    width slope of the measured gradient RMS at the norm's input, the exponent `derive` emits for it, and the slope
    of 1 - cos^2(u, x)."""
    graph, d, rules = _derived(_radial_head_graph, ADAM, (radial,))
    (norm,) = [op for op in graph.ops if op.kind == "norm"]
    grads, tangential = [], []
    for n in widths:
        torch.manual_seed(seed)
        model = GraphModel(graph, d, rules, Shape({"in": 16, "hidden": widths[0], "out": 8},
                                                  {"width": n / widths[0]}, {})).to(DT)
        g = _gen(100 + seed)
        x, target = torch.randn(32, 4, 16, generator=g, dtype=DT), torch.randn(32, 4, 8, generator=g, dtype=DT)
        outs, rec = model(None, inputs={"x": x}, record=True, retain_grad=True)
        ((outs[-1] * target).sum(-1).mean() + sum(0.5 * o.pow(2).sum(-1).mean() for o in outs[:-1])).backward()
        (h,), (y,) = rec["W_in"], rec["ln"]
        grads.append(float(h.grad.pow(2).mean().sqrt()))
        h, u = h.detach(), y.grad * model.used_parameter(norm, 0).detach()
        tangential.append(float(1 - ((u * h).sum(-1) ** 2 / (u.pow(2).sum(-1) * h.pow(2).sum(-1))).mean()))
    return log_slope(widths, grads), float(d.grad[norm.inputs[0].name].get("width")), log_slope(widths, tangential)


def test_radial_loss_head_makes_the_engine_over_estimate():
    """A loss read off a norm's output with O(1) per-entry sensitivity (1/2 |y|^2, a function of |y| alone) adds a
    gradient along x that the norm annihilates. Predicted: 1 - cos^2 ~ n^-1, and the gradient reaching the norm's
    input falls n^-1/2 below the exponent `derive` emits (the rule reads |u|, the tangential part is n^-1/2 of it).
    Null (no radial head): the measured slope matches the engine's, within the seeds' band. Thresholds of the radial
    head: half of each predicted gap."""
    null_gaps = []
    for seed in range(SETS):
        measured, engine, _ = _radial_head_slopes(False, seed)
        null_gaps.append(measured - engine)
        measured, engine, tangential = _radial_head_slopes(True, seed)
        assert measured - engine < -0.25, (seed, measured, engine)
        assert tangential < -0.5, (seed, tangential)
    assert abs(np.mean(null_gaps)) < bands.mean(null_gaps), null_gaps


# ----- 4. gain / lerp second-order terms ------------------------------------------------------------------------------

LOGIT_RATIOS = [1, 2, 4, 8]                        # d_model 32..256
LERP_RATIOS = [8, 16, 32, 64]                      # hidden 256..2048: the paired gap's finite-width drift is in band
LOGIT_FINITE_WIDTH = 0.005  # budget: second/first's finite-width slope offset, underived (findings 2026-11-25)


def _first_order(monkeypatch):
    """Gain and lerp deltas without their grown (second-order) terms: GAIN_DELTA / LERP_DELTA read without ``grown``."""
    monkeypatch.setattr(Gain, "delta", lambda self, op, xs, dxs, p, ctx: R._present(
        GAIN_DELTA, sigma=p.sigma, dx=dxs[0], mu=p.mu, x=xs[0]))
    monkeypatch.setattr(Lerp, "delta", lambda self, op, xs, dxs, p, ctx: R._present(
        LERP_DELTA, da=dxs[0], db=dxs[1], sigma=p.sigma, mu=p.mu, a=xs[0], b=xs[1]))


def _second_order_step(derived, shape: Shape, param: str, forward, loss, parts) -> dict[str, float]:
    """One `EngineOptimizer` Adam step of every group under ``derived``; ``parts(rec0, rec1, w, dw)`` splits the exact
    output change into (input x, its change dx, first-order part, second-order part) of ``param``'s op."""
    graph, d, rules = derived
    model = GraphModel(graph, d, rules, shape).double()
    groups = param_groups(model, 0.03, 1e-12, optimizer=ADAM, base_betas=(0.9, 0.99))
    (lr,) = [g["lr"] for g in groups if g["name"].startswith(f"{param}__")]
    opt = EngineOptimizer(groups)
    w0 = model.params[f"{param}__0"].detach().clone()
    (y0,), rec0 = forward(model)
    loss(y0).backward()
    opt.step()
    with torch.no_grad():
        (y1,), rec1 = forward(model)
    dw = model.params[f"{param}__0"].detach() - w0
    x, dx, first, second = parts(rec0, rec1, w0, dw)
    torch.testing.assert_close(y1 - y0.detach(), first + second, rtol=0, atol=1e-12)
    return {"lr": lr, "x": _rms(x), "dx": _rms(dx), "dw/w": _rms(dw) / _rms(w0),
            "second/first": _rms(second) / _rms(first)}


def _logit_scale_graph() -> Graph:
    return deep_transformer(logit_scale=True)


def _logit_gain_step(derived, ratio: float, seed: int) -> dict[str, float]:
    """`deep_transformer(logit_scale=True)`: the logit scale's exact change (x + dx)(w + dw) - x w = dx w + x dw + dx dw
    (claims.GAIN_DELTA)."""
    base = {"vocab": 32, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64}
    tokens = torch.randint(0, 32, (4, 8), generator=_gen(100 + seed))

    def parts(rec0, rec1, w0, dw):
        x0 = rec0["unembed"][0]
        dx = rec1["unembed"][0] - x0
        return x0, dx, dx * w0 + x0 * dw, dx * dw

    torch.manual_seed(seed)
    return _second_order_step(derived, Shape(base, {"width": ratio, "depth": 1.0}, {"stream": 1}), "logit_scale",
                              lambda model: model(tokens, record=True), lambda y: loss_fn([y], tokens), parts)


def _slopes(runs, key, ratios=LOGIT_RATIOS) -> list[float]:
    """Slope over ``ratios`` of ``key``, per seed (runs[seed][ratio])."""
    return [log_slope(ratios, [r[key] for r in seed]) for seed in runs]


def _mean_slope(runs, key, ratios=LOGIT_RATIOS) -> float:
    """`_slopes` averaged over the seeds."""
    return float(np.mean(_slopes(runs, key, ratios)))


def test_logit_gain_second_order_term_binds_the_logit_scale_lr(monkeypatch):
    """GAIN_DELTA's dx dw (grown + dx) dominates only if dx > x and dw > w. The logit scale's input (muP logits) is
    n^-1/2 at init and changes by ~1 in one step, so the term is what sets its lr: with it, lr 1 and dx dw / (first
    order) is constant in n; derived without it, lr n^1/2 and the dropped term outgrows every kept one (slope +1/2)."""
    engine = _derived(_logit_scale_graph, ADAM, init_independent_of=("depth",))
    _first_order(monkeypatch)
    first_order = _derived.__wrapped__(_logit_scale_graph, ADAM, init_independent_of=("depth",))
    assert first_order[2]["logit_scale"].lr == engine[2]["logit_scale"].lr + Mono.of(width=Fraction(1, 2))
    tests = 2 * 2       # (x, second/first) under each of the two derivations
    for derived, shift in ((engine, 0.0), (first_order, 0.5)):
        runs = [[_logit_gain_step(derived, r, seed) for r in LOGIT_RATIOS] for seed in range(SETS)]
        assert abs(_mean_slope(runs, "lr") - shift) < 1e-9                       # the executed group's lr
        x = _slopes(runs, "x")
        assert abs(np.mean(x) + 0.5) < bands.mean(x, tests), x                    # muP logits at init
        # dx = a + b n^-1/2 (readout update + W0 dh): dx / x between 0 (dx ~ x, the null) and 1/2
        assert 0.25 < _mean_slope(runs, "dx") - _mean_slope(runs, "x") < 0.55
        ratio = _slopes(runs, "second/first")
        assert abs(np.mean(ratio) - shift) < bands.mean(ratio, tests) + LOGIT_FINITE_WIDTH, shift
        if derived is engine:                                                     # dw << w, constant in n
            assert all(r["dw/w"] < 0.1 for seed in runs for r in seed) and abs(_mean_slope(runs, "dw/w")) < 1e-6


def _lerp_heads() -> Graph:
    """Two muP readouts (n^-1/2 at init, changing by ~1) mixed by a learned lerp: LERP_DELTA's grown + da / db case."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu", name="h")
    g.loss(g.lerp(g.linear(h, d_out, "W_a"), g.linear(h, d_out, "W_b"), "mix", "fac", dims=(d_out,)))
    return g


def _lerp_heads_step(derived, ratio: float, seed: int) -> dict[str, float]:
    """`_lerp_heads`: the mix's exact change (1 - w) da + w db + dw (b - a) + dw (db - da) (claims.LERP_DELTA); x is
    the endpoint a."""
    gen = _gen(100 + seed)
    x = torch.randn(16, 8, generator=gen, dtype=DT)
    t = torch.randn(16, 64, generator=gen, dtype=DT)

    def parts(rec0, rec1, w0, dw):
        a, b = rec0["W_a"][0], rec0["W_b"][0]
        da, db = rec1["W_a"][0] - a, rec1["W_b"][0] - b
        return a, da, (1 - w0) * da + w0 * db + dw * (b - a), dw * (db - da)

    torch.manual_seed(seed)
    return _second_order_step(derived, Shape({"in": 8, "hidden": 32, "out": 64}, {"width": ratio}, {}), "fac",
                              lambda model: model(None, inputs={"x": x}, record=True),
                              lambda y: ((y - t) ** 2).sum(-1).mean(), parts)


def test_lerp_second_order_term_binds_a_mix_of_readouts(monkeypatch):
    """LERP_DELTA's dw da (grown + da) dominates only if an endpoint changes by more than its init scale (da > a): a
    lerp of two muP readouts. With it the weight's lr is 1; derived without it, n^1/2, and dw (db - da) / (first order)
    grows like n^1/2. The paired (same seed) slope difference cancels most of the finite-width drift of both."""
    engine = _derived(_lerp_heads, ADAM)
    _first_order(monkeypatch)
    first_order = _derived.__wrapped__(_lerp_heads, ADAM)
    assert first_order[2]["fac"].lr == engine[2]["fac"].lr + Mono.of(width=Fraction(1, 2))
    kept, dropped = ([[_lerp_heads_step(derived, n, seed) for n in LERP_RATIOS] for seed in range(SETS)]
                     for derived in (engine, first_order))
    kept_slope, dropped_slope = (functools.partial(_mean_slope, runs, ratios=LERP_RATIOS) for runs in (kept, dropped))
    tests = 2       # x, the second/first gap
    assert abs(kept_slope("lr")) < 1e-9 and abs(dropped_slope("lr") - 0.5) < 1e-9
    assert abs(dropped_slope("dw/w") - kept_slope("dw/w") - 0.5) < 1e-9           # the lr's: Adam's first step is +-lr
    x = _slopes(kept, "x", LERP_RATIOS)
    assert abs(np.mean(x) + 0.5) < bands.mean(x, tests), x                        # muP readouts at init
    assert 0.25 < kept_slope("dx") - kept_slope("x") < 0.55                      # da / a grows: the binding case
    # 0 vs 1/2: the dropped term outgrows
    gap = np.array(_slopes(dropped, "second/first", LERP_RATIOS)) - np.array(_slopes(kept, "second/first", LERP_RATIOS))
    assert abs(gap.mean() - 0.5) < bands.mean(gap, tests), gap
    assert kept_slope("second/first") < 0.25                                     # nearer 0 than 1/2


# ----- 5. positions sum and batch noise -------------------------------------------------------------------------------

def _mlp() -> Graph:
    return mlp(biases=False)


_MLP_BASE = {"in": 8, "hidden": 32, "out": 16}
WEAK = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
_DOMINANCE = WEAK.moments()[2]   # sde's two-moment dominance, the noise-count condition


def _mlp_model(batch: float = 1, tokens: float = 1) -> GraphModel:
    torch.manual_seed(0)
    shape = Shape(_MLP_BASE, {"width": 1, "batch": batch, "tokens": tokens}, {})
    return GraphModel(*_derived(_mlp, ADAM, training=WEAK), shape).to(DT)


def _noise_targets(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    return torch.randn(*x.shape[:-1], _MLP_BASE["out"], generator=gen, dtype=DT)


def _mse(model: GraphModel, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    (y,), _ = model(None, inputs={"x": x})
    return ((y - t) ** 2).sum(-1).mean()


def _per_draw_grads(model: GraphModel, x: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
    params = {name: p.detach() for name, p in model.named_parameters()}

    def loss(p, xs, ts):
        (y,), _ = torch.func.functional_call(model, p, (None,), {"inputs": {"x": xs}})
        return ((y - ts) ** 2).sum(-1).mean()

    return torch.func.vmap(torch.func.grad(loss), in_dims=(None, 0, 0))(params, x, t)


def _gradient_noise(B: int, P: int, r: int, draws: int, seed: int) -> dict[str, torch.Tensor]:
    """Per draw, the mean over entries of the squared deviation of the mean-loss gradient from its across-draw mean;
    each draw is B sequences of P positions holding P / r distinct inputs repeated r times (targets too), so the
    noise count is B P / r."""
    gen = _gen(seed)
    x = torch.randn(draws, B, P // r, _MLP_BASE["in"], generator=gen, dtype=DT)
    t = _noise_targets(x, gen)
    grads = _per_draw_grads(_mlp_model(), x.repeat_interleave(r, 2), t.repeat_interleave(r, 2))
    return {name: (g - g.mean(0)).pow(2).flatten(1).mean(1) for name, g in grads.items()}


def _noise_rms(deviations: torch.Tensor) -> float:
    """RMS over entries of the across-draw std, from `_gradient_noise`'s per-draw deviations."""
    return math.sqrt(float(deviations.sum()) / (len(deviations) - 1))


def test_use_mean_gradient_noise_is_one_use_over_sqrt_p_noise():
    """The CLT on a mean of iid / exactly repeated draws: the step's gradient (the mean over its K = B P uses) has noise
    one use's sigma / sqrt(P_noise), P_noise = B P / r distinct draws however they split into sequences and positions;
    dividing by sqrt(K) instead is off by sqrt(r)."""
    single = _gradient_noise(1, 1, 1, draws=8000, seed=0)
    cases = ((1, 8, 1), (4, 8, 1), (1, 8, 4), (4, 8, 4), (2, 16, 2))
    tests = len(cases) * len(single)
    for B, P, r in cases:
        noise = _gradient_noise(B, P, r, draws=2000, seed=1)
        for name, deviations in noise.items():
            std, one = _noise_rms(deviations), _noise_rms(single[name])
            # the variances are means of the per-draw deviations; the stds agree exactly when their variances do
            band = math.hypot(*(bands.mean_rel(x, x.mean(), tests) for x in (deviations.numpy(), single[name].numpy())))
            assert abs((std * math.sqrt(B * P / r) / one) ** 2 - 1) < band, (B, P, r, name)
            if r == 4:
                assert abs(std * math.sqrt(B * P) / one - 1) > 0.5, (B, P, r, name)


def _positions_graph(positions: Mono = Mono.of(positions=1)) -> Graph:
    graph = Graph(positions=positions)
    n = graph.dim("hidden", width=1)
    h = graph.input("x", graph.dim("in"))
    h = graph.act(graph.linear(h, n, "W_in"), "relu", name="h0")
    h = graph.act(graph.linear(h, n, "W_h1"), "relu", name="h1")
    graph.loss(graph.linear(h, graph.dim("out"), "W_out"), CROSS_ENTROPY)
    return graph


def test_engine_eps_is_one_use_gradient_times_batch_noise():
    """eps = one use's gradient (rules.param_activation, the use-mean step's) at its smaller gradient scale (eps damps
    no step) x B^-1/2: the positions axis adds no sum factor (the readout's eps has none; the hidden weights' trained
    sqrt(positions), the readout's sign-diluted trained size, is above their init reading, the readout's init)."""
    _, derivation, rules = _derived(_positions_graph, ADAM, training=WEAK)
    init = _derived(_positions_graph, ADAM, training=WEAK, assumptions=Assumptions(gradient_scale=GradientScale.INIT))[1]
    readout = derivation.params["W_out"]
    assert readout.grad == init.params["W_out"].grad == Mono()
    assert rules["W_out"].eps == Mono.of(batch="-1/2")
    assert readout.mu.value({"width": 64, "positions": 4}) == 2 * readout.mu.value({"width": 64, "positions": 1})
    for name in ("W_in", "W_h1"):
        assert derivation.params[name].grad == readout.mu, name
        assert init.params[name].grad == readout.sigma, name
        assert rules[name].eps == mono_min([readout.mu, readout.sigma]) + Mono.of(batch="-1/2"), name
        assert rules[name].eps.get("positions") == 0, name


def test_parameterize_composes_sign_coherence_and_sde_factors():
    """Documents the composition `PER_TOKEN_POSITIONS` forbids: parameterize's lr is the sign-coherence lr
    (positions) times the SDE factor, so on a ray with positions grown with B both carry B^1/2. Held positions
    (ratio 1) leave every coefficient of every group equal to the graph without the axis: the SDE's sqrt(B) / n
    alone."""
    width = _derived(_positions_graph, ADAM)[2]
    pos_rules = _derived(_positions_graph, ADAM, training=WEAK)[2]
    sde_lr = schedule(Elementwise(), WEAK).lr
    assert sde_lr == Mono.of(batch="1/2", tokens="-1/2")
    for name, rule in pos_rules.items():
        assert rule.lr == width[name].lr + sde_lr, name
    held_ray = {"batch": 1, "width": 2}
    assert pos_rules["W_out"].lr.at(held_ray) == (sde_lr + Mono.of(width=-1)).at(held_ray)
    assert all(_DOMINANCE in r.assumes and PER_TOKEN_POSITIONS in r.assumes for r in pos_rules.values())
    plain = _derived(_positions_graph, ADAM, (Mono(),), training=WEAK)[2]
    assert all(_DOMINANCE in r.assumes and PER_TOKEN_POSITIONS not in r.assumes for r in plain.values())
    assert all(PER_TOKEN_POSITIONS not in r.assumes for r in width.values())
    coefficients = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
    for p in (1 / 16, 4):
        for name, rule in pos_rules.items():
            for c in coefficients:
                held = getattr(rule, c).value({"width": 1, "positions": 1, "batch": p, "tokens": 1})
                assert held == getattr(plain[name], c).value({"width": 1, "batch": p, "tokens": 1}), (name, c)


@pytest.mark.parametrize("axis", ["batch", "tokens"])
def test_positions_grown_by_the_training_scale_are_refused(axis):
    """Only literal axis sharing is caught (positions naming batch / tokens); positions = seq with seq growing B is
    not visible in the IR and stays a stated assumption (`PER_TOKEN_POSITIONS`)."""
    d = derive_for(_positions_graph(Mono.of(**{axis: 1})), ADAM)
    with pytest.raises(ValueError, match="per token"):
        parameterize(d, ADAM, training=WEAK)
    parameterize(d, ADAM)


_POS_BASE = {"in": 8, "hidden": 32, "out": 4}
_POS_B0 = 256


def _sde_displacement(T: int, positions_grow: bool, seed: int, base_steps: int = 8) -> float:
    """Mean-square output change on fixed probes after D = base_steps * 256 tokens of EngineOptimizer Adam on
    pure-noise targets (noise-dominated), one sequence of T positions per step, the engine's lr / betas at
    batch = T / 256 and positions = batch (grown) or 1 (held, the per-token reading); T = 256 is both base points."""
    p = T / _POS_B0
    torch.manual_seed(0)
    shape = Shape(_POS_BASE, {"width": 1, "positions": p if positions_grow else 1, "batch": p, "tokens": 1}, {})
    model = GraphModel(*_derived(_positions_graph, ADAM, training=WEAK), shape).to(DT)
    opt = EngineOptimizer(param_groups(model, 2e-3, 1e-12, optimizer=ADAM, base_betas=(0.9, 0.98)), momentum=None)
    gen = _gen(seed)
    probe = torch.randn(1, 256, _POS_BASE["in"], generator=_gen(99), dtype=DT)
    with torch.no_grad():
        (before,), _ = model(None, inputs={"x": probe})
    for _ in range(base_steps * _POS_B0 // T):
        x = torch.randn(1, T, _POS_BASE["in"], generator=gen, dtype=DT)
        t = 100 * torch.randn(1, T, _POS_BASE["out"], generator=gen, dtype=DT)
        opt.zero_grad()
        (y,), _ = model(None, inputs={"x": x})
        ((y - t) ** 2).sum(-1).mean().backward()
        opt.step()
    with torch.no_grad():
        (after,), _ = model(None, inputs={"x": probe})
    return float((after - before).pow(2).mean())


def test_sde_batch_factor_alone_keeps_the_trajectory():
    """T = 16 vs 256 tokens per step at fixed D, lr / betas from the shipped rules, log2 RMS change over 8 seeds:
    positions held (lr ~ sqrt(B)) predicts shift 0, positions grown with B (lr ~ B on W_h1, W_out: 1/4 at T = 16)
    predicts -2 bits. The band is the t quantile times the standard error of a shift, from the null's seed spread (two 8-seed base sets);
    it must separate the predictions (< 1 bit), and an independent base set must fall inside it. Grown is read by the
    nearer prediction (< -1). Its shortfall from -2 (about 0.4 bit) is mostly the held run's own offset (about +0.3,
    inside the band; grown - held is about -1.9): the SDE's finite-step error, 128 steps at T = 16 against 8 at
    T = 256 under the same beta clock, common to both T = 16 runs. W_in (lr ~ sqrt(B) either way) is not the cause:
    trained alone it moves the output 300x less in mean square than W_h1 and W_out."""
    def draws(T, grow, seeds):
        return np.array([_sde_displacement(T, grow, s) for s in seeds])

    def bits(d):
        return 0.5 * math.log2(d.mean())

    seeds = range(1, 9)
    base, other = draws(256, False, seeds), draws(256, False, range(101, 109))
    pooled = np.concatenate([base, other])
    tests = 3      # the null, the held run and the grown run each against the band
    band = (bands.t(len(pooled) - 1, tests) * math.sqrt(2) * 0.5 * pooled.std(ddof=1) / pooled.mean()
            / math.sqrt(len(seeds)) / math.log(2))
    null = bits(other) - bits(base)
    held, grown = bits(draws(16, False, seeds)) - bits(base), bits(draws(16, True, seeds)) - bits(base)
    assert band < 1, band
    assert abs(null) < band, (band, null)
    assert abs(held) < band, (band, held)
    assert grown < -band and grown < -1, (band, grown)


def test_sgd_attention_use_mean_step_is_the_incoherent_cross_term():
    """Item 1's SGD -1/2 (output change vs T at the derived seq^0 lr, the use-mean step): the cross-position term
    sqrt(fan_in / P) of (1 / P) sum_p g_p x_p^T x_q, which dominates the self term fan_in / P at P = T > d_model (random
    targets: the scores' gradient is incoherent over positions), i.e. the step's noise. A position-summed step would
    give +1/2."""
    Ts = [64, 256, 1024]
    _, d, _ = _derived(attention_block, SGD)
    incoherent, coherent = _incoherent_step(d, "W_q", SGD, "seq"), predicted(d, alone(d, "W_q"), "seq")
    mean = Mean.of([log_slope(Ts, [_score_steps(T, T + s, SGD)[0, 1] for T in Ts]) for s in range(SETS)])
    assert not misses({"attn": mean}, {"attn": incoherent["delta", "attn"]})
    assert mean.rejects(coherent["delta", "attn"], at=incoherent["delta", "attn"]), mean


def _sgd_positions_step(T: int, seed: int, targets: str) -> float:
    """RMS change of h1 after one EngineOptimizer SGD step of W_h1 alone at its derived lr (`_positions_graph`, hidden
    16, batch 2 of T positions), loss averaged over positions (the engine's use-mean step); targets a fixed linear
    teacher (gradient coherent over positions) or noise around the current output (incoherent)."""
    torch.manual_seed(seed)
    model = GraphModel(*_derived(_positions_graph, SGD), Shape({**_POS_BASE, "hidden": 16}, {"width": 1}, {})).to(DT)
    opt = EngineOptimizer([g for g in param_groups(model, 1e-4, optimizer=SGD, base_betas=(0.9, 0.99))
                           if g["name"].startswith("W_h1")])
    gen = _gen(seed)
    x = torch.randn(2, T, _POS_BASE["in"], generator=gen, dtype=DT)
    (y,), before = model(None, inputs={"x": x}, record=True)
    if targets == "teacher":
        t = x @ torch.randn(_POS_BASE["in"], _POS_BASE["out"], generator=_gen(0), dtype=DT)
    else:
        t = y.detach() + torch.randn(y.shape, generator=gen, dtype=DT)
    loss = ((y - t) ** 2).sum(-1)
    loss.mean().backward()
    opt.step()
    with torch.no_grad():
        _, after = model(None, inputs={"x": x}, record=True)
    return _rms(after["h1"][0] - before["h1"][0])


def test_sgd_lr_holds_for_the_use_mean_step():
    """SGD's lr has no positions factor; its step on x_q is lr / P sum_p g_p x_p^T x_q (the use mean): the self term
    fan_in / P, the incoherent cross term sqrt(fan_in / P) and the coherent E[g x^T] x_q (P^0, the aligned reading).
    Over P = 64..1024 > fan_in = 16: coherent gradients (a teacher) at the engine's exponent (the lr holds), rejecting
    the incoherent reading the engine derives where the positions are a tensor dim (attention's W_q,
    `_incoherent_step`); incoherent ones (noise) below the engine's (the lr is conservative). Their P^-1/2 is not
    derived on the positions axis: the engine's init reading keeps P^0 there (open, findings 2026-11-06 'The
    positions-incoherent SGD step...'), so it is pinned. A position-summed step is P times this (slopes + 1), which no
    SGD rule carries."""
    _, d, rules = _derived(_positions_graph, SGD)
    assert all(r.lr.get("positions") == 0 for r in rules.values())
    engine = predicted(d, alone(d, "W_h1"), "positions")["delta", "h1"]
    _, attention, _ = _derived(attention_block, SGD)
    incoherent = _incoherent_step(attention, "W_q", SGD, "seq")["delta", "attn"]
    Ts = [64, 256, 1024]

    def measured(targets):
        return lambda s: log_slope(Ts, [_sgd_positions_step(T, T + s, targets) for T in Ts])
    noise_slopes = [measured("noise")(s) for s in range(SETS)]
    noise = Mean.of(noise_slopes)
    teacher = fresh(measured("teacher"), incoherent, engine)
    assert teacher.conforms(engine), teacher
    assert teacher.rejects(incoherent, at=engine), teacher
    assert noise.value < engine and not noise.within(engine), noise
    assert abs(noise.value + 0.5) < bands.mean(noise_slopes), noise      # pin: the step noise's P^-1/2, not derived


# ----- 6. batch/token eps vs Complete(d)P -----------------------------------------------------------------------------

def test_engine_eps_is_root_v_in_both_regimes():
    """eps follows the root second moment b: sigma B^-1/2 noise-dominated, |A| signal-dominated (on the iso-horizon
    family A ~ D^-1/2 at A / sigma = 100). The paper's difference: tests/test_batch_duration.py."""
    ranges = (("batch", 16, 64), ("tokens", 4096, 16384))
    noisy = schedule(Elementwise(), WEAK)
    signal_scale = TrainingScale(WEAK.mean_gradient, axis_ranges=ranges, mean_noise_ratio=100)
    signal = schedule(Elementwise(), signal_scale)
    assert noisy.eps == Mono.of(batch="-1/2")
    assert signal.eps == signal_scale.mean_gradient


def test_complete_d_p_eps_dominant_limit_is_the_engines_dominant_rule():
    """Complete(d)P's eps over the co-scaled eps (e = eps / sqrt(v)) grows along D only; where it dominates, the
    paper's step is lr * eps^p (p the power eps enters Adam's step at, read off its records), the engine's
    `FIXED_DOMINANT` rule at gamma_D = its matched horizon minus e's D power, not the paper's own (findings
    2026-11-23)."""
    paper = ref.COMPLETE_D_P_SCHEDULE
    data = transform_rule_data(Elementwise())
    (p,) = data.output.without(data.damping, MARK).powers_of(MARK)
    family = replace(WEAK, duration_exponent=None)
    e = paper["eps"] - ref.at_matched_horizon(Elementwise(), family).eps
    assert e.axes == {"tokens"} and e.get("tokens") > 0
    dominant = replace(family, epsilon_response="fixed_dominant")
    gamma = matched_horizon(schedule(Elementwise(), dominant).lr) - e.get("tokens")
    limit = schedule(Elementwise(), replace(dominant, duration_exponent=gamma))
    assert limit.eps == Mono() and limit.lr == paper["lr"] + paper["eps"] * p


def _root_v_over_one_use(batch: int, tokens: int, seed: int, base_batch: int = 8,
                         base_steps: int = 64) -> dict[str, float]:
    """log2(sqrt(v_hat) / sigma_1) per parameter after EngineOptimizer Adam with the engine's rules at these
    batch / tokens ratios, on pure-noise targets; sigma_1 is the one-sample gradient RMS at the final state."""
    model = _mlp_model(batch, tokens)
    gen = _gen(seed)
    opt = EngineOptimizer(param_groups(model, 3e-3, 1e-12, optimizer=ADAM, base_betas=(0.9, 0.99)), momentum=None)
    for _ in range(base_steps * tokens // batch):
        x = torch.randn(base_batch * batch, 1, _MLP_BASE["in"], generator=gen, dtype=DT)
        opt.zero_grad()
        _mse(model, x, _noise_targets(x, gen)).backward()
        opt.step()
    x = torch.randn(512, 1, 1, _MLP_BASE["in"], generator=gen, dtype=DT)
    one = _per_draw_grads(model, x, _noise_targets(x, gen))
    out = {}
    for name, p in model.named_parameters():
        state = opt.state[p]
        v_hat = state["v"] / (1 - state["v_beta_product"])
        out[name] = 0.5 * math.log2(float(v_hat.mean() / one[name].pow(2).mean()))
    return out


def test_adam_root_v_scales_with_batch_not_tokens():
    """sqrt(v) per batch doubling: -1/2 (engine); per token doubling: 0 (engine) vs +1/2 (Complete(d)P's eps read
    with its own 'eps matches the gradient scale'). Mean shifts over 8 seeds are within their seed-spread band of the
    prediction (the null runs fresh seeds). Caveats: noise dominance holds by construction (pure-noise targets), not
    by measurement, and the residual signal pulls the batch shift toward 0; sigma_1 removes the trained state's drift
    (raw sqrt(v) falls with D, opposite to Complete(d)P). This shows what eps must track (sqrt(v), which is the
    gradient noise here by construction), not which eps minimises the loss."""
    seeds = range(1, SETS + 1)
    cells = {cell: [_root_v_over_one_use(*cell, seed) for seed in seeds] for cell in ((1, 1), (2, 1), (1, 2), (2, 2))}
    null = [_root_v_over_one_use(1, 1, seed + 10) for seed in seeds]
    # (from, to, the engine's shift per batch / token doubling)
    comparisons = ((cells[1, 1], null, 0.0), (cells[1, 1], cells[2, 1], -0.5), (cells[1, 2], cells[2, 2], -0.5),
                   (cells[1, 1], cells[1, 2], 0.0), (cells[2, 1], cells[2, 2], 0.0))
    tests = len(comparisons) * len(cells[1, 1][0])
    for name in cells[1, 1][0]:
        for a, b, engine in comparisons:
            shifts = [y[name] - x[name] for x, y in zip(a, b)]
            assert abs(np.mean(shifts) - engine) < bands.mean(shifts, tests), (name, engine)


# ----- 7. concat part sizes -------------------------------------------------------------------------------------------

CONCAT_BASE = {"in": 16, "out": 16, "h": 32}
CONCAT_RATIOS = (4, 16, 128)                                   # n = 128..4096
CONCAT_SIZES = 0.1      # finite-size allowance (`validate.off`): n = 128..4096, the cat's n + k extent against its n^1
CONCAT_SEEDS = powered_seeds(13)     # the power rule's minimum (`validate.off`): the fixed part's damped W_c row


class _SumShape(Shape):
    """The concatenated dim "cat" at the sum of its parts' extents (one power law cannot state n + k)."""

    def size(self, graph, dim_name):
        size = super().size                     # zero-argument super() is not available inside the generator
        return sum(size(graph, part) for part in ("h", "c")) if dim_name == "cat" else size(graph, dim_name)


def _concat_graph(c_axes: dict, frozen: str | None) -> Graph:
    """loss(W_out cat(relu(W_h x), W_c t)): a width part h next to a part c of size ``c_axes``."""
    g = Graph()
    d_in, d_out = g.dim("in"), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in, encoding="dense"), g.dim("h", width=1), "W_h"), "relu", name="hh")
    c = g.linear(g.input("t", d_in, encoding="dense"), g.dim("c", **c_axes), "W_c")
    g.loss(g.linear(g.concat([h, c], (g.dim("cat", width=1),), "y"), d_out, "W_out"), CROSS_ENTROPY)
    if frozen is not None:
        g.freeze(frozen)
    return g


def _concat_checks(monkeypatch, c_axes: dict, c_base: int, frozen=None, **kwargs) -> dict:
    """`validate.conformance` (Adam) along width, by (quantity, name); ``kwargs`` go to it."""
    monkeypatch.setattr(validate, "Shape", _SumShape)
    checks = conformance(_concat_graph(c_axes, frozen), ADAM, "width", ratios=CONCAT_RATIOS,
                         base={**CONCAT_BASE, "c": c_base, "cat": CONCAT_BASE["h"] + c_base}, batch=4, seq=1,
                         seeds=CONCAT_SEEDS, **kwargs)
    return {(c.quantity, c.name): c for c in checks}


@pytest.mark.parametrize("c_axes,c_base", [({"width": 1}, 32), ({"width": 1}, 8), ({}, 8)],
                         ids=["equal", "quarter", "fixed"])
def test_concat_unequal_parts_conform(monkeypatch, c_axes, c_base):
    """Parts n and n (null), n and n/4, n and a fixed k (a conditioning embedding): forward, per-part gradients,
    parameter gradients and one-step changes all at the engine's exponents."""
    checks = _concat_checks(monkeypatch, c_axes, c_base)
    assert {("grad", "hh"), ("grad", "W_c"), ("delta", "y")} <= set(checks)
    assert off(list(checks.values()), CONCAT_SIZES) == []


def test_the_concat_gate_fires_on_a_mutated_init(monkeypatch):
    """The conditioning part's init raised by n^1/2: its forward scale leaves the engine's exponent."""
    def edit(rules):
        rules["W_c"] = replace(rules["W_c"], init_std=rules["W_c"].init_std + Mono.of(width=Fraction(1, 2)))
        return rules

    checks = _concat_checks(monkeypatch, {"width": 1}, 32, edit_rules=edit)
    assert any(f.startswith("forward W_c ") for f in fired(list(checks.values()), CONCAT_SIZES))


def test_concat_dilution_is_size_weighted(monkeypatch):
    """A trained fixed-size part next to a frozen width part: cat and its change are diluted to n^-1/2 (the
    size-weighted mean square), where the max of the part scales would say 1; with the width part trained instead
    (null) both readings agree."""
    diluted = _concat_checks(monkeypatch, {}, 8, frozen="W_h")
    null = _concat_checks(monkeypatch, {}, 8, frozen="W_c")
    for key in (("forward", "y"), ("delta", "y")):
        assert abs(diluted[key].engine + 0.5) < 1e-9 and abs(null[key].engine) < 1e-9
        assert off([diluted[key], null[key]], CONCAT_SIZES) == []
        # the reading the dilution refutes (0) is missed by its gap from the engine's, less the allowance
        refuted = {**diluted, key: replace(diluted[key], engine=0.0)}
        miss = abs(diluted[key].engine) - CONCAT_SIZES
        assert any(f.startswith(str(refuted[key])) for f in fired(list(refuted.values()), miss))


def _trained_slices(graph, optimizer, d, ratio: float, seed: int, batch: int = 4, positions: int = 8) -> np.ndarray:
    """Mean squares of the trained part dW^T g' on h's and on c's slice: one engine step of W_out, then g' on a fresh
    batch."""
    shape = _concat_shape(ratio)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, optimizer), shape)
    opt = EngineOptimizer(param_groups(model, 1e-3, validate.BASE_EPS / positions, optimizer=optimizer,
                                       base_betas=(0.9, 0.99)))

    def gradient(record: bool):
        inputs = validate._inputs(graph, shape, batch, positions)
        targets = torch.randint(0, validate._classes(graph, shape), (batch, positions))
        opt.zero_grad()
        logits, rec = model(None, inputs=inputs, record=record, retain_grad=record)
        validate.mean_loss(graph, logits, targets, batch).backward()
        return rec

    before = model.params["W_out__0"].detach().clone()
    gradient(False)
    opt.step()
    rec = gradient(True)
    trained = rec["W_out"][0].grad @ (model.params["W_out__0"].detach() - before)   # stored scale: a common factor
    n = shape.size(graph, "h")
    return np.array([trained[..., :n].pow(2).mean().item(), trained[..., n:].pow(2).mean().item()])


def _consumer_response(optimizer):
    """The column response (`Optimizer.column_response`) of the concat graph's consumer W_out under ``optimizer``."""
    graph = _concat_graph({}, None)
    return optimizer.column_response(graph.params["W_out"], param_geometry(graph)["W_out"])


@pytest.mark.parametrize("frozen", ["W_h", "W_c"], ids=["diluted", "null"])
@pytest.mark.parametrize("optimizer", [o for o in (SGD, MUON, ADAM) if _consumer_response(o) is not None],
                         ids=lambda o: o.name)
def test_concat_training_slice_follows_the_consumers_column_response(frozen, optimizer):
    """The backward's training term reads the trained part dW^T g' of g's slice i at xs_i - x_cat, i.e. slices
    differing by x_c - x_h: right when the consumer's update columns respond to its input's with c = 1 (SGD: dW = -lr
    sum g y^T), so the slices are in the ratio of y's entries; with c = 0 (Adam normalises each input coordinate: dW
    is invariant to rescaling a column of y) its slices are alike (slope 0). The measured slope is c times the
    engine's gap. Exact for one step (no lr or step count to tune). Diluted (W_h frozen): engine gap 1/2, reported as a
    `NotMaximal` over-read on W_c (alike columns, or W_out's alike init part setting G above its grown part); null
    (W_c frozen, x_h = x_c): gap 0, nothing reported. A consumer with no declared response (Muon) is `test_concat_training_backward_states_...`'s;
    whether the grown part sizes the whole gradient, `test_an_sgd_head_attains_...`'s."""
    c = _consumer_response(optimizer)
    graph = _concat_graph({}, frozen)
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    gap = float(d.grad["W_c"].get("width") - d.grad["hh"].get("width"))
    assert gap == (0.5 if frozen == "W_h" else 0.0)
    reported = [issue for issue in d.issues if isinstance(issue, NotMaximal) and "feature concat" in issue]
    assert [issue.params for issue in reported] == ([("W_c",)] if gap else [])
    assert all(f"slice at {d.grad['W_c']}" in issue for issue in reported)
    slopes = []
    for seed in range(SETS):
        energies = [_trained_slices(graph, optimizer, d, r, seed) for r in CONCAT_RATIOS]
        ratios = [math.sqrt(on_c / on_h) for on_h, on_c in energies]        # rms of c's slice over h's
        slopes.append(log_slope(CONCAT_RATIOS, ratios))
    measured = float(np.mean(slopes))
    assert abs(measured - c * gap) < bands.mean(slopes), measured
    if frozen == "W_h" and c == 0:
        assert measured < gap - 0.3                          # the engine over-estimates the diluted part's slice


def test_concat_training_backward_states_the_input_proportional_update_only_where_undecided():
    """The training backward's term reads an input-proportional consumer update: a consumer with a declared column
    response (`Optimizer.column_response`: SGD 1, attained; Adam 0, below it) decides it, and nothing is stated; one
    with none (Muon, whose whitening depends on its rank) leaves `INPUT_PROPORTIONAL_UPDATE` stated: on the derivation,
    on the parameters its rows reach (`param_stated`); `REPRESENTATIVE_SELECTION` (its slices of g read
    `select_forward`) whatever the optimizer. The init reading and a positions concat (no column normalisation over
    the parts) state nothing."""
    graph = _concat_graph({}, None)
    g = Graph(positions=Mono.of(positions=1))
    x = g.input("x", g.dim("in"), encoding="dense")
    n = g.dim("h", width=1)
    parts = [g.act(g.linear(x, n, f"W_{i}"), "relu", name=f"h{i}") for i in range(2)]
    g.loss(g.linear(g.concat(parts, (n,), "y", along="positions"), g.dim("out"), "W_out"))
    for optimizer in (SGD, ADAM, MUON):
        d = derive_for(graph, optimizer)
        undecided = _consumer_response(optimizer) is None
        carried = {name for name, stated in d.param_stated.items() if INPUT_PROPORTIONAL_UPDATE in stated}
        assert carried == ({"W_h", "W_c", "W_out"} if undecided else set())
        assert (INPUT_PROPORTIONAL_UPDATE in d.stated) == undecided
        assert REPRESENTATIVE_SELECTION in d.stated
        init = derive_for(graph, optimizer, Assumptions(gradient_scale=GradientScale.INIT))
        assert INPUT_PROPORTIONAL_UPDATE not in init.stated
        assert INPUT_PROPORTIONAL_UPDATE not in derive_for(g, optimizer).stated


def test_a_consumer_without_a_declared_response_keeps_the_statement():
    """Muon's whitening depends on the update's rank: its consumer declares no column response, so the concat's reading
    stays `INPUT_PROPORTIONAL_UPDATE`, stated, and no gap is reported for it."""
    assert _consumer_response(MUON) is None
    d = derive_for(_concat_graph({}, "W_h"), MUON, init_independent_of=("depth",))
    assert INPUT_PROPORTIONAL_UPDATE in d.stated
    assert not [i for i in d.issues if isinstance(i, NotMaximal) and "feature concat" in i]


def _diluted_concat() -> tuple[Graph, Tensor, Dim]:
    """cat(n^-1/2 x, W_c t): a width part held at RMS n^-1/2 (whatever its readers) next to a fixed trained part c,
    and the out dim, with no reader yet."""
    g = Graph()
    d_in, d_out = g.dim("in"), g.dim("out")
    h = g.scale(g.input("x", g.dim("h", width=1), encoding="dense"), Mono.of(width=Fraction(-1, 2)), name="hh")
    c = g.linear(g.input("t", d_in, encoding="dense"), g.dim("c"), "W_c")
    return g, g.concat([h, c], (g.dim("cat", width=1),), "y"), d_out


def _gradient_slices(graph, optimizer, d, batch: int = 4, positions: int = 8) -> np.ndarray:
    """Rms of y's gradient at init and of its change after one engine step on the same batch (the grown part), on h's
    and c's slice (rows: init, change; columns: h, c), pooled over 3 seeds, at each of `CONCAT_RATIOS`."""
    out = []
    for ratio in CONCAT_RATIOS:
        shape = _SumShape({**CONCAT_BASE, "m": CONCAT_BASE["h"], "c": 8, "cat": CONCAT_BASE["h"] + 8},
                          validate._ratios("width", ratio), {})
        n, energy = shape.size(graph, "h"), np.zeros((2, 2))
        for seed in range(3):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, parameterize(d, optimizer), shape)
            opt = EngineOptimizer(param_groups(model, 1e-3, validate.BASE_EPS / positions, optimizer=optimizer,
                                               base_betas=(0.9, 0.99)))
            inputs = validate._inputs(graph, shape, batch, positions)
            targets = torch.randint(0, shape.size(graph, "out"), (batch, positions))

            def gradient():
                opt.zero_grad()
                logits, rec = model(None, inputs=inputs, record=True, retain_grad=True)
                validate.mean_loss(graph, logits, targets, batch).backward()
                return rec["y"][0].grad.detach().clone()

            before = gradient()
            opt.step()
            for row, part in enumerate((before, gradient() - before)):
                energy[row] += [part[..., :n].pow(2).mean().item(), part[..., n:].pow(2).mean().item()]
        out.append(np.sqrt(energy))
    return np.array(out)


def _gradient_slopes(slices: np.ndarray) -> np.ndarray:
    """The width slopes of `_gradient_slices`' entries, and (last column) of the change's c over h."""
    rows = [[log_slope(CONCAT_RATIOS, slices[:, row, col]) for col in (0, 1)] for row in (0, 1)]
    return np.array(rows + [[log_slope(CONCAT_RATIOS, slices[:, 1, 1] / slices[:, 1, 0])] * 2])


def _concat_gaps(d) -> list:
    return [i.params for i in d.issues if isinstance(i, NotMaximal) and "feature concat" in i]


def _two_heads(scaled: bool) -> Graph:
    """The diluted concat read by W_out (SGD) and W_out2 (Adam), W_out's output scaled by n^-1 if ``scaled``."""
    g, y, d_out = _diluted_concat()
    head = g.linear(y, d_out, "W_out")
    g.loss(g.scale(head, Mono.of(width=-1)) if scaled else head, CROSS_ENTROPY)
    g.loss(g.linear(y, d_out, "W_out2"), CROSS_ENTROPY)
    return g


SGD_HEAD = calculus.Assignment([(lambda p, _: p.name == "W_out", SGD, None), (lambda p, _: True, ADAM, None)],
                               "SGD head")


def _sigmoid_reader() -> Graph:
    g, y, d_out = _diluted_concat()
    g.loss(g.linear(g.act(y, "sigmoid"), d_out, "W_out"), CROSS_ENTROPY)
    return g


def _frozen_reader() -> Graph:
    """y -> frozen square A (entries n^-1/2) -> SGD readout: its update reaches y through A^T A y."""
    g, y, d_out = _diluted_concat()
    g.loss(g.linear(g.linear(y, g.dim("m", width=1), "A"), d_out, "W_out"), CROSS_ENTROPY)
    g.freeze("A")
    return g


def test_a_reader_behind_a_nonlinearity_keeps_the_statement():
    """The reading lifts c's slice over h's by the engine's gap (1/2), but behind a sigmoid the SGD reader's input
    slices are alike: measured, the grown part's c over h stays flat (slope 0), so the reading is not attained, and
    a reader that is not a matrix use decides nothing: stated, no gap reported."""
    graph = _sigmoid_reader()
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    gap = float(d.grad["W_c"].get("width") - d.grad["hh"].get("width"))
    assert gap == 0.5
    assert INPUT_PROPORTIONAL_UPDATE in d.stated and _concat_gaps(d) == []
    assert _gradient_slopes(_gradient_slices(graph, SGD, d))[2, 0] < gap - 0.3


def test_a_frozen_reader_does_not_make_the_concat_slices_alike():
    """A frozen A reading y adds no grown part, but the readout's update reaches y through A^T A y, whose diagonal keeps
    y's slice structure: measured, the grown gradient's c slice rises over h's (slope above 0), so an over-read is not
    shown: stated, no gap reported."""
    graph = _frozen_reader()
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    assert INPUT_PROPORTIONAL_UPDATE in d.stated and _concat_gaps(d) == []
    assert _gradient_slopes(_gradient_slices(graph, SGD, d))[2, 0] > 0.15


def _one_head() -> Graph:
    g, y, d_out = _diluted_concat()
    g.loss(g.linear(y, d_out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("build,optimizer,init", [
    (_one_head, SGD, {"W_out": "zero"}), (_one_head, SGD, None), (lambda: _two_heads(True), SGD_HEAD, None),
    (lambda: _two_heads(False), ADAM, None)], ids=["zero-sgd", "random-sgd", "scaled-sgd-beside-adam", "adam"])
def test_direct_readers_decide_the_concat_slices(build, optimizer, init):
    """Readers on the diluted concat itself decide each part's slice as they build it (`solve._concat_built`): a
    zero-init SGD head's grown part is the whole gradient, proportional to y, so c sits n^1/2 above h, the reading
    attained; a random-init head's alike init part, an SGD head scaled n^-1 beside an Adam head, or Adam heads (alike
    columns) build both slices at G, below the reading's c, a `NotMaximal` on W_c. Measured, each slice (the larger of
    its init and grown parts) has the built exponent."""
    graph = build()
    d = derive_for(graph, optimizer, init_independent_of=("depth",), init=init)
    op = d.graph.tensors["y"].producer
    built = [float(b.get("width")) for b in solve._concat_built(d, optimizer, param_geometry(d.graph), op)]
    read = [float(d.grad[t].get("width")) for t in ("hh", "W_c")]
    assert INPUT_PROPORTIONAL_UPDATE not in d.stated
    assert _concat_gaps(d) == ([("W_c",)] if read[1] > built[1] else []) and read[0] == built[0]
    slopes = _gradient_slopes(_gradient_slices(graph, optimizer, d))
    measured = slopes[1] if init else np.maximum(slopes[0], slopes[1])
    assert np.abs(measured[:2] - built).max() < 0.1, (measured, built)


def test_a_loss_on_the_concat_keeps_the_statement():
    """A path from the concat to the loss through no matrix: no consumer builds those slices (the loss sets them), so
    the reading is not decided and stays stated, with no gap reported."""
    g, y, _ = _diluted_concat()
    g.loss(y, CROSS_ENTROPY)
    for optimizer in (SGD, ADAM):
        d = derive_for(g, optimizer)
        assert INPUT_PROPORTIONAL_UPDATE in d.stated
        assert not [i for i in d.issues if isinstance(i, NotMaximal) and "feature concat" in i]


def test_a_shared_input_proportional_consumer_keeps_the_statement():
    """W reads two concats (cat(x1, t1 + theta), cat(n^-1/2 h2, t2)): under SGD its columns sum both uses' inputs, so
    they are not proportional to either concat's (one SGD step leaves theta's next gradient n^-1/2, above the n^-1 the
    reading gives): undecided, stated. Under Adam each entry is normalised on its own, alike for any uses: decided."""
    g = Graph()
    n, k, out, cat = g.dim("h", width=1), g.dim("c"), g.dim("out"), g.dim("cat", width=1)
    half = Mono.of(width=Fraction(-1, 2))
    a = g.concat([g.input("x1", n, encoding="dense"), g.bias(g.input("t1", k, encoding="dense"), "theta")],
                 (cat,), "a")
    h2 = g.linear(g.input("x2", n, encoding="dense"), n, "W_2", scale=half)
    b = g.concat([h2, g.input("t2", k, encoding="dense")], (cat,), "b")
    g.loss(g.add(g.linear(a, out, "W", scale=half), g.linear(b, out, "head", shared="W")))
    g.freeze("W_2")
    for optimizer in (SGD, ADAM):
        assert (INPUT_PROPORTIONAL_UPDATE in derive_for(g, optimizer).stated) == (optimizer is SGD)


def _concat_shape(ratio: float) -> _SumShape:
    return _SumShape({**CONCAT_BASE, "c": 8, "cat": CONCAT_BASE["h"] + 8}, validate._ratios("width", ratio), {})


def _concat_inputs(graph, shape, shifted: tuple[str, ...]) -> dict:
    """`validate._inputs` (batch 4, 8 positions), the inputs ``shifted`` given a common mean 1."""
    inputs = validate._inputs(graph, shape, 4, 8)
    return {name: x + 1 if name in shifted else x for name, x in inputs.items()}


def _step_change_energy(graph, optimizer, d, names: tuple[str, ...], seed: int, steps: int = 4,
                        shifted: tuple[str, ...] = ()) -> np.ndarray:
    """Mean square change of each tensor in ``names`` over the last of ``steps`` engine steps on one batch (the inputs
    ``shifted`` at mean 1), by `CONCAT_RATIOS` then name, at one seed."""
    energy = np.zeros((len(CONCAT_RATIOS), len(names)))
    for row, ratio in enumerate(CONCAT_RATIOS):
        shape = _concat_shape(ratio)
        torch.manual_seed(seed)
        model = GraphModel(graph, d, parameterize(d, optimizer), shape)
        opt = EngineOptimizer(param_groups(model, 1e-2, validate.BASE_EPS / 8, optimizer=optimizer,
                                           base_betas=(0.9, 0.99)))
        inputs = _concat_inputs(graph, shape, shifted)
        targets = torch.randint(0, shape.size(graph, "out"), (4, 8))
        seen = []
        for _ in range(steps):
            opt.zero_grad()
            logits, rec = model(None, inputs=inputs, record=True)
            seen.append([rec[name][0].detach().clone() for name in names])
            validate.mean_loss(graph, logits, targets, 4).backward()
            opt.step()
        energy[row] = [(after - before).pow(2).mean().item() for before, after in zip(seen[-2], seen[-1])]
    return energy


def _step_change_slopes(graph, optimizer, d, names: tuple[str, ...], steps: int = 4,
                        shifted: tuple[str, ...] = ()) -> list[float]:
    """Width slopes of the rms change of each tensor in ``names`` over the last of ``steps`` engine steps on one batch
    (the inputs ``shifted`` at mean 1), pooled over 3 seeds, at each of `CONCAT_RATIOS`."""
    energy = sum(_step_change_energy(graph, optimizer, d, names, seed, steps, shifted) for seed in range(3))
    return [log_slope(CONCAT_RATIOS, np.sqrt(energy[:, col])) for col in range(len(names))]


def _step_change_slope_draws(graph, optimizer, d, name: str) -> list[float]:
    """The width slope of ``name``'s rms change (`_step_change_energy`), one per seed: independent slope draws."""
    return [log_slope(CONCAT_RATIOS, np.sqrt(_step_change_energy(graph, optimizer, d, (name,), seed)[:, 0]))
            for seed in range(SETS)]


def _lifting_shared_reader(deciding_heads: bool) -> Graph:
    """W2 reads y = cat(W_a x, W_b t) and, at multiplier n^1/2, z = cat(n^-1/2 x2, t2): under SGD its columns on b's
    coordinates carry z's undiluted t2, n^1/2 above its columns on a's, so its update lifts y's b slice above the
    reading. ``deciding_heads``: y and z also read by unshared SGD heads W_out, W_zout (zero-init with W2)."""
    g = Graph()
    d_in, d_out = g.dim("in"), g.dim("out")
    n, k, cat = g.dim("h", width=1), g.dim("c"), g.dim("cat", width=1)
    y = g.concat([g.linear(g.input("x", d_in, encoding="dense"), n, "W_a"),
                  g.linear(g.input("t", d_in, encoding="dense"), k, "W_b")], (cat,), "y")
    p = g.scale(g.input("x2", n, encoding="dense"), Mono.of(width=Fraction(-1, 2)), name="p")
    z = g.concat([p, g.input("t2", k, encoding="dense")], (cat,), "z")
    out = g.add(g.linear(y, d_out, "W2"), g.linear(z, d_out, "head", shared="W2", scale=Mono.of(width=Fraction(1, 2))))
    if deciding_heads:
        out = g.add(out, g.add(g.linear(y, d_out, "W_out"), g.linear(z, d_out, "W_zout")))
    g.loss(out, CROSS_ENTROPY)
    return g


def test_a_shared_reader_beside_a_deciding_head_keeps_the_statement():
    """Beside W2 (shared, `_lifting_shared_reader`), unshared zero-init SGD heads on y and z reach their gradients,
    but W2's columns carry z's undiluted part and lift y's b slice, a contribution no reader's response bounds: the
    reading stays stated. It really fails: measured, b's change per step grows with width above the engine's delta."""
    graph = _lifting_shared_reader(True)
    d = derive_for(graph, SGD, init_independent_of=("depth",), init=dict.fromkeys(("W2", "W_out", "W_zout"), "zero"))
    assert INPUT_PROPORTIONAL_UPDATE in d.stated
    (measured,) = _step_change_slopes(graph, SGD, d, ("W_b",))
    assert measured > float(d.delta["W_b"].get("width")) + 0.3, measured


def test_a_lifting_shared_reader_alone_keeps_the_statement():
    """Negative control: W2 alone (shared, so undecided) keeps `INPUT_PROPORTIONAL_UPDATE` stated, and the reading
    really fails: measured, b's change per step grows with width above the engine's delta."""
    graph = _lifting_shared_reader(False)
    d = derive_for(graph, SGD, init_independent_of=("depth",), init={"W2": "zero"})
    assert INPUT_PROPORTIONAL_UPDATE in d.stated
    (measured,) = _step_change_slopes(graph, SGD, d, ("W_b",))
    assert measured > float(d.delta["W_b"].get("width")) + 0.3, measured


def _trained_diluted_part() -> Graph:
    """loss(W_out cat(W_h x, n^-1/2 tanh(W_c t))): a fixed part c diluted below the width part, behind a trained W_c."""
    g = Graph()
    d_in, d_out = g.dim("in"), g.dim("out")
    n, k, cat = g.dim("h", width=1), g.dim("c"), g.dim("cat", width=1)
    c = g.scale(g.act(g.linear(g.input("t", d_in, encoding="dense"), k, "W_c"), "tanh"),
                Mono.of(width=Fraction(-1, 2)), name="cc")
    g.loss(g.linear(g.concat([g.linear(g.input("x", d_in, encoding="dense"), n, "W_h"), c], (cat,), "y"), d_out,
                    "W_out"), CROSS_ENTROPY)
    return g


MUON_HEAD = calculus.Assignment([(lambda p, _: p.name == "W_out", MUON, None), (lambda p, _: True, SGD, None)],
                                "Muon head")


def test_a_diluted_part_under_a_deciding_head_is_reported():
    """A zero-init SGD head decides the reading (not stated), but the backward reads c's slice at the whole gradient G
    (`concat.SLICE`'s floor), while the head's grown part, proportional to y, builds it at G times c's dilution n^-1/2:
    W_c's gradient is over-read, a `NotMaximal` on W_c by that gap. Measured, W_c's change per step sits below the
    engine's delta by it (its gradient-linear lr low by the over-read)."""
    graph = _trained_diluted_part()
    d = derive_for(graph, SGD, init_independent_of=("depth",), init={"W_out": "zero"})
    op = d.graph.tensors["y"].producer
    built = solve._concat_built(d, SGD, param_geometry(d.graph), op)[1]
    gap = float((d.grad["cc"] - built).get("width"))
    assert INPUT_PROPORTIONAL_UPDATE not in d.stated and _concat_gaps(d) == [("W_c",)] and gap == 0.5
    slopes = _step_change_slope_draws(graph, SGD, d, "W_c")
    assert abs(np.mean(slopes) - (float(d.delta["W_c"].get("width")) - gap)) < bands.mean(slopes), slopes


def test_a_diluted_part_under_an_undeclared_head_keeps_the_statement():
    """Negative control: a Muon head (no declared column response) leaves the reading stated, and it really fails:
    measured, W_c's change per step falls with width below the engine's delta."""
    graph = _trained_diluted_part()
    d = derive_for(graph, MUON_HEAD, init_independent_of=("depth",), init={"W_out": "zero"})
    assert INPUT_PROPORTIONAL_UPDATE in d.stated
    (measured,) = _step_change_slopes(graph, MUON_HEAD, d, ("W_c",))
    assert measured < float(d.delta["W_c"].get("width")) - 0.3, measured


def _row_weighted_reader() -> Graph:
    """y = cat(x, W_c t) along rows (cat, out), read by W over its other axis (out), then summed over the rows with
    detached weights cat(n^-1/2 u, v): the c rows' output gradients sit n^1/2 above the h rows', and W, contracting
    out, carries that to y's slices (W^T delta_r per row) instead of making them alike."""
    g = Graph()
    d_in, d_out = g.dim("in"), g.dim("out")
    n, k, cat = g.dim("h", width=1), g.dim("c"), g.dim("cat", width=1)
    c = g.linear(g.input("t", (k, d_in), encoding="dense"), d_out, "W_c", over=(d_in,))
    y = g.concat([g.input("x", (n, d_out), encoding="dense"), c], (cat, d_out), "y")
    weights = g.concat([g.scale(g.input("u", n, encoding="dense"), Mono.of(width=Fraction(-1, 2)), name="uu"),
                        g.input("v", k, encoding="dense")], (cat,), "s")
    g.loss(g.mix(g.stop_gradient(weights, name="sd"), g.linear(y, d_in, "W", over=(d_out,)), cat, "red"), CROSS_ENTROPY)
    return g


ADAM_W = calculus.Assignment([(lambda p, _: p.name == "W", ADAM, None), (lambda p, _: True, SGD, None)], "Adam W")


ROW_MEANS = ("u", "x")      # the rows' data, given a common mean: W's bounded gradient is attained there


@pytest.mark.parametrize("optimizer,init,shifted",
                         [(SGD, None, ()), (ADAM_W, None, ()), (SGD, {"W": "zero"}, ROW_MEANS)],
                         ids=["sgd", "adam-reader", "zero-sgd-reader"])
def test_a_reader_contracting_another_axis_keeps_the_statement(optimizer, init, shifted):
    """W reads y over out, not over the joined rows, so neither its init part nor its grown one is alike over the
    parts: the rows' downstream weights put c's slice n^1/2 above the reading. The reading stays stated, and it really
    fails: measured, W_c's change per step grows with width above the engine's delta (its SGD lr sized by the under-read
    gradient). A zero-init SGD W is measured on `ROW_MEANS`: on mean-zero rows its lr is n^1/2 low, hiding it."""
    graph = _row_weighted_reader()
    d = derive_for(graph, optimizer, init_independent_of=("depth",), init=init)
    (measured,) = _step_change_slopes(graph, optimizer, d, ("W_c",), shifted=shifted)
    assert measured > float(d.delta["W_c"].get("width")) + 0.3, measured
    assert INPUT_PROPORTIONAL_UPDATE in d.stated


def _init_grad_slopes(graph, d, name: str, shifted: tuple[str, ...]) -> list[float]:
    """The width slope of parameter ``name``'s init gradient rms (one backward, the inputs ``shifted`` at mean 1), one
    per seed set."""
    def rms(ratio: float, seed: int) -> float:
        shape = _concat_shape(ratio)
        torch.manual_seed(seed)
        model = GraphModel(graph, d, parameterize(d, SGD), shape)
        logits, _ = model(None, inputs=_concat_inputs(graph, shape, shifted))
        validate.mean_loss(graph, logits, torch.randint(0, shape.size(graph, "out"), (4, 8)), 4).backward()
        return model.params[f"{name}__0"].grad.pow(2).mean().sqrt().item()
    return [log_slope(CONCAT_RATIOS, [rms(ratio, seed) for ratio in CONCAT_RATIOS]) for seed in range(SETS)]


@pytest.mark.parametrize("planted", [False, True], ids=["bound", "planted-mean-zero"])
def test_a_reader_over_rows_apart_by_data_attains_its_bounded_gradient(planted, monkeypatch):
    """W's init gradient sums the joined rows, apart by data only: the engine reads it coherent, n^1/2 (a bound), and
    on rows with a common mean (`ROW_MEANS`) it is attained: measured, W's init gradient slope is the engine's. Planted:
    the sum read mean zero (`read_mean_zero`), the engine reads 1 and the measured slope sits n^1/2 above it."""
    graph = _row_weighted_reader()
    if planted:
        read_mean_zero(monkeypatch, lambda graph, c: graph.tensors[c.site].producer.param is graph.params["W"])
    d = derive_for(graph, SGD, Assumptions(gradient_scale="init"), init_independent_of=("depth",), init={"W": "zero"})
    engine = float(d.params["W"].grad.get("width"))
    assert engine == (0 if planted else 0.5)
    slopes = _init_grad_slopes(graph, d, "W", ROW_MEANS)
    assert bool(abs(np.mean(slopes) - engine) > bands.mean(slopes)) is planted, (np.mean(slopes), engine)


@pytest.mark.parametrize("scale", [GradientScale.INIT, GradientScale.TRAINING], ids=lambda s: s.value)
def test_a_reader_passing_the_joined_axis_states_it_at_every_gradient_scale(scale):
    """The slice reading needs readers contracting the joined axis at init too: W over out passes the rows through,
    so `CONTRACTED_CONCAT_AXIS` is stated (on W_c) at either scale, and it really fails: measured, W_c's change per
    step grows with width above the engine's delta. A head contracting the joined axis (the diluted concat's W_out)
    states nothing."""
    graph = _row_weighted_reader()
    d = derive_for(graph, SGD, Assumptions(gradient_scale=scale), init_independent_of=("depth",))
    assert CONTRACTED_CONCAT_AXIS in d.stated and CONTRACTED_CONCAT_AXIS in d.param_stated["W_c"]
    (measured,) = _step_change_slopes(graph, SGD, d, ("W_c",))
    assert measured > float(d.delta["W_c"].get("width")) + 0.3, measured
    head = derive_for(_one_head(), SGD, Assumptions(gradient_scale=scale), init_independent_of=("depth",))
    assert CONTRACTED_CONCAT_AXIS not in head.stated


def test_the_concat_premises_carry_the_slice_reading_they_license():
    """The concat backward reads each part's slice as `select_forward` (g's scale): the premises it states for that
    (`CONTRACTED_CONCAT_AXIS`, `INPUT_PROPORTIONAL_UPDATE`) name that claim, so its credit is conditional on them."""
    for premise in (CONTRACTED_CONCAT_AXIS, INPUT_PROPORTIONAL_UPDATE):
        assert "select_forward" in premise.consequence
    d = derive_for(_row_weighted_reader(), SGD, init_independent_of=("depth",))
    assert any("select_forward" in s.consequence for s in d.stated)


def test_a_positions_concat_states_no_joined_axis_premise():
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    a, b = g.linear(x, d, "W_a"), g.linear(x, d, "W_b")
    g.loss(g.linear(g.concat([a, b], (d,), "cat", along="positions"), g.dim("one", base_size=1), "head"))
    derived = derive_for(g, SGD, init_independent_of=("depth",))
    assert CONTRACTED_CONCAT_AXIS not in derived.stated


MUON_W = calculus.Assignment([(lambda p, _: p.name == "W", MUON, None), (lambda p, _: True, SGD, None)], "Muon W")


def test_a_row_weighted_reader_without_a_declared_response_keeps_the_statement():
    """Negative control: W on Muon (no declared column response) leaves the reading stated, and it really fails:
    measured, W_c's change per step grows with width above the engine's delta."""
    graph = _row_weighted_reader()
    d = derive_for(graph, MUON_W, init_independent_of=("depth",))
    assert INPUT_PROPORTIONAL_UPDATE in d.stated
    (measured,) = _step_change_slopes(graph, MUON_W, d, ("W_c",))
    assert measured > float(d.delta["W_c"].get("width")) + 0.3, measured


def test_concat_dim_must_carry_the_parts_leading_order():
    """The joined dim's size must be the leading order of the parts' sum: a mismatch (the downstream fan-in would
    read another size than the rule's total) and parts on incomparable axes (no single power law) are refused."""
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    h, c, k = (g.linear(x, g.dim(name, **axes), f"W_{name}")
               for name, axes in (("h", {"width": 1}), ("c", {"heads": 1}), ("k", {})))
    with pytest.raises(ValueError, match=r"cat scales as 1, but the sum of the parts' extents \(n, 1\) as n"):
        g.concat([h, k], (g.dim("cat"),), "y")
    with pytest.raises(DerivationError, match=r"no part dominates the size \(n, heads\)"):
        g.concat([h, c], (g.dim("cat2", width=1),), "z")
    assert g.concat([h, k], (g.dim("cat3", width=1),), "w").producer.attrs["axis"].name == "cat3"
