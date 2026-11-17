"""P42 (external derivation P42) against the engine's softmax readings.

  * `test_step2_formula_is_the_shipped_training`: two executed SGD steps (`GraphModel`, `EngineOptimizer`, the engine's
    lr rules) on the attention graph give the scores of the formula `_step2_scores`, for equicorrelated tokens, linear and
    squared losses.
  * `test_step3_update_is_resolved_in_the_shipped_training`: the paired executed third increment resolves P49's third
    update (present, its sign), not its coefficient; a run omitting it is rejected.
  * `test_three_updates_concentrate_at_the_critical_rate`: at beta = 2/3, rho = 1/2, eta = 1/100 the limit's final row
    is certified concentrated after three updates and spread after two.
  * `test_shipped_sgd_k_eff_drops_at_the_third_update`: at fixed S the executed run's K_eff drops at t = 3, not at
    t = 2, on every seed (a finite-size drop, not concentration).
  * `test_score_rate_depends_on_loss_and_gram`: at the derived keys rate, linear and squared losses grow differently.
  * `test_non_attention_softmax_states_the_rate`: a growing-count softmax over per-position logits states it too.
  * `test_rate_needs_trained_logits`: it is stated where the logits depend in value on a stepped
    parameter (stop_gradient and detached uses included).
  * `test_pool_states_the_rate`, `test_feature_softmax_states_the_rate`, `test_sink_softmax_states_the_rate_through_its_sink`,
    `test_depth_read_states_the_rate`, `test_sinkhorn_states_the_rate_over_a_growing_count`: so do pooling over a growing
    block, a feature softmax, a sink softmax (trained sink only), a depth read and Sinkhorn (not at a fixed count).
  * `test_gaussian_scores_spread_without_c_over_keys`: Gaussian scores keep K_eff ~ keys while keys p_max grows.
  * `test_derivative_reading_needs_every_weight_bounded`: K_eff ~ keys does not give the per-entry derivative.
  * `test_derivative_needs_noncancellation`: the executed backward's two-sided bound and its counterexamples.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from experiments.attn_step2 import closed_form
from tensor_engine import SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.assumptions import KEY_COUNT_SCORE_RATE, SPREAD_ATTENTION_BEYOND_SAMPLE
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives.depth_read import attnres_graph
from tensor_engine.primitives.softmax import softmax
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import _ratios_of
from tests.test_claims_attention_limit import _engine_graph

RHO = 0.5           # equicorrelation C = (1 - rho) I + rho 11^T
D64 = torch.float64
SQUARED, LINEAR = (lambda f: (f - 1) ** 2 / 2), (lambda f: -f)


def _step2_scores(gram: np.ndarray, a: float, dloss) -> np.ndarray:
    """Limit scores after two SGD steps, sum loss with coefficient ``a`` on every weight (P42 F1; `closed_form` takes
    orthonormal tokens and squared targets only):
    w = C U^T e, e_p = l_p'(0); D_pq = -3a l_p'(-3a (U w)_p) U_pq (w_q - (U w)_p); s = -2a C D C."""
    size = len(gram)
    window = np.tril(np.ones((size, size))) / np.arange(1, size + 1)[:, None]
    w = gram @ (window.T @ dloss(np.zeros(size)))
    uw = window @ w
    d = -3 * a * dloss(-3 * a * uw)[:, None] * window * (w[None, :] - uw[:, None])
    return -2 * a * gram @ d @ gram


def _softmax_rows(scores: np.ndarray) -> np.ndarray:
    """Causal row softmax (entries q <= p), computed in place."""
    scores[np.triu_indices(len(scores), 1)] = -np.inf
    scores -= scores.max(1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= scores.sum(1, keepdims=True)
    return scores


def _step3_scores(cmul, size: int, a: float, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Limit scores of ``rows`` after two and after three SGD steps (P49 section 1, squared targets equal to 1, sum loss
    with coefficient ``a`` on every weight); ``cmul(X)`` is C X for the token Gram C. u = U^T 1, w = C u; the value
    readout after two steps is Lemma 1 (31); H = a G1, J = a G2 with G_pq = P_pq (f_p - 1)(b_q - f_p) for the
    readout b and output f = P b of that step; s2 = -2 C H C and
    s3 = s2 - 2CJC - CHCH^T CJC - CJCH^T CHC - 2CJCH^T CJC (P49 (49))."""
    count = np.arange(1, size + 1)

    def window(x):                                                      # U x
        return np.cumsum(x) / count

    def window_t(x):                                                    # U^T x
        return np.cumsum((x / count)[::-1])[::-1]

    def right(x):                                                       # x C (C symmetric)
        return cmul(x.T).T

    def attention_gradient(weights, b, f):                              # a G for output f = weights b, in place
        weights *= (a * (f - 1))[:, None]
        weights *= b[None, :] - f[:, None]
        return weights

    u = window_t(np.ones(size))
    w = cmul(u)
    b1 = 3 * a * w
    f1 = window(b1)
    h = np.tri(size) / count[:, None]
    attention_gradient(h, b1, f1)
    v = cmul(window_t(3 * a * window(w) - 1))
    big_b, big_a = u @ w, u @ v
    k = 3 * a - 6 * a ** 3 * big_a + a ** 5 * (3 * big_a ** 2 - big_a * big_b)
    m = -6 * a ** 3 * (big_b - big_a) + 6 * a ** 5 * big_a * (big_b - big_a)
    b2 = k * (w - v) + m * v
    s2 = -2 * right(cmul(h))
    s2_rows = s2[rows]
    p2 = _softmax_rows(s2)
    j = attention_gradient(p2, b2, p2 @ b2)
    picks = np.zeros((len(rows), size))
    picks[np.arange(len(rows)), rows] = 1
    chc = right(cmul(picks.T).T @ h)
    cjc = right(cmul(picks.T).T @ j)
    chch = right(chc @ h.T)
    cjch = right(cjc @ h.T)
    s3 = -2 * chc - 2 * cjc - right(chch @ j) - right(cjch @ h) - 2 * right(cjch @ j)
    return s2_rows, s3


def _dloss(loss) -> callable:
    def derivative(f: np.ndarray) -> np.ndarray:
        x = torch.tensor(f, dtype=D64, requires_grad=True)
        return torch.autograd.grad(loss(x).sum(), x)[0].numpy()
    return derivative


def _seq_exponent(rules, readout: str) -> float:
    """The seq exponent of the one lr that every attention weight shares (P42 trains all of them at one lr)."""
    along = {dict(rules[name].lr.powers).get("seq", 0) for name in ("W_q", "W_k", "W_v", "W_o", readout)}
    assert len(along) == 1
    return float(along.pop())


def _executed_scores(gram: np.ndarray, loss, width: int, seed: int, steps: int = 2, lr: float = 1.0,
                     omit_last: bool = False) -> list:
    """Scores after each of ``steps`` executed SGD steps on sum_p loss(f_p) at the engine's lr rules and base lr ``lr`` (so
    a = lr S^e): the shipped `GraphModel` on the attention graph with frozen tokens of Gram ``gram``, stepped by
    `EngineOptimizer`; ``omit_last`` steps the optimizer on zeroed gradients at the last step."""
    size = len(gram)
    graph = _engine_graph()
    derivation = derive_for(graph, SGD)
    shape = Shape({"d_in": size, "d_model": 1, "head_dim": 1, "heads": 1, "out": 1}, _ratios_of({"width": width, "seq": size}), {})
    torch.default_generator.manual_seed(seed)
    model = GraphModel(graph, derivation, parameterize(derivation, SGD), shape).double()
    model.params["U__0"].requires_grad_(False)                       # frozen token representations
    with torch.no_grad():                                               # orthonormal columns: token Gram exactly C
        model.params["U__0"].copy_(torch.linalg.qr(model.params["U__0"])[0] * width ** 0.5)
    tokens = {"tokens": torch.tensor(np.linalg.cholesky(gram))[None]}
    # beta1 = 0: the engine's SGD executes heavy-ball momentum at base_betas[0]; P42 / P49 step plain SGD
    optimizer = EngineOptimizer(param_groups(model, lr, optimizer=SGD, base_betas=(0.0, DEFAULT_BETAS[1])))
    scores = []
    for step in range(steps):
        optimizer.zero_grad()
        (f,), _ = model(None, inputs=tokens)
        loss(f[0, :, 0]).sum().backward()
        if omit_last and step == steps - 1:
            optimizer.zero_grad(set_to_none=False)
        optimizer.step()
        with torch.no_grad():
            _, recorded = model(None, record=True, inputs=tokens)
        scores.append(recorded["scores"][0][0, :, :, 0].numpy())
    return scores


def _mean_square(scores: np.ndarray) -> float:
    """(1/S^2) sum_{q <= p} s_pq^2."""
    return float((np.tril(scores) ** 2).sum() / len(scores) ** 2)


def _assert_agrees(measured: np.ndarray, predicted: np.ndarray, se: float) -> None:
    """The seed mean of ``measured`` (seeds x entries q <= p) is within ``se`` standard errors of ``predicted`` entry by
    entry and in the per-seed slope of the measured on the predicted (it pools the entries, so it resolves a rescaled
    update the entry bands do not)."""
    seeds = len(measured)
    error = measured.std(0, ddof=1) / math.sqrt(seeds)
    assert (np.abs(measured.mean(0) - predicted) < se * np.maximum(error, 1e-12)).all()
    slopes = (measured * predicted).sum((1, 2)) / (predicted ** 2).sum()
    assert abs(slopes.mean() - 1) < se * slopes.std(ddof=1) / math.sqrt(seeds), slopes.mean()


def test_step2_formula_is_the_shipped_training():
    """Over seeds, the executed scores (entries q <= p) agree with the formula's limit within SE standard errors of the
    seed mean, for the two losses of the rate counterexample (`_assert_agrees`). Width 1024 leaves an O(1/width) shift,
    far below the seed spread; a t_23 tail beyond 5 has probability 5e-5 per check."""
    size, width, seeds, se = 4, 1024, 24, 5
    gram = (1 - RHO) * np.eye(size) + RHO
    a = size ** _seq_exponent(parameterize(derive_for(_engine_graph(), SGD), SGD), "readout")
    for loss in (SQUARED, LINEAR):
        predicted = np.tril(_step2_scores(gram, a, _dloss(loss)))
        measured = np.stack([np.tril(_executed_scores(gram, loss, width, seed)[-1]) for seed in range(seeds)])
        _assert_agrees(measured, predicted, se)


def test_step3_update_is_resolved_in_the_shipped_training():
    """What the executed third update shows about P49's formula at a reachable width, and no more. Per seed, the paired
    third increment (executed scores after three steps minus after two, same run, so the two-step finite-width error
    cancels) is projected on s3 - s2 (`_step3_scores`): its slope m fits the third update's coefficient. Settings
    frozen from pilot seeds 0-15 (width 8192, a = 0.3, theta = a S = 1.2: m = 1.10 +- 0.13); asserted on fresh seeds
    16-47 (1.04 +- 0.18). A coefficient kappa is accepted iff |m - kappa| < SE standard errors: the update is present
    (kappa = 0 rejected) and has its sign (-1 and x3 rejected), while x0.8 and x1.25 (and x0.5) pass, so this width
    does not resolve the coefficient; the band is a t-band on the seed mean, not calibrated against the finite-width
    error's law. Executed control: the same runs with the third step on zeroed gradients must be rejected at kappa = 1."""
    size, width, se, a = 4, 8192, 5, 0.3
    gram = (1 - RHO) * np.eye(size) + RHO
    e = _seq_exponent(parameterize(derive_for(_engine_graph(), SGD), SGD), "readout")
    s2, s3 = (np.tril(x) for x in _step3_scores(lambda x: gram @ x, size, a, np.arange(size)))

    def slopes(seeds, omit_last=False):
        runs = [_executed_scores(gram, SQUARED, width, seed, steps=3, lr=a / size ** e, omit_last=omit_last)
                for seed in seeds]
        increments = np.stack([np.tril(run[2] - run[1]) for run in runs])
        values = (increments * (s3 - s2)).sum((1, 2)) / ((s3 - s2) ** 2).sum()
        return values.mean(), values.std(ddof=1) / math.sqrt(len(values))

    m, error = slopes(range(16, 48))
    accepted = {kappa: abs(m - kappa) < se * error for kappa in (0, 1, -1, 3)}
    assert accepted == {0: False, 1: True, -1: False, 3: False}, (m, error)
    m, error = slopes(range(16, 20), omit_last=True)
    assert not abs(m - 1) < se * error, (m, error)
    assert SPREAD_ATTENTION_BEYOND_SAMPLE in derive_for(_engine_graph(), SGD).stated   # whose training concentrates


def _row_stats(row: np.ndarray) -> tuple[float, float, float]:
    """K_eff / S, S p_max and the score range of a softmax over one row of S keys."""
    p = np.exp(row - row.max())
    p /= p.sum()
    return 1 / (p ** 2).sum() / len(row), len(row) * p.max(), float(np.ptp(row))


def _certified_k_eff(row: np.ndarray) -> float:
    """An upper bound on K_eff / S from the scores alone (`softmax_concentration`): the keys A within h of the top
    carry mass >= 1 - (S - |A|) e^-h, so K_eff <= |A| / (that mass)^2; the least bound over h with S e^-h < 1."""
    size, gaps = len(row), row.max() - row
    bounds = [(gaps <= h).sum() / (1 - (gaps > h).sum() * np.exp(-h)) ** 2 / size
              for h in np.unique(gaps) if size * np.exp(-h) < 1]
    return min(bounds, default=1.0)


def _range_floor(row: np.ndarray) -> float:
    """A lower bound on K_eff / S from the score range R of ``row``: p_max <= e^R / S, so sum p^2 <= e^R / S."""
    return float(np.exp(-np.ptp(row)))


def test_three_updates_concentrate_at_the_critical_rate():
    """P49 (30) in the deterministic limit: beta = 2/3 (a = eta S^(beta - 1)), equicorrelated tokens, squared targets
    equal to 1, eta = 1/100, final row. Concentration is certified, not read off a trend: at S = 8192 the bound
    `_certified_k_eff` on the t = 3 row lies below the floor `_range_floor` that the t = 2 row's range guarantees,
    and the t = 2 row stays within that floor at every size (P49's range scale keys^(59/3) passes log S near 3000, so
    the smaller sizes certify nothing at t = 3)."""
    rho, eta = RHO, 1 / 100
    c = 1 - rho
    for size in (2048, 4096, 8192):
        s2, s3 = _step3_scores(lambda x: c * x + rho * x.sum(0), size, eta * size ** (-1 / 3), np.array([size - 1]))
        assert _row_stats(s2[0])[0] >= _range_floor(s2[0]) > 0.99, size
    assert _certified_k_eff(s3[0]) < _range_floor(s2[0]), (_certified_k_eff(s3[0]), _range_floor(s2[0]))


def test_shipped_sgd_k_eff_drops_at_the_third_update():
    """The shipped path (GraphModel, EngineOptimizer, plain SGD) at S = 8, a = eta S^(-1/3) with eta = 0.4
    (theta = eta S^(2/3) = 1.6), where the limit's final row has K_eff / S = 0.14 at t = 3 and 0.998 at t = 2. On each
    of 8 seeds the executed final row's K_eff / S after three updates (0.13-0.51) is below the lower bound that the
    row's score range after two updates gives (`_range_floor`, 0.86-0.88), while after two updates it is not below the
    bound from one. A finite-size drop at fixed S, not concentration (a row uniform over half its keys would pass,
    with K_eff = Theta(S)), so not an executed refutation of asymptotic spread; that is the limit test's. Width 8192:
    at 2048 the seeds' final-row ranges were 34-510 against the limit's 155."""
    size, width, eta = 8, 8192, 0.4
    gram = (1 - RHO) * np.eye(size) + RHO
    e = _seq_exponent(parameterize(derive_for(_engine_graph(), SGD), SGD), "readout")
    lr = eta * size ** (-1 / 3) / size ** e
    for seed in range(8):
        s1, s2, s3 = (s[size - 1] for s in _executed_scores(gram, SQUARED, width, seed, steps=3, lr=lr))
        assert _row_stats(s2)[0] >= _range_floor(s1), (seed, _row_stats(s2)[0], _range_floor(s1))
        assert _row_stats(s3)[0] < _range_floor(s2), (seed, _row_stats(s3)[0], _range_floor(s2))


def test_score_rate_depends_on_loss_and_gram():
    y = np.random.default_rng(0).uniform(-1, 1, 6)
    assert np.allclose(_step2_scores(np.eye(6), 0.7, lambda f: f - y), closed_form(0.7, y)["score2"], atol=1e-12)

    d = derive_for(M.attention_block(), SGD)
    rules = parameterize(d, SGD)
    # P42's network trains every weight at one lr; the engine's sum-loss rule is it at fixed keys
    # (tests/test_claims_attention_limit.py::test_program_is_sgd)
    e = _seq_exponent(rules, "unembed")   # a = S^e; P42's beta (averaged loss) is 1 + e
    c = 1 - RHO
    squared = (lambda f: f - 1, 6 * (1 + e) - 4, 2511 / 4 * RHO ** 4 * c ** 4)       # (l', growth, limit)
    linear = (lambda f: -np.ones_like(f), 4 * e, 31 / 16 * (6 * RHO * c ** 2) ** 2)
    for dloss, growth, limit in (squared, linear):
        gaps = []
        for size in (256, 512, 1024, 2048):
            gram = (1 - RHO) * np.eye(size) + RHO
            gaps.append(abs(_mean_square(_step2_scores(gram, size ** e, dloss)) / size ** growth / limit - 1))
        assert all(b < a for a, b in zip(gaps, gaps[1:])), gaps        # converges to the limit at this growth
    # no exponent keeps both Theta(1) (squared: e = -1/3, linear: e = 0), so the derived one is stated
    assert KEY_COUNT_SCORE_RATE in d.stated
    assert KEY_COUNT_SCORE_RATE not in derive_for(M.transformer(), SGD).stated       # fixed keys


def _expected_max(keys: int) -> float:
    """E max of ``keys`` standard normals (quadrature of x k phi(x) Phi(x)^(k-1))."""
    x = torch.linspace(-8, 12, 200_001, dtype=torch.float64)
    density = keys * torch.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi) * torch.special.ndtr(x) ** (keys - 1)
    return torch.trapezoid(x * density, x).item()


def _finite_key_bias(keys: int, sigma: float) -> tuple[float, float]:
    """Exact O(1/k) delta-method expectation biases of K_eff / k = (mean w)^2 / mean(w^2) and of -log(mean w),
    w = e^(sigma Z), from the lognormal moments mu_m = E w^m = e^(m^2 sigma^2 / 2); the neglected remainder is the
    third-order delta-method terms, O(k^-2)."""
    m1, m2, m3, m4 = (math.exp(m * m * sigma ** 2 / 2) for m in (1, 2, 3, 4))
    k_eff = ((m2 - m1 ** 2) / m2 - 2 * m1 * (m3 - m1 * m2) / m2 ** 2 + m1 ** 2 * (m4 - m2 ** 2) / m2 ** 3) / keys
    return k_eff, (m2 - m1 ** 2) / (2 * m1 ** 2 * keys)


def test_gaussian_scores_spread_without_c_over_keys():
    """Per draw: K_eff / k -> e^(-sigma^2) and log(k p_max) = sigma max_k Z - sigma^2 / 2 + (log-normaliser fluctuation,
    O_P(k^-1/2) per draw). The mean over draws has a shift from the limit, the O(1/k) expectation bias of
    `_finite_key_bias` (remainder O(k^-2)). Each mean is checked within 4 standard errors (sample sd / sqrt(draws), which
    covers the fluctuation) of its limit plus that shift, and log(k p_max) grows without bound."""
    gen, draws = torch.Generator().manual_seed(0), 128
    sigma = math.sqrt(1 - RHO)
    logs = []
    for power in (8, 12, 16):
        keys = 2 ** power
        scores = (math.sqrt(RHO) * torch.randn(draws, 1, 1, generator=gen, dtype=torch.float64)
                  + sigma * torch.randn(draws, 1, keys, generator=gen, dtype=torch.float64))
        p = softmax(scores, "none")[:, 0]
        bias = _finite_key_bias(keys, sigma)
        for values, expected, shift in ((1 / p.square().sum(-1) / keys, math.exp(-sigma ** 2), bias[0]),
                                        (torch.log(keys * p.max(-1).values),
                                         sigma * _expected_max(keys) - sigma ** 2 / 2, bias[1])):
            error = values.std().item() / math.sqrt(draws)
            assert abs(values.mean().item() - expected - shift) < 4 * error, (keys, values.mean().item(), expected, error)
        logs.append(torch.log(keys * p.max(-1).values))
    for low, high in zip(logs, logs[1:]):
        error = math.sqrt((low.var() + high.var()).item() / draws)
        assert high.mean().item() - low.mean().item() > 4 * error         # keys p_max grows: no C / keys


def _vjp(scores: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """J v for the executed softmax over one row of keys (J symmetric: the backward is the Jacobian product)."""
    s = scores.clone().view(1, 1, -1).requires_grad_(True)
    (softmax(s, "none")[0, 0] @ v).backward()
    return s.grad.view(-1)


def test_derivative_reading_needs_every_weight_bounded():
    """p_1 = k^-1/2, the rest uniform, v = e_1: K_eff / k > 1/2 and v is noncancelling, yet k |J v| / |v| >= sqrt(k) - 1
    (exactly: (J v)_1 = p_1 (1 - p_1)) grows, so `SPREAD_ATTENTION_BEYOND_SAMPLE` names the two-sided weight bounds,
    not K_eff."""
    text = " ".join(SPREAD_ATTENTION_BEYOND_SAMPLE.statement.split())
    assert "supports only the aggregate reading" in text and "every weight in [a/keys, b/keys]" in text
    for keys in (2 ** 8, 2 ** 12, 2 ** 16):
        top = keys ** -0.5
        weights = torch.full((keys,), (1 - top) / (keys - 1), dtype=torch.float64)
        weights[0] = top
        scores = weights.log()
        p = softmax(scores.view(1, 1, -1), "none").view(-1)
        assert torch.allclose(p, weights, rtol=1e-12, atol=0)
        v = torch.zeros(keys, dtype=torch.float64)
        v[0] = 1
        assert 1 / p.square().sum().item() / keys > 0.5 and (v - v.mean()).norm().item() >= 0.5 * v.norm().item()
        assert keys * _vjp(scores, v).norm().item() / v.norm().item() >= (math.sqrt(keys) - 1) * (1 - 1e-12)


def test_derivative_needs_noncancellation():
    keys, gen = 64, torch.Generator().manual_seed(0)
    scores = torch.rand(keys, generator=gen, dtype=torch.float64)          # range 1: weights in [e^-1/k, e/k]
    p = softmax(scores.view(1, 1, -1), "none").view(-1)
    a, b = keys * p.min().item(), keys * p.max().item()
    for _ in range(20):
        v = torch.randn(keys, generator=gen, dtype=torch.float64)
        ratio = _vjp(scores, v).norm().item() / (v - v.mean()).norm().item() * keys
        assert a - 1e-12 <= ratio <= b + 1e-12
    assert _vjp(torch.zeros(keys, dtype=torch.float64), torch.ones(keys, dtype=torch.float64)).abs().max() < 1e-15
    m = keys // 2
    for delta in (0.25, 1e-2, 1e-4):
        scores = torch.tensor([math.log(1 - delta)] * m + [math.log(delta)] * m, dtype=torch.float64)
        p = softmax(scores.view(1, 1, -1), "none").view(-1)
        assert p.max() <= 2 / keys and 1 / p.square().sum() >= keys / 2
        v = torch.tensor([1.0] * m + [-1.0] * m, dtype=torch.float64)
        ratio = _vjp(scores, v).norm().item() / (v.norm().item() / keys)
        assert abs(ratio - 4 * delta * (1 - delta)) < 1e-12


def _keys_softmax(logits: str):
    """A growing-key softmax pooling trained values; its logits (queries' scores against data keys) trained, data, a
    frozen map of data, a stop_gradient of the trained embedding (stepped through the values), a stop_gradient of a map
    of data stepped nowhere else, or a detached use of a gain on data, the gain trained through a second use ("shared")
    or stepped nowhere ("lone")."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim, key_dim = g.dim("heads", width=1), g.dim("head_dim"), g.dim("key_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    source = g.input("raw", vocab) if logits in ("frozen", "never") else h
    on_data = logits in ("data", "shared", "lone")
    queries = (g.input("queries", (heads, key_dim), encoding="dense") if on_data
               else g.linear(source, (heads, key_dim), "W_score"))
    scores = g.contract(queries, g.input("keys", (heads, key_dim), encoding="dense"), key_dim, "scores")
    if logits in ("shared", "lone"):
        scores = g.gain(scores, "gained", (heads,), param_name="G")
        scores.producer.attrs["parameter_detached"] = True
    if logits in ("cut", "never"):
        scores = g.stop_gradient(scores, "detached")
    pooled = g.attend(g.softmax(scores, "probs"), g.linear(h, (heads, head_dim), "W_v"), "pool")
    if logits == "shared":
        pooled = g.gain(pooled, "trained_gain", (heads,), param_name="G")
    g.loss(g.linear(g.reshape(pooled, (d,), "merge"), vocab, "unembed"))
    if logits == "frozen":
        g.freeze("W_score")
    return g


@pytest.mark.parametrize("logits, stated", [("trained", True), ("data", False), ("frozen", False), ("cut", True),
                                            ("never", False), ("shared", True), ("lone", False)])
def test_rate_needs_trained_logits(logits, stated):
    assert (KEY_COUNT_SCORE_RATE in derive_for(_keys_softmax(logits), SGD).stated) is stated


def test_pool_states_the_rate():
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    block = g.dim("block", compression=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    pooled = g.pool(g.linear(x, d, "W_v"), g.linear(x, d, "W_z"), block, "pooled", bias=False)
    g.loss(g.linear(pooled, vocab, "W_out"))
    assert KEY_COUNT_SCORE_RATE in derive_for(g, SGD).stated


def test_attention_pooling_states_the_rate():
    """Softmax pooling over the whole sequence with trained per-key logits (no q . k): `pool` over a block growing like
    the sequence (a softmax of keyless logits is refused: it has no key axis)."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    pooled = g.pool(g.linear(h, d, "W_v"), g.linear(h, d, "W_score"), g.dim("block", seq=1), "pool", bias=False)
    g.loss(g.linear(pooled, vocab, "unembed"))
    assert KEY_COUNT_SCORE_RATE in derive_for(g, SGD).stated
    with pytest.raises(ValueError, match="softmax pooling of values over positions with learned logits is pool"):
        g.softmax(g.linear(h, d, "W_logits"), "probs")


def test_feature_softmax_states_the_rate():
    g = Graph()
    vocab, d, experts = g.dim("vocab"), g.dim("d", width=1), g.dim("experts", base_size=4, experts=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    g.loss(g.linear(g.feature_softmax(g.linear(x, experts, "W_router"), experts, "p"), vocab, "W_out"))
    assert KEY_COUNT_SCORE_RATE in derive_for(g, SGD).stated


def test_sink_softmax_states_the_rate_through_its_sink():
    """Data-only scores: the trained sink logit is the one trained logit, over the growing keys."""
    g = Graph(seq=Mono.of(seq=1))
    heads, key_dim = g.dim("heads", width=1), g.dim("key_dim")
    queries, keys = (g.input(name, (heads, key_dim), encoding="dense") for name in ("queries", "keys"))
    g.loss(g.sink_softmax(g.contract(queries, keys, key_dim, "scores"), "probs"))
    assert KEY_COUNT_SCORE_RATE in derive_for(g, SGD).stated


def test_depth_read_states_the_rate():
    """The trained query reads the growing stack: every input is a source of its logits."""
    assert KEY_COUNT_SCORE_RATE in derive_for(attnres_graph(layers=1), SGD).stated


def _sinkhorn_graph(count: dict[str, int]):
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", **count)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    g.loss(g.sinkhorn(g.linear(x, (n, n), "W_res"), n, n, "B"))
    return g


@pytest.mark.parametrize("count, stated", [({"width": 1}, True), ({}, False)])
def test_sinkhorn_states_the_rate_over_a_growing_count(count, stated):
    assert (KEY_COUNT_SCORE_RATE in derive_for(_sinkhorn_graph(count), SGD).stated) is stated
