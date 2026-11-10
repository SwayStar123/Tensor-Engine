"""P42's refutations against the engine's attention readings (pro_answers_compare/P42.md, task 114c).

  * `test_score_rate_depends_on_loss_and_gram`: two SGD steps of one causal head on frozen equicorrelated tokens
    (P42 F1's closed form, checked against `experiments.attn_step2.closed_form` at orthonormal tokens), at the lr
    exponent along the keys the engine derives for that network: a linear loss moves the scores Theta(1), squared
    targets Theta(keys); the derivation states `KEY_COUNT_SCORE_RATE` where the keys grow and not where they are fixed;
  * `test_gaussian_scores_spread_without_c_over_keys`: Theta(1) Gaussian scores through the executed softmax keep
    K_eff / keys -> e^(-sigma^2) while the largest weight is keys^(-1+o(1)), above every C / keys (P42 F7), the case
    `SPREAD_ATTENTION` now separates from a bounded score range;
  * `test_derivative_needs_noncancellation`: the executed softmax backward (autograd) sits between a/k and b/k times
    |v - mean v| for weights in [a/k, b/k], annihilates a constant v at uniform weights, and two equally frequent key
    types (K_eff >= k/2, p_max <= 2/k) give the ratio 4 delta (1 - delta) -> 0 (P42 open item 3).
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import torch

from experiments.attn_step2 import closed_form
from tensor_engine import SGD, derive_for, parameterize
from tensor_engine.assumptions import KEY_COUNT_SCORE_RATE
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives.softmax import softmax

RHO = 0.5           # equicorrelation C = (1 - rho) I + rho 11^T


def _step2_scores(gram: np.ndarray, a: float, dloss) -> np.ndarray:
    """Limit scores after two SGD steps, sum loss with coefficient ``a`` on every weight (P42 F1):
    w = C U^T e, e_p = l_p'(0); D_pq = -3a l_p'(-3a (U w)_p) U_pq (w_q - (U w)_p); s = -2a C D C."""
    size = len(gram)
    window = np.tril(np.ones((size, size))) / np.arange(1, size + 1)[:, None]
    w = gram @ (window.T @ dloss(np.zeros(size)))
    uw = window @ w
    d = -3 * a * dloss(-3 * a * uw)[:, None] * window * (w[None, :] - uw[:, None])
    return -2 * a * gram @ d @ gram


def _mean_square(scores: np.ndarray) -> float:
    """(1/S^2) sum_{q <= p} s_pq^2."""
    return float((np.tril(scores) ** 2).sum() / len(scores) ** 2)


def test_score_rate_depends_on_loss_and_gram():
    y = np.random.default_rng(0).uniform(-1, 1, 6)
    assert np.allclose(_step2_scores(np.eye(6), 0.7, lambda f: f - y), closed_form(0.7, y)["score2"], atol=1e-12)

    d = derive_for(M.attention_block(), SGD)
    rules = parameterize(d, SGD)
    # P42's network trains every weight at one lr; the engine's sum-loss rule is it at fixed keys
    # (tests/test_claims_attention_limit.py::test_program_is_sgd)
    along = {dict(rules[name].lr.powers).get("seq", 0) for name in ("W_q", "W_k", "W_v", "W_o", "unembed")}
    assert len(along) == 1
    e = float(along.pop())          # a = S^e; P42's beta (averaged loss) is 1 + e
    c = 1 - RHO
    squared = (lambda f: f - 1, 6 * (1 + e) - 4, 2511 / 4 * RHO ** 4 * c ** 4)       # (l', growth, limit)
    linear = (lambda f: -np.ones_like(f), 4 * e, 31 / 16 * (6 * RHO * c ** 2) ** 2)
    for dloss, growth, limit in (squared, linear):
        gaps = []
        for size in (256, 512, 1024, 2048):
            gram = (1 - RHO) * np.eye(size) + RHO
            gaps.append(abs(_mean_square(_step2_scores(gram, size ** e, dloss)) / size ** growth / limit - 1))
        assert all(b < a for a, b in zip(gaps, gaps[1:])) and gaps[-1] < 0.06, gaps
    # no exponent keeps both Theta(1) (squared: e = -1/3, linear: e = 0), so the derived one is stated
    assert KEY_COUNT_SCORE_RATE in d.stated
    assert KEY_COUNT_SCORE_RATE not in derive_for(M.transformer(), SGD).stated       # fixed keys


def test_gaussian_scores_spread_without_c_over_keys():
    gen = torch.Generator().manual_seed(0)
    sigma = math.sqrt(1 - RHO)
    scaled = []
    for power in (8, 12, 16):
        keys = 2 ** power
        scores = (math.sqrt(RHO) * torch.randn(128, 1, 1, generator=gen, dtype=torch.float64)
                  + sigma * torch.randn(128, 1, keys, generator=gen, dtype=torch.float64))
        p = softmax(scores, "none")[:, 0]
        k_eff = 1 / p.square().sum(-1)
        assert abs(k_eff.median().item() / keys / math.exp(-sigma ** 2) - 1) < 0.05
        # median keys * p_max: e^{sigma m_k} / e^{sigma^2 / 2}, m_k the median of the max of k standard normals
        median_max = NormalDist().inv_cdf(0.5 ** (1 / keys))
        predicted = math.exp(sigma * median_max - sigma ** 2 / 2)
        measured = (keys * p.max(-1).values).median().item()
        assert abs(measured / predicted - 1) < 0.1, (keys, measured, predicted)
        scaled.append(predicted)
    assert scaled[-1] > 2.5 * scaled[0]         # grows like e^{sigma sqrt(2 ln k)}: no C / keys


def _vjp(scores: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """J v for the executed softmax over one row of keys (J symmetric: the backward is the Jacobian product)."""
    s = scores.clone().view(1, 1, -1).requires_grad_(True)
    (softmax(s, "none")[0, 0] @ v).backward()
    return s.grad.view(-1)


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
