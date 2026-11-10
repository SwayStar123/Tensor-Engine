"""`assumptions.HEAD_AVERAGED_SCORES` against P43 (pro_answers_compare/P43.md): over H heads of a fixed head dimension d
the engine's exponents read scores and shares as head averages, which converge, while no bound uniform over heads holds.
Executed through the shipped ops (`torch_ops.contract` at the factor d^-1/2, `causal_softmax`, `attend`) on the exact
init law of the projected queries / keys / values given the tokens (iid N(0, 1) per head and coordinate, independent
across positions for orthogonal tokens, equal for identical ones)."""
from __future__ import annotations

import math

import pytest
import torch

from tensor_engine import ADAM, derive_for, torch_ops
from tensor_engine.assumptions import HEAD_AVERAGED_SCORES
from tensor_engine.model_zoo.models import attention_block
from tensor_engine.primitives.attend import attend
from tensor_engine.primitives.softmax import causal_softmax

D64 = torch.float64
SEEDS = range(3)
pytestmark = pytest.mark.usefixtures("one_thread")


def _heads(H, d, S, seed, identical=False):
    """(q, k, v, b): per-head features (1, S, H, d) and a readout gradient (H, d)."""
    gen = torch.Generator().manual_seed(seed)

    def draw():
        x = torch.randn(1, 1 if identical else S, H, d, generator=gen, dtype=D64)
        return x.expand(1, S, H, d).clone()
    return draw(), draw(), draw(), torch.randn(H, d, generator=gen, dtype=D64)


def _scores(q, k):
    return torch_ops.contract(q, k, 1, q.shape[-1] ** -0.5)


def test_growing_heads_state_the_head_average_reading():
    """The heads-growing block states the assumption and reads its scores at exponent 0: their head mean square."""
    d = derive_for(attention_block(grow="heads"), ADAM)
    assert HEAD_AVERAGED_SCORES in d.stated
    assert str(d.forward["scores"]) == "1"


@pytest.mark.parametrize("d", [1, 4])
def test_init_max_score_is_log_heads_over_root_d(d):
    """max |s| over 10^6 heads ~ ln(H) / sqrt(d) (a product of Gaussians), far above the sqrt(2 ln N) of a Gaussian of
    the scores' head mean square 1; at d = 1 within the -ln ln N / 2 finite-H correction of the limit."""
    for seed in SEEDS:
        s = _scores(*_heads(10 ** 6, d, 2, seed)[:2])
        top, ms = s.abs().max().item(), s.pow(2).mean().item()
        assert ms == pytest.approx(1.0, abs=0.01)
        assert top > 1.3 * math.sqrt(2 * ms * math.log(s.numel())), top
        if d == 1:
            assert 0.85 <= top / math.log(10 ** 6) <= 1.15, top


@pytest.mark.parametrize("d", [1, 4])
def test_smallest_weight_over_heads_is_a_power_of_heads(d):
    """-ln min_h P_1q / ln H -> beta = sqrt(2 / d) for two distinct tokens, so no (p + 1)^-1 H^-o(1) lower bound (two-sided
    at d = 1; d = 4 approaches beta from above); two identical tokens give every head exactly uniform weights."""
    beta, H = math.sqrt(2 / d), 10 ** 6
    for seed in SEEDS:
        q, k, _, _ = _heads(H, d, 2, seed)
        floor = -math.log(causal_softmax(_scores(q, k))[0, 1].min().item()) / math.log(H)
        assert floor >= 0.8 * beta and (d > 1 or floor <= 1.1 * beta), (floor, beta)
        q, k, _, _ = _heads(H, d, 2, seed, identical=True)
        assert torch.equal(causal_softmax(_scores(q, k))[0, 1], torch.full((2, H), 0.5, dtype=D64))


def _change_shares(H, seed):
    """One SGD step on the queries only (keys and values frozen: the change is linear in the readout gradient b) of
    f = sum_h b_h . A^h_1 (S = 2, d = 1, canonical rate): (max / mean of the head score changes D^h, their mean)."""
    q, k, v, b = _heads(H, 1, 2, seed)
    q.requires_grad_(True)
    (attend(causal_softmax(_scores(q, k)), v)[0, 1] * b).sum().backward()
    causal = torch.ones(2, 2, 1, dtype=D64).tril()
    change = ((_scores(q.detach() - q.grad, k) - _scores(q.detach(), k))[0] * causal).pow(2).sum((0, 1))
    return (change.max() / change.mean()).item(), change.mean().item()


def test_changes_only_head_shares_grow_with_heads():
    """Removing the init part and keeping the change linear in the backward signal does not bound the max / mean share
    (Theta_P(ln^4 H) at S = 2), while the mean change converges to its positive limit."""
    for seed in SEEDS:
        (share_s, _), (_, mean_m), (share_l, mean_l) = (_change_shares(H, seed) for H in (10 ** 3, 10 ** 5, 10 ** 6))
        assert share_l > 4 * share_s, (share_s, share_l)                # (ln 10^6 / ln 10^3)^4 = 16; bounded: 1
        assert mean_l == pytest.approx(mean_m, rel=0.1) and mean_l > 0.1


def _raw_query_gram_floor(n, seed):
    """Smallest eigenvalue of the readout's raw history Gram (1/n)[v0, v1]^T [v0, v1] after one SGD step on
    l(f) = f^2 / 2, f = <v, Y> / n, Y = n^-1/2 M0 a (P43's S = 2, d = 1 example, canonical rate n)."""
    gen = torch.Generator().manual_seed(seed)
    v0, a = (torch.randn(n, generator=gen, dtype=D64) for _ in range(2))
    y = torch_ops.linear(a, torch.randn(n, n, generator=gen, dtype=D64), 1, 1, n ** -0.5)
    v = v0.clone().requires_grad_(True)
    (torch.dot(v, y) / n).pow(2).div(2).backward()
    history = torch.stack((v0, v0 - n * v.grad), 1)
    return torch.linalg.eigvalsh(history.T @ history / n)[0].item()


def test_stable_query_hypothesis_is_not_automatic():
    """SG (raw query Grams' nonzero eigenvalues bounded below) fails: the eigenvalue is positive but O_P(1 / n)."""
    floors = {n: sorted(_raw_query_gram_floor(n, seed) for seed in range(9)) for n in (256, 4096)}
    assert all(f > 0 for fs in floors.values() for f in fs)
    assert floors[4096][4] < floors[256][4] / 4                      # 1 / n: 16x; a lower bound: 1x
