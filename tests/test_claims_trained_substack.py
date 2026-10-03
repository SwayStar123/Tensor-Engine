"""Area TrainedStack, the stack with an attention sublayer (tensor_engine/claims/trained_stack.py, `substack_*`,
`prenorm_attn_mixed_*`; T1 part C continued).

The Lean theorems state the depth recursion for ARBITRARY sublayers under four pointwise bounds along the realised
trajectory (output F, shared U0, local U1, prop Lipschitz Λ: ms db_P <= Λ ms s) and prove the MLP sublayer's; the attention
sublayer's bounds are a HYPOTHESIS. Validated here (float64, CPU), on an executed pre-norm transformer stack with causal
multi-head attention (QK-norm, heads growing with width as the engine's `deep_transformer`), the engine's derived rules, Adam:
  * the executed attention sublayer's prop-channel Lipschitz ratio ms(d out) / ms(d stream), at init and after Adam steps, is
    O(1) in width and depth (the hypothesis `hX` holds with Λ = O(1) in the measured regime);
  * the executed stream's change after a few Adam steps is Theta(1) in width and depth at alpha = 1 (the conclusion's regime).
The numerics measure the EXECUTED sublayer (not the Lean model's channel decomposition) and a finite set of sizes; they do
not prove the hypothesis.
"""
from __future__ import annotations

import functools

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.torch_optim import EngineOptimizer

from .models import deep_transformer
from .test_claims_trained_deep import BETAS, D, EPS0, ETA, EPS_NORM, _ms

T, HD, D0 = 6, 8, 4          # positions, head_dim (fixed), input features


@pytest.fixture(autouse=True, scope="module")
def _one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_claims_registered():
    from tensor_engine.claims import trained_stack
    names = {c.name for c in trained_stack.CLAIMS}
    assert {"substack_stream_bound", "prenorm_attn_mixed_stream"} <= names
    for c in trained_stack.CLAIMS:
        assert c.lean_identity.strip() and len(c.statement) > 200, c.name


@functools.lru_cache(maxsize=None)
def _rules():
    d = derive(deep_transformer(biases=False), init_independent_of=("depth",))
    assert d.issues == []
    return parameterize(d, ADAM)


def _norm(x, dim=-1, eps=EPS_NORM):
    return x / torch.sqrt((x ** 2).mean(dim=dim, keepdim=True) + eps)


class _Transformer:
    """x -> embed -> [ln_attn, W_q W_k W_v, QK-norm, causal softmax(q.k), W_o ; ln_mlp, W_up, gelu, W_down] x L (multiplier 1/L) ->
    ln_f -> unembed, with the engine's alpha = 1 rules for `deep_transformer` (heads n/head_dim)."""

    def __init__(self, n, L, seed):
        gen = torch.Generator().manual_seed(seed)
        self.n, self.L, self.H = n, L, n // HD
        val = lambda m: 1.0 if m is None else m.value({"width": float(n), "depth": float(L)})     # noqa: E731
        self.hp = {k: (val(r.init_std), ETA * val(r.lr), EPS0 * val(r.eps)) for k, r in _rules().items()}
        rnd = lambda *s: torch.randn(*s, generator=gen, dtype=D)                                   # noqa: E731
        sd = {k: v[0] for k, v in self.hp.items()}
        self.W0 = {"embed": sd["embed"] * rnd(n, D0), "unembed": sd["unembed"] * rnd(1, n), "ln_f": torch.ones(n, dtype=D)}
        for l in range(L):
            for w in ("W_q", "W_k", "W_v", "W_o", "W_up", "W_down"):
                self.W0[f"{w}.{l}"] = sd[w] * rnd(n, n)
            for g in ("ln_attn", "ln_mlp"):
                self.W0[f"{g}.{l}"] = torch.ones(n, dtype=D)
            for g in ("q_norm", "k_norm"):
                self.W0[f"{g}.{l}"] = torch.ones(HD, dtype=D)
        self.x = rnd(T, D0)
        self.p = {k: v.clone().requires_grad_(True) for k, v in self.W0.items()}
        self.mask = torch.tril(torch.ones(T, T, dtype=torch.bool))

    def attn(self, p, l, h):
        """The attention sublayer's output (before the multiplier) for the stream h (T, n)."""
        a = _norm(h) * p[f"ln_attn.{l}"]
        q, k, v = (( a @ p[f"W_{c}.{l}"].T).reshape(T, self.H, HD) for c in "qkv")
        q = _norm(q) * p[f"q_norm.{l}"]
        k = _norm(k) * p[f"k_norm.{l}"]
        s = torch.einsum("thd,shd->hts", q, k).masked_fill(~self.mask, float("-inf"))
        o = torch.einsum("hts,shd->thd", torch.softmax(s, dim=-1), v).reshape(T, self.n)
        return o @ p[f"W_o.{l}"].T

    def mlp(self, p, l, h):
        m = _norm(h) * p[f"ln_mlp.{l}"]
        return torch.nn.functional.gelu(m @ p[f"W_up.{l}"].T) @ p[f"W_down.{l}"].T

    def stream(self, p, upto=None):
        h = self.x @ p["embed"].T
        for l in range(self.L if upto is None else upto):
            h = h + self.attn(p, l, h) / self.L
            h = h + self.mlp(p, l, h) / self.L
        return h

    def forward(self, p):
        return p["unembed"] @ (_norm(self.stream(p)[-1]) * p["ln_f"])

    def train(self, steps):
        group = lambda k: k.split(".")[0]                                                              # noqa: E731
        groups = [{"params": [self.p[k]], "lr": self.hp[group(k)][1], "eps": self.hp[group(k)][2], "direction": "adam"}
                  for k in self.p]
        opt = EngineOptimizer(groups, betas=BETAS)
        for _ in range(steps):
            opt.zero_grad()
            torch.log1p(torch.exp(-self.forward(self.p)[0])).backward()
            opt.step()


def _detach(p):
    return {k: v.detach() for k, v in p.items()}


@functools.lru_cache(maxsize=None)
def _measure(n, L, seeds=3, steps=5):
    """(stream change after `steps` Adam steps, attention sublayer's executed Lipschitz ratio at init and after training)."""
    sl, lip0, lip1 = [], [], []
    for seed in range(seeds):
        net = _Transformer(n, L, seed)
        gen = torch.Generator().manual_seed(100 + seed)
        p0 = _detach(net.p)
        with torch.no_grad():
            h0 = net.stream(p0)
        net.train(steps)
        p1 = _detach(net.p)
        with torch.no_grad():
            h1 = net.stream(p1)
            sl.append(_ms(h1 - h0))
            for lst, p in ((lip0, p0), (lip1, p1)):
                ratios = []
                for l in range(L):
                    h = net.stream(p, upto=l)
                    v = torch.randn(T, n, generator=gen, dtype=D)
                    v = v / torch.sqrt((v ** 2).mean())
                    ratios.append(_ms(net.attn(p, l, h + 0.3 * v) - net.attn(p, l, h)) / 0.09)
                lst.append(max(ratios))
    return float(np.mean(sl)), float(np.mean(lip0)), float(np.mean(lip1))


CONFIGS = ((32, 2), (128, 2), (64, 4), (64, 8))


def test_attention_sublayer_executed_lipschitz_ratio_is_order_one():
    """The prop-channel Lipschitz ratio of the executed attention sublayer (the hypothesis `Λ` of `substack_ss_bound`): at init and
    after 5 Adam steps with the engine's rules, the worst block's ms(d out)/ms(d stream) is below 3 and does not grow with width or
    depth (mean of 3 seeds, a 0.3-rms random stream perturbation)."""
    vals = {c: _measure(*c) for c in CONFIGS}
    for c, (_, lip0, lip1) in vals.items():
        assert 0 < lip0 < 3 and 0 < lip1 < 3, (c, lip0, lip1)
    base = vals[(64, 4)]
    for c in ((32, 2), (128, 2), (64, 8)):
        assert vals[c][1] < 4 * base[1] and vals[c][2] < 4 * base[2], (c, vals[c], base)


def test_transformer_stack_stream_change_is_order_one():
    """The conclusion's regime: the executed stream change after 5 Adam steps stays within a constant factor over width 32 -> 128
    and depth 2 -> 8 (alpha = 1, the engine's rules, QK-norm transformer; mean of 3 seeds)."""
    vals = [_measure(*c)[0] for c in CONFIGS]
    assert min(vals) > 1e-3 and max(vals) < 6 * min(vals), vals
