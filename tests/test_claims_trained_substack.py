"""Area TrainedStack, the stack with an attention sublayer (tensor_engine/claims/trained_stack.py, `substack_*`,
`attention_*`, `prenorm_attn_mixed_stream`).

The Lean theorems state the depth recursion for ARBITRARY sublayers on T tokens under four pointwise bounds (output F, shared
U0, local U1, prop Lipschitz Λ in the largest token mean square) and prove them for the MLP sublayer and for plain causal
pre-norm attention with a fixed head count (`attention_sublayer_bounds`, from `attention_ops_global`). Checked here on the
shipped torch ops (float64): the two op inequalities hold with their sharp constants, the executed sublayer meets the four
bounds with the Lean constants and its telescope is exact, and the prefix norm is needed. The executed QK-norm transformer
with heads growing with width (the engine's `deep_transformer`, not covered by the proof) is measured: its prop-channel
Lipschitz ratio and its stream change after Adam steps are O(1) in width and depth.
"""
from __future__ import annotations

import functools

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive, parameterize, torch_ops
from tensor_engine.primitives.attend import attend
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.torch_optim import EngineOptimizer

from tensor_engine.model_zoo.models import deep_transformer
from .prenorm_scaffolding import BETAS, D, EPS0, EPS_NORM, ETA, mean_square

T, HD, D0 = 6, 8, 4          # positions, head_dim (fixed), input features


pytestmark = pytest.mark.usefixtures("one_thread")


def test_claims_registered():
    from tensor_engine.claims import trained_stack
    names = {c.name for c in trained_stack.CLAIMS}
    assert {"substack_stream_bound", "attention_ops_global", "attention_sublayer_bounds", "prenorm_attn_mixed_stream"} <= names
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
            sl.append(mean_square(h1 - h0))
            for lst, p in ((lip0, p0), (lip1, p1)):
                ratios = []
                for l in range(L):
                    h = net.stream(p, upto=l)
                    v = torch.randn(T, n, generator=gen, dtype=D)
                    v = v / torch.sqrt((v ** 2).mean())
                    ratios.append(mean_square(net.attn(p, l, h + 0.3 * v) - net.attn(p, l, h)) / 0.09)
                lst.append(max(ratios))
    return float(np.mean(sl)), float(np.mean(lip0)), float(np.mean(lip1))


CONFIGS = ((32, 2), (128, 2), (64, 4), (64, 8))


def test_attention_sublayer_executed_lipschitz_ratio_is_order_one():
    """The prop-channel Lipschitz ratio of the executed QK-norm attention sublayer (the bound `Λ` of `substack_ss_bound`): at init and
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


# ----- the attention sublayer's four bounds (Lean: `attention_ops_global`, `attention_sublayer_bounds`) ---------------------

def _ms(x):
    return (x ** 2).mean(-1)


def test_rmsnorm_lipschitz_is_sharp():
    """ms(N(x) - N(y)) <= ms(x - y)/eps for the executed RMS norm, with ratio -> 1 for inputs far below sqrt(eps)."""
    gen = torch.Generator().manual_seed(0)
    eps = 1e-2
    for scale in (1e-3, 1e-1, 1.0, 30.0):
        x, y = (scale * torch.randn(200, 64, generator=gen, dtype=D) for _ in range(2))
        ratio = _ms(torch_ops.norm(x, 1, eps=eps) - torch_ops.norm(y, 1, eps=eps)) / (_ms(x - y) / eps)
        assert float(ratio.max()) <= 1 + 1e-12, scale
    tiny = 1e-4 * torch.randn(2, 64, generator=gen, dtype=D)
    ratio = _ms(torch_ops.norm(tiny[:1], 1, eps=eps) - torch_ops.norm(tiny[1:], 1, eps=eps)) / (_ms(tiny[0] - tiny[1]) / eps)
    assert 0.999 < float(ratio) <= 1 + 1e-12


def test_causal_softmax_half_oscillation_is_sharp():
    """sum_j |p_i(a + d)_j - p_i(a)_j| <= osc_{j <= i}(d)/2 for every query row of the executed causal softmax; equality is
    approached by two keys at equal scores moved apart by a small amount."""
    gen = torch.Generator().manual_seed(1)
    Tn = 7
    for scale in (0.01, 1.0, 10.0):
        a = scale * torch.randn(50, Tn, Tn, generator=gen, dtype=D)
        d = scale * torch.randn(50, Tn, Tn, generator=gen, dtype=D)
        l1 = (causal_softmax(a + d) - causal_softmax(a)).abs().sum(2)
        mask = torch.ones(Tn, Tn, dtype=torch.bool).tril()
        osc = d.masked_fill(~mask, -torch.inf).amax(2) - d.masked_fill(~mask, torch.inf).amin(2)
        assert bool((l1 <= osc / 2 + 1e-12).all()), scale
    a = torch.zeros(1, 2, 2, dtype=D)
    d = torch.tensor([[[0.0, 0.0], [1e-4, -1e-4]]], dtype=D)
    l1 = (causal_softmax(a + d) - causal_softmax(a)).abs().sum(2)[0, 1]
    assert 0.999 < float(l1 / 1e-4) <= 1


def _attn(x, p, H, eps, kappa):
    """The executed pre-norm causal attention sublayer (shipped ops) on x (T, n), head h the coordinates h*D .. h*D + D - 1."""
    Tn, n = x.shape
    u = torch_ops.norm(x[None], 1, gain=p["g"], eps=eps)
    q, k, v = (torch_ops.linear(u, p[w], 1, 1).reshape(1, Tn, H, n // H) for w in "qkv")
    z = attend(causal_softmax(torch_ops.contract(q, k, 1, kappa)), v).reshape(1, Tn, n)
    return torch_ops.linear(z, p["o"], 1, 1)[0]


def _constants(p, p1, H, n, eps, kappa):
    """The Lean constants (`AttnConst.F / U0 / U1 / Λ`) of the step p -> p1, the envelopes the operator norms of both points."""
    op = lambda w: float(torch.linalg.matrix_norm(w, ord=2))                                       # noqa: E731
    G = max(float(p["g"].abs().max()), float(p1["g"].abs().max()))
    aq = op(p1["q"])                                                # only θ'.q enters (`AttnEnv.q'`)
    ak, av, ao = (max(op(p[w]), op(p1[w])) for w in "kvo")
    dq, dk, dv, do = (op(p1[w] - p[w]) for w in "qkvo")
    dg = float((p1["g"] - p["g"]).abs().max())
    nu = abs(kappa) * n
    KU = 2 * H * ao ** 2 * av ** 2 * (1 + 4 * nu ** 2 * aq ** 2 * ak ** 2 * G ** 4)
    F = H * ao ** 2 * av ** 2 * G ** 2
    U0 = 2 * (H * do ** 2 * av ** 2 * G ** 2 + H * ao ** 2 * dv ** 2 * G ** 2)
    U1 = 3 * (H * ao ** 2 * av ** 2 * G ** 2 * nu ** 2 * G ** 4 * (dq ** 2 * ak ** 2 + aq ** 2 * dk ** 2) + KU * dg ** 2)
    return F, U0, U1, KU * G ** 2 / eps


def _hybrids(p, p1):
    """The telescope's points θ, O', (O', V'), (O', V', Q'), θ' with θ's gain, θ'."""
    step = lambda keys: {w: (p1 if w in keys else p)[w] for w in "gqkvo"}                         # noqa: E731
    return [p, step("o"), step("ov"), step("ovq"), step("ovqk"), p1]


@pytest.mark.parametrize("n,H,Tn", [(16, 2, 5), (64, 4, 9), (48, 3, 17)])
def test_attention_four_bounds_executed(n, H, Tn):
    """The executed sublayer from θ to θ' (random matrices at 1/sqrt(n), gains near 1, steps of 10%) satisfies the four bounds
    with the Lean constants at every position (far from attained here: F, Λ sharpness is tested below), the channels
    (O + V, Q + K + gain, prop) sum exactly to the total change, and the prop channel at i is at most Λ max_{j <= i} ms s_j."""
    gen = torch.Generator().manual_seed(n + Tn)
    eps, kappa = 0.1, 1.0 / (n // H)
    rnd = lambda *s: torch.randn(*s, generator=gen, dtype=D)                                       # noqa: E731
    p = {"g": 1 + 0.1 * rnd(n), **{w: rnd(n, n) / n ** 0.5 for w in "qkvo"}}
    p1 = {w: p[w] + 0.1 * (rnd(n) if w == "g" else rnd(n, n) / n ** 0.5) for w in "gqkvo"}
    F, U0, U1, Lam = _constants(p, p1, H, n, eps, kappa)
    x, s = 2 * rnd(Tn, n), 0.5 * rnd(Tn, n)
    f = [_attn(x, q, H, eps, kappa) for q in _hybrids(p, p1)]
    shared, local, prop = f[2] - f[0], f[5] - f[2], _attn(x + s, p1, H, eps, kappa) - f[5]
    torch.testing.assert_close(shared + local + prop, _attn(x + s, p1, H, eps, kappa) - f[0], rtol=0, atol=1e-12)
    prefix = torch.cummax(_ms(s), 0).values
    ratios = [_ms(f[0]) / F, _ms(shared) / U0, _ms(local) / U1, _ms(prop) / (Lam * prefix)]
    for name, r in zip(("F", "U0", "U1", "Λ"), ratios):
        assert float(r.max()) <= 1, (name, float(r.max()))


def test_attention_output_bound_is_tight_in_the_head_count():
    """F = H ao² av² G² is attained up to o(1): position h < H holds sqrt(n) e_h, the last position the all-ones vector; with
    W_q = c I, W_k = W_v = W_o = I and D = 1, head h attends to position h as c grows, so z holds sqrt(n) in every head
    (ms z = H) while each value has ms 1. Dropping the factor H from F would fail here."""
    H = n = 8
    Tn, eps = H + 1, 1e-6
    x = torch.cat([n ** 0.5 * torch.eye(n, dtype=D), torch.ones(1, n, dtype=D)])
    eye = torch.eye(n, dtype=D)
    p = {"g": torch.ones(n, dtype=D), "q": 200.0 * eye, "k": eye, "v": eye, "o": eye}
    F = _constants(p, p, H, n, eps, 1.0)[0]
    ratio = float(_ms(_attn(x, p, H, eps, 1.0))[-1]) / F
    assert 0.99 < ratio <= 1, ratio


def test_attention_prop_bound_is_attained_up_to_two():
    """Λ = KU G²/eps is attained up to its factor 2 (the value and probability routes are added as 2a² + 2b²): with inputs far
    below sqrt(eps), W_q = W_k = 0 (uniform weights), W_v = W_o = I and every position moved by the same s, the output moves
    by s/sqrt(eps). A Λ without the norm's G²/eps would fail here."""
    gen = torch.Generator().manual_seed(4)
    n, Tn, eps = 16, 5, 1e-2
    eye, zero = torch.eye(n, dtype=D), torch.zeros(n, n, dtype=D)
    p = {"g": torch.ones(n, dtype=D), "q": zero, "k": zero, "v": eye, "o": eye}
    x = 1e-6 * torch.randn(Tn, n, generator=gen, dtype=D)
    s = (1e-5 * torch.randn(n, generator=gen, dtype=D)).expand(Tn, n)
    Lam = _constants(p, p, 1, n, eps, 1.0)[3]
    ratio = _ms(_attn(x + s, p, 1, eps, 1.0) - _attn(x, p, 1, eps, 1.0)) / (Lam * _ms(s))
    assert 0.49 < float(ratio.min()) and float(ratio.max()) <= 0.5, ratio


def test_attention_prop_needs_the_prefix_norm():
    """Moving only the first position moves the output at the last position: a prop bound in the query position's own movement
    (ms s_i) is false, the prefix maximum is needed."""
    gen = torch.Generator().manual_seed(3)
    n, H, Tn = 16, 2, 6
    rnd = lambda *s: torch.randn(*s, generator=gen, dtype=D)                                       # noqa: E731
    p = {"g": torch.ones(n, dtype=D), **{w: rnd(n, n) / n ** 0.5 for w in "qkvo"}}
    x = rnd(Tn, n)
    s = torch.zeros(Tn, n, dtype=D)
    s[0] = rnd(n)
    moved = _ms(_attn(x + s, p, H, 0.1, 0.125) - _attn(x, p, H, 0.1, 0.125))
    assert float(_ms(s)[-1]) == 0 and float(moved[-1]) > 1e-4, float(moved[-1])
