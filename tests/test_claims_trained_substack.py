"""Area TrainedStack, the transformer stack (tensor_engine/claims/trained_stack.py, `substack_*`, `attention_*`,
`mlp_sublayer_bounds`, `prenorm_transformer_*`).

The Lean theorems state the depth recursion for sublayers on T tokens under four bounds (output F, shared U0, local U1, prop
Lipschitz Λ in the largest token mean square), prove them globally for causal pre-norm attention (plain or QK-norm, a fixed
head count) and the pre-norm MLP (relu or gelu) as EXACT sublayers, and conclude that the executed trained transformer's
stream stays within O(1) of its init stream at the engine's alpha = 1 scales (`prenorm_transformer_trained_alpha_one`).
Checked here: the engine's derived rules for `deep_transformer(scale_heads=False)` are the theorem's scales; on the shipped
torch ops (float64) the op inequalities hold with their sharp constants, the executed sublayers meet the four bounds with
the Lean constants and their channels sum exactly, and the prefix norm is needed; the executed transformer's stream
displacement after Adam steps is O(1) in width and depth, for the covered fixed-head configurations and (measured, not
covered) the default growing head count.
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
from .prenorm_scaffolding import BETAS, D, EPS0, EPS_NORM, ETA

T, HD, HFIX, D0 = 6, 8, 4, 4    # positions, head_dim (growing heads), head count (fixed heads), input features
WD0 = 0.1                       # weight decay base constant (lr * wd = ETA * WD0 per step for every group)

pytestmark = pytest.mark.usefixtures("one_thread")


def test_claims_registered():
    from tensor_engine.claims import trained_stack
    names = {c.name for c in trained_stack.CLAIMS}
    assert {"substack_stream_bound", "attention_ops_global", "attention_score_features", "attention_sublayer_bounds",
            "mlp_sublayer_bounds", "prenorm_transformer_trained_alpha_one",
            "prenorm_transformer_trained_nonvacuous"} <= names
    for c in trained_stack.CLAIMS:
        assert c.lean_identity.strip() and len(c.statement) > 200, c.name


@functools.lru_cache(maxsize=None)
def _derived(scale_heads, qk_norm):
    d = derive(deep_transformer(biases=False, scale_heads=scale_heads, qk_norm=qk_norm), init_independent_of=("depth",))
    assert d.issues == []
    return parameterize(d, ADAM), d.factors


@pytest.mark.parametrize("qk_norm", [False, True])
def test_engine_rules_are_the_theorems_scales(qk_norm):
    """`PTAdamW`'s alpha = 1 scales are the engine's derivation for `deep_transformer(scale_heads=False)` under Adam: multipliers
    1, the embedding's init and lr width^0, every block matrix's init width^-1/2 and lr width^-1, every gain's lr width^0,
    every group's lr times weight decay width^0 (`AWLay`: 0 <= η λ <= 2 with O(1) base constants), the score factor
    width^-1 (`hκ`: κ n = O(1)) and the residual factor depth^-1."""
    rules, factors = _derived(False, qk_norm)
    exps = lambda m: (m.get("width"), m.get("depth"))                                               # noqa: E731
    mats = ("W_q", "W_k", "W_v", "W_o", "W_up", "W_down")
    gains = ("ln_attn", "ln_mlp") + (("q_norm", "k_norm") if qk_norm else ())
    assert set(mats + gains + ("embed",)) <= set(rules)
    for k in mats + gains + ("embed",):
        assert exps(rules[k].multiplier) == (0, 0), k
    assert exps(rules["embed"].init_std) == (0, 0) and exps(rules["embed"].lr) == (0, 0)
    for k in mats:
        assert exps(rules[k].init_std) == (-0.5, 0) and exps(rules[k].lr) == (-1, 0), k
    for k in gains:
        assert exps(rules[k].lr) == (0, 0), k
    for k in mats + gains + ("embed",):
        assert tuple(a + b for a, b in zip(exps(rules[k].lr), exps(rules[k].weight_decay))) == (0, 0), k
    assert exps(factors["scores"]) == (-1, 0)
    assert exps(factors["res_attn"]) == exps(factors["res_mlp"]) == (0, -1)


def _norm(x, dim=-1, eps=EPS_NORM):
    return x / torch.sqrt((x ** 2).mean(dim=dim, keepdim=True) + eps)


class _Transformer:
    """x -> embed -> [ln_attn, W_q W_k W_v, (QK-norm), causal softmax(κ q.k), W_o ; ln_mlp, W_up, gelu, W_down] x L
    (multiplier 1/L) -> ln_f -> unembed, with the engine's alpha = 1 rules for `deep_transformer`: fixed heads (HFIX heads of
    D = n/HFIX, the score factor n^-1) or growing heads (n/HD heads of D = HD, the factor 1); the factor's O(1) base constant,
    which the engine leaves undetermined (the theorem needs only κ n = O(1)), gives κ = 1/D in both. Trained by the engine's
    Adam with its weight decay."""

    def __init__(self, n, L, seed, scale_heads, qk_norm, wd0=WD0):
        gen = torch.Generator().manual_seed(seed)
        self.n, self.L, self.qk = n, L, qk_norm
        self.H = n // HD if scale_heads else HFIX
        self.Dh = n // self.H
        rules, factors = _derived(scale_heads, qk_norm)
        val = lambda m: 1.0 if m is None else m.value({"width": float(n), "depth": float(L)})     # noqa: E731
        self.kappa = val(factors["scores"]) * (1 / HD if scale_heads else HFIX)
        self.hp = {k: (val(r.init_std), ETA * val(r.lr), EPS0 * val(r.eps), wd0 * val(r.weight_decay))
                   for k, r in rules.items()}
        rnd = lambda *s: torch.randn(*s, generator=gen, dtype=D)                                   # noqa: E731
        sd = {k: v[0] for k, v in self.hp.items()}
        self.W0 = {"embed": sd["embed"] * rnd(n, D0), "unembed": sd["unembed"] * rnd(1, n), "ln_f": torch.ones(n, dtype=D)}
        for l in range(L):
            for w in ("W_q", "W_k", "W_v", "W_o", "W_up", "W_down"):
                self.W0[f"{w}.{l}"] = sd[w] * rnd(n, n)
            for g in ("ln_attn", "ln_mlp"):
                self.W0[f"{g}.{l}"] = torch.ones(n, dtype=D)
            if qk_norm:
                for g in ("q_norm", "k_norm"):
                    self.W0[f"{g}.{l}"] = torch.ones(self.Dh, dtype=D)
        self.x = rnd(T, D0)
        self.p = {k: v.clone().requires_grad_(True) for k, v in self.W0.items()}
        self.mask = torch.tril(torch.ones(T, T, dtype=torch.bool))

    def attn(self, p, l, h):
        """The attention sublayer's output (before the multiplier) for the stream h (T, n)."""
        a = _norm(h) * p[f"ln_attn.{l}"]
        q, k, v = ((a @ p[f"W_{c}.{l}"].T).reshape(T, self.H, self.Dh) for c in "qkv")
        if self.qk:
            q = _norm(q) * p[f"q_norm.{l}"]
            k = _norm(k) * p[f"k_norm.{l}"]
        s = (self.kappa * torch.einsum("thd,shd->hts", q, k)).masked_fill(~self.mask, float("-inf"))
        o = torch.einsum("hts,shd->thd", torch.softmax(s, dim=-1), v).reshape(T, self.n)
        return o @ p[f"W_o.{l}"].T

    def mlp(self, p, l, h):
        m = _norm(h) * p[f"ln_mlp.{l}"]
        return torch.nn.functional.gelu(m @ p[f"W_up.{l}"].T) @ p[f"W_down.{l}"].T

    def streams(self, p, upto=None):
        """The stream after the embedding and after every sublayer (`PNTf.fwd`)."""
        h = [self.x @ p["embed"].T]
        for l in range(self.L if upto is None else upto):
            h.append(h[-1] + self.attn(p, l, h[-1]) / self.L)
            h.append(h[-1] + self.mlp(p, l, h[-1]) / self.L)
        return h

    def forward(self, p):
        return p["unembed"] @ (_norm(self.streams(p)[-1][-1]) * p["ln_f"])

    def train(self, steps):
        group = lambda k: k.split(".")[0]                                                              # noqa: E731
        groups = [{"params": [self.p[k]], "lr": self.hp[group(k)][1], "eps": self.hp[group(k)][2],
                   "weight_decay": self.hp[group(k)][3], "direction": "adam"} for k in self.p]
        opt = EngineOptimizer(groups, betas=BETAS)
        for _ in range(steps):
            opt.zero_grad()
            torch.log1p(torch.exp(-self.forward(self.p)[0])).backward()
            opt.step()


def _detach(p):
    """A copy (the optimizer updates the parameters in place)."""
    return {k: v.detach().clone() for k, v in p.items()}


def _mxs(x):
    """The largest token mean square (`mxs`)."""
    return float((x ** 2).mean(-1).max())


@functools.lru_cache(maxsize=None)
def _measure(n, L, scale_heads, qk_norm, wd0=WD0, seeds=3, steps=5):
    """(the trained stream's largest displacement from the init stream over the 2L sublayers, the init stream's largest mxs,
    the attention sublayer's executed Lipschitz ratio at init and after training), means of `seeds` seeds."""
    disp, base, lip0, lip1 = [], [], [], []
    for seed in range(seeds):
        net = _Transformer(n, L, seed, scale_heads, qk_norm, wd0)
        gen = torch.Generator().manual_seed(100 + seed)
        p0 = _detach(net.p)
        with torch.no_grad():
            h0 = net.streams(p0)
        net.train(steps)
        p1 = _detach(net.p)
        with torch.no_grad():
            h1 = net.streams(p1)
            disp.append(max(_mxs(a - b) for a, b in zip(h1, h0)))
            base.append(max(_mxs(a) for a in h0))
            for lst, p in ((lip0, p0), (lip1, p1)):
                ratios = []
                for l in range(L):
                    h = net.streams(p, upto=l)[-1]
                    v = 0.3 * torch.randn(T, n, generator=gen, dtype=D)
                    ratios.append(_mxs(net.attn(p, l, h + v) - net.attn(p, l, h)) / _mxs(v))
                lst.append(max(ratios))
    return float(np.mean(disp)), float(np.mean(base)), float(np.mean(lip0)), float(np.mean(lip1))


CONFIGS = ((32, 2), (128, 2), (512, 2), (64, 4), (64, 8), (64, 16))
# (scale_heads, qk_norm): the theorem covers fixed heads, plain or QK-norm; the engine's default (growing heads) is measured.
SETTINGS = ((False, True), (False, False), (True, True))


@pytest.mark.parametrize("scale_heads,qk_norm", SETTINGS)
def test_attention_sublayer_executed_lipschitz_ratio_is_order_one(scale_heads, qk_norm):
    """The prop-channel Lipschitz ratio of the executed attention sublayer (the bound `Λ`): at init and after 5 Adam steps with
    the engine's rules, the worst block's mxs(d out)/mxs(d stream) is below 3 and does not grow with width or depth (mean of
    3 seeds, a random stream perturbation of entries 0.3 N(0, 1))."""
    vals = {c: _measure(*c, scale_heads, qk_norm) for c in CONFIGS}
    for c, (_, _, lip0, lip1) in vals.items():
        assert 0 < lip0 < 3 and 0 < lip1 < 3, (c, lip0, lip1)
    base = vals[(64, 4)]
    for c in ((32, 2), (128, 2), (512, 2), (64, 8), (64, 16)):
        assert vals[c][2] < 4 * base[2] and vals[c][3] < 4 * base[3], (c, vals[c], base)


@pytest.mark.parametrize("scale_heads,qk_norm", SETTINGS)
def test_transformer_stream_displacement_is_order_one(scale_heads, qk_norm):
    """The theorem's conclusion on the executed network: after 5 AdamW steps the trained stream's largest displacement from
    the init stream over all 2L sublayers, and the init stream, stay within a constant factor over width 32 -> 512 and depth
    2 -> 16 (alpha = 1, the engine's rules; mean of 3 seeds), and the displacement grows by at most 30% from width 128 to
    512 (a power law n^0.4 would multiply it by 1.7)."""
    vals = {c: _measure(*c, scale_heads, qk_norm) for c in CONFIGS}
    disp, base = [v[0] for v in vals.values()], [v[1] for v in vals.values()]
    assert min(disp) > 1e-3 and max(disp) < 6 * min(disp), disp
    assert max(base) < 6 * min(base), base
    assert vals[(512, 2)][0] < 1.3 * vals[(128, 2)][0], (vals[(128, 2)], vals[(512, 2)])


def test_transformer_stream_displacement_at_the_largest_decay():
    """As above at the largest decay the theorem allows (lr * wd = 2 per step, base decay 2 / ETA), fixed heads with QK-norm:
    the displacement stays within a constant factor over width and depth and grows by at most 30% from width 128 to 512."""
    wd0 = 2 / ETA
    vals = {c: _measure(*c, False, True, wd0) for c in ((128, 2), (512, 2), (64, 4), (64, 16))}
    disp = [v[0] for v in vals.values()]
    assert min(disp) > 1e-3 and max(disp) < 6 * min(disp), disp
    assert vals[(512, 2)][0] < 1.3 * vals[(128, 2)][0], (vals[(128, 2)], vals[(512, 2)])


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


def _attn(x, p, H, eps, kappa, qk=None):
    """The executed pre-norm causal attention sublayer (shipped ops) on x (T, n), head h the coordinates h*D .. h*D + D - 1;
    `qk`: QK-norm's eps (gains p["gq"], p["gk"] over the head dimension), None for plain attention."""
    Tn, n = x.shape
    u = torch_ops.norm(x[None], 1, gain=p["g"], eps=eps)
    q, k, v = (torch_ops.linear(u, p[w], 1, 1).reshape(1, Tn, H, n // H) for w in "qkv")
    if qk is not None:
        q, k = torch_ops.norm(q, 1, gain=p["gq"], eps=qk), torch_ops.norm(k, 1, gain=p["gk"], eps=qk)
    z = attend(causal_softmax(torch_ops.contract(q, k, 1, kappa)), v).reshape(1, Tn, n)
    return torch_ops.linear(z, p["o"], 1, 1)[0]


def _op(w):
    return float(torch.linalg.matrix_norm(w, ord=2))


def _constants(p, p1, H, n, eps, kappa, qk=None):
    """The Lean constants (`AttnConst.F / U0 / U1 / Λ`) of the step p -> p1, the envelopes the operator norms of both points;
    the feature constants ρ, μ of `attention_score_features` (1, 0 for plain attention)."""
    G = max(float(p["g"].abs().max()), float(p1["g"].abs().max()))
    aq = _op(p1["q"])                                               # only θ'.q enters (`AttnEnv.q'`)
    ak, av, ao = (max(_op(p[w]), _op(p1[w])) for w in "kvo")
    dq, dk, dv, do = (_op(p1[w] - p[w]) for w in "qkvo")
    dg = float((p1["g"] - p["g"]).abs().max())
    if qk is None:
        rho, mu = 1.0, 0.0
    else:
        rho = max(float(t[w].abs().max()) for t in (p, p1) for w in ("gq", "gk")) / qk ** 0.5
        mu = max(float((p1[w] - p[w]).abs().max()) for w in ("gq", "gk")) / qk ** 0.5
    nu = abs(kappa) * n
    mv = lambda a, d: 2 * mu ** 2 * a ** 2 + 2 * rho ** 2 * d ** 2                                  # noqa: E731
    KU = 2 * H * ao ** 2 * av ** 2 * (1 + 4 * nu ** 2 * rho ** 4 * aq ** 2 * ak ** 2 * G ** 4)
    F = H * ao ** 2 * av ** 2 * G ** 2
    U0 = 2 * (H * do ** 2 * av ** 2 * G ** 2 + H * ao ** 2 * dv ** 2 * G ** 2)
    U1 = 3 * (H * ao ** 2 * av ** 2 * G ** 2 * nu ** 2 * rho ** 2 * G ** 4 * (ak ** 2 * mv(aq, dq) + aq ** 2 * mv(ak, dk))
              + KU * dg ** 2)
    return F, U0, U1, KU * G ** 2 / eps


def _hybrids(p, p1):
    """The telescope's points θ, O', (O', V'), (O', V', Q', fq'), θ' with θ's gain, θ'."""
    step = lambda keys: {w: (p1 if w in keys else p)[w] for w in p}                               # noqa: E731
    return [p, step({"o"}), step({"o", "v"}), step({"o", "v", "q", "gq"}), step(set(p) - {"g"}), p1]


@pytest.mark.parametrize("n,H,Tn,qk", [(16, 2, 5, None), (64, 4, 9, None), (48, 3, 17, None), (16, 2, 5, 0.05),
                                       (48, 3, 17, 0.05)])
def test_attention_four_bounds_executed(n, H, Tn, qk):
    """The executed sublayer from θ to θ' (random matrices at 1/sqrt(n), gains near 1, steps of 10%; plain or QK-norm)
    satisfies the four bounds with the Lean constants at every position (F, Λ sharpness is tested below), the channels
    (O + V, Q + K + gain, prop) sum exactly to the total change, and the prop channel at i is at most Λ max_{j <= i} ms s_j."""
    gen = torch.Generator().manual_seed(n + Tn)
    eps, kappa = 0.1, 1.0 / (n // H)
    rnd = lambda *s: torch.randn(*s, generator=gen, dtype=D)                                       # noqa: E731
    p = {"g": 1 + 0.1 * rnd(n), **{w: rnd(n, n) / n ** 0.5 for w in "qkvo"}}
    if qk is not None:
        p |= {w: 1 + 0.1 * rnd(n // H) for w in ("gq", "gk")}
    p1 = {w: p[w] + 0.1 * (rnd(*p[w].shape) if p[w].dim() == 1 else rnd(n, n) / n ** 0.5) for w in p}
    F, U0, U1, Lam = _constants(p, p1, H, n, eps, kappa, qk)
    x, s = 2 * rnd(Tn, n), 0.5 * rnd(Tn, n)
    f = [_attn(x, q, H, eps, kappa, qk) for q in _hybrids(p, p1)]
    shared, local, prop = f[2] - f[0], f[5] - f[2], _attn(x + s, p1, H, eps, kappa, qk) - f[5]
    torch.testing.assert_close(shared + local + prop, _attn(x + s, p1, H, eps, kappa, qk) - f[0], rtol=0, atol=1e-12)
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


# ----- the score feature maps (Lean: `attention_score_features`) -------------------------------------------------------

def test_attention_local_channel_reads_the_qk_gain_step():
    """A QK-norm gain-only step (every matrix and the norm gain fixed) moves the output through the local channel only; with
    δq = δk = δg = 0 the bound U1 is its feature-step term alone (μ² of `attention_score_features`), which must be
    positive."""
    gen = torch.Generator().manual_seed(8)
    n, H, Tn, eps, qk = 16, 2, 7, 0.1, 0.05
    rnd = lambda *s: torch.randn(*s, generator=gen, dtype=D)                                       # noqa: E731
    p = {"g": torch.ones(n, dtype=D), **{w: rnd(n, n) / n ** 0.5 for w in "qkvo"},
         "gq": torch.ones(n // H, dtype=D), "gk": torch.ones(n // H, dtype=D)}
    p1 = {**p, "gq": 1 + 0.3 * rnd(n // H), "gk": 1 + 0.3 * rnd(n // H)}
    U1 = _constants(p, p1, H, n, eps, 1.0, qk)[2]
    x = 2 * rnd(Tn, n)
    local = _attn(x, p1, H, eps, 1.0, qk) - _attn(x, p, H, eps, 1.0, qk)
    assert 0 < float(_ms(local).max()) <= U1


def _qknorm(x, gain, H, eps):
    """`qkNorm`: the executed rmsnormGain on every head's D coordinates of x (..., n)."""
    n = x.shape[-1]
    return torch_ops.norm(x.reshape(*x.shape[:-1], H, n // H), 1, gain=gain, eps=eps).reshape(x.shape)


def test_qk_norm_feature_constants_are_sharp():
    """QK-norm with |γ| <= Γ: ms f(x) <= (Γ²/eps) ms x, ms(f x - f y) <= (Γ²/eps) ms(x - y) and, for a gain step of entries
    <= δ, ms(f' x - f x) <= (δ²/eps) ms x; all three ratios reach 1 for inputs far below sqrt(eps) with a uniform gain and
    step (constants ρ = Γ/sqrt(eps), μ = δ/sqrt(eps))."""
    gen = torch.Generator().manual_seed(5)
    n, H, eps = 24, 3, 1e-2
    rnd = lambda *s: torch.randn(*s, generator=gen, dtype=D)                                       # noqa: E731
    g, dg = 1 + 0.3 * rnd(n // H), 0.2 * rnd(n // H)
    Gam, delta = float(g.abs().max()), float(dg.abs().max())
    for scale in (1e-4, 1e-1, 1.0, 30.0):
        x, y = scale * rnd(100, n), scale * rnd(100, n)
        f = lambda z, gg: _qknorm(z, gg, H, eps)                                                       # noqa: E731
        assert float((_ms(f(x, g)) / (Gam ** 2 / eps * _ms(x))).max()) <= 1 + 1e-12
        assert float((_ms(f(x, g) - f(y, g)) / (Gam ** 2 / eps * _ms(x - y))).max()) <= 1 + 1e-12
        assert float((_ms(f(x, g + dg) - f(x, g)) / (delta ** 2 / eps * _ms(x))).max()) <= 1 + 1e-12
    G1, d1 = torch.full((n // H,), 1.5, dtype=D), torch.full((n // H,), 0.2, dtype=D)
    x, y = 1e-6 * rnd(2, n), 1e-6 * rnd(2, n)
    f = lambda z, gg: _qknorm(z, gg, H, eps)                                                           # noqa: E731
    for r in (_ms(f(x, G1)) / (1.5 ** 2 / eps * _ms(x)), _ms(f(x, G1) - f(y, G1)) / (1.5 ** 2 / eps * _ms(x - y)),
              _ms(f(x, G1 + d1) - f(x, G1)) / (0.2 ** 2 / eps * _ms(x))):
        assert 0.999 < float(r.min()) and float(r.max()) <= 1 + 1e-12


# ----- the MLP sublayer (Lean: `mlp_sublayer_bounds`) ------------------------------------------------------------------

ACTS = {"relu": (torch.relu, 1.0), "gelu": (torch.nn.functional.gelu, 1.25)}


def _mlp(x, p, eps, act):
    """The executed pre-norm MLP on every token of x (T, n): W_down act(W_up rmsnormGain(x))."""
    u = torch_ops.norm(x, 1, gain=p["g"], eps=eps)
    return torch_ops.linear(act(torch_ops.linear(u, p["a"], 1, 1)), p["b"], 1, 1)


def _mlp_constants(p, p1, eps, L):
    """`MlpConst.F / U0 / Λ` of the step p -> p1 with the activation's Lipschitz constant L."""
    G = max(float(p["g"].abs().max()), float(p1["g"].abs().max()))
    aA, aB = (max(_op(p[w]), _op(p1[w])) for w in "ab")
    dA, dB = (_op(p1[w] - p[w]) for w in "ab")
    dg = float((p1["g"] - p["g"]).abs().max())
    F = aB ** 2 * aA ** 2 * G ** 2
    U0 = 2 * G ** 2 * dB ** 2 * aA ** 2 + 2 * aB ** 2 * L ** 2 * (2 * G ** 2 * dA ** 2 + 2 * aA ** 2 * dg ** 2)
    return F, U0, aB ** 2 * L ** 2 * aA ** 2 * G ** 2 / eps


@pytest.mark.parametrize("act", ["relu", "gelu"])
@pytest.mark.parametrize("n,m", [(16, 32), (48, 24)])
def test_mlp_four_bounds_executed(n, m, act):
    """The executed MLP sublayer from θ to θ' meets F, U0 (its whole own change) and the prop bound Λ ms s per token, and the
    channels sum exactly to the total change."""
    gen = torch.Generator().manual_seed(n + m)
    fn, L = ACTS[act]
    eps = 0.1
    rnd = lambda *s: torch.randn(*s, generator=gen, dtype=D)                                       # noqa: E731
    p = {"g": 1 + 0.1 * rnd(n), "a": rnd(m, n) / n ** 0.5, "b": rnd(n, m) / m ** 0.5}
    p1 = {"g": p["g"] + 0.1 * rnd(n), "a": p["a"] + 0.1 * rnd(m, n) / n ** 0.5, "b": p["b"] + 0.1 * rnd(n, m) / m ** 0.5}
    F, U0, Lam = _mlp_constants(p, p1, eps, L)
    x, s = 2 * rnd(9, n), 0.5 * rnd(9, n)
    own, prop = _mlp(x, p1, eps, fn) - _mlp(x, p, eps, fn), _mlp(x + s, p1, eps, fn) - _mlp(x, p1, eps, fn)
    torch.testing.assert_close(own + prop, _mlp(x + s, p1, eps, fn) - _mlp(x, p, eps, fn), rtol=0, atol=1e-12)
    assert float((_ms(_mlp(x, p, eps, fn)) / F).max()) <= 1
    assert float((_ms(own) / U0).max()) <= 1
    assert float((_ms(prop) / (Lam * _ms(s))).max()) <= 1


def test_mlp_output_and_prop_bounds_are_attained():
    """F = aB² aA² G² and Λ = aB² Lφ² aA² G²/eps are attained (ratio -> 1): relu, W_up = W_down = I, positive inputs. A
    positive input far above sqrt(eps) makes the normed input ms 1 = G²; positive inputs far below sqrt(eps) moved by a
    positive s move the output by s/sqrt(eps)."""
    n, eps = 16, 1e-2
    eye = torch.eye(n, dtype=D)
    p = {"g": torch.ones(n, dtype=D), "a": eye, "b": eye}
    F, _, Lam = _mlp_constants(p, p, eps, 1.0)
    big = 100 * torch.rand(3, n, generator=torch.Generator().manual_seed(6), dtype=D) + 100
    assert 0.999 < float((_ms(_mlp(big, p, eps, torch.relu)) / F).min())
    tiny, s = 1e-6 * torch.ones(3, n, dtype=D), 1e-7 * torch.ones(3, n, dtype=D)
    r = _ms(_mlp(tiny + s, p, eps, torch.relu) - _mlp(tiny, p, eps, torch.relu)) / (Lam * _ms(s))
    assert 0.999 < float(r.min()) and float(r.max()) <= 1 + 1e-12


def test_mlp_own_change_reads_the_gain_step():
    """A gain-only step (matrices fixed, relu, W_up = W_down = I, inputs far above sqrt(eps)) moves the output by about
    δg²: U0's gain term 4 aB² Lφ² aA² δg² is needed (a U0 without it is 0 here) and is within 4 of attained."""
    n, eps = 16, 1e-2
    eye = torch.eye(n, dtype=D)
    p = {"g": torch.ones(n, dtype=D), "a": eye, "b": eye}
    p1 = {**p, "g": torch.full((n,), 1.2, dtype=D)}
    U0 = _mlp_constants(p, p1, eps, 1.0)[1]
    x = 100 * torch.rand(3, n, generator=torch.Generator().manual_seed(7), dtype=D) + 100
    r = _ms(_mlp(x, p1, eps, torch.relu) - _mlp(x, p, eps, torch.relu)) / U0
    assert 0.24 < float(r.min()) and float(r.max()) <= 1, r


def test_gelu_lipschitz_constant():
    """The executed gelu (erf form) has |gelu a| <= |a| and slope at most the constant of `actOK_gelu` (5/4); its largest
    slope is about 1.129, so 5/4 is within 11% of sharp."""
    a = torch.linspace(-12, 12, 200001, dtype=D)
    g = torch.nn.functional.gelu(a)
    assert bool((g.abs() <= a.abs() + 1e-15).all())
    slope = float((torch.diff(g) / torch.diff(a)).abs().max())
    assert 1.12 < slope <= ACTS["gelu"][1], slope

