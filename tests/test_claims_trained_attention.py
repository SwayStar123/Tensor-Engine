"""Area TrainedAttention (tensor_engine/claims/trained_attention.py): rule-level soundness for the TRAINED pre-norm attention
block (no gradient independence), validated numerically on a real block trained by the shipped Adam.

Network (float64, CPU): tokens (one-hot, V of them, T positions) -> embed (a trained linear layer on the one-hot input) -> RMS
norm with gain -> W_q, W_k, W_v -> per-head scores (`torch_ops.contract`, multiplier kappa) -> `torch_ops.causal_softmax` ->
`torch_ops.attend` -> W_o -> residual add -> RMS norm with gain -> unembed, trained on the cross-entropy of the LAST position's
logits by the shipped `EngineOptimizer` (Adam) with the parameterization `derive_for` finds (the two variants of
`tests/models.py::attention_block`: heads growing at fixed head_dim, and a fixed number of heads with head_dim growing).
  * `test_claims_registered`, `test_scales_are_the_derived_rules`: the theorems' scales (init, lr, kappa, the forward
    exponents of `Attn.vals` / `AttnHd.vals`) are the engine's derivation;
  * `test_trained_block_has_the_engine_exponents`: the Lean MODEL's channel decomposition of the trained block (hybrid base
    point: matrices at W0, last step dW, grown part G; `lchg` and the ops executed at the moved inputs) has every tensor's
    and change's mean square at most N^(2e) up to a small slope tolerance, e the engine's exponent; and the attention part of
    the head_dim block is far BELOW its bound (engine finding 9: attention learns one step late; the theorems are upper
    bounds and assert no attainment);
  * `test_adam_entries_are_bounded`: the shipped Adam's executed step has entries <= lr adamBound (`Cond.eE`), the init
    matrices have the operator norm^2 <= 64 s^2 (m + n) (`Cond.opE`);
  * `test_deterministic_lemmas`: the Lean lemmas behind the per-op bounds (`softmax_change_sq`, `contract_change_sq`,
    `ms_linear_entry`, `norm_change_le`, `attend_jensen`) on random data;
  * `test_heads_concentration`: the deterministic finding (`oneRow`: a bounded change of the input puts the whole output
    into one head, H times the average share, inside the operator-norm event) and its numerical counterpart: an Adam-trained
    block with H heads of fixed head_dim has a head share that grows only like a logarithm, the per-head score maxima
    saturate; with bounded heads the share is at most H;
  * `test_repeated_tokens_break_value_independence`: at init the attention output's scale is ms(v) / T only for DISTINCT tokens
    (the base-point claim `fZ`), Theta(ms v) when tokens repeat (why the witness does not grow `seq`);
  * `test_base_point_claims_at_init`: the scores' / logits' CLT bounds `fS` / `fU` at init.
Round 6 (the Gaussian witness, `trained_attention_gaussian_witness`, `trained_attention_lower_event`):
  * `test_chi_lower_tail`: the chi-square lower tail P(sum Z_i^2 <= n/2) against the proved bound (e^(1/4)/sqrt 2)^n;
  * `test_gaussian_witness_network`: the witness network of `Rules.TrainedAttn.Gw` (two heads, V = 2, T = 2, six
    independent Gaussian arrays at the engine's scales) simulated in float64 over many draws at several widths: the
    attention weights are nonzero and not uniform, the second moments E[q_i^2], E[S^2], E[lg^2] and E[ms(Z)] are below the
    proved bounds, the identity E[1_F <h,o>^2] = N^-1 E[1_F |h|^2 |Z|^2] behind the non-cancellation bound holds, and the
    norm-input lower-bound event fails with empirical frequency ~ 0 while the PROVED bound `probBound` is below 1/2 only for
    N of the order 2^24 (the bound is far from tight; the numerics show the real failure probability is negligible).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive_for, parameterize, torch_ops
from tensor_engine.claims import (RULE_MODEL_ATTN_HD_ADAM_TRAINED, RULE_MODEL_ATTN_HD_ADAM_TRAINED_NATURAL,
                                  RULE_MODEL_ATTN_PLAIN_ADAM_TRAINED, RULE_MODEL_ATTN_PLAIN_ADAM_TRAINED_NATURAL,
                                  TRAINED_ATTENTION_ADAM_ENTRIES, TRAINED_ATTENTION_CHI_LOWER,
                                  TRAINED_ATTENTION_GAUSSIAN_EVENT, TRAINED_ATTENTION_GAUSSIAN_WITNESS,
                                  TRAINED_ATTENTION_GLIN, TRAINED_ATTENTION_HEADS_FINDING,
                                  TRAINED_ATTENTION_LOWER_EVENT, TRAINED_ATTENTION_NONVACUOUS,
                                  TRAINED_ATTENTION_SCORE_CONSTS)
from tensor_engine.torch_optim import EngineOptimizer

from .models import attention_block

D64 = torch.float64
ETA, EPS0, BETAS = 0.3, 0.1, (0.9, 0.99)
EPS_NORM = 1e-6
SEQ = 8


@pytest.fixture(autouse=True, scope="module")
def _one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _ms(x):
    return float((x ** 2).mean())


def test_claims_registered():
    claims = (TRAINED_ATTENTION_ADAM_ENTRIES, TRAINED_ATTENTION_SCORE_CONSTS, TRAINED_ATTENTION_HEADS_FINDING,
              RULE_MODEL_ATTN_HD_ADAM_TRAINED, RULE_MODEL_ATTN_HD_ADAM_TRAINED_NATURAL,
              TRAINED_ATTENTION_GAUSSIAN_EVENT, RULE_MODEL_ATTN_PLAIN_ADAM_TRAINED,
              RULE_MODEL_ATTN_PLAIN_ADAM_TRAINED_NATURAL, TRAINED_ATTENTION_NONVACUOUS,
              TRAINED_ATTENTION_CHI_LOWER, TRAINED_ATTENTION_GLIN, TRAINED_ATTENTION_GAUSSIAN_WITNESS,
              TRAINED_ATTENTION_LOWER_EVENT)
    from tensor_engine.claims import trained_attention
    assert set(claims) == set(trained_attention.CLAIMS)           # every registered claim is listed here
    assert len({c.name for c in claims}) == len(claims)
    for c in claims:
        assert c.lean_identity.strip() and len(c.statement) > 200


def _derived(grow):
    d = derive_for(attention_block(grow=grow), ADAM)
    return d, parameterize(d, ADAM)


@pytest.mark.parametrize("grow", ["heads", "head_dim"])
def test_scales_are_the_derived_rules(grow):
    """`Scales` is stated with the engine's derived scales: init std width^-1/2 and lr width^-1 for W_q, W_k, W_v, W_o, the
    embedding / norm gains at init 1 and lr 1, the unembedding at init and lr width^-1; and the forward exponents are those
    of `Attn.vals` (heads) / `AttnHd.vals` (head_dim): the scores width^0 resp. width^-1/2, attention weights seq^-1,
    attention output seq^-1/2, logits width^-1/2."""
    d, rules = _derived(grow)
    val = lambda m, n: m.value({"width": float(n), "seq": float(SEQ)})   # noqa: E731
    for name, init, lr in (("embed", 0.0, 0.0), ("ln", 0.0, 0.0), ("ln_f", 0.0, 0.0), ("W_q", -0.5, -1.0),
                           ("W_k", -0.5, -1.0), ("W_v", -0.5, -1.0), ("W_o", -0.5, -1.0), ("unembed", -1.0, -1.0)):
        r = rules[name]
        assert math.isclose(val(r.init_std, 64), 64 ** init) and math.isclose(val(r.lr, 64), 64 ** lr), name
    fwd = {k: str(v) for k, v in d.forward.items()}
    assert fwd["scores"] == ("1" if grow == "heads" else "n^(-1/2)")
    assert (fwd["probs"], fwd["attn"], fwd["merge"], fwd["W_o"], fwd["unembed"]) == (
        "seq^-1", "seq^(-1/2)", "seq^(-1/2)", "seq^(-1/2)", "n^(-1/2)")
    assert str(d.factors["scores"]) == ("1" if grow == "heads" else "n^-1")


class Block:
    """The trained block of the module docstring; ``decomposition`` is the Lean model's (`TrainedAttn.Inst`)."""

    def __init__(self, grow, n, T=SEQ, V=16, Hfix=2, Dfix=8, seed=0, distinct=True):
        gen = torch.Generator().manual_seed(seed)
        self.grow, self.n, self.T, self.V = grow, n, T, V
        self.H, self.D = (n // Dfix, Dfix) if grow == "heads" else (Hfix, n // Hfix)
        d, rules = _derived(grow)
        val = lambda m: 1.0 if m is None else m.value({"width": float(n), "seq": float(T)})   # noqa: E731
        self.hp = {k: (val(r.init_std), ETA * val(r.lr), EPS0 * val(r.eps)) for k, r in rules.items()}
        self.kappa = 1.0 if str(d.factors["scores"]) == "1" else 1.0 / n
        shapes = {"embed": (n, V), "W_q": (n, n), "W_k": (n, n), "W_v": (n, n), "W_o": (n, n), "unembed": (V, n)}
        self.W0 = {k: self.hp[k][0] * torch.randn(*s, generator=gen, dtype=D64) for k, s in shapes.items()}
        self.W0["ln"] = torch.ones(n, dtype=D64)
        self.W0["ln_f"] = torch.ones(n, dtype=D64)
        self.tok = torch.randperm(V, generator=gen)[:T] if distinct else torch.zeros(T, dtype=torch.long)
        self.x = torch.nn.functional.one_hot(self.tok, V).to(D64)
        self.target = int(torch.randint(0, V, (1,), generator=gen))
        self.p = {k: v.clone().requires_grad_(True) for k, v in self.W0.items()}

    def forward(self, p):
        T, H, D, n = self.T, self.H, self.D, self.n
        h = torch_ops.linear(self.x[None], p["embed"], 1, 1)
        xh = torch_ops.norm(h, 1, p["ln"], EPS_NORM)
        q, k, v = (torch_ops.linear(xh, p[w], 1, 1).view(1, T, H, D) for w in ("W_q", "W_k", "W_v"))
        probs = torch_ops.causal_softmax(torch_ops.contract(q, k, 1, self.kappa))
        o = torch_ops.linear(torch_ops.attend(probs, v).reshape(1, T, n), p["W_o"], 1, 1)
        y = torch_ops.norm(h + o, 1, p["ln_f"], EPS_NORM)
        return torch_ops.linear(y, p["unembed"], 1, 1)[0]

    def train(self, steps):
        groups = [{"params": [self.p[k]], "lr": self.hp[k][1], "eps": self.hp[k][2], "direction": "adam"} for k in self.p]
        opt = EngineOptimizer(groups, betas=BETAS)
        snaps = [{k: v.detach().clone() for k, v in self.p.items()}]
        for _ in range(steps):
            opt.zero_grad()
            lg = self.forward(self.p)[-1]
            torch.nn.functional.cross_entropy(lg[None], torch.tensor([self.target])).backward()
            opt.step()
            snaps.append({k: v.detach().clone() for k, v in self.p.items()})
        return snaps

    def decomposition(self, snaps):
        W0, T, n, H, D, V = self.W0, len(snaps) - 1, self.n, self.H, self.D, self.V
        dW = {k: snaps[T][k] - snaps[T - 1][k] for k in W0}
        G = {k: snaps[T - 1][k] - snaps[0][k] for k in W0}
        Tn = self.T
        z3 = lambda *s: torch.zeros(3, *s, dtype=D64)    # noqa: E731

        def lchg(name, x, dx):
            W, S, Gr = W0[name], dW[name], G[name]
            f = lambda M, u: u @ M.T                      # noqa: E731
            return torch.stack([f(S, x) + f(S, dx[0]) + f(Gr, dx[0]), f(W, dx[1]) + f(Gr, dx[1]) + f(W, dx[0]),
                                f(W, dx[2]) + f(Gr, dx[2])])

        def nchg(gain, dgain, x, dx):
            base = torch_ops.norm(x, 1, gain, EPS_NORM)
            return torch.stack([torch_ops.norm(x + dx[c], 1, gain + (dgain if c == 0 else 0), EPS_NORM) - base
                                for c in range(3)])

        out = {}
        h = self.x @ W0["embed"].T
        dh = lchg("embed", self.x, z3(Tn, V))
        xh = torch_ops.norm(h, 1, W0["ln"], EPS_NORM)
        dxh = nchg(W0["ln"], dW["ln"], h, dh)
        qr = Tn - 1
        q, dq = xh[qr] @ W0["W_q"].T, lchg("W_q", xh[qr], dxh[:, qr])
        k, dk = xh @ W0["W_k"].T, lchg("W_k", xh, dxh)
        v, dv = xh @ W0["W_v"].T, lchg("W_v", xh, dxh)
        qh, kh, vh = q.view(H, D), k.view(Tn, H, D), v.view(Tn, H, D)
        dqh, dkh, dvh = dq.view(3, H, D), dk.view(3, Tn, H, D), dv.view(3, Tn, H, D)
        S = self.kappa * torch.einsum("hd,shd->hs", qh, kh)
        dS = torch.stack([self.kappa * torch.einsum("hd,shd->hs", qh + dqh[c], kh + dkh[c]) - S for c in range(3)])
        P = torch.softmax(S, -1)
        dP = torch.stack([torch.softmax(S + dS[c], -1) - P for c in range(3)])
        Z = torch.einsum("hs,shd->hd", P, vh)
        dZ = torch.stack([torch.einsum("hs,shd->hd", P + dP[c], vh + dvh[c]) - Z for c in range(3)])
        Zf, dZf = Z.reshape(n), dZ.reshape(3, n)
        o, dO = Zf @ W0["W_o"].T, lchg("W_o", Zf, dZf)
        res, dres = h[qr] + o, dh[:, qr] + dO
        y = torch_ops.norm(res, 1, W0["ln_f"], EPS_NORM)
        dy = nchg(W0["ln_f"], dW["ln_f"], res, dres)
        lg, dlg = y @ W0["unembed"].T, lchg("unembed", y, dy)
        out.update(h=h, dh=dh, xh=xh, dxh=dxh, q=q, dq=dq, k=k, dk=dk, v=v, dv=dv, S=S, dS=dS, P=P, dP=dP, Z=Zf,
                   dZ=dZf, o=o, dO=dO, res=res, dres=dres, y=y, dy=dy, lg=lg, dlg=dlg)
        return out, dW


# the width exponents e of the engine's evaluation (`Attn.vals` / `AttnHd.vals`): ms <= N^(2 e); every change width^0
FORWARD_E = {"heads": {"S": 0.0, "lg": -0.5}, "head_dim": {"S": -0.5, "lg": -0.5}}


def _measure(grow, widths, steps=3, seeds=2):
    rows = {}
    for n in widths:
        acc = []
        for seed in range(seeds):
            b = Block(grow, n, seed=seed)
            dec, _ = b.decomposition(b.train(steps))
            r = {name: _ms(dec[name]) for name in ("h", "xh", "q", "k", "v", "S", "P", "Z", "o", "res", "y", "lg")}
            for name in ("dh", "dxh", "dq", "dk", "dv", "dS", "dP", "dZ", "dO", "dres", "dy", "dlg"):
                for c in range(3):
                    r[f"{name}{c}"] = _ms(dec[name][c])
            acc.append(r)
        rows[n] = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
    return rows


def _slope(widths, vals):
    vals = np.maximum(np.array(vals, dtype=float), 1e-300)
    return float(np.polyfit(np.log(widths), np.log(vals), 1)[0])


@pytest.mark.parametrize("grow", ["heads", "head_dim"])
def test_trained_block_has_the_engine_exponents(grow):
    """Every tensor's mean square and every channel's change of the trained block grows at most like N^(2e) (up to a slope
    tolerance) for the engine's exponent e; the attention part of the head_dim block is far below its bound."""
    widths = (128, 256, 512)
    rows = _measure(grow, widths)
    tol = 0.35
    forward_e = {"S": FORWARD_E[grow]["S"], "lg": -0.5}
    for name in ("h", "xh", "q", "k", "v", "P", "Z", "o", "res", "y"):
        assert _slope(widths, [rows[n][name] for n in widths]) <= tol, name       # width exponent 0
    for name, e in forward_e.items():
        assert _slope(widths, [rows[n][name] for n in widths]) <= 2 * e + tol, name
    for name in ("dh", "dxh", "dq", "dk", "dv", "dS", "dP", "dZ", "dO", "dres", "dy", "dlg"):
        for c in range(3):
            vals = [rows[n][f"{name}{c}"] for n in widths]
            if max(vals) > 0:                                                   # the prop channel of a one-block graph is 0
                assert _slope(widths, vals) <= tol, (name, c)
    if grow == "head_dim":
        # engine finding 9: the attention part is far below the envelope after three steps (no attainment asserted)
        for name in ("dS1", "dP1"):
            assert _slope(widths, [rows[n][name] for n in widths]) < -0.5, name


@pytest.mark.parametrize("grow", ["heads", "head_dim"])
def test_adam_entries_are_bounded(grow):
    """`Cond.eE` ...: the executed Adam step has entries at most lr adamBound(beta1, beta2) whatever the gradients (here: the
    gradients of the real loss); `Cond.opE` ...: the Gaussian init matrices have |W0 v|^2 <= 64 sd^2 (m + n) |v|^2."""
    b1, b2 = BETAS
    bound = (1 - b1) / ((1 - b1 / math.sqrt(b2)) * math.sqrt(1 - b2))
    b = Block(grow, 128)
    snaps = b.train(4)
    for k in b.W0:
        lr = b.hp[k][1]
        for s in range(1, len(snaps)):
            assert float((snaps[s][k] - snaps[s - 1][k]).abs().max()) <= lr * bound * (1 + 1e-9), k
        W = b.W0[k]
        if W.dim() == 2:
            m, n = W.shape
            top = float(torch.linalg.matrix_norm(W, 2)) ** 2
            assert top <= 64 * b.hp[k][0] ** 2 * (m + n), k


def test_deterministic_lemmas():
    """The Lean lemmas behind the per-op bounds, on random data (including adversarial draws)."""
    rng = np.random.default_rng(0)
    sm = lambda a: np.exp(a - a.max()) / np.exp(a - a.max()).sum()      # noqa: E731
    for _ in range(200):
        T = int(rng.integers(2, 12))
        a = rng.normal(size=T) * rng.uniform(0, 3)
        M = rng.uniform(0, 2)
        d = rng.uniform(-M, M, size=T)
        p = sm(a).max()
        # softmax_change_sq: sum_s (P'_s - P_s)^2 <= 4 e^(4M) p^2 sum_s d_s^2
        assert ((sm(a + d) - sm(a)) ** 2).sum() <= 4 * math.exp(4 * M) * p ** 2 * (d ** 2).sum() + 1e-15
        # attend_jensen: (sum_s P_s v_s)^2 <= sum_s P_s v_s^2 ; attend_cs: Cauchy-Schwarz
        v = rng.normal(size=T)
        assert (sm(a) @ v) ** 2 <= sm(a) @ (v ** 2) + 1e-15
        w = rng.normal(size=T)
        assert (w @ v) ** 2 <= (w ** 2).sum() * (v ** 2).sum() + 1e-12
        # contract_change_sq (one head, D coordinates)
        Dn, kap = int(rng.integers(1, 9)), rng.uniform(0.1, 2)
        q, dq, k, dk = (rng.normal(size=Dn) for _ in range(4))
        lhs = (kap * (q + dq) @ (k + dk) - kap * q @ k) ** 2
        rhs = 3 * kap ** 2 * ((dq ** 2).sum() * (k ** 2).sum() + (q ** 2).sum() * (dk ** 2).sum()
                              + (dq ** 2).sum() * (dk ** 2).sum())
        assert lhs <= rhs + 1e-12
        # ms_linear_entry: ms(k W x) <= k^2 a^2 n^2 ms(x) for |W_ij| <= a (worst case: x = sign of a row sum pattern)
        m_, n_, a_, k_ = int(rng.integers(1, 6)), int(rng.integers(1, 9)), rng.uniform(0.1, 1.5), rng.uniform(0.2, 2)
        Wm = a_ * np.sign(rng.normal(size=(m_, n_)))
        x = rng.normal(size=n_)
        for xx in (x, np.sign(Wm[0])):
            assert ((k_ * Wm @ xx) ** 2).mean() <= k_ ** 2 * a_ ** 2 * n_ ** 2 * (xx ** 2).mean() + 1e-12
        # norm_change_le: ms(N_(G+dG)(h+dh) - N_G(h)) <= 2 g^2 min(4 ms(dh)/xl, 4) + 2 a^2 when ms(h) >= xl
        n2 = int(rng.integers(2, 10))
        h = rng.normal(size=n2) + rng.uniform(-1, 1)
        dh = rng.normal(size=n2) * rng.uniform(0, 3)
        G = rng.uniform(-2, 2, size=n2)
        dG = rng.uniform(-0.5, 0.5, size=n2)
        gam, aa, xl = float(np.abs(G).max()), float(np.abs(dG).max()), (h ** 2).mean()
        nrm = lambda u, g: u / math.sqrt((u ** 2).mean() + 1e-6) * g       # noqa: E731
        change = ((nrm(h + dh, G + dG) - nrm(h, G)) ** 2).mean()
        assert change <= 2 * gam ** 2 * min(4 * (dh ** 2).mean() / xl, 4) + 2 * aa ** 2 + 1e-12


def test_heads_concentration():
    """`heads_concentration` and its numerical counterpart. (1) `oneRow`: operator norm^2 <= 64 s^2 (m + n) and a bounded input
    change whose image lies entirely in head 0 (H times the average share). (2) Adam-trained blocks: with a bounded number of
    heads the head share is at most H (deterministic: `headSup_of_heads_le`); with H growing heads of fixed head_dim the
    share of the large change channels grows only like a logarithm (the maxima of heavy-tailed head norms), and the per-head
    score maxima saturate: no polynomial concentration, so the engine's rules are not contradicted (the theorem needs the
    per-head conditions as hypotheses all the same)."""
    for H, Dn, s in ((1, 4, 0.7), (3, 5, 0.3), (8, 8, 1.0)):
        n = H * Dn
        W = np.zeros((n, n))
        W[0, :] = s                                               # row (head 0, coordinate 0)
        assert np.linalg.norm(W, 2) ** 2 <= 64 * s ** 2 * (2 * n)
        y = W @ np.ones(n)
        head = (y.reshape(H, Dn) ** 2).sum(1)
        assert head[0] == pytest.approx(H * Dn * (y ** 2).mean()) and head[1:].sum() == 0.0

    def shares(grow, widths):
        out = {}
        for n in widths:
            acc = []
            for seed in range(2):
                b = Block(grow, n, seed=seed)
                dec, _ = b.decomposition(b.train(3))
                H, Dn = b.H, b.D
                r = {}
                for name in ("dq", "dk", "dv"):
                    for c in (0, 1):
                        x = dec[name][c].reshape(-1, H, Dn)
                        hs = (x ** 2).sum(-1)                      # (positions, heads)
                        r[f"{name}{c}"] = float((hs.max(-1).values / hs.mean(-1)).max())
                r["maxS"] = float(dec["S"].abs().max())
                r["maxdS1"] = float(dec["dS"][1].abs().max())
                acc.append(r)
            out[n] = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
        return out

    bounded = shares("head_dim", (64, 256))
    for n in bounded:
        for k, v in bounded[n].items():
            if k.startswith("d"):
                assert v <= 2.0 + 1e-9, (n, k, v)                 # H = 2 heads: at most H times the average share
    growing = shares("heads", (64, 512))                           # H = 8 and 64 heads
    for k in ("dq1", "dk1", "dv1"):
        assert growing[512][k] <= 8 * growing[64][k], (k, growing)            # linear in H would be 8x
    assert growing[512]["maxdS1"] <= 4 * growing[64]["maxdS1"] and growing[512]["maxS"] <= 4 * growing[64]["maxS"]


def test_repeated_tokens_break_value_independence():
    """The base-point claim `fZ` (E ms(attn) <= K_Z q_v / T): at init ms(Z) / ms(v) ~ 1 / T for DISTINCT tokens, ~ 1 for a
    repeated token (all values equal): with the engine's Theta(1) vocabulary and T -> infinity the tokens repeat, which is why
    the non-vacuity witness does not grow `seq`. (The engine's `value_independence` assumption states this.)"""
    ratios = {True: [], False: []}
    for distinct in (True, False):
        for seed in range(6):
            b = Block("head_dim", 256, seed=seed, distinct=distinct)
            dec, _ = b.decomposition([b.W0, b.W0])
            ratios[distinct].append(_ms(dec["Z"]) / _ms(dec["v"][-1]))
    assert np.mean(ratios[True]) < 3.0 / SEQ
    assert np.mean(ratios[False]) > 0.5


def test_base_point_claims_at_init():
    """`fS`, `fU` at initialisation: E ms(S) <= K_S kappa^2 D q_q q_k and E ms(lg) <= K_U ku^2 sU^2 d_model gamma_f^2, with the
    parameters' scales of `Scales` (q_q = q_k = k^2 rho s^2 N^w gamma^2, rho = max(1, P / N^w), P = 64 (n + n^2/m))."""
    for grow in ("heads", "head_dim"):
        for n in (64, 128):
            b = Block(grow, n, seed=3)
            dec, _ = b.decomposition([b.W0, b.W0])
            rho = max(1.0, 64 * (n + n * n / n) / n)
            sq = b.hp["W_q"][0] ** 2
            qq = rho * sq * n * 1.0
            bound_S = b.kappa ** 2 * b.D * qq * qq
            assert float((dec["S"] ** 2).mean()) <= bound_S
            bound_U = b.hp["unembed"][0] ** 2 * n * 1.0
            assert _ms(dec["lg"]) <= 4 * bound_U                   # K_U of order 1 (CLT: ms(lg) ~ sU^2 n ms(y))


# ---- round 6: the Gaussian witness -----------------------------------------------------------------------------------

def test_chi_lower_tail():
    """`trained_attention_chi_lower`: P(sum_i Z_i^2 <= n/2) <= (e^(1/4)/sqrt 2)^n, e^(1/4)/sqrt 2 = 0.908... < 1."""
    base = math.exp(0.25) / math.sqrt(2.0)
    assert 0.9 < base < 0.92
    rng = np.random.default_rng(0)
    for n in (4, 8, 16, 32, 64):
        z = rng.standard_normal((200000, n))
        freq = float(((z ** 2).sum(axis=1) <= n / 2).mean())
        assert freq <= base ** n * 1.001 + 3e-5, (n, freq, base ** n)
    # the bound is not vacuous growth: it decays geometrically
    assert base ** 64 < 3e-3


class GaussWitness:
    """Python transcription of `Rules.TrainedAttn.Gw.net` (GaussNet.lean), batched over draws, float64."""

    def __init__(self, N: float, B: int, seed: int):
        self.N, self.B = N, B
        self.D = math.ceil(N) + 1
        self.H, self.V, self.T = 2, 2, 2
        self.n = self.H * self.D
        g = torch.Generator().manual_seed(seed)
        n = self.n

        def z(*shape):
            return torch.randn(*shape, generator=g, dtype=D64)

        self.Ze, self.Zq, self.Zk, self.Zv, self.Zo, self.Zu = (z(B, n, self.V), z(B, n, n), z(B, n, n), z(B, n, n),
                                                                  z(B, n, n), z(B, self.V, n))
        sh = 1.0 / math.sqrt(N)
        h = [self.Ze[:, :, s] for s in range(self.T)]                       # tok s = s, ke = sE = 1
        self.h = torch.stack(h, dim=1)                                       # (B, T, n)
        ms = (self.h ** 2).mean(-1, keepdim=True)
        self.xh = self.h / torch.sqrt(ms + 1.0)                              # RMS norm, gain 1, eps 1
        q = torch.einsum("bij,bj->bi", self.Zq * sh, self.xh[:, 1])
        k = torch.einsum("bij,bsj->bsi", self.Zk * sh, self.xh)
        v = torch.einsum("bij,bsj->bsi", self.Zv * sh, self.xh)
        self.q, self.k, self.v = q, k, v
        kappa = 1.0 / self.D
        qh = q.view(B, self.H, self.D)
        kh = k.view(B, self.T, self.H, self.D)
        self.S = kappa * torch.einsum("bhd,bshd->bhs", qh, kh)               # (B, H, T)
        self.P = torch.softmax(self.S, dim=-1)                               # the query row (last) attends both keys
        vh = v.view(B, self.T, self.H, self.D)
        self.Z = torch.einsum("bhs,bshd->bhd", self.P, vh).reshape(B, n)
        self.o = torch.einsum("bij,bj->bi", self.Zo * sh, self.Z)
        self.res = self.h[:, 1] + self.o
        self.y = self.res / torch.sqrt((self.res ** 2).mean(-1, keepdim=True) + 1.0)
        self.lg = torch.einsum("bvj,bj->bv", self.Zu / N, self.y)
        self.kappa = kappa


def test_gaussian_witness_network():
    rng_widths = (8, 16, 32, 64)
    ratios, fails = {}, {}
    for N in rng_widths:
        w = GaussWitness(float(N), 4000, seed=N)
        n, D_, Nf = w.n, w.D, float(N)
        # nonzero, non-uniform attention
        assert float(w.S.abs().mean()) > 0
        assert float((w.P - 0.5).abs().max()) > 0
        # second moments against the proved bounds
        eq = float((w.q ** 2).mean())                                          # E q_i^2 <= n / N
        assert eq <= n / Nf, (N, eq, n / Nf)
        eS = float((w.S ** 2).mean())                                          # E S^2 <= kappa^2 D n^2 / N^2
        bS = w.kappa ** 2 * D_ * n ** 2 / Nf ** 2
        assert eS <= bS, (N, eS, bS)
        elg = float((w.lg ** 2).mean())                                        # E ms(lg) <= n / N^2
        assert elg <= n / Nf ** 2, (N, elg, n / Nf ** 2)
        ratios[N] = (eq / (n / Nf), eS / bS, elg / (n / Nf ** 2))
        # ms(Z) <= T q5 with q5 = rho (N^-1 N) >= 1 (Jensen on E); here ms(v) <= ms(xh) * (opnorm gain)
        msv = (w.v ** 2).mean(-1)                                              # (B, T)
        msZ = (w.Z ** 2).mean(-1)
        assert float((msZ - msv.sum(-1)).max()) <= 1e-9                        # Jensen: ms(Z) <= sum_s ms(v_s)
        # operator-norm event: |Z v|^2 <= 64 (m + n) |v|^2 holds with a huge margin for Gaussian arrays
        for arr in (w.Zq[:50], w.Zv[:50], w.Zo[:50]):
            assert float((torch.linalg.matrix_norm(arr, ord=2) ** 2).max()) <= 64 * (n + n)
        # the norm-input lower-bound event
        msh = (w.h ** 2).mean(-1)
        ms_res = (w.res ** 2).mean(-1)
        fail_emb = float((msh < 0.5).any(-1).double().mean())
        fail = float(((msh < 0.5).any(-1) | (ms_res < 0.25)).double().mean())
        chi = math.exp(0.25) / math.sqrt(2.0)
        assert fail_emb <= 2 * chi ** n + 0.01, (N, fail_emb, 2 * chi ** n)       # the proved chi-square tail
        fails[N] = fail
        # the Chebyshev identity: E[<h,o>^2] = N^-1 E[|h|^2 |Z|^2]  (Zo independent of h, Z)
        ho = (w.h[:, 1] * w.o).sum(-1)
        lhs = float((ho ** 2).mean())
        rhs = float(((w.h[:, 1] ** 2).sum(-1) * (w.Z ** 2).sum(-1)).mean()) / Nf
        assert abs(lhs - rhs) <= 0.15 * rhs, (N, lhs, rhs)
    assert fails[64] <= 1e-3 and fails[8] > fails[16] >= fails[32] >= fails[64], fails      # the event is not null
    # the bounds are CLT-tight up to O(1) factors (q: ratio ~ gamma^2; S: ratio ~ ms(xh)^2; lg ~ ms(y)): not vacuous
    for N, (a, b, c) in ratios.items():
        assert 0.05 < a <= 1 and 0.01 < b <= 1 and 0.05 < c <= 1, (N, a, b, c)


def test_lower_event_bound_is_valid_but_loose():
    """`probBound` (trained_attention_lower_event) is a valid upper bound but below 1/2 only for N ~ 2^24."""
    def prob_bound(N):
        D_ = math.ceil(N) + 1
        n = 2 * D_
        a = 9 * math.exp(-8)
        chi = math.exp(0.25) / math.sqrt(2.0)
        return 6 * a ** n + 2 * chi ** n + 1048576 * (2 + n) / N ** 2
    assert prob_bound(64) > 1                                   # vacuous at the simulated widths
    assert prob_bound(2 ** 20) > 0.5 > prob_bound(2 ** 25)
    assert prob_bound(1e12) < 1e-5
    # monotone decreasing in N from N ~ 100 on
    Ns = [2 ** k for k in range(7, 40)]
    vals = [prob_bound(N) for N in Ns]
    assert all(x >= y for x, y in zip(vals, vals[1:]))
