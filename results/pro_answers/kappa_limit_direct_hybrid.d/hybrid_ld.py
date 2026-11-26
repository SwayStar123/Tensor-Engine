"""Limit-direct Gram recursion of the arm (d) proxies (dense, GDN, KDA: llama.py) at init, under the trained proxy's
init law (`architecture_part.graph_model(cfg).base_init`, dumped to law.json by dump_law.py).

State: K, the stream Gram over the T = B * P token columns (B sequences of P positions). Per block:
    C = N(K) (stream RMSNorm);  K += mixer(C);  C = N(K);  K += swiglu(C);     readout input Gram: N(K_final).
Every map acts on the Gram only (fresh matrices per use, no reuse: forward_hybrid section 6). Labels in the report:
  N(K), swiglu: exact (closed form; the SwiGLU kernel as a Mehler series evaluated by Gauss-Hermite quadrature).
  delta mixer: c_o * kappa_gate(C) o Omega(C), kappa_gate exact (Mehler series), Omega = E[o^_s . o^_t] / 64 a
    Monte Carlo average over i.i.d. heads drawn from the exact per-head law (no approximation beyond sampling).
  attention: c_o c_v E[(1/4) sum_h A_h C A_h^T], v integrated exactly, A_h sampled from the exact per-group law.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

from tensor_engine.primitives.rope import rotary

HERE = Path(__file__).resolve().parent
HEAD, TAPS = 64, 4
DECAY_LOG_FLOOR, DECAY_BIAS, OUTPUT_EPS = -5.0, -4.0, 1e-6
DECAY_CAP = 1.0 - 2.0 ** -24          # bounded_decay's float32 cap (reached with probability < 1e-45: report)


def law(variant):
    """Per block the variance factors c = std^2 * base fan-in of every matrix, the taps' stds, the embedding's std."""
    raw = json.loads((HERE / "law.json").read_text())[variant]
    base = raw["base_init"]
    fan = {"wq": 256, "wk": 256, "wv": 256, "wo": 256, "b_proj": 256, "a_proj": 256, "g_proj": 256, "f_down": 256,
           "f_up": 64, "w1": 256, "w3": 256, "w2": 704}
    blocks = []
    for i, mixer in enumerate(raw["mixers"]):
        c = {"mixer": mixer}
        for key, value in base.items():
            if key.startswith(f"blocks.{i}."):
                leaf = key.split(".")[-2] if key.endswith(".weight") else key.split(".")[-1]
                if leaf in fan:
                    c[leaf] = value ** 2 * fan[leaf]
                elif leaf.endswith("_conv"):
                    c[leaf] = value
                elif leaf == "decay_bias":
                    c[leaf] = value
        blocks.append(c)
    return {"tok": base["tok.weight"], "blocks": blocks}


# ----- exact scalar kernels (Mehler series) ----------------------------------------------------------------------------

def mehler(f, order=60, nodes=200):
    """b_k^2, k < order, with E[f(X) f(Y)] = sum_k b_k^2 rho^k for unit Gaussians of correlation rho, and E f(X)^2."""
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / math.sqrt(2 * math.pi)
    fx = f(x)
    out, h_prev, h = [], np.zeros_like(x), np.ones_like(x)
    for k in range(order):
        out.append((w * fx * h).sum() ** 2)
        h_prev, h = h, (x * h - math.sqrt(k) * h_prev) / math.sqrt(k + 1)
    return np.array(out), (w * fx * fx).sum()


def series(coef, c):
    out = torch.zeros_like(c)
    for a in reversed(coef.tolist()):
        out = out * c + a
    return out


def silu_np(x):
    return x / (1 + np.exp(-x))


def sigmoid_np(x):
    return 1 / (1 + np.exp(-x))


class Kernels:
    """kappa_silu(rho) = E[silu(a_s) silu(a_t)], a ~ N(0, c1 [[1, rho], [rho, 1]]); kappa_gate the same for sigmoid."""

    def __init__(self, c1=None, cg=None):
        self.silu = None if c1 is None else mehler(lambda x: silu_np(math.sqrt(c1) * x))
        self.gate = None if cg is None else mehler(lambda x: sigmoid_np(math.sqrt(cg) * x))

    @staticmethod
    def tail(m):
        coef, total = m
        return total - coef.sum()


def normalise(k):
    d = k.diagonal().rsqrt()
    return k * d[:, None] * d[None]


def swiglu(c, blk, kern):
    """c2 c3 C o kappa_silu(C): exact."""
    return blk["w2"] * blk["w3"] * c * series(kern.silu[0], c)


def root(c):
    lam, vec = torch.linalg.eigh(c)
    return vec * lam.clamp_min(0).sqrt()


# ----- the delta mixer's head law ------------------------------------------------------------------------------------

def bounded_decay(x):
    return torch.exp(DECAY_LOG_FLOOR * torch.sigmoid(x)).clamp_max(DECAY_CAP)


def conv(x, w):
    """x (H, C, B, P), w (H, C, K): y_t = sum_j w_j x_{t-j}, zero-padded per sequence (`short_conv`)."""
    y = x * w[..., 0, None, None]
    for j in range(1, TAPS):
        y[..., j:] += x[..., :-j] * w[..., j, None, None]
    return y


def delta_heads(r, blk, B, P, H, gen, dtype=torch.float64):
    """o^ (H, 64, T) of H i.i.d. heads at input correlation C = r r^T (r: T x T root), at the block's law."""
    T = B * P

    def rows(scale, *shape):
        return (torch.randn(*shape, T, generator=gen, dtype=dtype) @ r.T * math.sqrt(scale))

    def tapped(name, wname):
        x = rows(blk[wname], H, HEAD).reshape(H, HEAD, B, P)
        w = torch.randn(H, HEAD, TAPS, generator=gen, dtype=dtype) * blk[name]
        return torch.nn.functional.silu(conv(x, w))
    q, k, v = tapped("q_conv", "wq"), tapped("k_conv", "wk"), tapped("v_conv", "wv")
    q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
    k = k / k.norm(dim=1, keepdim=True).clamp_min(1e-12)
    beta = torch.sigmoid(rows(blk["b_proj"], H)).reshape(H, B, P)
    if blk["mixer"] == "gdn":
        alpha = bounded_decay(rows(blk["a_proj"], H) + blk["decay_bias"]).reshape(H, B, P)
    else:      # KDA: f_down z has variance of order 1/r: the logit is the constant bias in the limit (forward_hybrid 1.2)
        alpha = bounded_decay(torch.full((H, B, P), blk["decay_bias"], dtype=dtype))
    q, k, v = (x.permute(0, 2, 3, 1) for x in (q, k, v))           # (H, B, P, 64)
    s = torch.zeros(H, B, HEAD, HEAD, dtype=dtype)
    o = torch.empty(H, B, P, HEAD, dtype=dtype)
    for t in range(P):
        s = s * alpha[:, :, t, None, None]
        kt = k[:, :, t]
        proj = torch.einsum("hbk,hbkv->hbv", kt, s)
        s = s + (beta[:, :, t, None] * kt)[..., None] * (v[:, :, t] - proj)[..., None, :]
        o[:, :, t] = torch.einsum("hbk,hbkv->hbv", q[:, :, t], s)
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + OUTPUT_EPS)
    return o.permute(0, 3, 1, 2).reshape(H, HEAD, T)


def delta_kernel(c, blk, B, P, heads, gen, batch=500):
    """(Omega, its se, m, its se): Omega_st = E[o^_s . o^_t] / 64, m_t = E[o^_t[c]] (the read's common mode)."""
    T = B * P
    r = root(c)
    s1, s2 = torch.zeros(T, T, dtype=torch.float64), torch.zeros(T, T, dtype=torch.float64)
    m1, m2 = torch.zeros(T, dtype=torch.float64), torch.zeros(T, dtype=torch.float64)
    done = 0
    while done < heads:
        h = min(batch, heads - done)
        o = delta_heads(r, blk, B, P, h, gen)
        psi = torch.einsum("hcs,hct->hst", o, o) / HEAD
        s1 += psi.sum(0)
        s2 += psi.pow(2).sum(0)
        mu = o.mean(1)
        m1 += mu.sum(0)
        m2 += mu.pow(2).sum(0)
        done += h
    om, mm = s1 / heads, m1 / heads
    se = ((s2 / heads - om ** 2).clamp_min(0) / (heads - 1)).sqrt()
    mse = ((m2 / heads - mm ** 2).clamp_min(0) / (heads - 1)).sqrt()
    return om, se, mm, mse


def delta_mixer(c, blk, kern, B, P, heads, gen):
    """The block's mixer Gram c_o kappa_gate(C) o Omega(C), and the head statistics."""
    om, se, m, mse = delta_kernel(c, blk, B, P, heads, gen)
    gate = series(kern.gate[0], c)
    return blk["wo"] * gate * om, dict(omega=om, omega_se=se, gate=gate, m=m, m_se=mse)


# ----- attention (QK RMS norm, RoPE, causal GQA with 4 query heads per kv head) -------------------------------------

def attention(c, blk, B, P, groups, gen, batch=200):
    """c_o c_v E[(1/4) sum_h A_h C A_h^T] (v integrated exactly), and its entrywise se."""
    T = B * P
    r = root(c)
    cb = c.reshape(B, P, B, P)
    mask = torch.ones(P, P, dtype=torch.bool).tril()
    s1, s2 = torch.zeros(T, T, dtype=torch.float64), torch.zeros(T, T, dtype=torch.float64)
    done = 0
    while done < groups:
        g = min(batch, groups - done)

        def draw(h):          # (g, B, P, h, 64), unit RMS per head (QK-norm: the scale c_q, c_k drops out)
            z = (torch.randn(g, h, HEAD, T, generator=gen, dtype=torch.float64) @ r.T).reshape(g, h, HEAD, B, P)
            z = z.permute(0, 3, 4, 1, 2)
            return rotary(z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True)))
        q, k = draw(4), draw(1)
        scores = torch.einsum("gbthc,gbsc->ghbts", q, k[:, :, :, 0]) / HEAD ** 0.5
        a = scores.masked_fill(~mask, -math.inf).softmax(-1)                  # (g, 4, B, P, P)
        y = torch.einsum("ghaibk,ghblk->gaibl", torch.einsum("ghaij,ajbk->ghaibk", a, cb), a).reshape(g, T, T) / 4
        s1 += y.sum(0)
        s2 += y.pow(2).sum(0)
        done += g
    mean = s1 / groups
    se = ((s2 / groups - mean ** 2).clamp_min(0) / (groups - 1)).sqrt()
    return blk["wo"] * blk["wv"] * mean, blk["wo"] * blk["wv"] * se


# ----- the proxy ------------------------------------------------------------------------------------------------------

def initial_gram(ids, tok_std):
    """K_0 = tok_std^2 [id_s = id_t] over the flattened (B, P) ids."""
    flat = ids.reshape(-1)
    return tok_std ** 2 * (flat[:, None] == flat[None]).to(torch.float64)


def proxy_gram(variant, ids, heads, groups, gen, record=None):
    """The readout input's Gram N(K_8) of the variant's proxy at token ids (B, P); ``record`` collects per-sublayer
    Grams and head statistics."""
    lw = law(variant)
    B, P = ids.shape
    k = initial_gram(ids, lw["tok"])
    for i, blk in enumerate(lw["blocks"]):
        kern = Kernels(blk["w1"], blk.get("g_proj"))
        c = normalise(k)
        if blk["mixer"] == "attention":
            add, se = attention(c, blk, B, P, groups, gen)
            stats = dict(se=se)
        else:
            add, stats = delta_mixer(c, blk, kern, B, P, heads, gen)
        k = k + add
        if record is not None:
            record.append((f"block{i}.mixer", c, add, stats))
        c = normalise(k)
        add = swiglu(c, blk, kern)
        k = k + add
        if record is not None:
            record.append((f"block{i}.mlp", c, add, {}))
    return normalise(k), k


# ----- pair closure: B sequences from 2-sequence recursions ----------------------------------------------------------

def pattern(ids):
    """The id pattern of a run of ids: each id replaced by the index of its first occurrence."""
    first = {}
    return tuple(first.setdefault(int(i), len(first)) for i in ids.reshape(-1))


def pair_classes(ids):
    """{pattern of the pair (a, b): [(a, b), ...]} over a < b, and {pattern of a: [a, ...]}."""
    pairs, singles = {}, {}
    for a in range(ids.shape[0]):
        singles.setdefault(pattern(ids[a]), []).append(a)
        for b in range(a + 1, ids.shape[0]):
            pairs.setdefault(pattern(ids[[a, b]]), []).append((a, b))
    return pairs, singles


def proxy_gram_pairs(variant, ids, heads, groups, gen):
    """Entrywise estimates of N(K_8) over B x P ids from one 1-sequence recursion per distinct sequence pattern
    (diagonal blocks) and one 2-sequence recursion per distinct pair pattern (cross blocks): every map's (a, b) block
    reads only the sub-Gram on sequences a and b, so each block has `proxy_gram`'s law. The blocks are independent draws,
    so the assembly is not a Gram: positions with equal prefixes (two sequences sharing their first token) get rows
    that differ by Monte Carlo noise, and the matrix can be indefinite. Returns it and the number of recursions run."""
    B, P = ids.shape
    pairs, singles = pair_classes(ids)
    out = torch.zeros(B * P, B * P, dtype=torch.float64)
    for members in singles.values():
        g = proxy_gram(variant, ids[members[0]][None], heads, groups, gen)[0]
        for a in members:
            out[a * P:(a + 1) * P, a * P:(a + 1) * P] = g
    for members in pairs.values():
        a0, b0 = members[0]
        g = proxy_gram(variant, ids[[a0, b0]], heads, groups, gen)[0][:P, P:]
        for a, b in members:
            out[a * P:(a + 1) * P, b * P:(b + 1) * P] = g
            out[b * P:(b + 1) * P, a * P:(a + 1) * P] = g.T
    return out, len(singles) + len(pairs)
