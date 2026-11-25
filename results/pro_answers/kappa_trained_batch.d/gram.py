"""The dense proxy's width-limit forward Gram over a whole batch: step rows S and held-out rows H.

A recursion is any callable ``recursion(ids_step, ids_held, gen) -> (gram, info)``, ids (rows, P) int64, ``gram`` a
dict of the final RMSNorm output's correlation Gram blocks: ``ss`` (S x S), ``hs`` (H x S) and ``hh_diag`` (the held
tokens' diagonal). The functionals (`functionals.py`) read nothing else (no held x held cross-row block), so a hybrid
recursion plugs in unchanged. `Recursion` is the Llama proxy of experiments/models/llama.py, dense or hybrid (layer pattern in the law):

    K_0 = s_tok [id_a = id_b];  per block  K += f_att E[A C A^T],  C = N(K);  K += g(N(K)),
    g(c) = f_mlp c S(c),  S(c) = E silu(z) silu(z'), z, z' ~ N(0, s_1) of correlation c;   Kt = N(K_8),
    N(K)_ab = K_ab / sqrt((K_aa + eps)(K_bb + eps))  (RMSNorm, gain 1),

f_att = (n s_v)(n s_o), f_mlp = s_3 (hidden s_2), s_x the base init variances (engine: `Traced.base_values`).
A delta (GDN / KDA) block's mixer is K += c_o kappa_gate(C) o Omega(C), Omega_st = E[o^_s . o^_t] / 64 over one head
(`Recursion.delta`), kappa_gate the sigmoid gate's Mehler series (the law of hybrid_ld.py, refereed).
Attention is within a row (causal, RoPE, QK RMS-norm, softmax scale 1/8); its law is the joint Gaussian of q, k over
the rows, so the cross-row blocks are exact in law. A block (r, r') depends only on rows r and r' (pairwise), so each
held row is drawn jointly with S only (conditionally on S's draw: no H x H cross-row block is formed). The expectation
over a KV group's (q, k) is Monte Carlo (``samples`` draws per attention layer, each one query head of a fresh group:
unbiased for the mean over heads, the 4 heads of a group being exchangeable); the MLP kernel is the closed-form Mehler
series.
"""
import math

import numpy as np
import torch

from tensor_engine.primitives.rope import rotary

HEAD = 64
F32_EPS = float(torch.finfo(torch.float32).eps)     # nn.RMSNorm / F.rms_norm default eps at the trained dtype
CHUNK = 1024
TAPS, DELTA_EPS, DECAY_LOG_FLOOR = 4, 1e-6, -5.0      # the delta mixer's short conv, output RMSNorm eps, decay floor


def mehler(var: float, order: int = 60, nodes: int = 200, f=lambda z: z / (1 + np.exp(-z))):
    """(b_k^2, k < order; E f(z)^2) for z ~ N(0, var): E f(z) f(z') = sum_k b_k^2 c^k (default f = silu)."""
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / math.sqrt(2 * math.pi)
    z = math.sqrt(var) * x
    f = f(z)
    out, h_prev, h = [], np.zeros_like(x), np.ones_like(x)
    for k in range(order):
        out.append((w * f * h).sum() ** 2)
        h_prev, h = h, (x * h - math.sqrt(k) * h_prev) / math.sqrt(k + 1)
    return np.array(out), float((w * f * f).sum())


def mehler_sigmoid(var: float) -> np.ndarray:
    """kappa_gate's coefficients: E sigmoid(z) sigmoid(z') = sum_k b_k^2 c^k, z ~ N(0, var)."""
    return mehler(var, f=lambda z: 1 / (1 + np.exp(-z)))[0]


def prefix_classes(ids: torch.Tensor) -> torch.Tensor:
    """Per token (row-major) the index of its prefix ids[r, :p+1] among the distinct prefixes: equal prefixes have
    equal limit representations (causal), so the Gram's root is taken over the distinct ones."""
    seen, out = {}, []
    for row in ids.tolist():
        key = ()
        for t in row:
            key = key + (t,)
            out.append(seen.setdefault(key, len(seen)))
    return torch.tensor(out)


class Blocks:
    """The recursion's state: K_SS, K_HS (float64) and the held rows' own blocks K_hh (rows_h, P, P)."""

    def __init__(self, ss, hs, hh):
        self.ss, self.hs, self.hh = ss, hs, hh

    def scales(self, eps: float):
        d_s = (self.ss.diagonal() + eps).rsqrt()
        d_h = (self.hh.diagonal(dim1=1, dim2=2).reshape(-1) + eps).rsqrt()
        return d_s, d_h

    def normalised(self, eps: float) -> "Blocks":
        d_s, d_h = self.scales(eps)
        rows, p = self.hh.shape[:2]
        dh = d_h.reshape(rows, p)
        return Blocks(self.ss * d_s[:, None] * d_s[None], self.hs * d_h[:, None] * d_s[None],
                      self.hh * dh[:, :, None] * dh[:, None, :])

    def add_map(self, f, eps: float, times: "Blocks" = None):
        """K += f(N(K)) entrywise (times ``times``' blocks, entrywise, where given), by row chunks."""
        d_s, d_h = self.scales(eps)
        for name, left in (("ss", d_s), ("hs", d_h)):
            big = getattr(self, name)
            for i in range(0, len(big), CHUNK):
                add = f(big[i:i + CHUNK] * left[i:i + CHUNK, None] * d_s[None])
                big[i:i + CHUNK] += add if times is None else add * getattr(times, name)[i:i + CHUNK]
        rows, p = self.hh.shape[:2]
        dh = d_h.reshape(rows, p)
        add = f(self.hh * dh[:, :, None] * dh[:, None, :])
        self.hh += add if times is None else add * times.hh


def _root(m: torch.Tensor) -> torch.Tensor:
    lam, vec = torch.linalg.eigh(m)
    return vec * lam.clamp_min(0).sqrt()[..., None, :]


class Recursion:
    def __init__(self, law: dict, samples: int, chunk: int = 4):
        """``law`` (`law_from_base`): s_tok and per block its mixer's variance factors; ``samples``: draws per mixer
        layer (attention: one query head of a fresh KV group; delta: one head)."""
        self.law, self.samples, self.chunk = law, samples, chunk
        self.silu = [mehler(b["s_1"])[0] for b in law["blocks"]]
        self.gate = [None if b["mixer"] == "attention" else mehler_sigmoid(b["c_g"]) for b in law["blocks"]]

    def g(self, block: int):
        return _series_map(self.silu[block], self.law["blocks"][block]["f_mlp"], times_c=True)

    def sampler(self, k: Blocks, rows: tuple, p: int, cls: torch.Tensor):
        """(draw(cols) -> Gaussian rows (rows_s + rows_h, p, cols) of covariance C = N(k) jointly over S and each held
        row, the normalised blocks (float32), the Cholesky jitter): S from the root of C_SS over its distinct prefixes,
        each held row from its conditional law given S's draw (pairwise blocks need nothing more)."""
        rows_s, rows_h = rows
        n_s, n_h = rows_s * p, rows_h * p
        d_s, d_h = k.scales(F32_EPS)
        dh = d_h.view(rows_h, p)
        first = torch.zeros(int(cls.max()) + 1, dtype=torch.long).scatter_(0, cls, torch.arange(n_s))
        cu = (k.ss[first][:, first] * d_s[first, None] * d_s[None, first]).double()   # C_SS, distinct prefixes
        jitter = 0.0
        while True:
            root, info = torch.linalg.cholesky_ex(cu)
            if int(info) == 0:
                break
            step = max(1e-12, 9 * jitter)
            cu.diagonal().add_(step)
            jitter += step
            del root
        del cu
        w = torch.linalg.solve_triangular(root, (k.hs[:, first] * dh.reshape(-1, 1) * d_s[None, first]).T.double(),
                                          upper=False)                                    # L W = C_uH
        chh = (k.hh * dh[:, :, None] * dh[:, None, :]).double()
        cond_root = _root(chh - torch.einsum("urp,urq->rpq", w.view(-1, rows_h, p), w.view(-1, rows_h, p))).float()
        root, w, chh = root.float(), w.float(), chh.float()
        css = torch.empty(n_s, n_s)
        chs = torch.empty(n_h, n_s)
        for big, out, left in ((k.ss, css, d_s), (k.hs, chs, d_h)):
            for i in range(0, len(big), CHUNK):
                out[i:i + CHUNK] = big[i:i + CHUNK] * left[i:i + CHUNK, None] * d_s[None]

        def draw(cols: int, gen) -> torch.Tensor:
            z = torch.randn(len(root), cols, generator=gen)
            y_s = (root @ z)[cls]
            y_h = (w.T @ z).view(rows_h, p, -1) + cond_root @ torch.randn(rows_h, p, cols, generator=gen)
            return torch.cat((y_s.view(rows_s, p, -1), y_h))
        return draw, Blocks(css, chs, chh), jitter

    def attention(self, k: Blocks, rows: tuple, p: int, cls: torch.Tensor, block: int, gen):
        """(sum over ``samples`` draws of A C A^T as Blocks, C = N(k); the Cholesky jitter)."""
        rows_s, rows_h = rows
        n_s, n_h = rows_s * p, rows_h * p
        draw, c, jitter = self.sampler(k, rows, p, cls)
        css, chs, chh = c.ss, c.hs, c.hh
        acc = Blocks(torch.zeros(n_s, n_s), torch.zeros(n_h, n_s), torch.zeros(rows_h, p, p))
        mask = torch.ones(p, p, dtype=torch.bool).tril()
        blk = self.law["blocks"][block]
        scale = torch.tensor([blk["s_q"], blk["s_k"]]).sqrt().reshape(1, 2, 1, 1, 1)
        done = 0
        while done < self.samples:
            b = min(self.chunk, self.samples - done)
            y = draw(2 * HEAD * b, gen)
            y = y.reshape(rows_s + rows_h, p, 2, b, HEAD).permute(3, 2, 0, 1, 4) * scale  # [draw, q|k, row, pos, ch]
            y = y * (y.pow(2).mean(-1, keepdim=True) + F32_EPS).rsqrt()                # QK RMS norm
            y = rotary(y.reshape(b * 2, rows_s + rows_h, p, 1, HEAD)).reshape(b, 2, rows_s + rows_h, p, HEAD)
            scores = (y[:, 0] @ y[:, 1].transpose(-1, -2)) / HEAD ** 0.5                 # [draw, row, t, s]
            a = scores.masked_fill(~mask, -math.inf).softmax(-1)
            for d in range(b):
                a_s, a_h = a[d, :rows_s], a[d, rows_s:]
                ac = torch.bmm(a_s, css.view(rows_s, p, n_s)).view(n_s, rows_s, p)       # (A C)[u, (r', s)]
                acc.ss += torch.bmm(ac.permute(1, 0, 2), a_s.transpose(1, 2)).permute(1, 0, 2).reshape(n_s, n_s)
                ac = torch.bmm(a_h, chs.view(rows_h, p, n_s)).view(n_h, rows_s, p)
                acc.hs += torch.bmm(ac.permute(1, 0, 2), a_s.transpose(1, 2)).permute(1, 0, 2).reshape(n_h, n_s)
                acc.hh += a_h @ chh @ a_h.transpose(1, 2)
                del ac
            done += b
        return acc, jitter

    def delta(self, k: Blocks, rows: tuple, p: int, cls: torch.Tensor, block: int, gen):
        """(sum over ``samples`` heads of o^ o^T / 64 as Blocks; the jitter): one head of the GDN / KDA mixer drawn from
        its exact law at C = N(k) (experiments/models/llama.py DeltaMixer, the law of hybrid_ld.delta_heads): rows of
        W z i.i.d. N(0, c C) per matrix, taps N(0, s^2) per channel, causal short conv per sequence, silu, L2-norm of
        q and k, beta = sigmoid(b), decay bounded_decay(a + bias) (GDN; KDA: the constant bias, its f_down path
        vanishing in the limit), the erasing delta-rule scan, RMSNorm over the head (eps 1e-6)."""
        rows_s, rows_h = rows
        n_s, n_h = rows_s * p, rows_h * p
        blk = self.law["blocks"][block]
        gdn = blk["mixer"] == "gdn"
        draw, _, jitter = self.sampler(k, rows, p, cls)
        acc = Blocks(torch.zeros(n_s, n_s), torch.zeros(n_h, n_s), torch.zeros(rows_h, p, p))
        cols = 3 * HEAD + 1 + int(gdn)
        r = rows_s + rows_h
        done = 0
        while done < self.samples:
            b = min(self.chunk, self.samples - done)
            y = draw(cols * b, gen).view(r, p, b, cols).permute(2, 0, 1, 3)              # [head, row, pos, col]

            def tapped(lo, name, factor):
                x = y[..., lo:lo + HEAD] * math.sqrt(blk[factor])
                taps = torch.randn(b, 1, 1, HEAD, TAPS, generator=gen) * blk[name]
                out = x * taps[..., 0]
                for j in range(1, TAPS):
                    out[:, :, j:] += x[:, :, :-j] * taps[..., j]
                return torch.nn.functional.silu(out)
            q = torch.nn.functional.normalize(tapped(0, "q_conv", "c_q"), dim=-1, eps=1e-12)
            kk = torch.nn.functional.normalize(tapped(HEAD, "k_conv", "c_k"), dim=-1, eps=1e-12)
            v = tapped(2 * HEAD, "v_conv", "c_v")
            beta = torch.sigmoid(y[..., 3 * HEAD] * math.sqrt(blk["c_b"]))
            if gdn:
                decay = bounded_decay(y[..., 3 * HEAD + 1] * math.sqrt(blk["c_a"]) + blk["decay_bias"])
            else:
                decay = bounded_decay(torch.full_like(beta, blk["decay_bias"]))
            state = torch.zeros(b, r, HEAD, HEAD)
            o = torch.empty(b, r, p, HEAD)
            for t in range(p):
                state = state * decay[:, :, t, None, None]
                kt = kk[:, :, t]
                proj = torch.einsum("hrk,hrkv->hrv", kt, state)
                state = state + (beta[:, :, t, None] * kt)[..., None] * (v[:, :, t] - proj)[..., None, :]
                o[:, :, t] = torch.einsum("hrk,hrkv->hrv", q[:, :, t], state)
            o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + DELTA_EPS)
            o_s = o[:, :rows_s].permute(1, 2, 0, 3).reshape(n_s, b * HEAD)
            o_h = o[:, rows_s:].permute(1, 2, 0, 3).reshape(n_h, b * HEAD)
            acc.ss.addmm_(o_s, o_s.T, alpha=1 / HEAD)
            acc.hs.addmm_(o_h, o_s.T, alpha=1 / HEAD)
            oh = o[:, rows_s:]                                                             # [head, row, pos, ch]
            acc.hh += torch.einsum("hrpc,hrqc->rpq", oh, oh) / HEAD
            done += b
        return acc, jitter

    def __call__(self, ids_step: torch.Tensor, ids_held: torch.Tensor, gen: torch.Generator):
        rows_s, p = ids_step.shape
        rows_h = ids_held.shape[0]
        fs, fh = ids_step.reshape(-1), ids_held.reshape(-1)
        cls = prefix_classes(ids_step)
        s_tok = self.law["s_tok"]
        k = Blocks(s_tok * (fs[:, None] == fs[None]).float(), s_tok * (fh[:, None] == fs[None]).float(),
                   s_tok * (ids_held[:, :, None] == ids_held[:, None, :]).float())    # float32 state (memory)
        info = {"distinct_step_prefixes": int(cls.max()) + 1, "jitter": []}
        for block, blk in enumerate(self.law["blocks"]):
            if blk["mixer"] == "attention":
                acc, jitter = self.attention(k, (rows_s, rows_h), p, cls, block, gen)
                for name in ("ss", "hs", "hh"):
                    getattr(k, name).add_(getattr(acc, name), alpha=blk["f_att"] / self.samples)
            else:      # K += c_o kappa_gate(C) o Omega, Omega the heads' mean (the gate is independent of o^ given z)
                acc, jitter = self.delta(k, (rows_s, rows_h), p, cls, block, gen)
                k.add_map(_series_map(self.gate[block], blk["c_o"] / self.samples), F32_EPS, times=acc)
            del acc
            info["jitter"].append(jitter)
            k.add_map(self.g(block), F32_EPS)
        d_s, d_h = (d.double() for d in k.scales(F32_EPS))
        out = {}
        for name, left in (("ss", d_s), ("hs", d_h)):
            big = getattr(k, name)
            out[name] = torch.empty(big.shape, dtype=torch.float64)
            for i in range(0, len(big), CHUNK):
                out[name][i:i + CHUNK] = big[i:i + CHUNK].double() * left[i:i + CHUNK, None] * d_s[None]
            setattr(k, name, None)
        out["hh_diag"] = k.hh.diagonal(dim1=1, dim2=2).reshape(-1).double() * d_h * d_h
        return out, info


def _series_map(coef, factor: float, times_c: bool = False):
    """c -> factor (c if times_c) sum_k coef_k c^k, entrywise."""
    coef = coef.tolist()

    def apply(c):
        out = torch.zeros_like(c)
        for a in reversed(coef):
            out = out * c + a
        return factor * (c * out if times_c else out)
    return apply


def bounded_decay(x: torch.Tensor) -> torch.Tensor:
    """`activations.bounded_decay`: exp(-5 sigmoid(x)), capped at float32's 1 - 2^-24."""
    return torch.exp(DECAY_LOG_FLOOR * torch.sigmoid(x)).clamp_max(1.0 - 2.0 ** -24)


def law_from_base(base: dict, mixers, width: int = 256, hidden: int = 704) -> dict:
    """The recursion's variance factors c = std^2 x fan-in from base init stds (``base``: name -> std,
    `Traced.base_values`) for the layer pattern ``mixers``; conv taps keep their std."""
    def c(i, name, fan=width):
        return base[f"blocks.{i}.{name}.weight"] ** 2 * fan
    blocks = []
    for i, mixer in enumerate(mixers):
        blk = {"mixer": mixer, "s_1": c(i, "mlp.w1"), "f_mlp": c(i, "mlp.w3") * c(i, "mlp.w2", hidden)}
        if mixer == "attention":
            blk.update(s_q=c(i, "mixer.wq"), s_k=c(i, "mixer.wk"), f_att=c(i, "mixer.wv") * c(i, "mixer.wo"))
        else:
            blk.update(c_q=c(i, "mixer.wq"), c_k=c(i, "mixer.wk"), c_v=c(i, "mixer.wv"), c_o=c(i, "mixer.wo"),
                       c_b=c(i, "mixer.b_proj"), c_g=c(i, "mixer.g_proj"), decay_bias=base[f"blocks.{i}.mixer.decay_bias"],
                       **{tap: base[f"blocks.{i}.mixer.{tap}"] for tap in ("q_conv", "k_conv", "v_conv")})
            if mixer == "gdn":
                blk["c_a"] = c(i, "mixer.a_proj")
        blocks.append(blk)
    return {"s_tok": base["tok.weight"] ** 2, "blocks": blocks}
