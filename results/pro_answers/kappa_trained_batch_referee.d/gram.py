"""The dense proxy's width-limit forward Gram over a whole batch: step rows S and held-out rows H.

A recursion is any callable ``recursion(ids_step, ids_held, gen) -> (gram, info)``, ids (rows, P) int64, ``gram`` a
dict of the final RMSNorm output's correlation Gram blocks: ``ss`` (S x S), ``hs`` (H x S) and ``hh_diag`` (the held
tokens' diagonal). The functionals (`functionals.py`) read nothing else (no held x held cross-row block), so a hybrid
recursion plugs in unchanged. `DenseRecursion` is the dense Llama proxy (experiments/models/llama.py):

    K_0 = s_tok [id_a = id_b];  per block  K += f_att E[A C A^T],  C = N(K);  K += g(N(K)),
    g(c) = f_mlp c S(c),  S(c) = E silu(z) silu(z'), z, z' ~ N(0, s_1) of correlation c;   Kt = N(K_8),
    N(K)_ab = K_ab / sqrt((K_aa + eps)(K_bb + eps))  (RMSNorm, gain 1),

f_att = (n s_v)(n s_o), f_mlp = s_3 (hidden s_2), s_x the base init variances (engine: `Traced.base_values`).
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


def mehler(var: float, order: int = 60, nodes: int = 200) -> tuple[np.ndarray, float]:
    """(b_k^2, k < order; E silu(z)^2) for z ~ N(0, var): E silu(z) silu(z') = sum_k b_k^2 c^k."""
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / math.sqrt(2 * math.pi)
    z = math.sqrt(var) * x
    f = z / (1 + np.exp(-z))
    out, h_prev, h = [], np.zeros_like(x), np.ones_like(x)
    for k in range(order):
        out.append((w * f * h).sum() ** 2)
        h_prev, h = h, (x * h - math.sqrt(k) * h_prev) / math.sqrt(k + 1)
    return np.array(out), float((w * f * f).sum())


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

    def add_map(self, f, eps: float):
        """K += f(N(K)) entrywise, by row chunks."""
        d_s, d_h = self.scales(eps)
        for big, left in ((self.ss, d_s), (self.hs, d_h)):
            for i in range(0, len(big), CHUNK):
                big[i:i + CHUNK] += f(big[i:i + CHUNK] * left[i:i + CHUNK, None] * d_s[None])
        rows, p = self.hh.shape[:2]
        dh = d_h.reshape(rows, p)
        self.hh += f(self.hh * dh[:, :, None] * dh[:, None, :])


def _root(m: torch.Tensor) -> torch.Tensor:
    lam, vec = torch.linalg.eigh(m)
    return vec * lam.clamp_min(0).sqrt()[..., None, :]


class DenseRecursion:
    def __init__(self, law: dict, samples: int, chunk: int = 4):
        """``law``: s_tok and per block lists s_q, s_k, s_1 (input variance factors n s of wq, wk, w1), f_att, f_mlp;
        ``samples``: head draws per attention layer."""
        self.law, self.samples, self.chunk = law, samples, chunk
        self.coef = [mehler(s)[0] for s in law["s_1"]]

    def g(self, block: int):
        coef, f = self.coef[block].tolist(), self.law["f_mlp"][block]

        def apply(c):
            out = torch.zeros_like(c)
            for a in reversed(coef):
                out = out * c + a
            return f * c * out
        return apply

    def attention(self, k: Blocks, rows: tuple, p: int, cls: torch.Tensor, block: int, gen):
        """(sum over ``samples`` draws of A C A^T as Blocks, C = N(k); the Cholesky jitter): S's draw from the root of
        C_SS over its distinct prefixes, each held row's from its conditional law given S's draw."""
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
        acc = Blocks(torch.zeros(n_s, n_s), torch.zeros(n_h, n_s), torch.zeros(rows_h, p, p))
        mask = torch.ones(p, p, dtype=torch.bool).tril()
        scale = torch.tensor([self.law["s_q"][block], self.law["s_k"][block]]).sqrt().reshape(1, 2, 1, 1, 1)
        done = 0
        while done < self.samples:
            b = min(self.chunk, self.samples - done)
            z = torch.randn(len(root), 2 * HEAD * b, generator=gen)                      # [u, (q|k) x draw x ch]
            y_s = (root @ z)[cls]
            y_h = (w.T @ z).view(rows_h, p, -1) + cond_root @ torch.randn(rows_h, p, 2 * HEAD * b, generator=gen)
            y = torch.cat((y_s.view(rows_s, p, -1), y_h))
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

    def __call__(self, ids_step: torch.Tensor, ids_held: torch.Tensor, gen: torch.Generator):
        rows_s, p = ids_step.shape
        rows_h = ids_held.shape[0]
        fs, fh = ids_step.reshape(-1), ids_held.reshape(-1)
        cls = prefix_classes(ids_step)
        s_tok = self.law["s_tok"]
        k = Blocks(s_tok * (fs[:, None] == fs[None]).float(), s_tok * (fh[:, None] == fs[None]).float(),
                   s_tok * (ids_held[:, :, None] == ids_held[:, None, :]).float())    # float32 state (memory)
        info = {"distinct_step_prefixes": int(cls.max()) + 1, "jitter": []}
        for block, f_att in enumerate(self.law["f_att"]):
            acc, jitter = self.attention(k, (rows_s, rows_h), p, cls, block, gen)
            for name in ("ss", "hs", "hh"):
                getattr(k, name).add_(getattr(acc, name), alpha=f_att / self.samples)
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


def law_from_base(base: dict, width: int, depth: int, hidden: int) -> dict:
    """The recursion's variance factors from base init stds (``base``: name -> std, `Traced.base_values`)."""
    def s(i, w):
        return base[f"blocks.{i}.{w}.weight"] ** 2
    blocks = range(depth)
    return {"s_tok": base["tok.weight"] ** 2,
            "s_q": [width * s(i, "mixer.wq") for i in blocks], "s_k": [width * s(i, "mixer.wk") for i in blocks],
            "s_1": [width * s(i, "mlp.w1") for i in blocks],
            "f_att": [width * s(i, "mixer.wv") * width * s(i, "mixer.wo") for i in blocks],
            "f_mlp": [width * s(i, "mlp.w3") * hidden * s(i, "mlp.w2") for i in blocks]}


def exact_law(depth: int = 4) -> dict:
    """The trained init law exactly: tok N(0, 1), nn.Linear U(+-1/sqrt(fan_in)) (variance 1/(3 fan_in)), gains 1."""
    return {"s_tok": 1.0, "s_q": [1 / 3] * depth, "s_k": [1 / 3] * depth, "s_1": [1 / 3] * depth,
            "f_att": [1 / 9] * depth, "f_mlp": [1 / 9] * depth}
