"""tok.weight's width-limit a, b on a whole batch in three passes (kappa_tok_real.md).

kappa_tok_jvp.md's formula, x_ac = eta omega sum_v w_v sum_{tau: y_tau = c} Pi^v(a, tau), w_v = h(e_v) / sqrt(V'_v),
V'_v = <R, Pi^v> (R = [y = y'] - 1/K on the step positions), evaluated without a per-id or per-row-pair recursion:

- the tangent Gram recursion is linear in its initial Gram (the primal-tangent cross Gram is 0 at every layer), so
  sum_v w_v Pi^v = L(Omega_0), Omega_0 = sum_v w_v o_v o_v^T: ONE tangent recursion carries every coincident id (pass 3);
- V'_v = <R, L(o_v o_v^T)> = o_v^T L*(R) o_v: ONE adjoint (backward Gram) recursion gives every id's V' (pass 2). L*'s
  attention term is E[A^T Gamma A] (values) + E[dq dq^T + dk dk^T], dq, dk the VJP of beta . A(q, k) v / sqrt(D) with
  beta ~ N(0, Gamma), v ~ N(0, g_v C) drawn fresh (the exact adjoint of the forward tangent map; no gradient independence);
- pass 1: the primal Gram over all positions jointly (gram.py's recursion), kept per sublayer.

Pass 3 needs only the held x step blocks, so it draws the held rows jointly and each step row jointly with them
(pairwise law exact, the step rows conditionally independent): its cost is linear in the rows. Pass 2 needs the step x step blocks of every row
pair (an id in several rows): joint draws over the whole step batch, as pass 1.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/user/wt-tok")
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d")
from tensor_engine.primitives.rope import rotary  # noqa: E402
import limit_tok as L  # noqa: E402

D = 64                      # head dim
SCALE = 1 / math.sqrt(D)


def mehler(var: float, order: int = 80, nodes: int = 200) -> np.ndarray:
    """b_k^2 (k < order): E silu(z) silu(z') = sum_k b_k^2 c^k, z, z' ~ N(0, var) of correlation c (gram.py)."""
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / math.sqrt(2 * math.pi)
    z = math.sqrt(var) * x
    f = z / (1 + np.exp(-z))
    out, h_prev, h = [], np.zeros_like(x), np.ones_like(x)
    for k in range(order):
        out.append((w * f * h).sum() ** 2)
        h_prev, h = h, (x * h - math.sqrt(k) * h_prev) / math.sqrt(k + 1)
    return np.array(out)


def series(coef, c: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(c)
    for a in reversed(coef):
        out = out * c + a
    return out


class Mlp:
    """SwiGLU's primal map c -> f c S(c) and its tangent multiplier d/dc [f c S(c)] (S the silu Mehler series)."""

    def __init__(self, gains: dict):
        b2 = mehler(gains["w1"])
        self.f = gains["w2"] * gains["w3"]
        self.primal = [0.0] + list(b2)                                  # c S(c)
        self.tangent = [(k + 1) * b for k, b in enumerate(b2)]          # (c S(c))'

    def add(self, k: torch.Tensor, d_left: torch.Tensor, d_right: torch.Tensor, chunk: int = 1024):
        """K += f c S(c), c = N(K) entrywise, in place by row chunks."""
        for i in range(0, len(k), chunk):
            c = k[i:i + chunk] * d_left[i:i + chunk, None] * d_right[None]
            k[i:i + chunk] += self.f * series(self.primal, c)

    def multiplier(self, c: torch.Tensor) -> torch.Tensor:
        return self.f * series(self.tangent, c)


def prefix_classes(ids: torch.Tensor) -> torch.Tensor:
    """Per position (row-major) the index of its prefix among the distinct prefixes (equal prefixes: equal limit reps)."""
    seen, out = {}, []
    for row in ids.tolist():
        key = ()
        for t in row:
            key = key + (t,)
            out.append(seen.setdefault(key, len(seen)))
    return torch.tensor(out)


def cholesky_root(m: torch.Tensor) -> torch.Tensor:
    """Lower Cholesky factor (float32) of a PSD matrix, float64 with a minimal escalating jitter."""
    cu = m.double()
    jitter, scale = 0.0, float(cu.diagonal().mean())
    while True:
        root, info = torch.linalg.cholesky_ex(cu)
        if int(info) == 0:
            return root.float()
        step = max(1e-10 * scale, 9 * jitter)
        cu.diagonal().add_(step)
        jitter += step


def eig_root(m: torch.Tensor) -> torch.Tensor:
    lam, vec = torch.linalg.eigh(m)
    return vec * lam.clamp_min(0).sqrt()[..., None, :]


def pinv_psd(m: torch.Tensor, rel: float = 1e-10) -> torch.Tensor:
    lam, vec = torch.linalg.eigh(m)
    keep = lam > rel * lam.abs().max().clamp_min(1e-300)
    inv = torch.where(keep, 1 / lam.where(keep, torch.ones_like(lam)), torch.zeros_like(lam))
    return (vec * inv[..., None, :]) @ vec.transpose(-1, -2)


def scales(k: torch.Tensor) -> torch.Tensor:
    return k.diagonal().rsqrt()


def normed(k: torch.Tensor) -> torch.Tensor:
    d = scales(k)
    return k * d[:, None] * d[None]


def qk(q, k):
    """Causal softmax attention of RMS-normed, rotated q, k: (..., rows, P, D) -> (..., rows, P, P)."""
    shape = q.shape
    q = rotary(F.rms_norm(q, (D,)).reshape(-1, shape[-2], 1, D)).reshape(shape)
    k = rotary(F.rms_norm(k, (D,)).reshape(-1, shape[-2], 1, D)).reshape(shape)
    p = shape[-2]
    mask = torch.ones(p, p, dtype=torch.bool).tril()
    return ((q @ k.transpose(-1, -2)) * SCALE).masked_fill(~mask, -math.inf).softmax(-1)


# ----- pass 1: the primal Gram over all positions (held row last) ----------------------------------------------------

def primal(ids: torch.Tensor, arch, samples: int, gen, store: str, chunk: int = 4, log=print):
    """Saves K before each sublayer (att_i, mlp_i) and the final K (fin) under ``store`` as float32 .npy."""
    rows, p = ids.shape
    n = rows * p
    flat = ids.reshape(-1)
    cls = prefix_classes(ids)
    first = torch.zeros(int(cls.max()) + 1, dtype=torch.long).scatter_(0, cls, torch.arange(n))
    k = arch.emb_var * (flat[:, None] == flat[None]).float()
    for i, g in enumerate(arch.gains):
        t0 = time.time()
        np.save(f"{store}/att_{i}.npy", k.numpy())
        c = normed(k)
        root = cholesky_root(c[first][:, first])
        acc = torch.zeros(n, n)
        done = 0
        while done < samples:
            b = min(chunk, samples - done)
            y = (root @ torch.randn(len(root), 2 * D * b, generator=gen))[cls]
            y = y.view(rows, p, b, 2, D).permute(2, 3, 0, 1, 4)                     # [draw, q|k, row, pos, ch]
            a = qk(y[:, 0], y[:, 1])
            del y
            for d in range(b):
                ac = torch.bmm(a[d], c.view(rows, p, n)).view(n, rows, p)         # (A C)[u, (r', s)]
                acc += torch.bmm(ac.permute(1, 0, 2), a[d].transpose(1, 2)).permute(1, 0, 2).reshape(n, n)
                del ac
            done += b
        del root, c
        k += (g["o"] * g["v"] / samples) * acc
        del acc
        np.save(f"{store}/mlp_{i}.npy", k.numpy())
        d = scales(k)
        Mlp(g).add(k, d, d)
        log(f"  pass 1 block {i}: {time.time() - t0:.0f} s")
    np.save(f"{store}/fin.npy", k.numpy())


def load(store: str, name: str, sl: slice | None = None) -> torch.Tensor:
    m = np.load(f"{store}/{name}.npy", mmap_mode="r")
    return torch.from_numpy(np.array(m if sl is None else m[sl, sl]))


# ----- pass 2: the adjoint recursion over the step positions ----------------------------------------------------------

def adjoint(step_ids: torch.Tensor, targets: torch.Tensor, K: int, arch, samples: int, gen, store: str,
            chunk: int = 2, log=print) -> torch.Tensor:
    """Gamma_0 = L*(R): the step positions' backward Gram at the embedding output."""
    rows, p = step_ids.shape
    n = rows * p
    sl = slice(0, n)
    y = targets.reshape(-1)
    gamma = (y[:, None] == y[None]).float() - 1 / K                        # R on z' (the final norm's output)
    d = scales(load(store, "fin", sl))
    gamma *= d[:, None] * d[None]
    cls = prefix_classes(step_ids)
    first = torch.zeros(int(cls.max()) + 1, dtype=torch.long).scatter_(0, cls, torch.arange(n))
    for i in reversed(range(len(arch.gains))):
        t0 = time.time()
        g = arch.gains[i]
        k = load(store, f"mlp_{i}", sl)
        d = scales(k)
        mlp = Mlp(g)
        for j in range(0, n, 1024):
            c = k[j:j + 1024] * d[j:j + 1024, None] * d[None]
            gamma[j:j + 1024] += mlp.multiplier(c) * gamma[j:j + 1024] * d[j:j + 1024, None] * d[None]
        k = load(store, f"att_{i}", sl)
        d = scales(k)
        k *= d[:, None] * d[None]
        root_c = cholesky_root(k[first][:, first])
        del k
        root_g = cholesky_root(gamma)
        acc = torch.zeros(n, n)
        done = 0
        while done < samples:
            b = min(chunk, samples - done)
            z = (root_c @ torch.randn(len(root_c), 3 * D * b, generator=gen))[cls]
            z = z.view(rows, p, b, 3, D).permute(2, 3, 0, 1, 4)                     # [draw, q|k|v, row, pos, ch]
            q, kk = z[:, 0].clone().requires_grad_(True), z[:, 1].clone().requires_grad_(True)
            v = z[:, 2] * math.sqrt(g["v"])
            beta = (root_g @ torch.randn(n, D * b, generator=gen)).view(rows, p, b, D).permute(2, 0, 1, 3)
            a = qk(q, kk)
            phi = (beta * (a @ v)).sum() * SCALE
            dq, dk = torch.autograd.grad(phi, (q, kk))
            for grad in (dq, dk):
                flat = grad.permute(1, 2, 0, 3).reshape(n, b * D)
                acc.addmm_(flat, flat.T, alpha=g["o"])
            a = a.detach()
            for e in range(b):                                                     # A^T Gamma A, blockwise
                m = torch.bmm(gamma.view(n, rows, p).permute(1, 0, 2), a[e]).permute(1, 0, 2).reshape(n, n)
                acc += g["o"] * g["v"] * torch.bmm(a[e].transpose(1, 2), m.view(rows, p, n)).view(n, n)
                del m
            done += b
        del root_c, root_g
        gamma += acc * (d[:, None] * d[None] / samples)
        del acc
        log(f"  pass 2 block {i}: {time.time() - t0:.0f} s")
    return gamma


# ----- pass 3: the weighted tangent recursion, held x step blocks -----------------------------------------------------

class Star:
    """The blocks pass 3 carries (float64): hh (H P, H P) over the held rows jointly, hs (B, H P, P) [held x step row
    r], rr (B, P, P)."""

    def __init__(self, hh, hs, rr):
        self.hh, self.hs, self.rr = hh, hs, rr

    @classmethod
    def of(cls, full: torch.Tensor, rows: int, p: int) -> "Star":
        n = rows * p
        full = full.double()
        hs = full[n:, :n].reshape(-1, rows, p).permute(1, 0, 2).clone()
        rr = torch.stack([full[r * p:(r + 1) * p, r * p:(r + 1) * p] for r in range(rows)])
        return cls(full[n:, n:].clone(), hs, rr)

    def diag_scales(self):
        return self.hh.diagonal().rsqrt(), self.rr.diagonal(dim1=1, dim2=2).rsqrt()

    def scaled(self, dh, ds) -> "Star":
        return Star(self.hh * dh[:, None] * dh[None], self.hs * dh[None, :, None] * ds[:, None, :],
                    self.rr * ds[:, :, None] * ds[:, None, :])

    def sampler(self):
        """draw(cols, gen) -> (B + H, P, cols): the held rows jointly, each step row jointly with them (float32)."""
        w = self.hs.transpose(1, 2) @ pinv_psd(self.hh)                          # Z_rH Z_HH^+
        cond = eig_root(self.rr - w @ self.hs).float()
        root, w = eig_root(self.hh).float(), w.float()
        p = cond.shape[-1]

        def draw(cols, gen):
            yh = root @ torch.randn(len(root), cols, generator=gen)
            yr = w @ yh + cond @ torch.randn(*cond.shape[:2], cols, generator=gen)
            return torch.cat((yr, yh.view(-1, p, cols)))
        return draw


def tangent(held_ids, step_ids, weights: dict, arch, samples: int, gen, store: str, chunk: int = 8, log=print):
    """The final normed tangent Gram's held x step block (H P, B P) at Omega_0 = sum_v w_v o_v o_v^T."""
    rows, p = step_ids.shape
    held = held_ids.shape[0]
    n = rows * p
    hf = held_ids.reshape(-1)
    wh = torch.tensor([weights.get(v, 0.0) for v in hf.tolist()], dtype=torch.float64)
    ws = torch.tensor([weights.get(v, 0.0) for v in step_ids.reshape(-1).tolist()], dtype=torch.float64).view(rows, p)
    eq = lambda a, b: (a[..., :, None] == b[..., None, :]).double()
    om = Star(eq(hf, hf) * wh[:, None], eq(hf[None], step_ids) * wh[None, :, None], eq(step_ids, step_ids) * ws[:, :, None])
    hp = held * p
    for i, g in enumerate(arch.gains):
        t0 = time.time()
        k = Star.of(load(store, f"att_{i}"), rows, p)
        dh, ds = k.diag_scales()
        c, oz = k.scaled(dh, ds), om.scaled(dh, ds)
        prim, tan = c.sampler(), oz.sampler()
        blocks = [(x.hh.float().view(held, p, held, p), x.hs.float().view(rows, held, p, p), x.rr.float()) for x in (c, oz)]
        acc = [torch.zeros(held, p, held, p, dtype=torch.float64), torch.zeros(rows, held, p, p, dtype=torch.float64),
               torch.zeros(rows, p, p, dtype=torch.float64)]
        done = 0
        while done < samples:
            b = min(chunk, samples - done)
            q, kk, dq, dk = (f(b * D, gen).view(rows + held, p, b, D).permute(2, 0, 1, 3) for f in (prim, prim, tan, tan))
            a, da = torch.func.jvp(qk, (q, kk), (dq, dk))
            for left, (hh, hs, rr) in zip(((da, da), (a, a)), blocks):     # dA (g_v C) dA^T and A (g_v Omega) A^T
                xs, xh = left[0][:, :rows], left[0][:, rows:]
                acc[0] += torch.einsum("bhigk,bglk->higl", torch.einsum("bhij,hjgk->bhigk", xh, hh), xh).double()
                acc[1] += torch.einsum("brhik,brlk->rhil", torch.einsum("bhij,rhjk->brhik", xh, hs), xs).double()
                acc[2] += torch.einsum("brik,brlk->ril", xs @ rr, xs).double()
            done += b
        f = g["o"] * g["v"] / samples
        om = Star(om.hh + f * acc[0].view(hp, hp), om.hs + f * acc[1].view(rows, hp, p), om.rr + f * acc[2])
        k = Star.of(load(store, f"mlp_{i}"), rows, p)
        dh, ds = k.diag_scales()
        c, mlp = k.scaled(dh, ds), Mlp(g)
        oz = om.scaled(dh, ds)
        om = Star(om.hh + mlp.multiplier(c.hh) * oz.hh, om.hs + mlp.multiplier(c.hs) * oz.hs,
                  om.rr + mlp.multiplier(c.rr) * oz.rr)
        log(f"  pass 3 block {i}: {time.time() - t0:.0f} s")
    dh, ds = Star.of(load(store, "fin"), rows, p).diag_scales()
    return om.scaled(dh, ds).hs.permute(1, 0, 2).reshape(hp, n)


# ----- the batch ------------------------------------------------------------------------------------------------------

def ab(step_ids, step_targets, held_ids, law: torch.Tensor, arch, samples: tuple, seed: int, held_targets=None,
       omega=math.sqrt(256 / 3), eta=1.0, eps=1e-8, n_base=256, log=print) -> dict:
    """a, b of one batch in the limit (module docstring): step rows (B, P), held rows (H, P); ``samples`` = (pass 1,
    pass 2, pass 3) draws per layer. a integrates the held targets over ``law`` (given ``held_targets``, a_real uses
    them); per_row: each held row's (a, b, a_real) (a_real nan without ``held_targets``)."""
    K = len(law)
    rows, p = step_ids.shape
    n = rows * p
    sigma_o = omega / n_base
    gen = torch.Generator().manual_seed(seed)
    out = {"time": {}}
    with tempfile.TemporaryDirectory(dir=os.environ.get("KAPPA_STORE")) as store:
        t0 = time.time()
        primal(torch.cat((step_ids, held_ids)), arch, samples[0], gen, store, log=log)
        out["time"]["primal"] = time.time() - t0
        t0 = time.time()
        with torch.enable_grad():
            gamma = adjoint(step_ids, step_targets, K, arch, samples[1], gen, store, log=log)
        out["time"]["adjoint"] = time.time() - t0
        flat = step_ids.reshape(-1)
        coincident = sorted(set(held_ids.reshape(-1).tolist()) & set(flat.tolist()))
        weights, detail = {}, {}
        for v in coincident:
            occ = (flat == v).nonzero().flatten()
            vp = float(gamma[occ][:, occ].double().sum())
            e = eps * n / (sigma_o * math.sqrt(vp))
            h = L.adam_factor(e)
            weights[v] = h / math.sqrt(vp)
            detail[v] = {"Vp": vp, "e": e, "h": h, "count": len(occ)}
        del gamma
        t0 = time.time()
        hs = tangent(held_ids, step_ids, weights, arch, samples[2], gen, store, log=log)
        out["time"]["tangent"] = time.time() - t0
    y = step_targets.reshape(-1)
    labels = torch.unique(y)
    x = eta * omega * hs @ (y[:, None] == labels[None]).double()
    out["a"], out["b"] = L.gain_curvature(x, law, labels)
    real = torch.full((len(x),), math.nan, dtype=torch.float64)
    if held_targets is not None:
        hit = (held_targets.reshape(-1)[:, None] == labels[None]).double()
        real = (x * hit).sum(1) - x.sum(1) / K
        out["a_real"] = float(real.mean())
    out["per_row"] = [(*L.gain_curvature(xr, law, labels), float(ar.mean()))
                      for xr, ar in zip(x.view(len(held_ids), p, -1), real.view(len(held_ids), p))]
    out.update(x=x, labels=labels, detail=detail)
    return out
