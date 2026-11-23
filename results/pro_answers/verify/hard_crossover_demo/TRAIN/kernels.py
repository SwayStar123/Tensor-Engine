"""Kernel statistics of every weight matrix at frozen weights (T2 §4 table; P300 in-batch P_eff)."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import windows

HEAD_ROWS = 2048


def matrices(model):
    return {name[:-len(".weight")]: mod for name, mod in
            ((n + ".weight", m) for n, m in model.named_modules() if isinstance(m, nn.Linear))}


class Capture:
    """Per-position inputs and output cotangents of every Linear (the head's cotangent on a fixed row subset)."""

    def __init__(self, model, head_rows):
        self.mods = matrices(model)
        self.head_rows = head_rows
        self.x, self.d, self.handles = {}, {}, []
        for name, mod in self.mods.items():
            self.handles.append(mod.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def fwd(mod, inp, out):
            self.x.setdefault(name, []).append(inp[0].detach().reshape(-1, inp[0].shape[-1]))
            if out.requires_grad:
                def bwd(g):
                    g = g.detach().reshape(-1, g.shape[-1])
                    if name == "out":
                        g = g[:, self.head_rows]
                    self.d.setdefault(name, []).append(g.clone())
                out.register_hook(bwd)
        return fwd

    def pop(self):
        x = {k: torch.cat(v) for k, v in self.x.items()}
        d = {k: torch.cat(v) for k, v in self.d.items()}
        self.x, self.d = {}, {}
        return x, d

    def close(self):
        for h in self.handles:
            h.remove()


def batch_grad(model, cap, rng, seqs, chunk=8, val=False, want_logits=False):
    """(grads {matrix: G}, inputs, cotangents, softmax stats, loss) of one batch of ``seqs`` sequences."""
    mods = cap.mods
    params = [m.weight for m in mods.values()]
    grads = [torch.zeros_like(p) for p in params]
    sm = {"pibar": None, "sum_pi2": 0.0, "count": 0, "loss": 0.0}
    for start in range(0, seqs, chunk):
        x, y = windows(rng, min(chunk, seqs - start), val=val)
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum") / (seqs * x.shape[1])
        for g, gi in zip(grads, torch.autograd.grad(loss, params)):
            g += gi
        with torch.no_grad():
            pi = torch.softmax(logits.flatten(0, 1), -1)
            sm["pibar"] = pi.sum(0) if sm["pibar"] is None else sm["pibar"] + pi.sum(0)
            sm["sum_pi2"] += float((pi * pi).sum())
            sm["count"] += pi.shape[0]
            sm["loss"] += float(loss)
        del logits, pi
    xs, ds = cap.pop()
    return dict(zip(mods, grads)), xs, ds, sm


@torch.no_grad()
def heldout_inputs(model, cap, rng, seqs, chunk=8):
    for start in range(0, seqs, chunk):
        x, _ = windows(rng, min(chunk, seqs - start), val=True)
        model(x)
    xs, _ = cap.pop()
    return xs


def inbatch_inv_p(X, D):
    """P300's estimator: (row-mean 1/P_eff, pooled 1/P_eff), each with the 1/n sample-Gram correction (law.inv_p)."""
    n = X.shape[1]
    S = X @ X.T / n
    s = float(S.diagonal().mean())
    P = X.shape[0]
    SD = S @ D
    w = (D * SD).sum(0)
    keep = w > 0
    num = (SD[:, keep] ** 2).sum(0)
    raw_row = float((num / w[keep]).mean()) / (P * s)
    raw_pool = float(num.sum() / w[keep].sum()) / (P * s)
    corr = lambda inv: max((inv - 1 / n) / (1 + 1 / n), 0.0)
    return corr(raw_row), corr(raw_pool), raw_row


def stats_for(name, G, G2, X, D, Xh):
    """All of T2's §4 statistics for one matrix. G, G2: independent-batch gradients; X, D: batch-1 inputs and
    cotangents; Xh: held-out inputs."""
    n = G.shape[1]
    out = {"n": n, "m": G.shape[0]}
    gg2 = (G * G2).sum(1)
    nrm = 0.5 * ((G * G).sum(1) + (G2 * G2).sum(1))
    # (ii) rho^2: pooled and per-row
    out["rho2_pool"] = float(gg2.sum() / (nrm.sum() - gg2.sum()))
    r = gg2 / (nrm - gg2)
    out["rho2_row_mean"] = float(r.mean())
    out["rho2_row_median"] = float(r.median())
    # (iii) chi_G: <G Xh^T, G2 Xh^T> / (n <s''> P'' <G, G2>), minus the isotropic 1/n
    Ph = Xh.shape[0]
    C = Xh.T @ Xh
    sh = float((Xh * Xh).sum() / (Ph * n))
    num = ((G @ C) * G2).sum(1)
    chi_pool = float(num.sum() / (n * sh * Ph * gg2.sum()))
    out["chi_raw_pool"] = chi_pool
    out["chi_pool"] = chi_pool - 1 / n
    out["P_G"] = 1 / out["chi_pool"] if out["chi_pool"] > 0 else math.inf
    pos = gg2 > 0
    chi_rows = num[pos] / (n * sh * Ph * gg2[pos]) - 1 / n
    out["chi_row_median"] = float(chi_rows.median()) if pos.any() else math.nan
    out["P_G_row_median"] = 1 / out["chi_row_median"] if out["chi_row_median"] > 0 else math.inf
    # (iv) P_x from the cross-batch Gram S x = X Xh^T / n
    s = float((X * X).sum() / (X.shape[0] * n))
    Sx = X @ Xh.T / n
    q = (Sx * Sx).sum(1)                       # per batch position: sum_q Sx_pq^2
    sp = (X * X).sum(1) / n
    inv_u = float(q.mean()) / (Ph * s * sh) - 1 / n
    out["P_x_unweighted"] = 1 / inv_u if inv_u > 0 else math.inf
    D2 = D * D
    wq = (D2 * q[:, None]).sum(0)
    ws = (D2 * sp[:, None]).sum(0)
    keep = ws > 0
    inv_w_pool = float(wq[keep].sum() / ws[keep].sum()) / (Ph * sh) - 1 / n
    inv_w_row = float((wq[keep] / ws[keep]).mean()) / (Ph * sh) - 1 / n
    out["P_x_dweighted_pool"] = 1 / inv_w_pool if inv_w_pool > 0 else math.inf
    out["P_x_dweighted_row"] = 1 / inv_w_row if inv_w_row > 0 else math.inf
    # (i) P300 in-batch P_eff
    inv_row, inv_pool, raw = inbatch_inv_p(X, D)
    out["P_eff_in_row"] = 1 / inv_row if inv_row > 0 else math.inf
    out["P_eff_in_pool"] = 1 / inv_pool if inv_pool > 0 else math.inf
    out["h_in_step1"] = math.pi * out["P_eff_in_row"] / 2 - 1
    # S1: top eigen-shares of the held-out input covariance
    ev = torch.linalg.eigvalsh(C.double()).flip(0)
    out["eig_share_top1"] = float(ev[0] / ev.sum())
    out["eig_share_top5"] = float(ev[:5].sum() / ev.sum())
    out["s"] = s
    return out


def softmax_stats(sm):
    pibar = sm["pibar"] / sm["count"]
    p2 = float((pibar * pibar).sum())
    p3 = float((pibar ** 3).sum())
    return {"sum_pibar2": p2, "mean_sum_pi2": sm["sum_pi2"] / sm["count"],
            "Veff_H_pibar": (1 - p2) / (p2 - p3), "loss": sm["loss"]}


def dot_by_matrix(A, B):
    return {k: float((A[k] * B[k]).sum()) for k in A}
