"""Kernel statistics from accumulated sufficient statistics (exact at the full demo batch, no position subsampling).

Same estimators as the answer's `TRAIN/kernels.py` (`inbatch_inv_p`, `stats_for`), rewritten in Gram form: with
G = D^T X, C = X^T X and C_h = X_h^T X_h, every P x P product of those estimators is an n x n one.
"""
import math
import numpy as np
import torch

C2 = 0.979326          # Adam's long-run variance at (0.9, 0.95) (REF_T2), as in the answer's analyzeA.py
_Z = np.random.default_rng(0).standard_normal(400000)


def corr(inv, n):
    """law.inv_p's 1/n sample-Gram correction."""
    return max((inv - 1 / n) / (1 + 1 / n), 0.0)


def inv(x):
    return 1 / x if x > 0 else math.inf


def inbatch(G, C):
    """P300 in-batch 1/P_eff (row mean, pooled), raw: mean_j g_j C g_j^T / (|g_j|^2 tr C)."""
    gc = ((G @ C) * G).sum(1)
    gg = (G * G).sum(1)
    keep = gg > 0
    tr = float(C.diagonal().sum())
    return float((gc[keep] / gg[keep]).mean()) / tr, float(gc.sum() / gg.sum()) / tr


def fresh(halves, Ch, Ph):
    """rho^2 (per half batch, pooled), chi_raw of the population gradient, from independent half-batch gradients:
    U-statistics over distinct pairs."""
    n = Ch.shape[0]
    sh = float(Ch.diagonal().sum()) / (Ph * n)
    k = len(halves)
    pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
    S = np.mean([float((halves[a] * halves[b]).sum()) for a, b in pairs])
    T = np.mean([float((h * h).sum()) for h in halves])
    num = np.mean([float(((halves[a] @ Ch) * halves[b]).sum()) for a, b in pairs])
    rho2 = S / (T - S)
    chi_raw = num / (n * sh * Ph * S) if S > 0 else math.nan
    return rho2, chi_raw


def jackknife(fn, items):
    """(estimate, standard error) of fn over leave-one-out subsets."""
    full = fn(items)
    k = len(items)
    loo = np.array([fn(items[:i] + items[i + 1:]) for i in range(k)])
    return full, float(math.sqrt((k - 1) / k * ((loo - loo.mean()) ** 2).sum()))


def matrix_stats(G, C, P, halves, Ch, Ph, wq, ws, sum_q, sum_sp):
    """Every statistic of one weight matrix. G: training-batch gradient (m x n); C: its input Gram over P positions;
    halves: independent half-batch gradients (two from the training batch, two from a fresh batch); Ch: held-out input
    Gram over Ph positions; wq, ws: per-row sums of d^2 q_p and d^2 sp_p over the training batch (q_p = x_p Ch x_p^T / n^2,
    sp_p = |x_p|^2 / n); sum_q, sum_sp: their unweighted sums."""
    n = G.shape[1]
    out = {"n": n, "m": G.shape[0], "P": P, "Ph": Ph}
    raw_row, raw_pool = inbatch(G, C)
    out["P_eff_in_row"] = inv(corr(raw_row, n))
    out["P_eff_in_pool"] = inv(corr(raw_pool, n))
    out["h_in"] = math.pi * out["P_eff_in_row"] / 2 - 1
    rho2_half, se_rho = jackknife(lambda hs: fresh(hs, Ch, Ph)[0], halves)
    chi_raw, se_chi = jackknife(lambda hs: fresh(hs, Ch, Ph)[1], halves)
    out["rho2"] = 2 * rho2_half             # full batch = two halves: same signal, half the noise variance
    out["rho2_se"] = 2 * se_rho
    out["chi"] = chi_raw - 1 / n
    out["chi_se"] = se_chi
    out["P_G"] = inv(out["chi"])
    out["P_G_lo"] = inv(out["chi"] + 2 * se_chi)            # 2-SE band on P_Gbar (inf when chi - 2 SE <= 0)
    out["P_G_hi"] = inv(out["chi"] - 2 * se_chi)
    sh = float(Ch.diagonal().sum()) / (Ph * n)
    s = sum_sp / P
    out["P_x_unweighted"] = inv(sum_q / P / (Ph * s * sh) - 1 / n)
    keep = ws > 0
    out["P_x"] = inv(float(wq[keep].sum() / ws[keep].sum()) / (Ph * sh) - 1 / n)
    ev = torch.linalg.eigvalsh(Ch).flip(0)
    out["eig_top1"] = float(ev[0] / ev.sum())
    return out


def h1(rho2, PG, Px):
    return math.pi / 2 * (1 + rho2) / (rho2 / PG + 1 / Px) - 1


def h_acc(T, rho2, PG, Px):
    """T2.2 with the frozen-v readout F(r) = r/sqrt(1+r^2), r ~ N(0, rho2) (the answer's analyzeA.h_acc)."""
    r = _Z * math.sqrt(max(rho2, 0))
    EF2 = np.mean(r * r / (1 + r * r))
    EFp = np.mean((1 + r * r) ** -1.5)
    D = T * EF2 + C2 * np.mean(1 / (1 + r * r))
    return D / (EFp ** 2 * (T * max(rho2, 0) / PG + 1 / Px)) - 1
