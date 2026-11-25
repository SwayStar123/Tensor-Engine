"""out.weight and norm.weight's first-step a, b per held-out token from the limit Gram (`gram.py`), in the engine's
units (`tp.kappa`: base lr 1, c the base constant) and under its readout limit (`KAPPA_LIMIT_READOUT`).

Step rows S (N = |S| tokens, targets y_S, classes C = distinct targets, D = |C|), l_c = 1_S/K - 1_{I_c},
l_R = 1_S/K (each of the K - D classes outside C), rho_a(l) = (Kt_aS l) / sqrt(l^T Kt_SS l).

out.weight (Adam's first step psi_eps(g) = g / (|g| + eps), g = l . zeta_S / N per coordinate, jointly Gaussian with
zeta_a: Lemma E, E psi_eps(g) zeta_a = (1 - r(eps/s)) E sign(g) zeta_a, s = |l|_Kt / N):
    fdot_ac = -Lam sqrt(2/pi) (1 - r_c) rho_a(l_c),   X_ac = fdot_ac - fdot_aR  (the loss is blind to a common shift),
    a = mean_a sum_C (pi_c - 1/K) X_ac,   b = (1/K) mean_a [sum_C X_ac^2 - (sum_C X_ac)^2 / K],   Lam = lr n.
norm.weight (gain; g_i = sum_c W_ci m_c / N over all K readout rows, m_c = l_c . zeta_S, W ~ N(0, sigma_W^2)):
    fdot_ac = -eta sqrt(2/pi) E_zeta[(1 - r) zeta_a m_c / |m|],  |m|^2 = sum_C m_c^2 + (K - D) M_R^2 / K^2,
    eta = lr n sigma_W, read by Stein: E zeta_a F(M) = sum_j Cov(zeta_a, M_j) E d_j F(M), M = (m_C, M_R) Gaussian;
    b adds the engine's finite-shape b_perp = ((K - 1) / K) v n mean_a E[(psi + lam)^2] Kt_aa (`tp.kappa._perp`:
    the readout's input z = gain * zeta is affine in c, zdot = -(lr psi + lam) zeta with lam = lr wd).
"""
import math

import numpy as np
import torch
from scipy import integrate

SQ = math.sqrt(2 / math.pi)


def _inv_mean(t: float) -> float:
    """E 1 / (|G| + t), G ~ N(0, 1)."""
    return 2 * integrate.quad(lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi) / (x + t), 0, 40,
                              limit=200, points=[t, 10 * t, 1.0])[0]


def r_eps(t: float) -> float:
    """Lemma E's factor: E[t |G| / (|G| + t)] / E|G| = t (1 - t E 1/(|G| + t)) / sqrt(2/pi)."""
    return 0.0 if t == 0 else t * (1 - t * _inv_mean(t)) / SQ


def psi2_drop(t: float) -> float:
    """1 - E psi_eps(G)^2 = E[(2 t |G| + t^2) / (|G| + t)^2], G ~ N(0, 1)."""
    f = lambda x: (2 * t * x + t * t) / (x + t) ** 2 * math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    return 0.0 if t == 0 else 2 * integrate.quad(f, 0, 40, limit=200, points=[t, 10 * t, 1.0])[0]


def contractions(gram: dict, y: torch.Tensor):
    """(classes, Q = O^T Kss O, v_C = O^T Kss 1, q1 = 1^T Kss 1, u = Khs 1, Nhc = Khs O) with O the step targets'
    one-hot (N x D)."""
    kss, khs = gram["ss"], gram["hs"]
    n_step = len(kss)
    classes, idx = torch.unique(y, return_inverse=True)
    d = len(classes)
    ko = torch.zeros(d, n_step, dtype=kss.dtype).index_add_(0, idx, kss)          # O^T Kss  (D x N)
    q = torch.zeros(d, d, dtype=kss.dtype).index_add_(1, idx, ko)                  # O^T Kss O
    v = kss.sum(1)
    vc = torch.zeros(d, dtype=kss.dtype).index_add_(0, idx, v)
    nhc = torch.zeros(khs.shape[0], d, dtype=kss.dtype).index_add_(1, idx, khs)    # Khs O
    return classes, q, vc, v.sum(), khs.sum(1), nhc


def gain(x: torch.Tensor, classes: torch.Tensor, pi: torch.Tensor, k: int, held_targets=None) -> torch.Tensor:
    """Per held token a = sum_c (E[e_y] - 1/K)_c X_ac over C (X is 0 off C): the held target integrated over pi (the
    engine's), or the held token's own target ``held_targets`` (real text)."""
    if held_targets is None:
        return x @ (pi[classes] - 1 / k)
    pos = torch.searchsorted(classes, held_targets)
    hit = (pos < len(classes)) & (classes[pos.clamp_max(len(classes) - 1)] == held_targets)
    own = torch.where(hit, x.gather(1, pos.clamp_max(len(classes) - 1)[:, None])[:, 0], torch.zeros_like(x[:, 0]))
    return own - x.sum(1) / k


def out_weight(con, k: int, n_step: int, pi: torch.Tensor, lam_lr: float, eps: float, held_targets=None):
    """Per held token (a, b) of out.weight and the eps factors' range."""
    classes, q, vc, q1, u, nhc = con
    den = q1 / k ** 2 - 2 * vc / k + q.diagonal()                       # l_c^T Kt l_c
    num = u[:, None] / k - nhc                                          # Kt_aS l_c
    s_c, s_r = den.sqrt() / n_step, q1.sqrt() / (k * n_step)
    r_c = torch.tensor([r_eps(eps / float(s)) for s in s_c], dtype=den.dtype)
    r_r = r_eps(eps / float(s_r))
    f_c = -lam_lr * SQ * (1 - r_c) * num / den.sqrt()
    f_r = -lam_lr * SQ * (1 - r_r) * u / q1.sqrt()                       # rho(1_S / K) = rho(1_S)
    x = f_c - f_r[:, None]
    a = gain(x, classes, pi, k, held_targets)
    b = ((x * x).sum(1) - x.sum(1) ** 2 / k) / k
    return a, b, {"r_rest": r_r, "r_class_max": float(r_c.max()), "D": len(classes),
                  "a_integrated": None if held_targets is None else gain(x, classes, pi, k)}


def norm_weight(con, k: int, n_step: int, pi: torch.Tensor, eta: float, sigma_w: float, vn: float, lam: float,
                eps: float, kt_aa: torch.Tensor, samples: int, gen: torch.Generator, held_targets=None):
    """Per held token (a, b_coherent, b_perp) of norm.weight and diagnostics; E over M by ``samples`` Gaussian draws."""
    classes, q, vc, q1, u, nhc = con
    d = len(classes)
    sig = torch.empty(d + 1, d + 1, dtype=q.dtype)                       # Cov(M), M = (m_C, M_R)
    sig[:d, :d] = q1 / k ** 2 - (vc[:, None] + vc[None]) / k + q
    sig[:d, d] = sig[d, :d] = q1 / k - vc
    sig[d, d] = q1
    lam_min = float(torch.linalg.eigvalsh(sig)[0])
    root = torch.linalg.cholesky(sig + max(0.0, -lam_min) * 2 * torch.eye(d + 1, dtype=q.dtype))
    halves = []
    for half in range(2):                                                 # two independent halves: their MC spread
        e1, q3, q3r, mm, done = 0.0, torch.zeros(d, d, dtype=q.dtype), torch.zeros(d, dtype=q.dtype), [], 0
        while done < samples // 2:
            bsz = min(256, samples // 2 - done)
            z = torch.randn(bsz, d + 1, generator=gen, dtype=q.dtype) @ root.T
            m, mr = z[:, :d], z[:, d]
            norm = (m.pow(2).sum(1) + (k - d) * mr.pow(2) / k ** 2).sqrt()
            mt = m - mr[:, None] / k
            e1 += float((1 / norm).sum())
            q3 += (mt / norm[:, None] ** 3).T @ m
            q3r += (mt * (mr / norm ** 3)[:, None]).sum(0) * (k - d) / k ** 2
            mm.append(norm)
            done += bsz
        halves.append((e1 / done, q3 / done, q3r / done, torch.cat(mm)))
    cov_m = u[:, None] / k - nhc                                          # Cov(zeta_a, m_c) = Kt_aS l_c
    cov_r = u                                                             # Cov(zeta_a, M_R)

    def fdot(e1, q3, q3r):
        jac = e1 * torch.eye(d, dtype=q.dtype) - q3                       # E d F_c / d m_j
        return -eta * SQ * (cov_m @ jac.T + cov_r[:, None] * (-e1 / k - q3r)[None])
    x = fdot(*[(h1 + h2) / 2 for h1, h2 in zip(*[h[:3] for h in halves])])
    a_halves = [gain(fdot(*h[:3]), classes, pi, k, held_targets) for h in halves]
    norms = torch.cat([h[3] for h in halves])
    a = gain(x, classes, pi, k, held_targets)
    b_coh = ((x * x).sum(1) - x.sum(1) ** 2 / k) / k
    t = eps * n_step / (sigma_w * norms)                                  # eps / s per draw
    r_hi = max(r_eps(float(t.max())), 0.0)
    drop = psi2_drop(float(t.median()))
    b_perp = (k - 1) / k * vn * (1 - drop + lam ** 2) * kt_aa      # `_perp` corrected: the whole self-term, D-free
    return a, b_coh, b_perp, {"lam_min_cov": lam_min, "eps_r_max": r_hi, "psi2_drop": drop,
                               "norm_m_cv": float(norms.std() / norms.mean()),
                               "a_half_diff": float((a_halves[0] - a_halves[1]).mean()),
                               "a_integrated": None if held_targets is None else gain(x, classes, pi, k)}
