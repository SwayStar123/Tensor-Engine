"""Measure the lr-Hessian row-sum weights w_g and the optimum shift under a planted per-group mis-scaling."""
import numpy as np
from toys import run


def argmin_parab(s, L):
    """Vertex of the parabola through the 5 grid points around the grid minimum (3 at an edge -> nan)."""
    i = int(np.argmin(L))
    if i < 2 or i > len(s) - 3:
        return np.nan
    c = np.polyfit(s[i - 2:i + 3], L[i - 2:i + 3], 2)
    return -c[1] / (2 * c[0])


def jack(fn, data):
    """data: (seeds, ...). Returns fn(mean), jackknife SE."""
    n = data.shape[0]
    full = np.asarray(fn(data.mean(0)), float)
    loo = np.array([fn(np.delete(data, i, 0).mean(0)) for i in range(n)], float)
    return full, np.sqrt((n - 1) / n * ((loo - loo.mean(0)) ** 2).sum(0))


def curves(toy, mult, sgrid, offs, seeds):
    """Loss table L[seed, 1 + G*len(offs), len(sgrid)]: row 0 = rule, then group g offset d on top of the shared s."""
    G = toy.G
    rows = [np.zeros(G)]
    for g in range(G):
        for d in offs:
            e = np.zeros(G)
            e[g] = d
            rows.append(e)
    rows = np.array(rows)
    cfg = (sgrid[None, :, None] + rows[:, None, :] + np.asarray(mult)[None, None, :]).reshape(-1, G)
    out = np.array([run(toy, cfg, sd).reshape(len(rows), len(sgrid)) for sd in seeds])
    return out


def weights_fd(Lm, sgrid, offs, G, a_steps=2, b=0.5, s0=None):
    """FD weights at the grid point nearest the rule optimum. Lm: mean table. Returns w (G,), H11, Hgg (G,), s*."""
    offs = list(offs)
    sstar = argmin_parab(sgrid, Lm[0])
    i0 = int(np.argmin(np.abs(sgrid - (sstar if s0 is None else s0))))
    a = sgrid[i0 + a_steps] - sgrid[i0]
    k = a_steps + int(round(b / (sgrid[1] - sgrid[0])))    # same stencil as the mixed difference with every group offset
    H11 = (Lm[0, i0 + k] - Lm[0, i0 + a_steps - (k - a_steps)] - Lm[0, i0 - a_steps + (k - a_steps)] + Lm[0, i0 - k]) / (4 * a * b)
    w, Hgg = [], []
    for g in range(G):
        rp = 1 + g * len(offs) + offs.index(b)
        rm = 1 + g * len(offs) + offs.index(-b)
        mixed = (Lm[rp, i0 + a_steps] - Lm[rm, i0 + a_steps] - Lm[rp, i0 - a_steps] + Lm[rm, i0 - a_steps]) / (4 * a * b)
        w.append(mixed / H11)
        Hgg.append((Lm[rp, i0] - 2 * Lm[0, i0] + Lm[rm, i0]) / b ** 2)
    return np.array(w), H11, np.array(Hgg), sstar


def shifts(Lm, sgrid, offs, G):
    """Optimum shift s*(g, d) - s*(rule) for every group/offset."""
    s0 = argmin_parab(sgrid, Lm[0])
    return np.array([[argmin_parab(sgrid, Lm[1 + g * len(offs) + j]) - s0 for j in range(len(offs))] for g in range(G)])
