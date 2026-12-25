"""F200-T33 check (numpy only): does a cross-entropy readout's p-dependent cotangent move a sharp softmax's change
factor F = N rms(dp) / rms(ds), or does the propagated logit change W dx?

A numpy replica of `tests/joint_router.py` at `SETTINGS` (vocab 64, source 32 r, members 32, 32 positions): one-hot
tokens -> embed E -> RMS norm (gain) -> W -> softmax p -> readout R -> objective. One sign step (Adam's first step at
eps = 0) of chosen parameter sets. Scales are arguments (defaults in `SCALES`), not fits.

Objectives: `ce` (cotangent g = R^T (q - e_y), q = softmax(R p): depends on p) and `linear` (g = R^T (1/V - e_y): the
same cotangent frozen at q uniform, an objective linear in R p).

    python fleet/T33/check_softmax_ce_cotangent.py
"""
from __future__ import annotations

import math

import numpy as np

V, N, N0, POSITIONS = 64, 32, 32, 32
RATIOS = (1, 2, 4)
SEEDS = 200
# logit RMS at the base, readout std, lr of embed / gain / W relative scale (only ratios between lrs matter to F)
SCALES = {"logit_rms": 1.0, "readout_std": 1.0 / math.sqrt(N), "lr_embed": 1.0, "lr_gain": 1.0, "lr_w": 1.0}
STEP = 1e-3     # a small common step: F is read in the linear regime


def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def jac(p, v):
    return p * (v - (p * v).sum(-1, keepdims=True))


def forward(E, gain, W, tok):
    h = E[tok]
    rms = np.sqrt((h ** 2).mean(-1, keepdims=True))
    x = gain * h / rms
    return h, rms, x, x @ W.T


def one(seed: int, r: int, objective: str, stepped: tuple, scales: dict, n0: int = N0):
    """(|ds|^2, |dp|^2, |g|-share of the p-dependent cotangent) for one draw at width ratio r."""
    rng = np.random.default_rng(seed)
    n = n0 * r
    tok, y = rng.integers(0, V, POSITIONS), rng.integers(0, V, POSITIONS)
    E = rng.standard_normal((V, n))
    gain = np.ones(n)
    W = rng.standard_normal((N, n)) * scales["logit_rms"] / math.sqrt(n0) / r     # logit RMS r^-1/2, anchored at the base
    R = rng.standard_normal((V, N)) * scales["readout_std"]
    h, rms, x, s = forward(E, gain, W, tok)
    p = softmax(s)
    target = np.eye(V)[y]
    g_lin = (1.0 / V - target) @ R
    g = (softmax(p @ R.T) - target) @ R if objective == "ce" else g_lin
    a = jac(p, g)                                   # dL/ds per position
    gx = a @ W
    gW = a.T @ x
    ggain = (gx * h / rms).sum(0)
    gh = gain * (gx - x / gain * (gx * x / gain).mean(-1, keepdims=True)) / rms   # RMS norm's backward
    gE = np.zeros_like(E)
    np.add.at(gE, tok, gh)
    E2, gain2, W2 = E.copy(), gain.copy(), W.copy()
    if "embed" in stepped:
        E2 -= STEP * scales["lr_embed"] * np.sign(gE)
    if "gain" in stepped:
        gain2 -= STEP * scales["lr_gain"] * r ** -1.0 * np.sign(ggain)
    if "w" in stepped:
        W2 -= STEP * scales["lr_w"] * r ** -1.0 * np.sign(gW)
    s2 = forward(E2, gain2, W2, tok)[3]
    ds, dp = s2 - s, softmax(s2) - p
    return (ds ** 2).sum(), (dp ** 2).sum(), ((g - g_lin) ** 2).sum() / (g ** 2).sum()


def slopes(objective: str, stepped: tuple, scales: dict = SCALES, seeds: int = SEEDS, n0: int = N0) -> dict:
    """Mean and SE over seeds of the per-seed least-squares slopes over RATIOS of rms(ds), rms(dp) and F."""
    x = np.log(RATIOS)
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    out = np.zeros((seeds, 3))
    share = []
    for wi, r in zip(w, RATIOS):
        draws = np.array([one(k, r, objective, stepped, scales, n0) for k in range(seeds)])
        logs = 0.5 * np.log(draws[:, :2])
        out += wi * np.column_stack([logs[:, 0], logs[:, 1], logs[:, 1] - logs[:, 0]])
        share.append(math.sqrt(draws[:, 2].mean()))
    mean, se = out.mean(0), out.std(0, ddof=1) / math.sqrt(seeds)
    return {"ds": (mean[0], se[0]), "dp": (mean[1], se[1]), "F": (mean[2], se[2]), "share": share}


def closed_form(sigma: float, draws: int = 4000) -> tuple:
    """(F_iid, F_prop, F_coh) at logit RMS sigma: N rms(J v) / rms(v) for v i.i.d., for v = J g (g i.i.d.) and for
    v = J g with each member's column normalised over POSITIONS rows (a sign step's coherent part), by Monte Carlo over
    Gaussian logits. F_iid^2 = N tr J^2, F_prop^2 = N^2 tr J^4 / tr J^2 (trace means over rows)."""
    rng = np.random.default_rng(0)
    p = softmax(rng.standard_normal((draws, N)) * sigma)
    g = rng.standard_normal((draws, N))
    v = jac(p, g)
    f_iid = N * math.sqrt((v ** 2).sum() / (g ** 2).sum())
    f_prop = N * math.sqrt((jac(p, v) ** 2).sum() / (v ** 2).sum())
    c = v.reshape(-1, POSITIONS, N)
    c = (c / np.sqrt((c ** 2).sum(1, keepdims=True))).reshape(-1, N)
    return f_iid, f_prop, N * math.sqrt((jac(p, c) ** 2).sum() / (c ** 2).sum())


def main() -> None:
    print("change factor by the logit change's law, over the width (logit RMS r^-1/2)")
    logs = []
    for r in RATIOS:
        fs = closed_form(SCALES["logit_rms"] / math.sqrt(r))
        logs.append([math.log(f) for f in fs])
        print(f"  r={r}: F_iid {fs[0]:.3f}  F_prop {fs[1]:.3f}  F_coh {fs[2]:.3f}")
    x = np.log(RATIOS)
    for name, col in (("F_iid", 0), ("F_prop", 1), ("F_coh", 2)):
        print(f"  slope {name}: {np.polyfit(x, [l[col] for l in logs], 1)[0]:+.3f}")
    for stepped in (("w",), ("embed", "gain"), ("embed", "gain", "w")):
        for objective in ("ce", "linear"):
            s = slopes(objective, stepped)
            print(f"{'+'.join(stepped):14s} {objective:6s} " + "  ".join(
                f"{k} {s[k][0]:+.3f} +- {s[k][1]:.3f}" for k in ("ds", "dp", "F"))
                + f"  |g - g_lin| / |g| = {s['share'][0]:.3f}")
    s = slopes("ce", ("w",), seeds=48, n0=512)
    print("w, base width 512: " + "  ".join(f"{k} {s[k][0]:+.3f} +- {s[k][1]:.3f}" for k in ("ds", "dp", "F")))


if __name__ == "__main__":
    main()
