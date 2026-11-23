"""Referee: T_eff = (sum w)^2 / sum w^2 for the demo schedule, EMA of weights, decoupled decay (own code)."""
import numpy as np
T = 512


def lr(conv):
    t = np.arange(1, T + 1)
    w = 10
    if conv == "a":   # linear warmup t/w, cosine over (t-w)/(T-w) to 0.1
        return np.where(t <= w, t / w, 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (t - w) / (T - w))))
    if conv == "b":   # torch-style: step index from 0, warmup (s+1)/w, cosine progress (s-w)/(T-w)
        s = t - 1
        return np.where(s < w, (s + 1) / w, 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (s - w) / (T - w))))
    if conv == "c":   # warmup 2% = 10.24 steps, continuous
        w = 0.02 * T
        return np.where(t <= w, t / w, 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (t - w) / (T - w))))


def teff(w):
    return w.sum() ** 2 / np.sum(w * w)


def ema_weights(T, half, debias=False):
    b = 0.5 ** (1 / half)
    # theta_bar_T = b^T theta_0 + sum_s (1-b) b^(T-s) theta_s ; theta_s = theta_0 + sum_{t<=s} delta_t
    s = np.arange(1, T + 1)
    e = (1 - b) * b ** (T - s)
    if debias:
        e = e / e.sum()
    return np.cumsum(e[::-1])[::-1]  # W_t = sum_{s>=t} e_s


for conv in "abc":
    w = lr(conv)
    W = ema_weights(T, 32)
    print(f"conv {conv}: T_eff schedule {teff(w):.2f}; with EMA(32) {teff(w*W):.2f}; EMA debiased {teff(w*ema_weights(T,32,True)):.2f};"
          f" const lr + EMA {teff(np.ones(T)*W):.2f}; drift factor S1(EMA)/S1 const {np.sum(W)/T:.4f}, "
          f"noise var S2 ratio {np.sum(W*W)/T:.4f}")
    for lw in [1e-4, 1e-3]:
        lam = lw / 1.0  # peak lr * wd ; per-step decay factor 1 - lr_t*wd with lr_t relative to peak
        dec = np.array([np.prod(1 - lam * w[t + 1:]) for t in range(T)])
        print(f"   decay peak lr*wd={lw}: T_eff {teff(w*dec):.2f}; W0 retention {np.prod(1-lam*w):.4f}; with EMA {teff(w*dec*W):.2f}")
    print(f"   warmup share of noise weight sum_{{t<=10}} w^2/sum w^2 = {np.sum(w[:10]**2)/np.sum(w**2):.4f}")
