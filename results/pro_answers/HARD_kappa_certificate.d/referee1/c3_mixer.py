"""Referee1 C3: forward_hybrid's cross-sequence mixer kernel (its e4: Sigma = I, two sequences of 16, mean over the
16x16 cross block of (1/64) sum_c Phi_s Phi_t', and the diagonal) under three init laws:
  fh      : forward_hybrid's (preacts N(0, Sigma), decay logit a~ - 4 (GDN) / constant -4 (KDA));
  master  : master's limit (preacts N(0, Sigma); decay_bias ~ N(0, 1): per head (GDN, added to a~) / per key channel
            (KDA, a~ term vanishes at r^0, map F6), drawn per head particle);
  certify : PR #430 lineage (base stds: preacts N(0, Sigma / 3); decay_bias the constant -4).
Taps N(0, 1/4) in all three. Independent numpy code (not forward_hybrid's mixer.py)."""
import sys
import numpy as np

C, KT = 64, 4
CAP = 1.0 - 2.0 ** -24


def silu(x):
    return x / (1.0 + np.exp(-x))


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def run(law, mixer, H, P, rng, eps=1e-6):
    T = 2 * P
    s = 1 / np.sqrt(3) if law == "certify" else 1.0
    pre = lambda *shape: s * rng.standard_normal(shape + (T,))          # rows N(0, s^2 I): Sigma = I
    out = {}
    def conv(x, w):
        y = np.zeros_like(x)
        for lo in (0, P):
            for j in range(KT):
                y[:, :, lo + j:lo + P] += w[:, :, j:j + 1] * x[:, :, lo:lo + P - j]
        return y
    q, k, v = (silu(conv(pre(H, C), rng.standard_normal((H, C, KT)) / 2)) for _ in range(3))
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    k /= np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1e-12)
    beta = sig(pre(H))
    if mixer == "gdn":
        logit = pre(H) + (rng.standard_normal((H, 1)) if law == "master" else -4.0)
        alpha = np.minimum(np.exp(-5 * sig(logit)), CAP)[:, None, :] * np.ones((1, C, 1))   # (H, C, T) per key ch.
    else:
        b = rng.standard_normal((H, C, 1)) if law == "master" else -4.0 * np.ones((H, C, 1))
        alpha = np.minimum(np.exp(-5 * sig(b)), CAP) * np.ones((1, 1, T))
    gate = sig(pre(H, C))
    o = np.empty((H, C, T))
    for lo in (0, P):
        S = np.zeros((H, C, C))                     # S[h, key, value]
        for t in range(lo, lo + P):
            S *= alpha[:, :, t, None]
            kt = k[:, :, t]
            proj = np.einsum("hk,hkv->hv", kt, S)
            S += (beta[:, t, None] * kt)[:, :, None] * (v[:, :, t] - proj)[:, None, :]
            o[:, :, t] = np.einsum("hk,hkv->hv", q[:, :, t], S)
    phi = gate * o / np.sqrt((o * o).mean(1) + eps)[:, None, :]
    a, bb = phi[:, :, :P], phi[:, :, P:]
    kern = np.einsum("hcs,hct->hst", a, bb) / C
    ctrl = np.einsum("hcs,hct->hst", a, np.roll(bb, 1, 0)) / C
    diag = (phi * phi).mean(1)
    return kern.mean((1, 2)), ctrl.mean((1, 2)), diag.mean(1), alpha[:, 0, :].mean(1), phi.mean((1, 2))


total, P = int(sys.argv[1]), 16
for mixer in ("gdn", "kda"):
    for law in ("fh", "master", "certify"):
        rng = np.random.default_rng(7)
        parts = [run(law, mixer, 500, P, rng) for _ in range(total // 500)]
        cross, ctrl, diag, alpha, mean = (np.concatenate(z) for z in zip(*parts))
        n = len(cross)
        print(f"{mixer:3s} {law:8s} heads {n}: cross {cross.mean():+.4e} +- {cross.std()/n**.5:.1e}  "
              f"ctrl(other head) {ctrl.mean():+.4e} +- {ctrl.std()/n**.5:.1e}  diag {diag.mean():.4f} +- {diag.std()/n**.5:.1e}  "
              f"cross/diag {cross.mean()/diag.mean():.4f}  mean decay {alpha.mean():.4f}  mean Phi {mean.mean():+.4f}", flush=True)
