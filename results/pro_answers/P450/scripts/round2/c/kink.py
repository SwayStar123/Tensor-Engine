# Example K: y = RMSNorm(W x) (W sign-trained, x frozen), u = leaky_a(y + beta), f = R.u / n (R sign-trained, lr t b),
# statistic rho_2 = <y, dy> / (n rms y rms dy) at theta_1.  Exact limit (1-D quadratures) vs the level-1 prediction
# with the flip-surface term (Theorem K1) and without it (kink-free formula); plus a finite-n row-form run.
# alpha = 0: dead coordinates (y + beta < 0) get dh = -y <y,dy>/(n rms) with a CLT-scale scalar, so h moves by
# t c sigma sign(y) with one global sign sigma = sign <y0, dy0> (in law, +-1 w.p. 1/2).  Both take sigma per branch.
import sys
import numpy as np
from math import sqrt, pi, exp, erf
from scipy import integrate

phi = lambda x: exp(-x * x / 2) / sqrt(2 * pi)
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))


def e_dead(beta):
    """E[|Y|; Y < -beta], Y ~ N(0, 1)."""
    return phi(beta) if beta >= 0 else sqrt(2 / pi) - phi(beta)


def exact(t, beta, al, b, c, s=1.0, sig=0.0):
    lam = lambda z: 1.0 if z > 0 else al
    leaky = lambda z: z if z > 0 else al * z
    w = t * c / s
    # E[h1^2]/s^2: alive rows shift by w sign R (uncorrelated with Y), dead rows (alpha = 0) by w sig sign(Y)
    r = sqrt(1 + w * w) if al > 0 else sqrt(1 + w * w + 2 * w * sig * e_dead(beta))

    def E(fun):
        tot = 0.0
        for sg in (1.0, -1.0):
            sh = lambda Y: sg if (al > 0 or Y + beta > 0) else sig * np.sign(Y)   # shift direction of the row
            pts = sorted({-beta, 0.0, -beta * r - w, -beta * r + w})
            edges = [-10.0] + pts + [10.0]
            for lo, hi in zip(edges[:-1], edges[1:]):
                tot += integrate.quad(lambda Y: fun(Y, sg, (Y + w * sh(Y)) / r) * phi(Y), lo, hi,
                                      epsabs=1e-13, limit=200)[0]
        return tot
    sY = lambda Y: 1.0 if Y + beta > 0 else (-1.0 if al > 0 else 0.0)
    ER = lambda Y, sg: sg / sqrt(2 * pi) + t * b * sY(Y) / 2            # E[R1 ; sign R0 = sg]
    ER2 = lambda Y, sg: 0.5 + 2 * t * b * sY(Y) * sg / sqrt(2 * pi) + (t * b * sY(Y)) ** 2 / 2
    num = E(lambda Y, sg, y1: y1 * lam(y1 + beta) * ER(Y, sg))
    den = sqrt(E(lambda Y, sg, y1: lam(y1 + beta) ** 2 * ER2(Y, sg)))
    chi1 = E(lambda Y, sg, y1: leaky(y1 + beta) * ER(Y, sg)) - 1
    return np.sign(chi1) * num / den, chi1


def level1(beta, al, b, c, s=1.0, sig=0.0):
    """Thm K1 slope and the kink-free slope (chi0 -> -1); for alpha = 0 on the branch sig."""
    norm = sqrt(Phi(beta) + al * al * Phi(-beta))
    reg = b * (1 + al) * phi(beta) + (c / s) * sqrt(2 / pi) * (Phi(beta) + al * Phi(-beta))
    if al > 0:   # two-sided flip, H = (c/s) sign R on both sides
        flip = -(c / s) * sqrt(2 / pi) * (1 - al) * beta * phi(beta)
    else:        # alive side only, H_+ = (c/s)(sign R + a); the dead side's H is independent of R
        a = sig * beta * e_dead(beta)
        flip = -(c / s) * beta * phi(beta) * (max(1 - a, 0) - max(-1 - a, 0)) / sqrt(2 * pi)
    return -(reg + flip) / norm, -reg / norm


def rowsim(n, t, beta, al, b, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    cn = np.mean(np.abs(x))
    h = rng.standard_normal(n) * sqrt(np.mean(x * x))
    R = rng.standard_normal(n)
    lam = lambda z: np.where(z > 0, 1.0, al)
    leaky = lambda z: np.where(z > 0, z, al * z)

    def fwd(h, R):
        rms = sqrt(np.mean(h * h))
        y = h / rms
        f = R @ leaky(y + beta) / n
        chi = f - 1
        dy = chi * R * lam(y + beta) / n
        return y, dy, rms, chi
    y, dy, rms, chi = fwd(h, R)
    dh = (dy - y * (y @ dy) / n) / rms
    h1 = h - t * cn * np.sign(dh)
    R1 = R - t * b * np.sign(chi * leaky(y + beta))
    sig = float(np.sign(y @ dy)) if al == 0 else 0.0     # dead rows: h1 - h = t cn sign(y) sign(<y, dy>)
    init = (y @ dy) / (n * chi)       # <y0, R0 lam(y0 + beta)>/n^2: CLT-scale, correlated with sig
    y, dy, _, chi1 = fwd(h1, R1)
    return ((y @ dy) / n - chi1 * init) / (sqrt(np.mean(y * y)) * sqrt(np.mean(dy * dy))), sig


if __name__ == "__main__":
    c = sqrt(2 / pi)
    cases = ((-1.0, 0.1, 0.0), (-1.0, 0.1, 1.0), (1.0, 0.1, 1.0),
             (2.0, 0.0, 0.0), (0.5, 0.0, 1.0), (-1.0, 0.0, 0.0), (-1.0, 0.0, 1.0), (-2.0, 0.0, 0.0))
    nseeds = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    for beta, al, b in cases:
        branches = (1.0, -1.0) if al == 0 else (0.0,)
        runs = [rowsim(1000000, 0.2, beta, al, b, sd) for sd in range(nseeds)]
        for sig in branches:
            pred, kf = level1(beta, al, b, c, sig=sig)
            ex = [exact(t, beta, al, b, c, sig=sig)[0] / t for t in (0.2, 0.01, 0.002)]
            v = np.array([r for r, s_ in runs if s_ == sig]) / 0.2
            fin = f"{v.mean():.5f} +- {v.std() / sqrt(len(v)):.5f} ({len(v)} seeds)" if len(v) > 1 else "-"
            print(f"beta={beta} alpha={al} b={b} sigma={sig:+.0f}: K1 {pred:.5f}, kink-free {kf:.5f}; "
                  f"exact rho2/t at t=0.2/0.01/0.002 = {ex[0]:.5f} / {ex[1]:.5f} / {ex[2]:.5f}; n=1e6 t=0.2: {fin}",
                  flush=True)
