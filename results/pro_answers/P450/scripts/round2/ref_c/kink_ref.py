# Referee: Example K at alpha = 0 (relu after RMSNorm) for beta < 0, where dead rows (Y < -beta) have both signs of Y,
# so the dead-row shift is t c sigma sign(Y) (sigma = one global sign), not a uniform t c sd.
# Exact limit (own code) for given sigma, author's two-point formula, referee's formula, and a row-form run.
import sys
from math import sqrt, pi, exp, erf
import numpy as np
from scipy import integrate
phi = lambda x: exp(-x * x / 2) / sqrt(2 * pi)
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
C = sqrt(2 / pi)

def exact(t, beta, b, sigma, c=C):
    w = t * c
    alive = lambda Y: Y + beta > 0
    d = lambda Y, sR: sR if alive(Y) else sigma * np.sign(Y)
    rr = [1.0]
    def E(F):  # F(Y, sR) already includes the R-conditional expectations; sum over sign R (prob 1/2 each)
        pts = sorted({-beta, 0.0} | {-beta * r_ - w * s_ for r_ in rr for s_ in (1, -1)})
        e = [-12.0] + pts + [12.0]
        return sum(integrate.quad(lambda Y: F(Y, sR) * phi(Y), lo, hi, limit=200, epsabs=1e-13)[0]
                   for sR in (1, -1) for lo, hi in zip(e[:-1], e[1:]) if hi > lo)
    rms = sqrt(E(lambda Y, sR: 0.5 * (Y + w * d(Y, sR)) ** 2))
    rr.append(rms)   # kink of y1 + beta sits at Y = -beta rms - w dir
    y1 = lambda Y, sR: (Y + w * d(Y, sR)) / rms
    ER = lambda Y, sR: sR * phi(0) + (t * b / 2 if alive(Y) else 0.0)          # E[R1; sign R = sR]
    ER2 = lambda Y, sR: 0.5 + ((2 * t * b * sR * phi(0) + (t * b) ** 2 / 2) if alive(Y) else 0.0)
    lam = lambda z: 1.0 if z > 0 else 0.0
    num = E(lambda Y, sR: y1(Y, sR) * lam(y1(Y, sR) + beta) * ER(Y, sR))
    den = sqrt(E(lambda Y, sR: lam(y1(Y, sR) + beta) * ER2(Y, sR)))
    chi1 = E(lambda Y, sR: max(y1(Y, sR) + beta, 0) * ER(Y, sR)) - 1
    return np.sign(chi1) * num / den

def author(beta, b, sd, c=C):
    return -(b * phi(beta) + c * (C * Phi(beta) - beta * phi(beta) * (1 + sd * beta * phi(beta)) / sqrt(2 * pi))) / sqrt(Phi(beta))

def referee(beta, b, sigma, c=C):
    e = C - phi(beta) if beta < 0 else phi(beta)       # E[|Y|; Y < -beta]
    return -(b * phi(beta) + c * (C * Phi(beta) - beta * phi(beta) * (1 - sigma * e * beta) / sqrt(2 * pi))) / sqrt(Phi(beta))

def rowsim(n, t, beta, b, seed, c=C):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    cn = np.mean(np.abs(x))
    h = rng.standard_normal(n) * sqrt(np.mean(x * x))
    R = rng.standard_normal(n)
    def fwd(h, R):
        y = h / sqrt(np.mean(h * h))
        chi = R @ np.maximum(y + beta, 0) / n - 1
        return y, chi * R * (y + beta > 0), chi
    y, dy, chi = fwd(h, R)
    dh = dy - y * (y @ dy) / n
    sigma = -np.sign(y @ dy) * np.sign(chi) * 0 + np.sign(-(y @ dy))   # dead rows: dh = -y S, h1 = h + t c sign(y) sign(S)... see below
    h1 = h - t * cn * np.sign(dh)
    R1 = R - t * b * np.sign(chi * np.maximum(y + beta, 0))
    dead = (y + beta <= 0)
    sig = np.sign(np.mean(((h1 - h) / (t * cn) * np.sign(y))[dead]))  # realised global sign of the dead shift
    y1, dy1, _ = fwd(h1, R1)
    rho = (y1 @ dy1) / (n * sqrt(np.mean(y1 * y1)) * sqrt(np.mean(dy1 * dy1)))
    # finite-n init term <y0,dy0>/n, whose sign is tied to sigma: subtract it to remove the branch-correlated O(n^-1/2) bias
    init = (y @ dy) / (n * sqrt(np.mean(dy1 * dy1)))
    return rho, rho - init, sig

if __name__ == "__main__":
    for beta, b in ((-1.0, 0.0), (-1.0, 1.0), (0.5, 1.0)):
        print(f"beta={beta} b={b}")
        for sigma in (1, -1):
            sd_author = -sigma if beta > 0 else sigma        # author's sd = shift of dead rows at the surface
            ex = [exact(t, beta, b, sigma) / t for t in (0.2, 0.01, 0.002)]
            print(f"  sigma={sigma:+d}: exact rho2/t at t=0.2/0.01/0.002 = " + " / ".join(f"{v:.5f}" for v in ex)
                  + f";  referee slope {referee(beta, b, sigma):.5f};  author formula (sd={sd_author:+d}) {author(beta, b, sd_author):.5f}", flush=True)
        if len(sys.argv) > 1:
            runs = [rowsim(1000000, 0.2, beta, b, s) for s in range(int(sys.argv[1]))]
            for sigma in (1, -1):
                v = np.array([r[0] for r in runs if r[2] == sigma]) / 0.2
                v2 = np.array([r[1] for r in runs if r[2] == sigma]) / 0.2
                if len(v):
                    print(f"  n=1e6 t=0.2 sigma={sigma:+d}: rho2/t = {v.mean():.5f} +- {v.std()/sqrt(len(v)):.5f}; "
                          f"minus init term {v2.mean():.5f} +- {v2.std()/sqrt(len(v2)):.5f} ({len(v)} seeds)", flush=True)
