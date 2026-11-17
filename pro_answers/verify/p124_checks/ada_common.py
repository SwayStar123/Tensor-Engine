import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from ns import p, q, ns_matrix, A as QA, B as QB, C as QC

L = 3.4445 ** 5
ALPHA = np.sqrt(2 / np.pi)
BETA2 = 1 - 2 / np.pi
BETA = np.sqrt(BETA2)
FAILS = 0


def check(name, ok, info=""):
    global FAILS
    if not ok:
        FAILS += 1
    print(("PASS " if ok else "FAIL ") + name + "  " + info, flush=True)


def finish():
    print("FAILS: %d" % FAILS)


def mp_nodes(d, N=300):
    """Quadrature (nodes x, weights w) of MP_d, spectrum of UU^T/K with m/K=d, incl. atom at 0 if d>1."""
    a, b = (1 - np.sqrt(d)) ** 2, (1 + np.sqrt(d)) ** 2
    th, gw = np.polynomial.legendre.leggauss(N)
    th = (th + 1) * np.pi / 2
    gw = gw * np.pi / 2
    x = (a + b) / 2 + (b - a) / 2 * np.cos(th)
    # density = sqrt((b-x)(x-a))/(2 pi d x); dx = (b-a)/2 sin th dth ; sqrt = (b-a)/2 sin th
    w = gw * ((b - a) / 2) ** 2 * np.sin(th) ** 2 / (2 * np.pi * d * x)
    if d == 1:
        w = gw * np.sin(th / 2) ** 2 * 4 / (2 * np.pi) * 1.0  # handled below generically
        w = gw * ((b - a) / 2) ** 2 * np.sin(th) ** 2 / (2 * np.pi * d * np.maximum(x, 1e-300))
    if d > 1:
        x = np.concatenate([[0.0], x])
        w = np.concatenate([[1 - 1 / d], w])
    return x, w


def Pfun(lam, m):
    """p(t)/t with t=sqrt(lam/m); entire in lam."""
    t = np.sqrt(lam / m + 0j)
    return p(t) / t


def free(m, n, K, Nth=6000, delta=None, nq=300, weight=None, argscale=None, bfac=0.03):
    """Returns (S_free, G_free) of (47),(48) via contour integration of the Silverstein fixed point."""
    c, d = m / n, m / K
    x, wq = mp_nodes(d, nq)
    t = BETA2 + ALPHA ** 2 * x
    w = (t - BETA2) / (ALPHA ** 2 * t) if weight is None else weight(t)
    tmax = t.max()
    lam_hi = (1 + np.sqrt(c)) ** 2 * tmax * 1.02 + 0.5
    dl = 0.05 if delta is None else delta
    a = (lam_hi + dl) / 2
    x0 = lam_hi - a
    b = a * bfac
    th = (np.arange(Nth) + 0.5) * np.pi / Nth
    z = x0 + a * np.cos(th) + 1j * b * np.sin(th)
    dz = -a * np.sin(th) + 1j * b * np.cos(th)
    s = np.empty(Nth, complex)
    prev = -1 / z[0]
    for k in range(Nth):
        sk = prev
        for it in range(100):
            den = 1 + t * sk
            Fv = -1 / sk + c * np.sum(wq * t / den) - z[k]
            Fd = 1 / sk ** 2 - c * np.sum(wq * t ** 2 / den ** 2)
            step = Fv / Fd
            sk = sk - step
            if abs(step) < 1e-14 * abs(sk):
                break
        s[k] = sk
        prev = sk
    mm = np.array([np.sum(wq * (-1) / (zk * (1 + t * sk))) for zk, sk in zip(z, s)])
    mn = np.array([np.sum(wq * (-w) / (zk * (1 + t * sk))) for zk, sk in zip(z, s)])

    def integ(g, mfun):
        f = g * mfun * dz
        return -(np.pi / Nth) / np.pi * np.sum(f.imag)

    sc = m if argscale is None else argscale
    P = Pfun(z, sc)
    out = {}
    out["mass"] = integ(np.ones_like(z), mm)
    out["mean"] = integ(z, mm)
    out["massw"] = integ(np.ones_like(z), mn)
    out["S"] = m * integ(z / sc * P ** 2, mm)
    out["G"] = ALPHA * np.sqrt(n * K) * m * integ(z / np.sqrt(sc) * P, mn)
    return out


def free_real(m, n, K, Nu=40000, nq=120, weight=None, argscale=None, eta_end=1e-10, chunk=4000):
    """Same as free() but by real-axis Stieltjes inversion with an eta-homotopy (no complex p)."""
    c, d = m / n, m / K
    x, wq = mp_nodes(d, nq)
    t = BETA2 + ALPHA ** 2 * x
    w = (t - BETA2) / (ALPHA ** 2 * t) if weight is None else weight(t)
    lam_hi = (1 + np.sqrt(c)) ** 2 * t.max() * 1.02 + 0.5
    umax = np.sqrt(lam_hi)
    du = umax / Nu
    u = (np.arange(Nu) + 0.5) * du
    xs = u ** 2
    sc = m if argscale is None else argscale
    ms = np.empty(Nu)
    mn = np.empty(Nu)
    mass = 0.0
    etas = 10 ** np.linspace(0, np.log10(eta_end), 45)
    for lo in range(0, Nu, chunk):
        xc = xs[lo:lo + chunk]
        s = None
        for ie, eta in enumerate(etas):
            z = xc + 1j * eta
            if s is None:
                s = -1 / z
                for _ in range(300):
                    s = 1 / (-z + c * (wq * t / (1 + t * s[:, None])).sum(1))
            for _ in range(8):
                den = 1 + t * s[:, None]
                Fv = -1 / s + c * (wq * t / den).sum(1) - z
                Fd = 1 / s ** 2 - c * (wq * t ** 2 / den ** 2).sum(1)
                s = s - Fv / Fd
            s = np.where(s.imag < 0, np.conj(s), s)
        den = 1 + t * s[:, None]
        ms[lo:lo + chunk] = ((wq * (-1) / den).sum(1) / z).imag / np.pi
        mn[lo:lo + chunk] = ((wq * (-w) / den).sum(1) / z).imag / np.pi
    pt = p(np.sqrt(xs / sc))
    meas = 2 * u * du
    out = {"mass_cont": np.sum(ms * meas), "mean": np.sum(xs * ms * meas), "massw": np.sum(mn * meas)}
    out["S"] = m * np.sum(pt ** 2 * ms * meas)
    out["G"] = ALPHA * np.sqrt(n * K) * m * np.sum(np.sqrt(xs) * pt * mn * meas)
    return out
