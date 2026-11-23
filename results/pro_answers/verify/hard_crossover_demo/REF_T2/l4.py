"""Referee: L4 closed law, its limits, table rows, horizon, secants (own code)."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scalar import taps

C, C2 = 0.985347, 0.979326
p, b = taps(None)


def F(r):
    """Stationary E[u | r] (own Laplace derivation: z_k ~ N(r,1))."""
    def f(x):
        t = np.exp(x)
        q = 1 + 2 * t * b
        return np.exp(0.5 * x - 0.5 * np.sum(np.log(q)) - t * r * r * np.sum(b / q)) * np.sum(p / q)
    return r / np.sqrt(np.pi) * quad(f, -60, 60, limit=400)[0]


rg = np.concatenate([np.linspace(0, 3, 61)[1:], np.linspace(3.25, 40, 148)])
Fg = np.array([F(r) for r in rg])
rr = np.concatenate([-rg[::-1], [0], rg])
FF = np.concatenate([-Fg[::-1], [0], Fg])
Fi = lambda r: np.interp(r, rr, FF, left=-1, right=1)
xh, wh = np.polynomial.hermite_e.hermegauss(200)
wh = wh / wh.sum()


def moments(rho2):
    if rho2 == 0:
        return 0.0, C, 1.0
    r = np.sqrt(rho2) * xh
    EF2 = np.sum(wh * Fi(r) ** 2)
    EFp = np.sum(wh * r * Fi(r)) / rho2
    E1 = np.sum(wh / (1 + r * r))
    return EF2, EFp, E1


def h_acc(Px, PG, rho2, Teff):
    EF2, EFp, E1 = moments(rho2)
    if np.isinf(Teff):
        return PG * EF2 / (rho2 * EFp**2) - 1
    D = Teff * EF2 + C2 * E1                     # divided by S2
    Cc = EFp**2 * (Teff * rho2 / PG + 1 / Px)
    return D / Cc - 1


def h1(Px, PG, rho2):
    return (np.pi / 2) * (1 + rho2) / (rho2 / PG + 1 / Px) - 1


def secF(h, n0=256, n1=2048):
    return 0.5 * np.log2((1 + h / n0) / (1 + h / n1)) / np.log2(n1 / n0)


if __name__ == "__main__":
    print(f"F(0.1)={F(0.1):.5f} F(1)={F(1):.5f} F(3)={F(3):.5f} F'(0)~{F(1e-4)/1e-4:.6f} (c={C})")
    print("h_inf/(P_G) + 1/P_G as function of rho2 (should go 1 -> pi/2):")
    for r2 in [1e-4, 0.01, 0.1, 0.3, 1, 3, 10, 100, 1000]:
        EF2, EFp, _ = moments(r2)
        print(f"  rho2={r2}: (h_inf+1)/P_G = {EF2/(r2*EFp**2):.5f}")
    print("noise side c2/c^2 =", C2 / C**2)
    rows = [(100, 30, 0.01), (300, 100, 1.0), (3000, 1000, 0.01), (1000, 100, 0.01), (100, 1000, 0.01)]
    for Px, PG, r2 in rows:
        vals = [h1(Px, PG, r2)] + [h_acc(Px, PG, r2, T) for T in (20, 100, 372.1, np.inf)]
        print(f"P_x={Px} P_G={PG} rho2={r2}: h(1)={vals[0]:.0f} h(20)={vals[1]:.0f} h(100)={vals[2]:.0f} "
              f"h(372.1)={vals[3]:.0f} h(inf)={vals[4]:.0f} T_mix={PG/(r2*Px):.2f} drift F secant={secF(vals[3]):.3f}")
    # horizon (linear regime)
    k = C2 / C**2
    for Px, PG, r2 in [(1000, 100, 0.01), (3000, 100, 0.01)]:
        Ts = []
        for n in (256, 512, 1024, 2048):
            num, den = k - (n + 1) / Px, r2 * ((n + 1) / PG - 1)
            Ts.append(max(0.0, num / den))
        # exact (nonlinear moments) crossing: smallest Teff with h_acc <= n
        ex = []
        for n in (256, 512, 1024, 2048):
            g = lambda T: h_acc(Px, PG, r2, T) - n
            ex.append(0.0 if g(1e-9) <= 0 else (brentq(g, 1e-9, 1e7) if g(1e7) < 0 else np.inf))
        print(f"horizon P_x={Px} P_G={PG} rho2={r2}: linear formula {['%.2f' % t for t in Ts]}; with exact moments {['%.2f' % t for t in ex]}")
    print("secant h for 0.083:", brentq(lambda h: secF(h) - 0.083, 1, 1e4))
    for h in [5, 30, 51, 100, 128, 300, 1000, 3000]:
        print(f"  h={h}: F secant {secF(h):.4f}  Q secant {2*secF(h):.4f}")
    print("local gate h <= n*2*0.083/(1-2*0.083):", [round(n * 0.166 / 0.834, 1) for n in (256, 512, 1024, 2048)])
