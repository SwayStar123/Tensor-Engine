"""Target 3: one-step factor-of-two criteria (Sol 19, Astra |mu|/sigma>=2), the two-point counterexample (both),
Sol's deterministic infinite-SNR counterexample, and an empirical multi-step map frozen-vs-Adam eta* (Gaussian noise)."""
import numpy as np
from scipy.special import erf

rng = np.random.default_rng(3)

print("== Sol (19): S=1 diagonal H Gaussian, P0=1/sqrt(mu^2+sig^2): eta_F/eta_A in [1/sqrt2, 1.2 sqrt(pi/2)=1.504] ==")
r = np.geomspace(1e-3, 1e3, 20001)
ratio = (r / np.sqrt(1 + r * r)) / erf(r / np.sqrt(2))
print(f"   single coordinate: min f/g={ratio.min():.4f} at r={r[ratio.argmin()]:.3g}; max f/g={ratio.max():.4f} at r={r[ratio.argmax()]:.3g}")
worst = []
for trial in range(5):
    d = 3
    Hd = rng.uniform(0.1, 2, d)
    x0 = rng.normal(0, 1, d)
    sig = rng.uniform(0.1, 3, d)
    mu = Hd * x0
    G = mu + sig * rng.standard_normal((400000, d))
    uA = np.sign(G)
    uF = G / np.sqrt(mu ** 2 + sig ** 2)
    eA = (mu @ uA.mean(0)) / np.mean((uA * uA) @ Hd)
    eF = (mu @ uF.mean(0)) / np.mean((uF * uF) @ Hd)
    print(f"   3D trial {trial}: r={np.round(np.abs(mu)/sig,2)}  eta_A(MC)={eA:.4f} eta_F(MC)={eF:.4f} ratio={eF/eA:.4f}")

print("== Astra criterion: S=1, all |mu|/sigma>=2, any noise law: eta_A/eta_F in [1/2, sqrt5/2=1.118] ==")
laws = {
    "gauss": lambda n: rng.standard_normal(n),
    "laplace": lambda n: rng.laplace(0, 1 / np.sqrt(2), n),
    "twopoint(a=0.2)": lambda n: np.where(rng.random(n) < 0.2, np.sqrt(0.8 / 0.2), -np.sqrt(0.2 / 0.8)),
    "twopoint(a=0.8)": lambda n: np.where(rng.random(n) < 0.8, np.sqrt(0.2 / 0.8), -np.sqrt(0.8 / 0.2)),
    "student3": lambda n: rng.standard_t(3, n) / np.sqrt(3),
}
for name, law in laws.items():
    for rr in [2.0, 2.5, 4.0]:
        g = rr + law(1000000)
        ratio = np.mean(np.sign(g)) / (rr / np.sqrt(rr * rr + 1))
        print(f"   {name:16s} r={rr}: eta_A/eta_F={ratio:.4f}")

print("== two-point counterexample (both): mean 1 var 1, eta_A=2a-1, eta_F=1/sqrt2 ==")
for a in [0.9, 0.6, 0.51, 0.501]:
    G = np.where(rng.random(2000000) < a, 1 + np.sqrt((1 - a) / a), 1 - np.sqrt(a / (1 - a)))
    eA = np.mean(np.sign(G))
    eF = np.mean(G / np.sqrt(2)) / np.mean(G * G / 2)
    print(f"   a={a}: mean={G.mean():.4f} var={G.var():.4f}  eta_A={eA:.4f} (2a-1={2*a-1:.4f})  eta_F={eF:.4f}  eta_F/eta_A={eF/eA:.2f}")

print("== Sol counterexample: H=I2, x0=(1,delta), no noise, p=q=eps=0, P0=diag(1,1/delta) ==")
for delta in [0.1, 1e-2, 1e-4]:
    for S in [2, 5, 20]:
        grid = np.geomspace(1e-6, 3, 200001)
        RF = 0.5 * ((1 - grid) ** (2 * S) + delta ** 2 * (1 - grid / delta) ** (2 * S))
        e = 1 / (2 * S - 1)
        etaF = (1 + delta ** e) / (1 + delta ** (e - 1))
        RA = []
        for eta in grid[::50]:
            x = np.array([1.0, delta])
            for s in range(S):
                x = x - eta * np.sign(x)
            RA.append(0.5 * x @ x)
        etaA = grid[::50][int(np.argmin(RA))]
        print(f"   delta={delta:g} S={S}: eta_F formula={etaF:.5g} grid={grid[RF.argmin()]:.5g}  eta_A(grid)={etaA:.4g}  eta_F/eta_A={etaF/etaA:.3g}")

print("== empirical multi-step map (Gaussian, 1D, H=1, p=0.9): log2(eta_frozen*/eta_adam*); frozen P0=1/sqrt(mu0^2+sig^2) ==")


def adam_R(x0, sig, eta, p, q, S, reps):
    x = np.full(reps, x0)
    m = np.zeros(reps)
    v = np.zeros(reps)
    for s in range(1, S + 1):
        g = x + sig * rng.standard_normal(reps)
        m = p * m + (1 - p) * g
        v = q * v + (1 - q) * g * g
        x = x - eta * (m / (1 - p ** s)) / np.sqrt(v / (1 - q ** s))
    return 0.5 * np.mean(x * x)


def frozen_R(x0, sig, eta, p, S):
    P0 = 1 / np.sqrt(x0 ** 2 + sig ** 2)
    z = np.array([x0, 0.0])
    C = np.zeros((2, 2))
    for s in range(1, S + 1):
        k = eta * P0 / (1 - p ** s)
        T = np.array([[1 - k * (1 - p), -k * p], [1 - p, p]])
        B = (1 - p) * np.array([-k, 1.0])
        z = T @ z
        C = T @ C @ T.T + sig ** 2 * np.outer(B, B)
    return 0.5 * (z[0] ** 2 + C[0, 0])


grid = np.geomspace(1e-4, 3, 41)
for q in [0.9, 0.999]:
    for S in [10, 100, 1000]:
        line = []
        for r0 in [0.1, 1.0, 10.0, 100.0]:
            x0, sig = 1.0, 1.0 / r0
            RA = [adam_R(x0, sig, e, 0.9, q, S, 10000) for e in grid]
            RF = [frozen_R(x0, sig, e, 0.9, S) for e in grid]
            line.append(f"r0={r0:g}:{np.log2(grid[np.argmin(RF)]/grid[np.argmin(RA)]):+.2f}")
        print(f"   q={q} S={S}: " + "  ".join(line))
