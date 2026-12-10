"""P452 T5: per-seed checks of the Model T / F limits (imports model_tf). Seeds fixed."""
import numpy as np
from model_tf import run, qcoef, rho_from_alpha, T_LR, A, MU, VU, EU2

t = T_LR


def model_T_k3_regime_a(n=10 ** 6, seeds=16):
    print("Model T, regime (a) eps=1/n, k=3: predicted rho3 = 0 iff xi<0 (sign); Adam: 0.2262 (xi>0) / -0.0395 (xi<0)")
    for name, opt in (("sign", (0.0, 0.0)), ("adam", (0.9, 0.999))):
        out = []
        for s in range(seeds):
            xi, al, rh = run(n, "T", opt, 1.0 / n, 3, t, 300 + s)
            out.append((np.sign(xi), rh[3]))
        out = np.array(out)
        for sg in (1, -1):
            r = out[out[:, 0] == sg, 1]
            print(f"  {name} sign(xi)={sg:+d}: {len(r)} seeds, rho3 in [{r.min():.4f}, {r.max():.4f}]")


def model_T_regime_c_plugin(ns=(10 ** 4, 10 ** 5, 10 ** 6), seeds=8):
    """Regime (c) e_n = n^-1/4: step-2 Q at finite e_n is a2 g1/(sqrt(b2)|g1| + e_n) (plug-in), -> kappa2 sign g1."""
    print("Model T, regime (c), k=3: measured alpha2/t vs plug-in a2|g1|/(sqrt(b2)|g1|+e_n) and limit kappa2")
    for name, (b1, b2) in (("sign", (0.0, 0.0)), ("adam", (0.9, 0.999))):
        a2 = 1 / (1 + b1) if b1 else 1.0
        sb2 = np.sqrt(1 / (1 + b2)) if b2 else 1.0
        g1 = abs((t * (1 + A) - 1) * t * MU)
        for n in ns:
            e = n ** -0.25
            al2 = np.array([run(n, "T", (b1, b2), e, 3, t, 400 + s)[1][2] / t for s in range(seeds)])
            plug = a2 * g1 / (sb2 * g1 + e)
            print(f"  {name} n={n:>7d}: alpha2/t mean={al2.mean():.4f} sd={al2.std():.4f}; plug-in {plug:.4f}; limit {a2 / sb2:.4f};"
                  f" rho3 plug-in {rho_from_alpha(t * plug, 3, t, 'T'):.4f}")


def model_F_regime_c_ratio(ns=(10 ** 4, 10 ** 5, 10 ** 6), seeds=12, K=4):
    """sqrt(n) e_n rho_k / xi -> B_k sqrt(v_u)/(k-1)."""
    chis = [l * t * A - 1 for l in range(K)]
    print("Model F, regime (c): per-seed sqrt(n) e_n rho_k / xi_n vs B_k sqrt(v_u)/(k-1)")
    for name, (b1, b2) in (("sign", (0.0, 0.0)), ("adam", (0.9, 0.999))):
        Bk, pred = 0.0, {}
        for k in range(2, K + 1):
            Bk += abs(qcoef(chis[:k - 1], b1, b2)[1])
            pred[k] = Bk * np.sqrt(VU) / (k - 1)
        for n in ns:
            e = n ** -0.25
            rows = [run(n, "F", (b1, b2), e, K, t, 500 + s) for s in range(seeds)]
            msg = " ".join(f"k={k}: {np.median([np.sqrt(n) * e * r[2][k] / r[0] for r in rows]):.4f} (pred {pred[k]:.4f})"
                           for k in range(2, K + 1))
            print(f"  {name} n={n:>7d}: {msg}")


def super_clt(ns=(10 ** 4, 10 ** 5, 10 ** 6), seeds=12):
    """|S_2| / (sqrt(n) rms(dy) rms(b)) = sqrt(n)|rho_2| vs |xi| sqrt(v_u)/e_n (regime c)."""
    print("Model F, regime (c): sqrt(n)|rho2| / (|xi| sqrt(v_u) / e_n) -> 1")
    for n in ns:
        e = n ** -0.25
        r = [run(n, "F", (0.9, 0.999), e, 2, t, 600 + s) for s in range(seeds)]
        q = [np.sqrt(n) * abs(x[2][2]) / (abs(x[0]) * np.sqrt(VU) / e) for x in r]
        print(f"  n={n:>7d}: median {np.median(q):.4f}, range [{min(q):.4f}, {max(q):.4f}]; 1/e_n = {1 / e:.1f}")


if __name__ == "__main__":
    model_T_k3_regime_a()
    model_T_regime_c_plugin()
    model_F_regime_c_ratio()
    super_clt()
