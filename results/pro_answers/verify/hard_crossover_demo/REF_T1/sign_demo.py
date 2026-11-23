"""Referee: direct sign-step MC at the DEMO batch (B = 256 real windows, P = 262,144) on the collision Gram, computed per
distinct token: A^2 = (1/(m P)) sum_v c_v ||U e_v||^2, U = sign(sum_v D_v e_v'), e_v the token's input vector.
Inputs: 'gauss' e_v ~ N(0, I_n); 'swiglu' e_v = silu(a) * b, a, b ~ N(0, 1/3) iid (w2's input at block 0).
Cotangent: projection J . (u - e_y) (Gaussian rows), or times the w1 factor silu'(a') b' per (row, token).
usage: python sign_demo.py INPUT COT n nbatch"""
import sys, math
import numpy as np

DATA = '<scratch>/work/DATA/'
T = np.load(DATA + 'tokens.npy', mmap_mode='r')
V, S, B, M = 50304, 1024, 256, 64


def main():
    inp, cot, n, nb = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    rng = np.random.default_rng(17 + n)
    out = []
    for b in range(nb):
        idx = rng.choice((len(T) - 1) // S, B, replace=False)
        w = np.stack([np.asarray(T[i * S:i * S + S + 1], dtype=np.int64) for i in idx])
        x, y = w[:, :-1].ravel(), w[:, 1:].ravel()
        P = len(x)
        ux, ix = np.unique(x, return_inverse=True)
        c = np.bincount(ix).astype(np.float64)
        uy, iy = np.unique(y, return_inverse=True)
        J = rng.standard_normal((len(uy), M)).astype(np.float32)
        Ju = (J.sum(0, dtype=np.float64) + math.sqrt(V - len(uy)) * rng.standard_normal(M)) / V
        Dv = np.zeros((len(ux), M))
        np.add.at(Dv, ix, (Ju[None, :] - J[iy]).astype(np.float64))
        if cot == 'w1':
            a = rng.standard_normal((len(ux), M)) / math.sqrt(3)
            bb = rng.standard_normal((len(ux), M)) / math.sqrt(3)
            sg = 1 / (1 + np.exp(-a))
            Dv *= sg * (1 + a * (1 - sg)) * bb
        if inp == 'gauss':
            E = rng.standard_normal((len(ux), n)).astype(np.float32)
        else:
            a = (rng.standard_normal((len(ux), n)) / math.sqrt(3))
            E = (a / (1 + np.exp(-a)) * rng.standard_normal((len(ux), n)) / math.sqrt(3)).astype(np.float32)
        U = np.sign(Dv.T.astype(np.float32) @ E)                  # M x n
        UE = (U @ E.T).astype(np.float64)                          # M x distinct
        a2 = (UE ** 2 * c[None, :]).sum() / (M * P)
        s = float((c[:, None] * E.astype(np.float64) ** 2).sum() / (P * n))
        inv = (a2 / (n * s) - 1) / ((2 / math.pi) * (n - 1))
        R = ((c[:, None] * Dv ** 2).sum(0) / (Dv ** 2).sum(0)).mean() / P
        out.append((inv, R))
        print(f"{inp} {cot} n={n} batch {b}: direct P_eff {1/inv:7.2f}  estimand {1/R:7.2f}", flush=True)
    v = np.array(out)
    m, se = v[:, 0].mean(), v[:, 0].std(ddof=1) / math.sqrt(nb)
    print(f"SUMMARY {inp} {cot} n={n}: direct {1/m:.2f} [{1/(m+se):.2f},{1/(m-se):.2f}] 1SE; estimand {1/v[:,1].mean():.2f}; direct/estimand {v[:,1].mean()/m:.3f}")


if __name__ == '__main__':
    main()
