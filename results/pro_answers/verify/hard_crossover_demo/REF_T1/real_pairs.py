"""Referee check, model-free: exact per-row estimand E[R]/P, R = sum_v c_v D_v^2 / sum_v D_v^2, on REAL windows of the
corpus (inputs w[:1024], targets w[1:]), collision Gram (token-determined input), Gaussian embeddings implied.
Cotangent law (the declared one): row i of a hidden matrix carries d_p = J_i . (u - e_{y_p}), J_i ~ N(0, I_V) a random
projection (u = 1/V). Variants:
  proj    : as above (w2-type Gaussian rows)
  w1      : proj times a token-determined factor f_v = silu'(a) b, a, b ~ N(0, 1/3) iid per (row, token)
  w3      : factor silu(a)
  shuf    : targets permuted within the batch (independent targets, beta = pi2 apart from burstiness of y)
  white   : d_p iid N(0,1)
  centred : J_i . (p - e_y) (global mean removed)
usage: python real_pairs.py B nbatch rows seed"""
import sys, math, json
import numpy as np

T = np.load('<scratch>/work/DATA/tokens.npy', mmap_mode='r')
PU = np.load('<scratch>/work/DATA/unigram.npy')
V, S = 50304, 1024
NW = (len(T) - 1) // S


def batch(rng, B):
    idx = rng.choice(NW, B, replace=False)
    w = np.stack([np.asarray(T[i * S:i * S + S + 1], dtype=np.int64) for i in idx])
    return w[:, :-1].ravel(), w[:, 1:].ravel()


def ratio(c, D):
    return float((c * D * D).sum() / (D * D).sum())


def main():
    B, nb, rows, seed = map(int, sys.argv[1:5])
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("proj", "w1", "w3", "shuf", "white", "centred")}
    for b in range(nb):
        x, y = batch(rng, B)
        P = len(x)
        c = np.bincount(x, minlength=V).astype(np.float64)
        ys = rng.permutation(y)
        for r in range(rows):
            J = rng.standard_normal(V)
            Ju = J.mean()
            Jp = J @ PU
            a = Ju - J[y]
            D = np.bincount(x, a, minlength=V)
            out["proj"].append(ratio(c, D))
            out["centred"].append(ratio(c, np.bincount(x, Jp - J[y], minlength=V)))
            A1 = rng.standard_normal(V) / math.sqrt(3)
            B1 = rng.standard_normal(V) / math.sqrt(3)
            sg = 1 / (1 + np.exp(-A1))
            out["w1"].append(ratio(c, D * sg * (1 + A1 * (1 - sg)) * B1))
            out["w3"].append(ratio(c, D * A1 * sg))
            out["shuf"].append(ratio(c, np.bincount(x, Ju - J[ys], minlength=V)))
            out["white"].append(ratio(c, np.bincount(x, rng.standard_normal(P), minlength=V)))
    res = {}
    for k, v in out.items():
        v = np.array(v)
        if np.all(np.isnan(v)):
            continue
        # SE: over batches (rows within a batch are correlated through the batch)
        per_b = v.reshape(nb, rows).mean(1) / P
        m = per_b.mean()
        se = per_b.std(ddof=1) / math.sqrt(nb) if nb > 1 else float('nan')
        res[k] = dict(inv=m, se=se, p_eff=1 / m, p_eff_lo=1 / (m + se), p_eff_hi=1 / (m - se))
        print(f"B={B} P={P} {k:8s} P_eff {1/m:9.2f}  [{1/(m+se):8.2f}, {1/(m-se):8.2f}]  (nb={nb}, rows={rows})", flush=True)
    json.dump(res, open(f"real_pairs_B{B}_s{seed}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
