"""MC of the head formula on a collision Gram: tokens ~ Zipf(s, V), Gaussian embeddings, targets from a declared
bigram law q(y|u) = (1 - theta) p_y + theta 1[y = succ(u)], cotangent 1/V - onehot (uniform softmax). Every row's
sign step is measured directly; rows averaged uniformly and by target frequency. Against peff.head."""
import math
import numpy as np
import peff

V, B, S = 4096, 2, 1024
P = B * S


def main(reps=5):
    for zs in (0.0, 1.0):
        p = peff.zipf(zs, V)
        cdf = np.cumsum(p)
        c = peff.Counts.of(p, P)
        pis = np.array([1.0, c.pi2, c.pi3])
        for theta in (0.0, 0.5):
            succ = np.random.default_rng(7).permutation(V)
            pred = np.argsort(succ)                                    # pred[y] = the u with succ(u) = y
            pk = np.stack([p[pred] ** k for k in (1, 2, 3)])
            A = (1 - theta) * np.outer(pis, p) + theta * pk
            Bq = (1 - theta) ** 2 * np.outer(pis, p ** 2) + (2 * theta * (1 - theta) * p[None, :] + theta ** 2) * pk
            uni, tgt, absent, frac = peff.head(p, B, S, A=A, Bq=Bq)
            line = (f"zipf {zs} theta {theta}: formula uniform-row {uni.p_eff:8.2f} target-weighted {tgt.p_eff:8.2f} "
                    f"absent rows {absent.p_eff:8.2f} (absent fraction {frac:.3f}) |")
            for n in (64, 256, 1024):
                out = []
                for rep in range(reps):
                    rng = np.random.default_rng(100 * rep + n)
                    tok = np.minimum(np.searchsorted(cdf, rng.random(P)), V - 1)
                    y = np.where(rng.random(P) < theta, succ[tok], np.minimum(np.searchsorted(cdf, rng.random(P)), V - 1))
                    X = rng.standard_normal((V, n))[tok]
                    D = np.full((P, V), 1.0 / V)
                    D[np.arange(P), y] -= 1
                    U = np.sign(D.T @ X)
                    rows = ((U @ X.T) ** 2).mean(1) / (n * (X ** 2).mean()) - 1      # per-row excess
                    inv = rows / ((2 / math.pi) * (n - 1))
                    w = np.bincount(y, minlength=V) / P
                    out.append((inv.mean(), (w * inv).sum(), inv[w == 0].mean(), (w == 0).mean()))
                out = np.array(out)
                m, se = out.mean(0), out.std(0, ddof=1) / math.sqrt(reps)
                line += (f" n={n}: uniform {1/m[0]:8.2f} (+-{100*se[0]/m[0]:.1f}%) target {1/m[1]:8.2f} (+-{100*se[1]/m[1]:.1f}%)"
                         f" absent {1/m[2]:8.2f} frac {m[3]:.3f} |")
            print(line, flush=True)


if __name__ == "__main__":
    main()
