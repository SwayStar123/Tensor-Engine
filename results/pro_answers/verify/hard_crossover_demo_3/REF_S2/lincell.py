"""Independent re-implementation of S2's LinToy cell m = (0,-5) under Adam(0.9,0.95): weights and planted shifts.
Spec (from S2's docstring/defaults): E 64x32 std 1, W 8x32 std 1/32, target A ~ N(0,1) (64x8) from rng(1000),
y = A[tok] + N(0,1), loss 1/2|xW^T - y|^2/m, Zipf(1) tokens, batch 32, T 128, 2% warmup + cosine to 10%.
Own seeds (init/data) 7000+, own grid search, own estimators."""
import sys, json, numpy as np
V, n, m, P, T = 64, 32, 8, 32, 128
p = 1 / np.arange(1, V + 1); p /= p.sum()
A = np.random.default_rng(1000).standard_normal((V, m))
t = np.arange(T); wu = max(1, round(0.02 * T))
SCH = np.where(t < wu, (t + 1) / wu, 0.1 + 0.45 * (1 + np.cos(np.pi * np.clip((t - wu) / (T - wu), 0, 1))))
MULT = np.array([0.0, -5.0])

def train(cfg, seed):
    """cfg (K,2) log2 lr per group (E, W). Returns final population loss (K,). Same init/data for all K (paired)."""
    K = cfg.shape[0]
    r = np.random.default_rng(seed)
    E = np.broadcast_to(r.standard_normal((V, n)), (K, V, n)).copy()
    W = np.broadcast_to(r.standard_normal((m, n)) / n, (K, m, n)).copy()
    mE, vE, mW, vW = (np.zeros_like(E), np.zeros_like(E), np.zeros_like(W), np.zeros_like(W))
    lrE, lrW = 2.0 ** cfg[:, 0], 2.0 ** cfg[:, 1]
    for k in range(T):
        tok = r.choice(V, P, p=p)
        y = A[tok] + r.standard_normal((P, m))
        X = E[:, tok]                                   # K,P,n
        res = (np.einsum('kpn,kmn->kpm', X, W) - y) / (P * m)
        gW = np.einsum('kpm,kpn->kmn', res, X)
        gX = np.einsum('kpm,kmn->kpn', res, W)
        gE = np.zeros_like(E)
        np.add.at(gE, (slice(None), tok), gX)
        for (prm, g, mm, vv, lr) in ((E, gE, mE, vE, lrE), (W, gW, mW, vW, lrW)):
            mm *= 0.9; mm += 0.1 * g
            vv *= 0.95; vv += 0.05 * g * g
            upd = (mm / (1 - 0.9 ** (k + 1))) / (np.sqrt(vv / (1 - 0.95 ** (k + 1))) + 1e-8)
            prm -= (lr * SCH[k])[:, None, None] * upd
    res = np.einsum('kvn,kmn->kvm', E, W) - A
    L = 0.5 * np.einsum('v,kvm->k', p, res * res) / m
    return np.where(np.isfinite(L), L, 1e6)

def vertex(s, L):
    i = int(np.argmin(L))
    if i < 2 or i > len(s) - 3:
        return np.nan
    c = np.polyfit(s[i - 2:i + 3], L[i - 2:i + 3], 2)
    return -c[1] / (2 * c[0])

if __name__ == "__main__":
    out = open("lincell.jsonl", "a")
    sc = np.arange(-8, 2.1, 0.5)
    Lc = np.mean([train(sc[:, None] + MULT, sd) for sd in (6990, 6991)], 0)
    cen = sc[np.argmin(Lc)]
    print("coarse centre", cen, flush=True)
    sg = cen + np.arange(-2.5, 2.51, 0.25)
    PL = 0.5 * np.log2((1 + 300 / 2048) / (1 + 300 / 256))
    offs = [PL, -0.5, -0.25, 0.25, 0.5]
    rows = [np.zeros(2)] + [np.eye(2)[g] * d for g in range(2) for d in offs]
    cfg = np.array([sv + MULT + r_ for r_ in rows for sv in sg])
    for seed in range(7000, 7000 + int(sys.argv[1])):
        L = train(cfg, seed).reshape(len(rows), len(sg))
        out.write(json.dumps(dict(seed=seed, sg=sg.tolist(), offs=offs, L=L.tolist())) + "\n")
        out.flush()
        print("seed", seed, "rule vertex", round(vertex(sg, L[0]), 3), flush=True)
