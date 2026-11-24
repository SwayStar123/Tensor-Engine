"""Noise calibration from round 2's CPU-shape lr grids, and the loaded token count from the declared unigram."""
import json, sys
import numpy as np
C, F, DATA = sys.argv[1], sys.argv[2], sys.argv[3]
rows = [json.loads(l) for l in open(C)]
print("## CPU-shape noise (C.jsonl: T=128, B=8xS=128, quarter-octave, 7 points, seeds 1-2)")
for field in ("ema_val_loss", "raw_val_loss"):
    for w in sorted({r["width"] for r in rows}):
        lrs = sorted({r["log2_lr"] for r in rows if r["width"] == w})
        tab = np.array([[next(r[field] for r in rows if (r["width"], r["log2_lr"], r["seed"]) == (w, lr, s)) for lr in lrs]
                        for s in (1, 2)])
        x = np.array(lrs) - np.mean(lrs)
        X = np.stack([np.ones_like(x), x, x**2], 1)
        res, kap = [], []
        for y in tab:
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            res.append(y - X @ b)
            kap.append(2 * b[2])
        res = np.array(res)
        sig_fit = np.sqrt((res**2).sum() / (res.size - 6))          # within-seed scatter about each seed's quadratic
        d = tab[0] - tab[1]
        sig_pair = np.std(d - d.mean(), ddof=1) / np.sqrt(2)        # seed x lr interaction, seed offset removed
        bm, *_ = np.linalg.lstsq(X, tab.mean(0), rcond=None)
        kappa = 2 * bm[2]
        depth = tab.mean(0).max() - tab.mean(0).min()
        print(f"{field} w{w}: kappa(seed-mean) {kappa:.3f} nats/oct^2 (per seed {kap[0]:.3f}, {kap[1]:.3f}); sigma_fit {sig_fit:.4f}; "
              f"sigma_pair {sig_pair:.4f}; bowl depth {depth:.3f}; r=sigma/(kappa*0.25) at h=0.5: {sig_fit/(kappa*0.25):.2f} / {sig_pair/(kappa*0.25):.2f}; "
              f"7-pt vertex sd/seed = sigma/(kappa*h*sqrt(28)), h=.25: {sig_fit/(kappa*0.25*np.sqrt(28)):.3f} oct")
print()
print("## loaded token count from the declared unigram (V = 50,304), B*S = 262,144, T = 2^27")
p = np.sort(np.load(f"{DATA}/unigram.npy").astype(float))[::-1]
p = p / p.sum()
BS, T = 262144, 2**27
print("support (p>0):", int((p > 0).sum()))
print("V_step  = #{v: B*S*p_v >= 1} (in the batch every step on average):", int((BS * p >= 1).sum()))
print("V_half  = #{v: 1-exp(-B*S*p_v) >= 1/2}:", int((1 - np.exp(-BS * p) >= 0.5).sum()))
for c in (1, 16, 256, 512, 4096):
    print(f"V_run({c}) = #{{v: T*p_v >= {c}}}:", int((T * p >= c).sum()))
cum = np.cumsum(p)
for q in (0.5, 0.8, 0.9, 0.95, 0.99, 0.999):
    print(f"tokens covering {q} of the mass:", int(np.searchsorted(cum, q) + 1))
tail = 1 - cum
for n in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536):
    print(f"n={n}: n_res = #{{v: p_v > tail_v/n}} = {int((p > tail / n).sum())}; perplexity-count exp(H) = {np.exp(-(p[p>0]*np.log(p[p>0])).sum()):.0f}; 1/sum p^2 = {1/(p**2).sum():.0f}")
print("top-K map (K kept + 1 other): K, other mass, V_step of the mapped law")
for K in (16, 32, 64, 128, 256, 512, 1024):
    print(K, f"{1-cum[K-1]:.3f}", K + 1)
