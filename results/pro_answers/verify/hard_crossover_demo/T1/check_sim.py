"""peff's formulas at the proxy shape (width 256, S 1024, V 50304, as constructed) beside the torch model's init
kernels (init_kernels.py -> sim_*.out: seed means of the split-half estimate and of the direct sign step)."""
import numpy as np
import peff

V, S, N = 50304, 1024, 256
for name, p, targets in (("uniform ids, uniform targets", np.full(V, 1 / V), "uniform"),
                         ("zipf 1.0 ids, uniform targets", peff.zipf(1.0, V), "uniform"),
                         ("zipf 1.0 ids, targets drawn independently from the unigram", peff.zipf(1.0, V), "unigram")):
    pi2 = float((p ** 2).sum())
    beta = pi2 if targets == "unigram" else None
    mu2, tau2, sig2 = peff.target_shares(p) if targets == "unigram" else (0.0, 0.0, 1.0)
    print(name)
    for B in (1, 2, 4):
        w1 = peff.collision(p, B, S, beta=beta, f2=peff.modulation("w1")).p_eff
        gauss = peff.collision(p, B, S, beta=beta).p_eff
        wv = [peff.value(p, B, S, *peff.stream_parts(p, S, blk, n=N), mu2=mu2, sig2=tau2 + sig2).p_eff for blk in range(4)]
        a, r, c, K = peff.stream_parts(p, S, 4, n=N)
        hd = peff.head(p, B, S, logit_var=1 / 3, n=N, shared=peff.mixed_moments(p, B, S, a, r, c, K)["mean"])
        print(f"  B={B}: w1/w3 rows {w1:.1f} | Gaussian rows (w2) {gauss:.1f} | wv by block " + " ".join(f"{x:.1f}" for x in wv)
              + f" | wo {peff.wo(p, B, S, mu2=mu2, sig2=tau2 + sig2).p_eff:.2f} | head uniform rows {hd[0].p_eff:.1f} (absent {hd[2].p_eff:.1f})", flush=True)
