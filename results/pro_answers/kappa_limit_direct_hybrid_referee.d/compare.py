"""Engine LimitModel particle Gram (readout input, coef 0) vs the recursion, per variant / V.
    python compare.py P"""
import glob, math, sys
import torch
P = int(sys.argv[1])
for variant in ("gdn", "kda"):
    try:
        rec = torch.load(f"logs/rec_{variant}_P{P}.pt")
    except FileNotFoundError:
        continue
    lim, R = rec["runs"], len(rec["runs"])
    limit, lse = lim.mean(0), lim.std(0) / math.sqrt(R)
    mask = torch.ones(P, P, dtype=torch.bool).triu(1)
    mse = lim[:, mask].mean(1).std() / math.sqrt(R)     # the recursion's se of the off-diagonal mean
    byV = {}
    for f in sorted(glob.glob(f"logs/eng0_{variant}_V*_B1_P{P}_s*.pt")):
        d = torch.load(f)
        assert torch.equal(d["ids"], rec["ids"]), f
        byV.setdefault(int(f.split("_V")[1].split("_")[0]), []).append(d["grams"])
    for V, gs in sorted(byV.items()):
        g = torch.cat(gs)
        S = len(g)
        n = 256 * V
        e = (g - limit)[:, mask]
        bias, fl = e.mean(0), e - e.mean(0)
        line = f"{variant} V={V} (256V={n}), {S} seeds: rms err {e.pow(2).mean().sqrt():.3e}"
        if S > 1:
            bse = (fl.pow(2).sum(0) / (S - 1) / S + lse[mask] ** 2).sqrt()
            z = bias / bse
            m = e.mean(1)
            line += (f", fluct x sqrt(256V) {fl.pow(2).mean().sqrt() * math.sqrt(n):.3f}, bias rms {bias.pow(2).mean().sqrt():.2e}"
                     f" (se rms {bse.pow(2).mean().sqrt():.2e}), mean z^2 {z.pow(2).mean():.2f}, max|z| {z.abs().max():.2f}"
                     f" over {mask.sum()} entries; off-diag mean: engine {g[:, mask].mean():.5f}, recursion {limit[mask].mean():.5f}"
                     f", diff {m.mean():+.2e} +- {(m.var() / S + mse ** 2).sqrt():.1e} (recursion se {mse:.1e} included)")
        print(line)
