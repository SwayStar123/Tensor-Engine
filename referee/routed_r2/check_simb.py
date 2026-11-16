"""simb.one equals sim.one_seed (the p78 referee's exact model) on identical draws, raw / frozen / rms streams."""
import torch
import sim
import simb

for kw in [dict(), dict(frozen_E=True), dict(stream="rms"), dict(stream="norm")]:
    for (D, V, P, k, F) in [(4, 4, 4, 2, 3), (8, 5, 3, 3, 8), (2, 4, 4, 8, 2)]:
        c0 = sim.b1_cfg(D, V, P, k, 0.5, F, stream=kw.get("stream", "raw"), frozen_E=kw.get("frozen_E", False))
        c1 = simb.cfg_of(D, V, P, k, 0.5, F, **kw)
        worst = 0.0
        for seed in range(5):
            ref = sim.one_seed(c0, seed)[0.0]
            gen = torch.Generator().manual_seed(seed)
            th = sim.init(c0, gen)
            toks = torch.randint(V, (P,), generator=gen)
            labels = torch.randint(V, (P,), generator=gen)
            sel = torch.einsum("nd,pd->pn", th["R"], sim.stream(th, toks, c0)).topk(k, dim=1).indices
            th = {"E": th["E"], "R": th["R"], "G": th["G"], "U": th["U"], "B": th["B"], "W": th["W"]}
            got = simb.one(th, toks, labels, sel, c1)
            worst = max(worst, abs(got[0].item() - ref[0]) / abs(ref[1]), abs(got[1].item() - ref[1]) / abs(ref[1]))
        print(kw, (D, V, P, k, F), f"max rel diff {worst:.1e}")
        assert worst < 1e-10
