"""Direct proxy for M_g B_g / b_g at init: per-group gradient signal-to-noise, SNR_g = |E g_g|^2 / (tr Cov g_g / B),
from per-sequence gradients (64 sequences), parameter space and through Adam's coordinatewise sign (coherence
E sign(g) per coordinate, squared and summed: the weak-force response). Writes results/<arch>_<data>.proxy.json."""
import json, sys, math
import torch, torch.nn.functional as F
import tiny


def main(arch, ds, n=64):
    data = tiny.corpus(ds)
    m = tiny.build(arch, 0)
    P = dict(m.named_parameters())
    grads = []
    for x, y in tiny.batches(data[0], n, 1, 4242):
        m.zero_grad()
        F.cross_entropy(m(x).flatten(0, 1), y.flatten()).backward()
        grads.append({k: p.grad.detach().clone() for k, p in P.items()})
    out = {}
    for g in sorted({tiny.group_of(k) for k in P}):
        ks = [k for k in P if tiny.group_of(k) == g]
        G = torch.stack([torch.cat([gr[k].flatten() for k in ks]) for gr in grads])  # (n, params)
        mean = G.mean(0)
        var = G.var(0).sum().item()
        sig = mean.pow(2).sum().item() - var / n               # unbiased |E g|^2
        coh = G.sign().mean(0).pow(2).mean().item() - 1 / n   # E[sign]^2 per coordinate, debiased
        out[g] = {"snr_per_sample": sig / var, "sign_coherence": coh}
    json.dump(out, open(f"results/{arch}_{ds}.proxy.json", "w"), indent=1)
    print(arch, ds, {g: (round(v["snr_per_sample"], 4), round(v["sign_coherence"], 5)) for g, v in out.items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
