"""Per-coordinate init SNR r0 = |E g| / sd(g) at batch 16 (128 init minibatches, `run.init_moments`), per tensor kind:
quantiles and the fractions with r0 >= 1 and >= 10. The estimate's own floor: a zero-mean coordinate reads
|mean|/sd ~ 1/sqrt(128) = 0.09. Usage: python snr.py VARIANT [VARIANT ...]  (prints JSON lines)."""
import json
import sys

import torch

from common import make_model
from run import NOISE_BATCHES, init_moments, kind_label


def snr(variant, seed=1):
    torch.set_num_threads(1)
    model = make_model(variant, seed)
    m1, m2 = init_moments(model, seed, NOISE_BATCHES)
    pooled = {}
    for n in m1:
        sd = ((m2[n] - m1[n] ** 2).clamp_min(0) * NOISE_BATCHES / (NOISE_BATCHES - 1)).sqrt()
        hit = sd > 0
        r = (m1[n].abs()[hit] / sd[hit]).flatten()
        k = kind_label(n).split(".", 1)[-1] if n.startswith("blocks.") else n
        pooled.setdefault(k, []).append(r)
    out = {}
    for k, rs in sorted(pooled.items()):
        r = torch.cat(rs)
        q = torch.quantile(r[torch.randperm(len(r))[:200_000]], torch.tensor([0.5, 0.9, 0.99]))
        out[k] = dict(n=len(r), q50=round(float(q[0]), 3), q90=round(float(q[1]), 3), q99=round(float(q[2]), 3),
                      ge1=round(float((r >= 1).float().mean()), 4), ge10=round(float((r >= 10).float().mean()), 5))
    allr = torch.cat([torch.cat(v) for v in pooled.values()])
    out["ALL"] = dict(n=len(allr), ge1=round(float((allr >= 1).float().mean()), 4),
                      ge10=round(float((allr >= 10).float().mean()), 5))
    return out


if __name__ == "__main__":
    for v in sys.argv[1:]:
        print(json.dumps(dict(variant=v, snr=snr(v))), flush=True)
