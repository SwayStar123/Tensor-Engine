"""Check (b) for one delta mixer: the real llama.py DeltaMixer (block 1's law) at widths 1024, 2048, 4096, fed an input
whose Gram is exactly C, against the limit c_o kappa_gate(C) o Omega(C). C: block 1's input of the limit recursion
on B = 2 sequences of 32 ids with planted coincidences (common mode and repeats both present).

    python check_mixer.py gdn|kda [seeds] [heads]
"""
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

import finite
import hybrid_ld as H

torch.set_num_threads(2)
variant = sys.argv[1]
seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 48
heads = int(sys.argv[3]) if len(sys.argv) > 3 else 40000
gen = torch.Generator().manual_seed(1)
B, P = 2, 32
ids = torch.randint(0, 50304, (B, P), generator=gen)
ids[1, 5] = ids[0, 5]           # a cross-sequence coincidence at equal positions
ids[1, 20] = ids[0, 3]          # one at different positions
ids[0, 17] = ids[0, 9]          # a within-sequence repeat
rec = []
H.proxy_gram(variant, ids, 4000, 4000, gen, rec)
c = rec[2][1]                   # block 1's mixer input N(K)
blk = H.law(variant)["blocks"][1]
t = time.time()
limit, stats = H.delta_mixer(c, blk, H.Kernels(blk["w1"], blk["g_proj"]), B, P, heads, gen)
limit_se = blk["wo"] * stats["gate"] * stats["omega_se"]
print(f"{variant}: limit c_o Gamma(C) at {heads} heads in {time.time() - t:.1f}s; diag mean {limit.diagonal().mean():.5f},"
      f" cross-sequence block mean {limit[:P, P:].mean():.5f}; max entry se {limit_se.max():.2e}")
print(f"  common mode m_t = E o^_t[c]: t=0 {stats['m'][0]:.4f}, t=8 {stats['m'][8]:.4f}, t=31 {stats['m'][31]:.4f}"
      f" (se {stats['m_se'].max():.1e}); gate mean 1/2 exactly")
mask = torch.ones_like(limit, dtype=torch.bool).triu()
for n in (1024, 2048, 4096):
    t = time.time()
    errs = []
    for s in range(seeds):
        g = torch.Generator().manual_seed(1000 * n + s)
        mixer = finite.block(variant, 1, n, g).mixer
        z = finite.exact_input(c, n, g).reshape(B, P, n)
        with torch.no_grad():
            errs.append((finite.gram(mixer(z)) - limit)[mask])
    e = torch.stack(errs)
    bias, fl = e.mean(0), e - e.mean(0)
    bias_se = (fl.pow(2).sum(0) / (seeds - 1) / seeds + limit_se[mask] ** 2).sqrt()
    z = bias / bias_se
    rms = e.pow(2).mean().sqrt().item()
    print(f"  n={n}: rms error {rms:.3e} (x sqrt(n) = {rms * math.sqrt(n):.3f}); fluctuation rms x sqrt(n) "
          f"{fl.pow(2).mean().sqrt().item() * math.sqrt(n):.3f}; bias rms {bias.pow(2).mean().sqrt():.2e}"
          f" (its se rms {bias_se.pow(2).mean().sqrt():.2e}), mean z^2 {z.pow(2).mean():.2f} over {z.numel()} entries,"
          f" max |z| {z.abs().max():.2f}; diag bias {bias[:1].item():+.2e}; {seeds} seeds {time.time() - t:.0f}s")
