"""gram.DenseRecursion (exact init law) against the shipped Llama at finite widths (default PyTorch init = the law)."""
import sys, json, math
import numpy as np, torch
sys.path.insert(0, "/home/user/wt-strata"); sys.path.insert(0, "/tmp/claude-0/ref_strata")
from gram import DenseRecursion, exact_law
from experiments.models.llama import Llama
torch.set_num_threads(2)
D = "/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d/"
counts = np.load(D + "data/counts.npy").astype(np.float64)
law = torch.tensor(counts / counts.sum())
gen = torch.Generator().manual_seed(3)
P = 32
ids_s = torch.multinomial(law, 4 * P, True, generator=gen).reshape(4, P)
ids_h = torch.multinomial(law, 2 * P, True, generator=gen).reshape(2, P)
ids_s[1, :8] = ids_s[0, :8]                                    # a shared prefix: exercises the distinct-prefix root
rec = DenseRecursion(exact_law(4), 16384)
gram, _ = rec(ids_s, ids_h, torch.Generator().manual_seed(4))
allids = torch.cat([ids_s, ids_h]); uniq, remap = torch.unique(allids, return_inverse=True)
ns = ids_s.numel()
for width, seeds in ((512, 24), (1024, 12), (2048, 6)):
    acc = torch.zeros(allids.numel(), allids.numel(), dtype=torch.float64)
    for sd in range(seeds):
        torch.manual_seed(1000 + sd)
        m = Llama(width, 4, len(uniq), P)
        with torch.no_grad():
            x = m.tok(remap)
            for blk in m.blocks:
                x = blk(x)
            z = m.norm(x).reshape(-1, width).double()
        acc += z @ z.T / width
        del m
    acc /= seeds
    ss, hs = acc[:ns, :ns], acc[ns:, :ns]
    hd = acc[ns:, ns:].diagonal()
    off = ~torch.eye(ns, dtype=torch.bool)
    d_ss = (ss - gram["ss"])[off]; d_hs = hs - gram["hs"]
    print(f"width {width} seeds {seeds}: ss offdiag rms diff {d_ss.pow(2).mean().sqrt():.4f} max {d_ss.abs().max():.4f} "
          f"mean diff {d_ss.mean():+.4f} | hs rms {d_hs.pow(2).mean().sqrt():.4f} max {d_hs.abs().max():.4f} "
          f"mean {d_hs.mean():+.4f} | hh_diag diff {float((hd - gram['hh_diag']).abs().max()):.2e} | "
          f"recursion offdiag mean {gram['ss'][off].mean():.4f} rms {gram['ss'][off].pow(2).mean().sqrt():.4f}", flush=True)
    sel = gram["ss"][off] > 0.5
    print(f"   high-corr entries (recursion > 0.5, n={int(sel.sum())}): mean diff {d_ss[sel].mean():+.4f}", flush=True)
