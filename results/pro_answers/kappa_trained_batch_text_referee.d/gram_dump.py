"""Referee: rerun the author's pipeline for text seed 300, saving the limit Gram and the windows (functionals then
recomputed independently by own_functionals.py)."""
import sys
import numpy as np
import torch
D = "/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d"
sys.path.insert(0, "/tmp/claude-0/ref_text/src")
import run_batch as rb
from gram import DenseRecursion, law_from_base

torch.set_num_threads(2)
seed = 300
law, base = rb.setup("base_50304.json", 50304, None)
const = rb.constants(base)
rec = DenseRecursion(law_from_base(base["base"], rb.WIDTH, rb.DEPTH, rb.HIDDEN), 64)
stream = torch.from_numpy(np.load(f"{D}/data/stream.npy").astype(np.int64))
gen = torch.Generator().manual_seed(seed)
starts = torch.randint(0, len(stream) - 33, (512,), generator=gen)
win = torch.stack([stream[s:s + 33] for s in starts.tolist()])
ids_s, y_s, ids_h, y_h = win[:256, :-1], win[:256, 1:], win[256:, :-1], win[256:, 1:]


def saving(a, b, g):
    gram, info = rec(a, b, g)
    np.save("gram_ss.npy", gram["ss"].numpy())
    np.save("gram_hs.npy", gram["hs"].numpy())
    np.save("gram_hhdiag.npy", gram["hh_diag"].numpy())
    return gram, info


res, info = rb.evaluate(ids_s, y_s, ids_h, law, saving, const, gen, y_held=y_h)
np.save("win300.npy", win.numpy())
np.savez("rerun300.npz", **{k: v.numpy() for k, v in res.items()})
z = np.load(f"{D}/runs/text/batch_300.npz")
for k in ("a_out", "b_out", "a_norm", "b_norm_coh", "b_perp"):
    print(k, "rerun mean", res[k].double().mean().item(), "stored mean", z[k].astype(float).mean(),
          "max|diff|", np.abs(res[k].numpy() - z[k]).max())
print(info)
