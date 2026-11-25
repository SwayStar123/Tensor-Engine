"""Text batch seed 300 re-run (run_batch.py's text branch), Gram computed once, functionals under target variants."""
import sys, json, time
import numpy as np, torch
sys.path.insert(0, "/home/user/wt-strata"); sys.path.insert(0, "/tmp/claude-0/ref_strata")
import functionals as fn, run_batch as rb
from gram import DenseRecursion, law_from_base
torch.set_num_threads(2)
D = "/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d/"
counts = np.load(D + "data/counts.npy").astype(np.float64)
law = torch.tensor(counts / counts.sum())
base = json.load(open(D + "base_50304.json")); const = rb.constants(base)
rec = DenseRecursion(law_from_base(base["base"], 256, 4, 704), 64)
stream = torch.from_numpy(np.load(D + "data/stream.npy").astype(np.int64))
seed = int(sys.argv[1]); P = 32
gen = torch.Generator().manual_seed(seed)
starts = torch.randint(0, len(stream) - P - 1, (512,), generator=gen)
win = torch.stack([stream[s:s + P + 1] for s in starts.tolist()])
ids_s, y_s, ids_h, y_h = win[:256, :-1], win[:256, 1:], win[256:, :-1], win[256:, 1:]
t0 = time.time(); gram, info = rec(ids_s, ids_h, gen); print("gram", time.time() - t0, flush=True)
k, n = len(law), ids_s.numel()
def run(ys, yh, g, tag):
    con = fn.contractions(gram, ys.reshape(-1))
    a_o, b_o, d_o = fn.out_weight(con, k, n, law, const["lam_lr"], const["eps"], yh)
    a_n, b_c, b_p, _ = fn.norm_weight(con, k, n, law, const["eta"], const["sigma_w"], const["vn"], const["lam_decay"],
                                      const["eps"], gram["hh_diag"], 4000, g, yh)
    r = dict(a_out=float(a_o.mean()), b_out=float(b_o.mean()), a_norm=float(a_n.mean()),
             b_norm=float((b_c + b_p).mean()), b_coh=float(b_c.mean()), D=d_o["D"])
    r["k_out"], r["k_norm"] = r["b_out"] / r["a_out"], r["b_norm"] / r["a_norm"]
    print(tag, json.dumps({x: round(v, 5) for x, v in r.items()}), flush=True)
pg = torch.Generator().manual_seed(seed + 77)
perm_s = y_s.reshape(-1)[torch.randperm(n, generator=pg)].reshape(y_s.shape)
perm_h = y_h.reshape(-1)[torch.randperm(y_h.numel(), generator=pg)].reshape(y_h.shape)
iid_s = torch.multinomial(law, n, True, generator=pg).reshape(y_s.shape)
run(y_s, y_h.reshape(-1), gen, "V1 real step tgt, own held tgt (as committed)")
run(y_s, None, torch.Generator().manual_seed(1), "V2 real step tgt, held tgt integrated over pi")
run(perm_s, perm_h.reshape(-1), torch.Generator().manual_seed(2), "V3 step tgt permuted, held tgt permuted (own)")
run(perm_s, None, torch.Generator().manual_seed(3), "V4 step tgt permuted, held integrated")
run(iid_s, None, torch.Generator().manual_seed(4), "V5 step tgt iid from law, held integrated")
# input-structure diagnostics
fs = ids_s.reshape(-1); fh = ids_h.reshape(-1)
cnt = torch.bincount(fs, minlength=k)[fh]
print("text held absent frac", float((cnt == 0).float().mean()), "distinct step prefixes", info["distinct_step_prefixes"])
print("bigram (held id, held tgt) seen in step frac", float(np.mean([((ids_s.reshape(-1) == a) & (y_s.reshape(-1) == b)).any().item() for a, b in zip(fh[:2000].tolist(), y_h.reshape(-1)[:2000].tolist())])))
