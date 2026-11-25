"""tok.weight's limit a, b on one real-token batch (FineWeb-Edu GPT-2 ids, the measured stream): rows step rows (256)
and held held rows (1), random windows of 33 tokens (inputs w[:-1], targets w[1:]); or, with --uniform, the arm (d)
probe's law (uniform ids, Zipf targets). S1 S2 S3: draws per layer of joint.ab's passes; --mc: the MC seed (default:
the batch seed). Saves per held row (a, b, a_real); x (float32) to x/. Usage: run_real.py seed S1 S2 S3 [--uniform] [--mc=SEED] [rows [held]]"""
import json, math, resource, sys, time
import numpy as np
import torch
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_real.d")
import joint as J
import limit_tok as L
torch.set_num_threads(1)
DATA = "/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d/data"
HERE = "/home/user/wt-tok/results/pro_answers/kappa_tok_real.d"
P, K = 32, 50304
seed, s1, s2, s3 = map(int, sys.argv[1:5])
uniform = "--uniform" in sys.argv
rest = [a for a in sys.argv[5:] if not a.startswith("--")]
mc = int(next((a[5:] for a in sys.argv if a.startswith("--mc=")), seed))
rows = int(rest[0]) if rest else 256
held = int(rest[1]) if len(rest) > 1 else 1
gen = torch.Generator().manual_seed(seed)
if uniform:
    w = 1 / torch.arange(1, K + 1, dtype=torch.float64)
    law = w / w.sum()
    ids = torch.randint(0, K, (rows + held, P), generator=gen)
    y = torch.multinomial(law, (rows + held) * P, True, generator=gen).view(rows + held, P)
else:
    counts = np.load(f"{DATA}/counts.npy").astype(np.float64)
    law = torch.tensor(counts / counts.sum())
    stream = np.load(f"{DATA}/stream.npy", mmap_mode="r")
    starts = torch.randint(0, len(stream) - P - 1, (rows + held,), generator=gen).tolist()
    win = torch.from_numpy(np.stack([np.asarray(stream[s:s + P + 1], dtype=np.int64) for s in starts]))
    ids, y = win[:, :-1], win[:, 1:]
t0 = time.time()
r = J.ab(ids[:rows], y[:rows], ids[rows:], law, L.Arch(), (s1, s2, s3), mc, held_targets=y[rows:],
         log=lambda s: print(s, flush=True))
counts = [d["count"] for d in r["detail"].values()]
info = {"seed": seed, "mc_seed": mc, "samples": [s1, s2, s3], "law": "uniform ids, Zipf targets" if uniform else "real text",
        "rows": rows, "held": held, "a": r["a"], "b": r["b"], "kappa": r["b"] / r["a"], "a_real": r["a_real"],
        "coincident_ids": len(counts), "coincident_held_positions": int(sum((ids[rows:] == v).sum() for v in r["detail"])),
        "step_occurrences": int(sum(counts)), "time": r["time"], "total_s": time.time() - t0,
        "max_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20}
print(json.dumps(info), flush=True)
tag = f"{'uniform' if uniform else 'real'}_{rows}x{held}_{seed}_{mc}_{s1}_{s2}_{s3}"
torch.save({**info, "per_row": r["per_row"], "detail": r["detail"]}, f"{HERE}/run_{tag}.pt")
torch.save({"x": r["x"].float(), "labels": r["labels"]}, f"{HERE}/x/x_{tag}.pt")       # ~13 MB, not committed
