"""Part B: final EMA-weights val loss of the Engine arm over (width, base lr, seed); rows appended to a JSONL.

    python partB.py OUT.jsonl STEPS HEAD_DIM "w:lr:seed w:lr:seed ..."
"""
import json, sys, time
from common import *

out, steps, head_dim = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
jobs = [tuple(float(v) for v in j.split(":")) for j in sys.argv[4].split()]
BATCH, VAL = 8, 128
val = windows(np.random.default_rng(4242), VAL, val=True)
done = set()
if os.path.exists(out):
    for line in open(out):
        r = json.loads(line)
        done.add((r["width"], r["log2_lr"], r["seed"], r["steps"], r["head_dim"]))
for w, lr, seed in jobs:
    w, seed = int(w), int(seed)
    if (w, lr, seed, steps, head_dim) in done:
        continue
    t = time.time()
    cfg = cfg_for(w, lr, seed, BATCH, steps, head_dim)
    model, opt, ema, losses, ema_loss = train(cfg, steps, val, data_seed=seed)
    row = {"width": w, "log2_lr": lr, "seed": seed, "steps": steps, "head_dim": head_dim, "batch": BATCH,
           "seq": SEQ, "val_windows": VAL, "ema_val_loss": ema_loss,
           "final_train_loss_mean_last8": float(np.mean(losses[-8:])) if losses else None,
           "wall_s": time.time() - t}
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(row, flush=True)
    del model, opt, ema
