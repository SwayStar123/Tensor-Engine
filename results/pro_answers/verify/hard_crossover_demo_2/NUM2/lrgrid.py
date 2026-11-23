"""Task C: final validation loss (EMA and raw weights) of the Engine arm over a quarter-octave base-lr grid.
Rows appended to C/C.jsonl. Within a seed every lr shares the init (cfg seed) and the data order (data_seed = seed).
A seed whose EMA curve has its minimum at a grid edge gets up to two extra points beyond that edge.

    python lrgrid.py WIDTH "SEEDS" "LOG2_LRS"
"""
import json, os, sys, time
from num_common import *
from num_common import cfg2, data_fn, train2

width = int(sys.argv[1])
seeds = [int(s) for s in sys.argv[2].split()]
grid = [float(v) for v in sys.argv[3].split()]
STEPS, BATCH, HEAD_DIM, EMA_HL, VAL = 128, 8, 16, 8, 256
OUT = "C/C.jsonl"
val = windows(np.random.default_rng(4242), VAL, val=True)
data = data_fn("real")


def rows():
    if not os.path.exists(OUT):
        return []
    return [json.loads(l) for l in open(OUT)]


def run(lr, seed):
    if any(r["width"] == width and r["log2_lr"] == lr and r["seed"] == seed for r in rows()):
        return
    t = time.time()
    cfg = cfg2(width, lr, seed, BATCH, STEPS, HEAD_DIM, ema_halflife=EMA_HL)
    model, losses, sched, ema_loss, raw_loss = train2(cfg, STEPS, STEPS, data, data_seed=seed, val=val)
    row = {"width": width, "log2_lr": lr, "seed": seed, "steps": STEPS, "batch": BATCH, "seq": SEQ, "head_dim": HEAD_DIM,
           "ema_halflife": EMA_HL, "warmup_steps": max(1, round(STEPS * cfg.warmup_frac)), "val_windows": VAL,
           "ema_val_loss": ema_loss, "raw_val_loss": raw_loss, "train_last8": float(np.mean(losses[-8:])),
           "wall_s": time.time() - t}
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(row, flush=True)


for seed in seeds:
    for lr in grid:
        run(lr, seed)
    for _ in range(2):
        curve = sorted((r["log2_lr"], r["ema_val_loss"]) for r in rows() if r["width"] == width and r["seed"] == seed)
        xs, ys = zip(*curve)
        i = int(np.nanargmin(ys))
        if 0 < i < len(xs) - 1:
            break
        run(xs[0] - 0.25 if i == 0 else xs[-1] + 0.25, seed)
