"""Part A: kernel numbers along one Engine-arm training run on real text (CPU shape)."""
import json, math, sys, time
from common import *
from kernels import *

width = int(sys.argv[1])
steps = int(sys.argv[2])            # the schedule's length
stop = int(sys.argv[3])             # train up to this step
probe_ts = [int(v) for v in sys.argv[4].split(",")]
log2_lr = float(sys.argv[5])
out = sys.argv[6]
BATCH, BIG, HELD = 8, 32, 8
DELTAS = (1, 4, 16, 64)
M2_BATCHES = 4
m2_times = sorted({t + d for t in probe_ts for d in DELTAS if t + d <= stop} | set(probe_ts))
cfg = cfg_for(width, log2_lr, 1, BATCH, steps)
val = windows(np.random.default_rng(12345), 128, val=True)
head_rows = torch.from_numpy(np.random.default_rng(7).choice(50304, HEAD_ROWS, replace=False))
stored = {}
result = {"config": {"width": width, "steps": steps, "stop": stop, "log2_lr": log2_lr, "batch": BATCH, "big": BIG,
                     "heldout_seqs": HELD, "seq": SEQ, "head_dim": cfg.head_dim, "ema_halflife": cfg.ema_halflife},
          "probes": {}, "m2": {}, "rho2_track": {}, "train_loss": []}
t0 = time.time()


def save():
    json.dump(result, open(out, "w"), indent=1)


def callback(step, model, opt):
    if step not in m2_times:
        return
    t = time.time()
    cap = Capture(model, head_rows)
    rng = np.random.default_rng(1000 + step)
    G1, X1, D1, sm1 = batch_grad(model, cap, rng, BATCH)
    G2, _, _, _ = batch_grad(model, cap, rng, BATCH)
    extra = [batch_grad(model, cap, rng, BATCH)[0] for _ in range(M2_BATCHES - 2)]
    cap.pop()
    gs = [G1, G2, *extra]
    gsum = {k: sum(g[k] for g in gs) for k in G1}
    sq = {k: sum(float((g[k] ** 2).sum()) for g in gs) for k in G1}
    K = len(gs)
    # unbiased <Gbar, Gbar> from distinct-batch pairs; one batch's <G,G> = mean ||g_i||^2
    self_dot = {k: (float((gsum[k] ** 2).sum()) - sq[k]) / (K * (K - 1)) for k in G1}
    result["rho2_track"][step] = {k: self_dot[k] / (sq[k] / K - self_dot[k]) for k in G1}
    for t_base, (bsum, bself, bK) in stored.items():
        delta = step - t_base
        if delta in DELTAS:
            row = {}
            for k in G1:
                cross = float((bsum[k] * gsum[k]).sum()) / (bK * K)
                a, b = bself[k], self_dot[k]
                row[k] = {"cross": cross, "self_t": a, "self_tD": b,
                          "corr": cross / math.sqrt(a * b) if a > 0 and b > 0 else math.nan}
            result["m2"][f"{t_base}+{delta}"] = row
    del extra, gs
    if step in probe_ts:
        stored[step] = (gsum, self_dot, K)
        Xh = heldout_inputs(model, cap, rng, HELD)
        rows = {k: stats_for(k, G1[k], G2[k], X1[k], D1[k], Xh[k]) for k in G1}
        del X1, D1, Xh
        G1 = G2 = None
        Gb1, Xb1, Db1, smb = batch_grad(model, cap, rng, BIG)
        Gb2, _, _, _ = batch_grad(model, cap, rng, BIG)
        Xhb = heldout_inputs(model, cap, rng, BIG)
        big = {k: stats_for(k, Gb1[k], Gb2[k], Xb1[k], Db1[k], Xhb[k]) for k in Gb1}
        del Gb1, Gb2, Xb1, Db1, Xhb
        result["probes"][step] = {"batch": rows, "big": big, "softmax": softmax_stats(sm1),
                                  "softmax_big": softmax_stats(smb)}
        # keep only base gradients still needed for later deltas
        for tb in list(stored):
            if all(tb + d > stop or tb + d <= step for d in DELTAS) and tb != step:
                del stored[tb]
    cap.close()
    print(f"probe t={step} {time.time()-t:.1f}s (elapsed {time.time()-t0:.0f}s)", flush=True)
    save()


class Stop(Exception):
    pass


def cb(step, model, opt):
    callback(step, model, opt)
    if step >= stop and stop < steps:
        raise Stop


try:
    model, opt, ema, losses, ema_loss = train(cfg, steps, val, data_seed=1, callback=cb, log_every=16)
    result["ema_val_loss"] = ema_loss
    result["train_loss"] = losses
except Stop:
    pass
result["wall_s"] = time.time() - t0
save()
print("done", result.get("ema_val_loss"), result["wall_s"])
