"""CPU-shape analogue of the demo's dense Engine arm (built through experiments.release.arms)."""
import math, json, os, sys, time
sys.path.insert(0, "/home/user/Tensor-Engine")
import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import replace
from experiments.demos import plan
from experiments.release import arms
from experiments.release.config import RunConfig
from experiments.release.train import _schedule, _ema_update, _swap

torch.set_num_threads(2)

# Deviation: the trace's graph-equals-model check (float64 double-backward at vocab 50304) exceeds the 5 GB cap, so the
# derivation at vocab 50304 runs with check=False; check_trace.py runs the same check at a reduced vocab instead.
_trace = arms.trace
def _trace_nocheck(*a, **k):
    k.setdefault("check", os.environ.get("TRACE_CHECK", "0") == "1")
    return _trace(*a, **k)
arms.trace = _trace_nocheck
DATA = "<scratch>/work/DATA/tokens.npy"
SEQ = 128
HOLD = 2_000_000
TRACE_SEQS = 1    # the engine trace's example sequences (the demo: 8 at S=1024); memory only
_tok = None


def tokens():
    global _tok
    if _tok is None:
        _tok = np.load(DATA, mmap_mode="r")
    return _tok


def windows(rng, count, val=False):
    t = tokens()
    n = len(t)
    lo, hi = (n - HOLD, n - SEQ - 2) if val else (0, n - HOLD - SEQ - 2)
    offs = rng.integers(lo, hi, size=count)
    w = np.stack([np.asarray(t[o:o + SEQ + 1], dtype=np.int64) for o in offs])
    w = torch.from_numpy(w)
    return w[:, :-1], w[:, 1:]


def cfg_for(width, log2_lr, seed, batch, steps, head_dim=64):
    c = plan.config("dense", "engine", width, log2_lr, seed)
    tok = steps * batch * SEQ
    c.update(seq=SEQ, head_dim=head_dim, batch_seqs=batch, tokens=tok, micro_seqs=batch, compile=False,
             reference={"batch_seqs": batch, "tokens": tok, "trace_seqs": TRACE_SEQS}, name=f"cpu-d{width}-lr{log2_lr:g}-s{seed}")
    return RunConfig(**c)


def build(cfg):
    model, groups, info = arms.build(cfg, fast=True)
    return model, groups, info


@torch.no_grad()
def evaluate(model, val_windows):
    x, y = val_windows
    tot = 0.0
    model.eval()
    for i in range(0, len(x), 16):
        lg = model(x[i:i + 16])
        tot += float(F.cross_entropy(lg.flatten(0, 1), y[i:i + 16].flatten(), reduction="sum"))
    model.train()
    return tot / y.numel()


def train(cfg, steps, val_windows, data_seed, callback=None, log_every=0):
    """The release loop's schedule, AdamW groups and weight EMA (half-life steps/16), fp32 on CPU."""
    model, groups, info = build(cfg)
    opt = torch.optim.AdamW(groups)
    init_lrs = [g["lr"] for g in opt.param_groups]
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    ema = {n: p.detach().float().clone() for n, p in params.items()}
    decay = 2 ** (-1 / cfg.ema_halflife)
    rng = np.random.default_rng(data_seed)
    losses = []
    for step in range(steps):
        if callback is not None:
            callback(step, model, opt)
        s = _schedule(step, steps, cfg.warmup_frac, cfg.final_lr_frac)
        for g, l0 in zip(opt.param_groups, init_lrs):
            g["lr"] = l0 * s
        opt.zero_grad(set_to_none=True)
        x, y = windows(rng, cfg.batch_seqs)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            return model, opt, ema, losses, float("nan")
        loss.backward()
        opt.step()
        _ema_update(ema, params, decay)
        losses.append(float(loss))
        if log_every and (step + 1) % log_every == 0:
            print(f"step {step+1} loss {float(loss):.4f}", flush=True)
    if callback is not None:
        callback(steps, model, opt)
    _swap(params, ema)
    ema_loss = evaluate(model, val_windows)
    _swap(params, ema)
    return model, opt, ema, losses, ema_loss


def _watchdog(cap_gb=4.8):
    import threading
    def run():
        while True:
            with open("/proc/self/status") as f:
                rss = next(int(l.split()[1]) for l in f if l.startswith("VmRSS")) / 2**20
            if rss > cap_gb:
                print(f"WATCHDOG: RSS {rss:.2f} GB > cap, exiting", flush=True)
                import faulthandler; faulthandler.dump_traceback(all_threads=True)
                os._exit(3)
            time.sleep(0.5)
    threading.Thread(target=run, daemon=True).start()


_watchdog()
