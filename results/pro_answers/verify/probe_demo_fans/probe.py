"""Kernel probe along the shipped dense Engine arm at the demo shape (S 1024, B 256 x 1024 via accumulation, V 50304).

usage: probe.py WIDTH SEED STOP FULL_STEPS OUT [--micro M] [--uniform] [--check]
Trains updates 0..STOP-1 of the demo's 512-step schedule (`plan.config("dense", "engine", ...)`, `arms.build`,
`torch.optim.AdamW(groups)` as `train.py`, bf16 autocast as on the demo's GPUs). At every update t (weights after t
updates) the training batch's in-batch P_eff is recorded; at t in FULL_STEPS the fresh statistics too (a fresh batch,
a held-out batch). --uniform: the planted control, uniform ids at t = 0 only (STOP must be 0).
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from experiments.demos import plan
from experiments.release import arms
from experiments.release.config import RunConfig
from experiments.release.data import Shards, Order
from experiments.release.train import _schedule, _batch, training_loss
from stats import matrix_stats, inbatch, corr, inv

ap = argparse.ArgumentParser()
ap.add_argument("width", type=int)
ap.add_argument("seed", type=int)
ap.add_argument("stop", type=int)
ap.add_argument("full", type=lambda s: [int(v) for v in s.split(",")])
ap.add_argument("out")
ap.add_argument("--micro", type=int, default=8)
ap.add_argument("--held", type=int, default=64, help="held-out sequences per full probe")
ap.add_argument("--uniform", action="store_true")
ap.add_argument("--check", action="store_true", help="the trace's graph-equals-model check")
ap.add_argument("--trace-seqs", type=int, default=1)
ap.add_argument("--data", default="/tmp/claude-0/data/shards")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("THREADS", "4")))

LOG2_LR = plan.sweep.PROTOCOL["centres"]["llama"]["engine"]     # the Engine release centre; the proxy optimum is not run yet
c = plan.config("dense", "engine", a.width, LOG2_LR, a.seed)
c.update(compile=False, micro_seqs=a.micro, data_dir=a.data,
         reference={**c["reference"], "trace_seqs": a.trace_seqs})    # the trace example only (memory)
cfg = RunConfig(**c)
_trace = arms.trace
arms.trace = lambda *args, **kw: _trace(*args, **{**kw, "check": a.check})    # memory: the float64 check at V 50304
t0 = time.time()
model, groups, info = arms.build(cfg)
opt = torch.optim.AdamW(groups)
init_lrs = [g["lr"] for g in opt.param_groups]
steps = cfg.tokens // (cfg.batch_seqs * cfg.seq)
accum = cfg.batch_seqs // cfg.micro_seqs
train = Shards(cfg.data_dir, "train")
order = Order(train.windows(cfg.seq), cfg.seed)
FRESH0, HELD0 = 100, 180        # order batches far beyond the run's: never trained on within STOP <= 64 updates
assert a.stop <= 64
mods = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)}
result = {"config": {**vars(a), "log2_lr": LOG2_LR, "steps": steps, "batch_seqs": cfg.batch_seqs, "seq": cfg.seq,
                     "accum": accum, "groups": info["groups"], "stated": info["stated"],
                     "build_s": time.time() - t0},
          "inbatch": {}, "full": {}, "loss": {}}
print(f"built in {time.time()-t0:.0f}s; {len(mods)} linears; steps {steps}, accum {accum}", flush=True)


class Hooks:
    """Per-Linear sufficient statistics. mode 'gram': C += x^T x. With Ch set also the d^2-weighted P_x sums."""

    def __init__(self):
        self.mode, self.Ch = None, None
        self.reset()
        for name, mod in mods.items():
            mod.register_forward_hook(self._hook(name))

    def reset(self):
        self.C, self.P, self.wq, self.ws, self.sq, self.ssp = {}, {}, {}, {}, {}, {}

    def _hook(self, name):
        def fwd(mod, inp, out):
            if self.mode is None:
                return
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            n = x.shape[1]
            C = (x.T @ x).double()
            self.C[name] = self.C.get(name, 0) + C
            self.P[name] = self.P.get(name, 0) + x.shape[0]
            if self.Ch is not None and out.requires_grad:
                q = ((x @ self.Ch[name].float()) * x).sum(1) / n ** 2
                sp = (x * x).sum(1) / n
                self.sq[name] = self.sq.get(name, 0.0) + float(q.sum())
                self.ssp[name] = self.ssp.get(name, 0.0) + float(sp.sum())

                def bwd(g):
                    d2 = g.detach().reshape(-1, g.shape[-1]).float() ** 2
                    self.wq[name] = self.wq.get(name, 0) + (d2.T @ q).double()
                    self.ws[name] = self.ws.get(name, 0) + (d2.T @ sp).double()
                out.register_hook(bwd)
        return fwd


hooks = Hooks()


def inputs(batch_index):
    if a.uniform:
        g = torch.Generator().manual_seed(10_000 * a.seed + batch_index)
        ids = torch.randint(0, 50257, (cfg.batch_seqs, cfg.seq + 1), generator=g)
        return ids[:, :-1], ids[:, 1:]
    return _batch(train, order, order.global_batch(batch_index, cfg.batch_seqs), cfg.seq, "cpu")


def grads():
    return {n: m.weight.grad.detach().float().clone() for n, m in mods.items()}


def run_batch(batch_index, half_snap=False, seqs=None):
    """Forward/backward of one demo batch in micro-batches; returns (mean loss, [first-half grads] if half_snap)."""
    x, y = inputs(batch_index)
    if seqs is not None:
        x, y = x[:seqs], y[:seqs]
    k = len(x) // cfg.micro_seqs
    losses, first = [], None
    for i in range(k):
        sl = slice(i * cfg.micro_seqs, (i + 1) * cfg.micro_seqs)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss, _ = training_loss(model, model(x[sl]), y[sl])
        (loss / k).backward()
        losses.append(float(loss.detach()))
        if half_snap and i + 1 == k // 2:
            first = grads()
    return float(np.mean(losses)), first


@torch.no_grad()
def held_gram(t):
    hooks.reset()
    hooks.mode = "gram"
    x, _ = inputs(HELD0 + t)
    for i in range(0, a.held, cfg.micro_seqs):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            model(x[i:i + cfg.micro_seqs])
    hooks.mode = None
    return dict(hooks.C), dict(hooks.P)


def save():
    Path(a.out).write_text(json.dumps(result, indent=1))


for t in range(a.stop + 1):
    full = t in a.full
    ts = time.time()
    if full:
        Ch, Ph = held_gram(t)
        opt.zero_grad(set_to_none=True)
        _, F2a = run_batch(FRESH0 + t, half_snap=True)
        F2 = grads()
    hooks.reset()
    hooks.mode, hooks.Ch = "gram", (Ch if full else None)
    opt.zero_grad(set_to_none=True)
    loss, G1a = run_batch(t, half_snap=full)       # the training step's own batch: its gradient is the update's
    hooks.mode, hooks.Ch = None, None
    G = grads()
    result["loss"][t] = loss
    result["inbatch"][t] = {}
    for n in mods:
        raw_row, raw_pool = inbatch(G[n].double(), hooks.C[n])
        result["inbatch"][t][n] = {"P_eff_in_row": inv(corr(raw_row, G[n].shape[1])),
                                   "P_eff_in_pool": inv(corr(raw_pool, G[n].shape[1]))}
    if full:
        result["full"][t] = {
            n: matrix_stats(G[n].double(), hooks.C[n], hooks.P[n],
                            [h.double() for h in (G1a[n], G[n] - G1a[n], F2a[n], F2[n] - F2a[n])],
                            Ch[n], Ph[n], hooks.wq[n], hooks.ws[n], hooks.sq[n], hooks.ssp[n])
            for n in mods}
        del F2a, F2, G1a, Ch
    print(f"t={t} loss {loss:.4f} {'full ' if full else ''}{time.time()-ts:.0f}s", flush=True)
    save()
    if t == a.stop:
        break
    scale = _schedule(t, steps, cfg.warmup_frac, cfg.final_lr_frac)
    for g, l0 in zip(opt.param_groups, init_lrs):
        g["lr"] = l0 * scale
    opt.step()
print(f"done {time.time()-t0:.0f}s", flush=True)
