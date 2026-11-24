"""Round-2 numerics: round 1's shipped-path harness (TRAIN/common.py) with a pluggable data source and schedule knobs."""
import sys
sys.path.insert(0, "<scratch>/work/TRAIN")
from common import *          # noqa: F401,F403  (plan, arms, RunConfig, windows, evaluate, _schedule, _ema_update, _swap)
from common import SEQ, windows, _schedule, _ema_update, _swap, evaluate, plan, arms, RunConfig
import numpy as np
import torch
import torch.nn.functional as F

V = 50304
UNIGRAM = "<scratch>/work/DATA/unigram.npy"


def cfg2(width, log2_lr, seed, batch, steps, head_dim, warmup_frac=None, ema_halflife=None):
    c = plan.config("dense", "engine", width, log2_lr, seed)
    tok = steps * batch * SEQ
    c.update(seq=SEQ, head_dim=head_dim, batch_seqs=batch, tokens=tok, micro_seqs=batch, compile=False,
             reference={"batch_seqs": batch, "tokens": tok, "trace_seqs": 1}, name=f"cpu-d{width}-lr{log2_lr:g}-s{seed}")
    if warmup_frac is not None:
        c["warmup_frac"] = warmup_frac
    if ema_halflife is not None:
        c["ema_halflife"] = ema_halflife
    return RunConfig(**c)


def data_fn(mode):
    """(rng, count, val) -> (x, y). real: FineWeb windows; uniform: iid uniform ids and independent uniform targets;
    shuffle: real ids, targets permuted over all positions of the batch."""
    if mode == "real":
        return lambda rng, n, val=False: windows(rng, n, val)
    if mode == "uniform":
        def f(rng, n, val=False):
            return (torch.from_numpy(rng.integers(0, V, size=(n, SEQ))),
                    torch.from_numpy(rng.integers(0, V, size=(n, SEQ))))
        return f
    if mode == "shuffle":
        def f(rng, n, val=False):
            x, y = windows(rng, n, val)
            perm = torch.from_numpy(rng.permutation(y.numel()))
            return x, y.flatten()[perm].view_as(y)
        return f
    raise ValueError(mode)


FROZEN_CHECK = {}


def train2(cfg, steps, stop, data, data_seed, callback=None, val=None, freeze=None):
    """Round 1's loop (release _schedule / AdamW groups / _ema_update) up to step ``stop`` of a ``steps`` schedule.
    callback(t, model) sees the weights after t optimizer steps. Returns (model, losses, sched, ema_loss, raw_loss)."""
    model, groups, info = arms.build(cfg, fast=True)
    frozen = {}
    if freeze is not None:   # NUM3 switch: requires_grad_(False) before the optimizer is built; AdamW skips grad-None params
        p = dict(model.named_parameters())[freeze]
        p.requires_grad_(False)
        frozen = {"name": freeze, "before": p.detach().clone(), "param": p,
                  "group": [{k: v for k, v in g.items() if k != "params"} for g in groups if any(q is p for q in g["params"])]}
    opt = torch.optim.AdamW(groups)
    init_lrs = [g["lr"] for g in opt.param_groups]
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    ema = {n: p.detach().float().clone() for n, p in params.items()}
    decay = 2 ** (-1 / cfg.ema_halflife)
    rng = np.random.default_rng(data_seed)
    losses, sched = [], []
    for step in range(stop):
        if callback is not None:
            callback(step, model)
        s = _schedule(step, steps, cfg.warmup_frac, cfg.final_lr_frac)
        sched.append(s)
        for g, l0 in zip(opt.param_groups, init_lrs):
            g["lr"] = l0 * s
        opt.zero_grad(set_to_none=True)
        x, y = data(rng, cfg.batch_seqs)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            return model, losses, sched, float("nan"), float("nan")
        loss.backward()
        opt.step()
        _ema_update(ema, params, decay)
        losses.append(float(loss))
    if callback is not None:
        callback(stop, model)
    if frozen:
        FROZEN_CHECK.clear()
        FROZEN_CHECK.update({"name": frozen["name"], "group": str(frozen["group"]),
                            "bit_identical": bool(torch.equal(frozen["before"], frozen["param"].detach())),
                            "requires_grad": frozen["param"].requires_grad, "grad_is_none": frozen["param"].grad is None,
                            "in_opt_state": frozen["param"] in opt.state})
    ema_loss = raw_loss = None
    if val is not None:
        raw_loss = evaluate(model, val)
        _swap(params, ema)
        ema_loss = evaluate(model, val)
        _swap(params, ema)
    return model, losses, sched, ema_loss, raw_loss
