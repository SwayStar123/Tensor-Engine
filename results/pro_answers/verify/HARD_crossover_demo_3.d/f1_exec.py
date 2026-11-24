"""Focus 1 (executed): the shipped Engine arm (`plan.config`, `arms.build`, AdamW on the engine's groups as
`release/train.py`), float64, real text, CPU shape. On one fixed probe batch, per update t:

- the premise: the largest entry move of the embedding and of block 0's attention gain against a_t;
- block 0's token readers' input: mean share s_t against the answer's bound, top eigen-share against the worst-case
  bound of `f1_floor.py` E (so 1/P_eff <= it for any cotangent);
- control: the same two bounds read on a stream read (block 2's `w1` input), which they must not cover.

    REF_TOKENS=tokens.npy python f1_exec.py WIDTH LOG2_LR SEED BATCH SEQ STEPS
"""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../.."))
from experiments.demos import plan  # noqa: E402
from experiments.release import arms  # noqa: E402
from experiments.release.config import RunConfig  # noqa: E402
from experiments.release.train import _schedule  # noqa: E402

from f1_floor import c_adam  # noqa: E402

width, log2_lr, seed, batch, seq, steps = (int(a) for a in sys.argv[1:7])
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
data = np.load(os.environ["REF_TOKENS"], mmap_mode="r")


def windows(rng):
    offsets = rng.integers(0, len(data) - seq - 2, size=batch)
    w = torch.from_numpy(np.stack([np.asarray(data[o:o + seq + 1], dtype=np.int64) for o in offsets]))
    return w[:, :-1], w[:, 1:]


c = plan.config("dense", "engine", width, log2_lr, seed)
total = 512 * batch * seq
c.update(seq=seq, head_dim=64 if width >= 256 else 16, batch_seqs=batch, tokens=total, micro_seqs=batch, compile=False,
         reference={"batch_seqs": batch, "tokens": total, "trace_seqs": 1}, name=f"ref3-d{width}-s{seed}")
cfg = RunConfig(**c)
model, groups, _ = arms.build(cfg, fast=True)
model.double()
names = {id(p): n for n, p in model.named_parameters()}
group_of = {names[id(p)]: g for g in groups for p in g["params"]}
base = 2.0**log2_lr
tok = next(n for n in group_of if n.startswith("tok"))
gain = "blocks.0.attn_norm.weight"
reader, stream = "blocks.0.mixer.wq", "blocks.2.mlp.w1"
modules = dict(model.named_modules())
linear = {n: m for n, m in modules.items() if isinstance(m, torch.nn.Linear)}
out = {"config": dict(width=width, log2_lr=log2_lr, seed=seed, batch=batch, seq=seq),
       "lr_over_base": {tok: group_of[tok]["lr"] / base, gain: group_of[gain]["lr"] / base},
       "lr_times_fan_in_over_base": sorted({round(group_of[n + ".weight"]["lr"] * m.in_features / base, 6)
                                            for n, m in linear.items()}),
       "betas": sorted({tuple(g["betas"]) for g in groups}), "weight_decay": {tok: group_of[tok]["weight_decay"],
                                                                             gain: group_of[gain]["weight_decay"]},
       "steps": []}
seen = {}
for name in (reader, stream):
    modules[name].register_forward_hook(
        lambda _m, i, _o, name=name: seen.__setitem__(name, i[0].detach().reshape(-1, i[0].shape[-1])))


def shares(x):
    """(mean share, top eigen-share) of the probe batch's inputs x (uses x n): the Gram's 1'S1/(P tr S), lambda_max/tr."""
    cov = x.T @ x
    mean = x.sum(0)
    return float(mean @ mean / (len(x) * cov.trace())), float(torch.linalg.eigvalsh(cov)[-1] / cov.trace())


rng = np.random.default_rng(1000 + seed)
probe = windows(np.random.default_rng(seed))[0]
optimizer = torch.optim.AdamW(groups)
rates = [g["lr"] for g in groups]
start = {n: dict(model.named_parameters())[n].detach().clone() for n in (tok, gain)}
rows = torch.linalg.norm(start[tok], dim=1) / math.sqrt(width)
weight = torch.bincount(probe.flatten(), minlength=len(rows)).double() / probe.numel()
decay = {tok: 1.0, gain: 1.0}
moved = {tok: 0.0, gain: 0.0}    # a_t per parameter: the summed lr times Adam's per-coordinate bound
for t in range(steps + 1):
    with torch.no_grad():
        model(probe)
    s, lam = shares(seen[reader])
    s2, lam2 = shares(seen[stream])
    if t == 0:
        s0, lam0 = s, lam
    a, a_gain = moved[tok], moved[gain]
    b = a / (rows * decay[tok])
    spread = float((weight * b * b / (1 - b)).sum().sqrt()) if float(b[weight > 0].max()) < 1 else math.inf
    ratio = (decay[gain] + a_gain) / (decay[gain] - a_gain) if a_gain < decay[gain] else math.inf
    moves = {n: float((dict(model.named_parameters())[n].detach() - decay[n] * start[n]).abs().max()) for n in (tok, gain)}
    row = {"t": t, "a": a, "a_gain": a_gain, "move_tok": moves[tok], "move_gain": moves[gain], "s": s,
           "s_bound": ((math.sqrt(s0) + 2 * a) * (1 + a) / (1 - a)) ** 2 if a < 1 else math.inf,
           "lam": lam, "lam_bound": (ratio * (math.sqrt(lam0) + spread)) ** 2,
           "stream_s": s2, "stream_lam": lam2}
    out["steps"].append(row)
    print(json.dumps(row), file=sys.stderr, flush=True)
    if t == steps:
        break
    x, y = windows(rng)
    scale = _schedule(t, 512, cfg.warmup_frac, cfg.final_lr_frac)
    for g, lr in zip(optimizer.param_groups, rates):
        g["lr"] = lr * scale
    model.zero_grad(set_to_none=True)
    torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
    optimizer.step()
    for n in decay:    # the group's lr is the scheduled one here
        moved[n] += group_of[n]["lr"] * c_adam(t + 1)
        decay[n] *= 1 - group_of[n]["lr"] * group_of[n]["weight_decay"]
print(json.dumps(out))
