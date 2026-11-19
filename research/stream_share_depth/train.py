"""One run of the stream-share study (PREREG.md); appends a JSON line to OUT.

    python research/stream_share_depth/train.py OUT MODEL DEPTH LOG2_LR K SEED --steps N [--delta D]

The branch-factor scan run of `branch_depth_exponent/train.py` (engine init, groups and coefficients at DEPTH through
`attnres_depth/run.build`; wo / w2 init and lr x 2^(K + D log2(DEPTH / 4))), with the stream-composition probes on a
fixed batch (`Composition`): the embedding and branch parts of the stream the head reads, the blocks' writes and their
accumulated changes, and the per-step movement of the branch part in late windows. Probes do not touch training.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "attnres_depth")]

import models  # noqa: E402
from run import BATCH, SEQ, build, engine, evaluate, python_source, schedule  # noqa: E402
from tensor_engine.primitives.depth_read import KEY_EPS, source_keys, source_values  # noqa: E402

L0 = 4
PROBE = 8                       # probe batch size (as branch_depth_exponent)
CHECKPOINTS = (0.0, 0.25, 0.5, 1.0)
MOVE_FRACS = (0.5, 0.75, 0.9)   # late windows of per-step movement
WINDOW = 3                      # consecutive steps per window
SHIPPED_READ = models.depth_read


class Composition:
    """Captures, on probe forwards, the embedding e, the stream h the final norm reads, its branch part b = h - (e's
    share of h), and each block's write. Pre-norm: h = e + sum of writes. AttnRes: h = sum_s alpha_s v_s over the stack
    (v_0 = e), so b = h - alpha_0 e, read with the final read's own weights."""

    def __init__(self, net):
        self.net, self.on = net, False
        self.writes, self.last_read = [], None
        net.norm.register_forward_pre_hook(self.final_hook)
        for block in net.blocks:
            block.register_forward_hook(self.block_hook)

    def read(self, stack, query, partial=None):
        out = SHIPPED_READ(stack, query, partial)
        if self.on:
            values = source_values(stack, partial).detach()
            alpha = torch.softmax((source_keys(values, (3,), KEY_EPS) * query.detach()).sum(3), dim=2)
            self.last_read = alpha, values
        return out

    def block_hook(self, module, args, out):
        if self.on:
            self.writes.append((out[:, :, -1] if self.net.attnres else out - args[0]).detach())

    def final_hook(self, module, args):
        if self.on:
            self.h = args[0].detach()

    @torch.no_grad()
    def __call__(self, x):
        self.on, self.writes = True, []
        self.net(x)
        self.on = False
        e = self.net.embed(x)
        own = self.last_read[0][:, :, :1] * e if self.net.attnres else e
        return {"e": e, "h": self.h, "b": self.h - own, "writes": torch.stack(self.writes)}


def norm(t):
    return t.norm().item()


def perp(v, h):
    """v with its component along h removed, per token."""
    return v - (v * h).sum(-1, keepdim=True) / (h * h).sum(-1, keepdim=True) * h


def gram(vectors):
    """|sum|^2 and sum of |v|^2 of the rows of a (blocks, ...) tensor."""
    return {"sum_sq": vectors.sum(0).pow(2).sum().item(), "diag_sq": vectors.pow(2).sum().item()}


def composition_row(c, c0):
    """Norms of the stream's parts at a checkpoint (c) against init (c0)."""
    changes = c["writes"] - c0["writes"]
    return {"e": norm(c["e"]), "e_part": norm(c["h"] - c["b"]), "h": norm(c["h"]), "b": norm(c["b"]),
            "de": norm(c["e"] - c0["e"]),
            "b0": norm(c0["b"]), "writes_full": gram(c["writes"]), "writes_change": gram(changes),
            "writes_init": gram(c0["writes"])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("model", choices=("attnres", "prenorm"))
    p.add_argument("depth", type=int)
    p.add_argument("log2_lr", type=float)
    p.add_argument("k", type=float)
    p.add_argument("seed", type=int)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--delta", type=float, default=0.0)
    a = p.parse_args()
    torch.set_num_threads(1)
    attnres = a.model == "attnres"
    traced, rules = engine(attnres)
    data = python_source()
    data.seq, data.eval_windows = SEQ, 256
    net, opt, _ = build(traced, rules, attnres, "engine", a.depth, a.log2_lr, a.seed,
                        a.k + a.delta * math.log2(a.depth / L0))
    probe = Composition(net)
    models.depth_read = probe.read
    (probe_x,), _ = data.batch(torch.Generator().manual_seed(999), PROBE)
    marks = {round(f * a.steps): f for f in CHECKPOINTS}
    window = {round(f * a.steps) + i: f for f in MOVE_FRACS for i in range(WINDOW)}
    base = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator().manual_seed(1000 + a.seed)
    start, train, status, comp, moves = time.time(), [], "complete", {}, {}
    c0 = probe(probe_x)
    for t in range(a.steps + 1):
        if t in marks:
            comp[marks[t]] = composition_row(probe(probe_x), c0)
        if t == a.steps:
            break
        sched = schedule(t, a.steps)
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * sched
        (x,), y = data.batch(gen, BATCH)
        loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            status = "diverged"
            break
        before = probe(probe_x) if t in window else None
        opt.zero_grad()
        loss.backward()
        opt.step()
        train.append(loss.item())
        if before is not None:
            after = probe(probe_x)
            step = after["writes"] - before["writes"]
            moves.setdefault(window[t], []).append({
                "move": norm(perp(after["b"] - before["b"], before["h"])) / norm(before["h"]) / sched,
                "step_writes": gram(step)})
    done = status == "complete"
    row = {"model": a.model, "depth": a.depth, "log2_lr": a.log2_lr, "k": a.k, "delta": a.delta, "seed": a.seed,
           "steps": a.steps, "status": status, "secs": round(time.time() - start, 1),
           "train_last50": sum(train[-50:]) / max(1, len(train[-50:])) if done else None,
           "val": evaluate(net, data, "val") if done else None,
           "test": evaluate(net, data, "test") if done else None,
           "composition": comp, "moves": moves}
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k not in ("composition", "moves")}))


if __name__ == "__main__":
    main()
