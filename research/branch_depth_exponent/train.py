"""One run of the branch-factor scan (PREREGISTRATION.md) with the assumption probes; appends a JSON line to OUT.

    python research/branch_depth_exponent/train.py OUT MODEL DEPTH LOG2_LR K SEED --steps N [--delta D]

The engine's init, groups and coefficients at DEPTH (`attnres_depth/run.build`, engine arm), with the branch outputs'
(wo, w2) init and lr x 2^(K + D log2(DEPTH / 4)): D = 0 is the engine arm, D != 0 the control arm (declared exponent
engine + D). Probes on a fixed batch at fixed fractions of training: depth-read weights and source correlations
(attnres), the final hidden state's relative change, each block's write against its input (the mean of the stack it
reads, or the stream), and the coherence of the blocks' changes over depth.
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
from run import BATCH, BRANCH_OUTPUTS, SEQ, build, depth_exponent, engine, evaluate, python_source, schedule  # noqa: E402
from tensor_engine.primitives.depth_read import KEY_EPS, source_keys, source_values  # noqa: E402

L0 = 4
CHECKPOINTS = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)
PROBE = 8               # probe batch size
SHIPPED_READ = models.depth_read


class Probe:
    """Records every depth read's weights and sources, and each block's written change, during probe forwards."""

    def __init__(self, net):
        self.on, self.reads, self.writes, self.inputs, self.final = False, [], [], [], None
        net.norm.register_forward_pre_hook(lambda m, a: setattr(self, "final", a[0].detach()) if self.on else None)
        for block in net.blocks:
            block.register_forward_hook(self.block_hook)

    def read(self, stack, query, partial=None):
        out = SHIPPED_READ(stack, query, partial)
        if self.on:
            values = source_values(stack, partial).detach()
            keys = source_keys(values, (3,), KEY_EPS)
            alpha = torch.softmax((keys * query.detach()).sum(3), dim=2)
            self.reads.append((alpha, keys, values, out.detach()))
        return out

    def block_hook(self, module, args, out):
        if self.on:     # what the block writes (the pushed entry, or the branch sum added to the stream) and its input
            attnres = isinstance(module, models.AttnResBlock)
            self.writes.append(out[:, :, -1] if attnres else out - args[0])
            self.inputs.append(args[0].mean(2) if attnres else args[0])


def read_stats(reads):
    """Per depth read with n >= 2 sources: n x mean-token max weight, normalised entropy, n x weight on the newest
    source, mean pairwise source cosine, read RMS over mean source RMS (uniform weights: sqrt(1/n + (1 - 1/n) cos))."""
    rows = []
    for alpha, keys, values, out in reads:
        n = alpha.shape[-1]
        if n < 2:
            continue
        ent = -(alpha * alpha.clamp_min(1e-30).log()).sum(-1) / math.log(n)
        gram = torch.einsum("btsd,btud->btsu", keys, keys) / keys.shape[-1]
        cos = (gram.sum((-1, -2)) - gram.diagonal(dim1=-2, dim2=-1).sum(-1)) / (n * (n - 1))
        rows.append({"n": n, "conc": (n * alpha.amax(-1)).mean().item(), "entropy": ent.mean().item(),
                     "newest": (n * alpha[..., -1]).mean().item(), "cos": cos.mean().item(),
                     "read_over_source": out.pow(2).mean().sqrt().item() / values.pow(2).mean((0, 1, 3)).sqrt().mean().item()})
    return rows


def coherence(changes):
    """|sum of the blocks' changes| / sum of |changes|: 1 coherent, 1 / sqrt(L) independent; and the mean pairwise
    cosine of the changes (flattened over the probe batch)."""
    flat = torch.stack([c.flatten() for c in changes])
    norms = flat.norm(dim=1)
    unit = flat / norms.clamp_min(1e-30)[:, None]
    gram = unit @ unit.T
    n = len(changes)
    return {"sum_ratio": (flat.sum(0).norm() / norms.sum()).item(),
            "pair_cos": ((gram.sum() - gram.diagonal().sum()) / max(1, n * (n - 1))).item()}


def cosine(a, b):
    """Mean per-token cosine of two (batch, positions, features) tensors."""
    return F.cosine_similarity(a, b, dim=-1).mean().item()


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
    exponents = {depth_exponent(getattr(r, f)) for n, r in rules.items() if n.endswith(BRANCH_OUTPUTS) for f in ("init_std", "lr")}
    assert len(exponents) == 1, f"branch outputs' init and lr depth exponents differ: {exponents}"
    data = python_source()
    data.seq, data.eval_windows = SEQ, 256
    branch = a.k + a.delta * math.log2(a.depth / L0)
    net, opt, _ = build(traced, rules, attnres, "engine", a.depth, a.log2_lr, a.seed, branch)
    probe = Probe(net)
    models.depth_read = probe.read
    (probe_x,), _ = data.batch(torch.Generator().manual_seed(999), PROBE)
    marks = {round(f * a.steps) for f in CHECKPOINTS}
    base = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator().manual_seed(1000 + a.seed)
    start, train, status, probes, init = time.time(), [], "complete", [], None

    def take(t):
        nonlocal init
        probe.on, probe.reads, probe.writes, probe.inputs = True, [], [], []
        with torch.no_grad():
            net(probe_x)
        probe.on = False
        if init is None:
            init = (probe.final, probe.writes)
        final, writes = probe.final, probe.writes
        row = {"step": t, "final_change": ((final - init[0]).pow(2).mean() / init[0].pow(2).mean()).sqrt().item(),
               "write_coherence": coherence([w - w0 for w, w0 in zip(writes, init[1])]) if t else None,
               "write_input_cos": sum(cosine(w, x) for w, x in zip(writes, probe.inputs)) / len(writes),
               "reads": read_stats(probe.reads)}
        probes.append(row)

    for t in range(a.steps + 1):
        if t in marks:
            take(t)
        if t == a.steps:
            break
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * schedule(t, a.steps)
        (x,), y = data.batch(gen, BATCH)
        loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            status = "diverged"
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        train.append(loss.item())
    done = status == "complete"
    row = {"model": a.model, "engine_exponent": float(exponents.pop()), "depth": a.depth, "log2_lr": a.log2_lr, "k": a.k, "delta": a.delta, "seed": a.seed,
           "steps": a.steps, "status": status, "secs": round(time.time() - start, 1),
           "train_last50": sum(train[-50:]) / max(1, len(train[-50:])) if done else None,
           "val": evaluate(net, data, "val") if done else None,
           "test": evaluate(net, data, "test") if done else None, "probes": probes}
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k != "probes"}))


if __name__ == "__main__":
    main()
