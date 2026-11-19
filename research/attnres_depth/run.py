"""One training run per (model, arm, depth, log2 base lr, seed); appends a JSON line to OUT.

    python research/attnres_depth/run.py OUT MODEL ARM DEPTH LOG2_LR SEED [--steps N]

MODEL attnres | prenorm (`models.Net`), ARM engine | completep | mup (PREREGISTRATION.md). Every arm starts from the
engine's own init, groups and coefficients at the traced depth and rescales init, lr and eps by (L/L0)^(e_arm - e_engine)
per parameter, so all arms coincide at L0 = 4 and differ only in their depth exponents.
"""
import argparse
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from experiments.xarch_common import python_source  # noqa: E402
from models import Net  # noqa: E402
from tensor_engine import ADAM, EngineOptimizer, MultiplierFree, derive_for, parameterize, trace  # noqa: E402

WIDTH, L0, BATCH, SEQ, EPS, BETAS, WARMUP = 64, 4, 32, 64, 1e-8, (0.9, 0.99), 0.05
BRANCH_OUTPUTS = ("mixer.wo.weight", "mlp.w2.weight")      # the matrices that write into the stream / partial sum
FIELDS = ("init_std", "lr", "eps")


def engine(attnres: bool):
    torch.manual_seed(0)
    traced = trace(lambda width, depth: Net(width, depth, attnres), lambda m: (torch.randint(0, 256, (2, SEQ)),), None,
                   {"idx": "BT"}, axes={"width": (WIDTH, 2 * WIDTH), "depth": (1, 2)})
    derivation = derive_for(traced.graph, ADAM)
    # a depth stack's reads fade as L^-1 at a fixed embedding: their norms' inputs are reported degenerate along depth
    unexpected = [u for u in derivation.unresolved if u not in derivation.degenerate_issues() or "ray depth=1" not in u]
    assert not unexpected, unexpected
    return traced, parameterize(derivation, ADAM, MultiplierFree())


def depth_exponent(mono) -> Fraction:
    return Fraction(0) if mono is None else Fraction(mono.get("depth"))


def arm_exponents(arm: str, name: str, rule) -> dict:
    """Depth exponent per coefficient. engine: derived; mup: none; completep: CompleteP alpha = 1 (Table 1,
    `docs/papers/completep.md` 4.1) with the branch multiplier m_L^-1 folded into the branch-output matrices (init,
    lr x L^-1; eps x L^-1 / L^-1 = 1), eps m_L^-1 on every other parameter inside a block, nothing elsewhere."""
    if arm == "engine":
        return {f: depth_exponent(getattr(rule, f)) for f in FIELDS}
    if arm == "mup" or not name.startswith("blocks."):
        return dict.fromkeys(FIELDS, Fraction(0))
    if name.endswith(BRANCH_OUTPUTS):
        return {"init_std": Fraction(-1), "lr": Fraction(-1), "eps": Fraction(0)}
    return {"init_std": Fraction(0), "lr": Fraction(0), "eps": Fraction(-1)}


def build(traced, rules, attnres, arm, depth, log2_lr, seed, branch=0.0):
    torch.manual_seed(seed)
    net = Net(WIDTH, depth, attnres)
    scale = {"width": WIDTH, "depth": depth}
    traced.init_(net, rules, scale)
    groups = [g for g in traced.param_groups(net, rules, scale, 2.0 ** log2_lr, EPS, optimizer=ADAM, base_betas=BETAS)
              if g["params"][0].requires_grad]
    factors = {}
    with torch.no_grad():
        for g in groups:
            rule = rules[traced.engine_name(g["name"])]
            own, ref = arm_exponents(arm, g["name"], rule), arm_exponents("engine", g["name"], rule)
            f = {k: (depth / L0) ** float(own[k] - ref[k]) for k in FIELDS}
            if g["name"].endswith(BRANCH_OUTPUTS):       # the post-hoc branch scan: init and lr x 2^branch
                f["init_std"] *= 2.0 ** branch
                f["lr"] *= 2.0 ** branch
            g["params"][0].mul_(f["init_std"])
            g["lr"] *= f["lr"]
            g["eps"] *= f["eps"]
            factors[g["name"]] = {k: str(own[k]) for k in FIELDS}
    return net, EngineOptimizer(groups), factors


def second_moment(state: dict):
    """Adam's v in a parameter's (nested) transform state."""
    for key, value in state.items():
        if key == "v" and torch.is_tensor(value):
            return value
        if isinstance(value, dict) and (found := second_moment(value)) is not None:
            return found
    return None


def schedule(t: int, steps: int) -> float:
    w = max(1, int(WARMUP * steps))
    return (t + 1) / w if t < w else 0.5 * (1 + math.cos(math.pi * (t - w) / max(1, steps - w)))


@torch.no_grad()
def evaluate(net, data, split: str) -> float:
    total, count = 0.0, 0
    for (x,), y in data.eval_batches(split, size=64):
        total += F.cross_entropy(net(x).flatten(0, 1), y.flatten(), reduction="sum").item()
        count += y.numel()
    return total / count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("model", choices=("attnres", "prenorm"))
    p.add_argument("arm", choices=("engine", "completep", "mup"))
    p.add_argument("depth", type=int)
    p.add_argument("log2_lr", type=float)
    p.add_argument("seed", type=int)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--branch", type=float, default=0.0, help="post-hoc: branch-output init and lr x 2^branch")
    a = p.parse_args()
    torch.set_num_threads(1)
    attnres = a.model == "attnres"
    traced, rules = engine(attnres)
    data = python_source()
    data.seq, data.eval_windows = SEQ, 256
    net, opt, factors = build(traced, rules, attnres, a.arm, a.depth, a.log2_lr, a.seed, a.branch)
    base = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator().manual_seed(1000 + a.seed)
    start, train, status = time.time(), [], "complete"
    for t in range(a.steps):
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
    # Adam's RMS sqrt(v) per group at the end against its eps (a group with zero gradient makes it huge: see eps_check.py)
    eps_ratio = max(g["eps"] / (second_moment(opt.state[q]).mean().sqrt().item() + 1e-30)
                    for g in opt.param_groups for q in g["params"])
    row = {"model": a.model, "arm": a.arm, "depth": a.depth, "log2_lr": a.log2_lr, "seed": a.seed, "branch": a.branch,
           "steps": a.steps,
           "status": status, "secs": round(time.time() - start, 1),
           "train_last50": sum(train[-50:]) / max(1, len(train[-50:])) if status == "complete" else None,
           "val": evaluate(net, data, "val") if status == "complete" else None,
           "test": evaluate(net, data, "test") if status == "complete" else None,
           "max_eps_over_rms_sqrt_v": eps_ratio, "exponents": factors}
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k != "exponents"}))


if __name__ == "__main__":
    main()
