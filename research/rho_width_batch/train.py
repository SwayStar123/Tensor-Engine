"""One run of the rho study (PREREG.md); appends a JSON line to OUT.

    python research/rho_width_batch/train.py OUT OPT WIDTH DEPTH BATCH LOG2_LR SEED [--tokens N]

OPT adam | sgd. The pre-norm `models.Net` at (WIDTH, DEPTH) with the engine's init, groups and coefficients for OPT
(traced at width 64, depth 4; `EngineOptimizer`) and its batch rule at fixed tokens (base at B0 = 32; LOG2_LR is the
base lr there), BATCH sequences of SEQ tokens per step, N training tokens, 5 % warmup +
cosine. Probes at fixed fractions of the run on a fixed held-out batch: each block's update transported to the
vocab-centred logits by one JVP per block (per step over a window of W steps, and cumulative from init), the
random-direction null, the planted coherent case, the branch-output (wo, w2) channel and its split-half halves
(Spearman-Brown).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.func import functional_call, jvp
from torch.nn.attention import SDPBackend, sdpa_kernel

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

from experiments.xarch_common import python_source  # noqa: E402
from models import Net  # noqa: E402
from tensor_engine import ADAM, SGD, EngineOptimizer, MultiplierFree, derive_for, parameterize, trace  # noqa: E402
from tensor_engine.sde import TrainingScale, parameter_schedules  # noqa: E402

W0, L0, B0, SEQ, EPS, BETAS, WARMUP = 64, 4, 32, 64, 1e-8, (0.9, 0.99), 0.05
FRACS = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0)
WINDOW = 3              # consecutive per-step probes per fraction
PROBE = 4               # held-out probe sequences
BRANCH_OUTPUTS = ("mixer.wo.weight", "mlp.w2.weight")
OPTIMIZERS = {"adam": ADAM, "sgd": SGD}


def engine(optimizer):
    torch.manual_seed(0)
    traced = trace(lambda width, depth: Net(width, depth), lambda m: (torch.randint(0, 256, (2, SEQ)),), None,
                   {"idx": "BT"}, axes={"width": (W0, 2 * W0), "depth": (L0 // 4, L0 // 2)})
    derivation = derive_for(traced.graph, optimizer)
    assert not derivation.unresolved, derivation.unresolved
    batch = parameter_schedules(derivation, optimizer, TrainingScale.weak_force())
    return traced, parameterize(derivation, optimizer, MultiplierFree()), batch


def batch_exponent(mono) -> float:
    return 0.0 if mono is None else float(mono.get("batch"))


def at_batch(traced, groups, batch_rules, batch: int):
    """The engine's batch rule at fixed tokens (`sde.parameter_schedules`, weak-force convention): lr, eps and each
    1 - beta x (batch / B0)^exponent."""
    ratio = batch / B0
    for g in groups:
        s = batch_rules[traced.engine_name(g["name"])]
        g["lr"] *= ratio ** batch_exponent(s.lr)
        if g.get("eps") is not None:
            g["eps"] *= ratio ** batch_exponent(s.eps)
        if "betas" in g:
            g["betas"] = tuple(1 - (1 - b) * ratio ** batch_exponent(e)
                               for b, e in zip(g["betas"], (s.one_minus_beta1, s.one_minus_beta2)))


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


def gram_stats(vectors) -> dict:
    """Mean off-diagonal cosine of the rows (rho) and the rows' norms."""
    flat = torch.stack(vectors)
    norms = flat.norm(dim=1)
    unit = flat / norms.clamp_min(1e-300)[:, None]
    gram = unit @ unit.T
    k = len(vectors)
    return {"rho": ((gram.sum() - gram.diagonal().sum()) / (k * (k - 1))).item(), "norms": norms.tolist()}


class Transport:
    """Pushes a tangent on one block's parameters to the vocab-centred logits on the probe batch: one JVP from the
    block's cached input (`refresh` at the current parameters) through the blocks above it."""

    def __init__(self, net, probe_x):
        self.net, self.x, self.inputs = net, probe_x, []
        self.blocks = [[f"blocks.{l}.{k}" for k, _ in b.named_parameters()] for l, b in enumerate(net.blocks)]

    @torch.no_grad()
    def refresh(self):
        h, self.inputs = self.net.embed(self.x), []
        for block in self.net.blocks:
            self.inputs.append(h)
            h = block(h)

    def __call__(self, block: int, tangent: dict) -> torch.Tensor:
        module, prefix = self.net.blocks[block], f"blocks.{block}."
        own = {k: v.detach() for k, v in module.named_parameters()}
        names = [k.removeprefix(prefix) for k in tangent]

        def logits(*sub):
            h = functional_call(module, {**own, **dict(zip(names, sub))}, (self.inputs[block],))
            for above in self.net.blocks[block + 1:]:
                h = above(h)
            out = self.net.head(self.net.norm(h))
            return out - out.mean(-1, keepdim=True)

        with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):    # the fused CPU kernel has no forward-mode derivative
            _, du = jvp(logits, tuple(own[k] for k in names), tuple(tangent.values()))
        return du.flatten().double()


def halves(net, gen) -> dict:
    """A fixed random half of each branch-output matrix's fan-in columns."""
    masks = {}
    for k, v in net.named_parameters():
        if k.endswith(BRANCH_OUTPUTS):
            fan_in = v.shape[-1]
            m = torch.zeros(fan_in, dtype=torch.bool)
            m[torch.randperm(fan_in, generator=gen)[:fan_in // 2]] = True
            masks[k] = m
    return masks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("opt", choices=tuple(OPTIMIZERS))
    p.add_argument("width", type=int)
    p.add_argument("depth", type=int)
    p.add_argument("batch", type=int)
    p.add_argument("log2_lr", type=float)
    p.add_argument("seed", type=int)
    p.add_argument("--tokens", type=int, default=400 * 32 * SEQ)
    p.add_argument("--no-probes", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    optimizer = OPTIMIZERS[a.opt]
    traced, rules, batch_rules = engine(optimizer)
    data = python_source()
    data.seq, data.eval_windows = SEQ, 256
    torch.manual_seed(a.seed)
    net = Net(a.width, a.depth)
    scale = {"width": a.width, "depth": a.depth}
    traced.init_(net, rules, scale)
    groups = [g for g in traced.param_groups(net, rules, scale, 2.0 ** a.log2_lr, EPS, optimizer=optimizer,
                                             base_betas=BETAS) if g["params"][0].requires_grad]
    at_batch(traced, groups, batch_rules, a.batch)
    opt = EngineOptimizer(groups)
    base = [g["lr"] for g in opt.param_groups]
    steps = a.tokens // (a.batch * SEQ)
    starts = {} if a.no_probes else {min(round(f * steps), steps - WINDOW): f for f in FRACS}
    window = {s + i: (f, i) for s, f in starts.items() for i in range(WINDOW)}
    assert len(window) == WINDOW * len(starts), "probe windows overlap: too few steps"
    probe_x = next(iter(data.eval_batches("val", size=PROBE)))[0][0]
    transport = Transport(net, probe_x)
    gen = torch.Generator().manual_seed(2000 + a.seed)
    masks = halves(net, gen)
    plant_c = torch.randn(PROBE, SEQ, 256, generator=gen)
    plant_c -= plant_c.mean(-1, keepdim=True)
    named = dict(net.named_parameters())
    init = {k: v.detach().clone() for k, v in named.items()}
    data_gen = torch.Generator().manual_seed(1000 + a.seed)
    start, train, status, probes, probe_secs = time.time(), [], "complete", {}, 0.0
    first_steps = {}            # fraction -> per-block transported per-step update at the window's first step

    def block_tangents(source):
        return [{k: source[k] for k in names} for names in transport.blocks]

    def checkpoint(f, delta):
        """Statistics at a fraction's first window step: cumulative, random null, plant, split-half, branch outputs."""
        row = probes[f]
        if f > 0:
            cum = block_tangents({k: named[k].detach() - init[k] for k in named})
            row["cum"] = gram_stats([transport(l, tg) for l, tg in enumerate(cum)])
        rand = [{k: torch.randn(v.shape, generator=gen) * v.pow(2).mean().sqrt() for k, v in tg.items()}
                for tg in block_tangents(delta)]
        row["rand"] = gram_stats([transport(l, tg) for l, tg in enumerate(rand)])
        net.zero_grad()
        (functional_call(net, named, (probe_x,)) * plant_c).sum().backward()
        plant = block_tangents({k: v.grad.detach().clone() for k, v in named.items()})
        net.zero_grad()
        row["plant"] = gram_stats([transport(l, tg) for l, tg in enumerate(plant)])
        bo = [{k: v for k, v in tg.items() if k.endswith(BRANCH_OUTPUTS)} for tg in block_tangents(delta)]
        row["branch_out"] = gram_stats([transport(l, tg) for l, tg in enumerate(bo)])
        split = [[transport(l, {k: v * (masks[k] == side) for k, v in tg.items()}) for side in (True, False)]
                 for l, tg in enumerate(bo)]
        row["half_cos"] = [F.cosine_similarity(u, w, dim=0).item() for u, w in split]

    for t in range(steps):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * schedule(t, steps)
        (x,), y = data.batch(data_gen, a.batch)
        loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            status = "diverged"
            break
        opt.zero_grad()
        loss.backward()
        before = {k: v.detach().clone() for k, v in named.items()} if t in window else None
        opt.step()
        train.append(loss.item())
        if before is None:
            continue
        tick = time.time()
        f, i = window[t]
        delta = {k: named[k].detach() - before[k] for k in named}
        transport.refresh()
        us = [transport(l, tg) for l, tg in enumerate(block_tangents(delta))]
        stats = gram_stats(us)
        row = probes.setdefault(f, {"frac": f, "step": t, "step_rho": [], "step_norms": []})
        row["step_rho"].append(stats["rho"])
        row["step_norms"].append(stats["norms"])
        if i == 0:
            first_steps[f] = [(u / u.norm()).float() for u in us]
            checkpoint(f, delta)
        probe_secs += time.time() - tick
    fracs = sorted(first_steps)
    for f in fracs:         # shuffled pairing: block l at this fraction against block m != l at every other fraction
        cos = [torch.dot(u, w).item() for g in fracs if g != f
               for l, u in enumerate(first_steps[f]) for m, w in enumerate(first_steps[g]) if m != l]
        probes[f]["shuffled"] = sum(cos) / len(cos)
    done = status == "complete"
    row = {"opt": a.opt, "width": a.width, "depth": a.depth, "batch": a.batch, "log2_lr": a.log2_lr, "seed": a.seed,
           "tokens": a.tokens, "steps": steps, "status": status, "secs": round(time.time() - start, 1),
           "probe_secs": round(probe_secs, 1),
           "train_last50": sum(train[-50:]) / max(1, len(train[-50:])) if done else None,
           "val": evaluate(net, data, "val") if done else None,
           "probes": [probes[f] for f in sorted(probes)]}
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k != "probes"}))


if __name__ == "__main__":
    main()
