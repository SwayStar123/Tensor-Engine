"""One training run of the kill tests (PREREGISTRATION.md): a JSON record on stdout.

Arms: ``engine`` (the traced rules at reference experts = 4, Adam, per-group lr octaves on top) and ``sp`` (the model as
constructed, one AdamW lr). Balancers: ``quantile`` (K1) and ``auxfree`` with a bias step (K2)."""
from __future__ import annotations

import argparse
import functools
import json
import math
import time
from statistics import NormalDist

import numpy as np
import torch
import torch.nn.functional as F

from experiments.moe_kill.model import K, SEQ, VOCAB, MoE, TinyMoE
from experiments.tinystories import splits, windows
from tensor_engine import ADAM, CROSS_ENTROPY, derive_for, factor_branches, format_table, parameterize, trace
from tensor_engine.torch_routing import AuxFreeBias, QuantileBalancing

WIDTH, REFERENCE_EXPERTS = 64, 4
BASE_EPS, BETAS = 1e-8, (0.9, 0.99)
EXPERT_GROUP = ("w_up", "w_down")       # the routed members' matrices; the router and all else are "the rest"


def order_factor(experts: int) -> float:
    """lambda = phi(tau) / (k / N), tau = Phi^-1(1 - k / N): a Gaussian score's d ln p / d (b / sigma)."""
    normal, share = NormalDist(), K / experts
    return normal.pdf(normal.inv_cdf(1 - share)) / share


def rule_step(experts: int, tokens: int, r: float, sigma: float) -> float:
    """The hand law's bias step at dimensionless gain ``r``: gamma = r sigma / (lambda sqrt(c)), c = P k / N."""
    return r * sigma / (order_factor(experts) * math.sqrt(tokens * K / experts))


def balancer_factory(kind: str, experts: int, step: float | None):
    return functools.partial(QuantileBalancing, experts) if kind == "quantile" else \
        functools.partial(AuxFreeBias, experts, step)


def assert_sparse_matches(model, idx):
    """The training executor equals the traced dense path (float64, eval: no balancer update)."""
    reference = model.double().eval()
    with torch.no_grad():
        for moe in reference.moes():
            moe.sparse = False
        dense = reference(idx)
        for moe in reference.moes():
            moe.sparse = True
        gap = (reference(idx) - dense).abs().max().item()
    if gap > 1e-9:
        raise AssertionError(f"sparse MoE executor differs from the traced path by {gap}")
    model.float()


def engine_groups(experts, tokens, steps, balancer=("quantile", None)):
    """The engine's AdamW groups per unit base lr at ``experts``, as {parameter: group}, and what the setup changed.
    The trace's base build is the target at the training step's shape, so init and multipliers stay the constructed
    model's: along experts every init rule but the router's is flat, and the router's envelope
    min(experts^1/2 n^-1, n^-1/2) is refused between expert counts at one width (PREREGISTRATION.md). lr, eps and
    betas move from the reference build by the derived rules; ``steps`` places the run in the selection tail."""
    build = lambda width, experts: TinyMoE(width, experts, balancer_for(balancer, experts))
    example = lambda m: (torch.randint(0, VOCAB, (tokens // SEQ, SEQ)),)
    traced = trace(build, example, None, {"idx": "BT"},
                   axes={"width": (WIDTH, 2 * WIDTH), "experts": (experts, 2 * experts)}, objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    if derivation.issues:
        raise RuntimeError(f"derivation issues: {derivation.issues}")
    rules = parameterize(derivation, ADAM)
    scale = {"width": WIDTH, "experts": experts}
    torch.manual_seed(0)
    model = build(WIDTH, experts)
    constructed = {name: p.detach().clone() for name, p in model.named_parameters()}
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors, branches=factor_branches(derivation))
    traced.init_(model, rules, scale)
    names = [name for name, _ in model.named_parameters()]
    if names != list(constructed):
        raise RuntimeError("setup registered multipliers: the runs' constructed model is not the engine's")
    init = {name: (p.std().item(), constructed[name].std().item()) for name, p in model.named_parameters()}
    groups = traced.param_groups(model, rules, scale, base_lr=1.0, base_eps=BASE_EPS, base_betas=BETAS, stock=True,
                                 reference={"width": WIDTH, "experts": REFERENCE_EXPERTS}, base_steps=float(steps))
    keep = ("lr", "eps", "betas", "weight_decay")
    return {"groups": {g["name"]: {key: g[key] for key in keep} for g in groups}, "init_std": init,
            "table": format_table(rules)}


def balancer_for(spec, experts):
    """The trace's builds take the run's balancer kind at their own expert count (the step moves no coefficient)."""
    kind, step = spec
    return balancer_factory(kind, experts, step)


def in_expert_group(name: str) -> bool:
    return any(part in EXPERT_GROUP for part in name.split("."))


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    loss = sum(F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()).item() for x in batches)
    model.train()
    return loss / len(batches)


@torch.no_grad()
def load_shares(model, x):
    """Per MoE, each expert's share of the selections of ``x`` relative to k / N, minus 1 (eval: bias held)."""
    model.eval()
    model(x[:, :-1])
    model.train()
    out = []
    for moe in model.moes():
        index, scores = moe.observed
        experts = scores.shape[-1]
        counts = torch.bincount(index.reshape(-1), minlength=experts).double()
        out.append((counts / (index.numel() / experts) - 1).numpy())
    return out


def score_stats(moe: MoE):
    """Of the last selection: the scores' per-expert spread over tokens (mean over experts), and the measured
    sensitivity d ln p / d b = (density of the selection margin at 0) / (k / N), by a window of 0.2 margin sds."""
    index, scores = moe.observed
    scores = scores.reshape(-1, scores.shape[-1]).double()
    biased = scores + moe.balancer.bias.double()
    top = biased.topk(K + 1, dim=-1).values
    selected = torch.zeros_like(biased, dtype=torch.bool).scatter_(1, index.reshape(-1, K), True)
    margin = biased - torch.where(selected, top[:, K:K + 1], top[:, K - 1:K])       # against the best other cut
    width = 0.2 * margin.std().item()
    density = (margin.abs() < width).double().mean().item() / (2 * width)
    return {"sigma": scores.std(0).mean().item(), "sensitivity": density / (K / scores.shape[-1]),
            "bias_sd": moe.balancer.bias.std().item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("engine", "sp"), default="engine")
    p.add_argument("--experts", type=int, required=True)
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lr", type=float, required=True, help="base lr (engine: at the reference build)")
    p.add_argument("--expert-octaves", type=float, default=0.0)
    p.add_argument("--rest-octaves", type=float, default=0.0)
    p.add_argument("--balancer", choices=("quantile", "auxfree"), default="quantile")
    p.add_argument("--step", type=float, default=None, help="auxfree bias step, score units")
    p.add_argument("--horizons", type=int, nargs="+", default=[16, 64, 256])
    p.add_argument("--probe-every", type=int, default=0, help="K2: split-half load probe period (0: off)")
    p.add_argument("--probe-tokens", type=int, default=0, help="tokens of each probe half")
    p.add_argument("--data", required=True)
    p.add_argument("--groups", help="engine arm: `prepare`'s file for this expert count")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    torch.set_num_threads(1)
    started = time.time()
    data = splits((("train", 0.9), ("val", 1.0)), args.data)
    rng = np.random.default_rng(args.seed)
    val_rng = np.random.default_rng(10 ** 6)                       # one validation set for every run
    val = [windows(data["val"], 8192 // SEQ, SEQ, val_rng, "cpu") for _ in range(4)]
    probe_rng = np.random.default_rng(10 ** 6 + 1 + args.seed)
    balancer = (args.balancer, args.step)
    torch.manual_seed(args.seed)
    model = TinyMoE(WIDTH, args.experts, balancer_for(balancer, args.experts))
    if args.arm == "engine":
        with open(args.groups) as handle:
            derived = json.load(handle)["groups"]
        groups = []
        for name, parameter in model.named_parameters():
            octaves = args.expert_octaves if in_expert_group(name) else args.rest_octaves
            groups.append({"params": [parameter], **derived[name], "betas": tuple(derived[name]["betas"]),
                           "lr": args.lr * derived[name]["lr"] * 2.0 ** octaves})
        optimizer = torch.optim.AdamW(groups)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=BETAS, eps=BASE_EPS, weight_decay=0.0)
    assert_sparse_matches(model, val[0][:2, :-1])
    for moe in model.moes():
        moe.sparse = True
    model.train()
    batch = args.tokens // SEQ
    horizons = sorted({*args.horizons, args.steps})
    record = {**vars(args), "val": {}, "probes": [], "loads": [], "diverged": False}
    load_sq = [np.zeros(args.experts) for _ in model.moes()]
    load_sum = [np.zeros(args.experts) for _ in model.moes()]
    window_start = 0
    for step in range(1, args.steps + 1):
        x = windows(data["train"], batch, SEQ, rng, "cpu")
        loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        if not math.isfinite(loss.item()):
            record["diverged"] = True
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        for layer, moe in enumerate(model.moes()):
            index = moe.observed[0]
            relative = torch.bincount(index.reshape(-1), minlength=args.experts).double().numpy() / \
                (index.numel() / args.experts) - 1
            load_sq[layer] += relative ** 2
            load_sum[layer] += relative
        if args.probe_every and step % args.probe_every == 0:
            halves = [load_shares(model, windows(data["val"], args.probe_tokens // SEQ, SEQ, probe_rng, "cpu"))
                      for _ in range(2)]
            record["probes"].append({"step": step, "cross": [float(np.mean(a * b)) for a, b in zip(*halves)]})
        if step % 100 == 0 or step == args.steps:
            n = step - window_start
            record["loads"].append({
                "step": step,
                "step_rms": [math.sqrt(float(np.mean(sq / n))) for sq in load_sq],          # per-step load error
                "window_rms": [math.sqrt(float(np.mean((s / n) ** 2))) for s in load_sum],  # of the window mean
                "max_share": [float(np.max(s / n)) + 1 for s in load_sum],
                "scores": [score_stats(moe) for moe in model.moes()]})
            load_sq = [np.zeros(args.experts) for _ in model.moes()]
            load_sum = [np.zeros(args.experts) for _ in model.moes()]
            window_start = step
        if step in horizons:
            record["val"][step] = evaluate(model, val)
            record["train_loss_at_%d" % step] = loss.item()
    record["seconds"] = time.time() - started
    print(json.dumps(record))


if __name__ == "__main__":
    main()
