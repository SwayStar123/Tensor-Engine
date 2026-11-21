"""Coordinate checks of the frontier replicas (validation; small, one job at a time on the shared GPU).

Each replica (`experiments/models/`: DeepSeek-V4, DeepSeek-V4.1-Flash, Kimi K3) is traced by `frontend.trace` along
width, depth and experts, its rules are derived for an arm (``adam``: Adam / AdamW with the muP gauge; ``muon``: the
engine's Muon chain; ``hyperp``: the HyperP sphere preset), and the shipped path applies them to the real nn.Module
(`Traced.init_`, `Traced.param_groups`, `EngineOptimizer` / AdamW). A few optimizer steps on byte-level TinyStories,
then, per leaf module, the RMS of its output at init and the RMS change of its output on a fixed probe batch, with
the log-log slope along the swept axis. Under correct rules every slope is ~0 (activations Theta(1), each layer's
change Theta(1)); along depth each block's own change is ~1/L under alpha = 1 rules (first / last block compared).
Finite sizes bias slopes; three seeds; the spread is reported.

    python -m experiments.frontier_check --model kimi_k3 --axis width --values 64,128,256 --arm muon
"""
from __future__ import annotations

import argparse
import functools
import json
import math
from pathlib import Path
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, MUON, derive_for
from tensor_engine.frontend import trace
from tensor_engine.geometry import PRESETS
from tensor_engine.parameterization import parameterize
from tensor_engine.torch_optim import EngineOptimizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VOCAB = 256          # bytes
ADAM_EPS = 1e-8
ENGINE_EPS = 1e-12
LR = {"adam": 2.0 ** -8, "muon": 2.0 ** -6, "hyperp": 2.0 ** -6}


@dataclass
class Replica:
    """A replica: ``build(width, depth, experts)`` -> nn.Module mapping token ids (B, T) to logits (B, T, VOCAB)."""
    build: Callable[..., nn.Module]
    seq: int = 64
    trace_axes: dict = field(default_factory=lambda: {"width": (64, 128), "depth": (1, 2)})
    defaults: dict = field(default_factory=lambda: {"width": 64, "depth": 2})


def _replicas() -> dict[str, Replica]:
    from experiments.models import frontier
    return frontier.REPLICAS


def _optimizer(arm: str):
    return {"adam": ADAM, "muon": MUON, "hyperp": PRESETS["hyperp"].optimizer}[arm]


def example(rep: Replica) -> tuple[torch.Tensor]:
    """The token batch the replica is traced on."""
    return (torch.randint(0, VOCAB, (2, rep.seq)),)


@functools.cache
def engine(model: str, arm: str):
    """Trace the replica (one block per stack, two values per axis) and derive the arm's rules."""
    rep = _replicas()[model]
    torch.manual_seed(0)
    traced = trace(lambda **kw: rep.build(**kw), lambda m: example(rep), None,
                   {"idx": "BT"}, axes=rep.trace_axes)
    opt = _optimizer(arm)
    d = derive_for(traced.graph, opt)
    if d.unresolved:
        raise RuntimeError(f"{model} / {arm}: derivation issues {d.unresolved}")
    gauge = PRESETS["hyperp"].gauge if arm == "hyperp" else PRESETS["mup"].gauge
    return traced, parameterize(d, opt, gauge), d


def make(model: str, arm: str, sizes: dict, seed: int, lr: float):
    """The replica at these sizes with the arm's rules applied through the shipped path."""
    rep = _replicas()[model]
    traced, rules, _ = engine(model, arm)
    torch.manual_seed(seed)
    net = rep.build(**sizes)
    widths = {a: sizes[a] for a in traced.bases}
    depths = {a: sizes[a] for a in rep.trace_axes if a not in traced.bases}
    traced.init_(net, rules, {**widths, **depths})
    net = net.to(DEVICE)
    # The arms keep eps unscaled across exposure because its rule is undetermined there.
    if arm == "adam":
        groups = traced.param_groups(net, rules, {**widths, **depths}, lr, ADAM_EPS, base_betas=(0.9, 0.99),
                                     exposure_base_eps=ADAM_EPS)
        opt = torch.optim.AdamW([g for g in groups if g["params"][0].requires_grad], betas=(0.9, 0.99),
                                weight_decay=0.0)
    else:
        groups = traced.param_groups(net, rules, {**widths, **depths}, lr, ENGINE_EPS, optimizer=_optimizer(arm),
                                     base_betas=(0.9, 0.99), exposure_base_eps=ENGINE_EPS)
        opt = EngineOptimizer([g for g in groups if g["params"][0].requires_grad])
    return net, opt


def text(seq: int):
    from experiments.xarch_common import stories
    data = stories()
    data.seq = seq
    return data


def _keep(outputs: dict, name: str, out) -> None:
    """Record a module's output if it is a tensor (modules returning tuples, e.g. mHC coefficients, are skipped)."""
    if torch.is_tensor(out):
        outputs[name] = out.detach()


def measure(model: str, arm: str, sizes: dict, steps: int, seed: int, data, batch: int, lr: float) -> dict:
    net, opt = make(model, arm, sizes, seed, lr)
    outputs = {}
    hooks = [m.register_forward_hook(lambda mod, inp, out, name=name: _keep(outputs, name, out))
             for name, m in net.named_modules() if name]
    (probe,), _ = data.batch(torch.Generator().manual_seed(7), batch)
    with torch.no_grad():
        net(probe)
    before = dict(outputs)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        (x,), y = data.batch(gen, batch)
        loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        net(probe)
    for h in hooks:
        h.remove()
    rms = lambda t: t.float().pow(2).mean().sqrt().item()  # noqa: E731
    return {k: (rms(before[k]), rms(outputs[k] - before[k]), loss.item())
            for k in before if torch.is_tensor(before[k]) and before[k].is_floating_point()}


def _predicted(traced, derivation, module: str, axis: str) -> dict:
    """The engine's exponents along ``axis`` of a leaf module's output (the tensor its weight's op produces, named after
    the weight; a block index maps to the representative block): {"init": forward, "delta": change per step}."""
    block = re.sub(r"\.(first|last)\.", ".0.", module)
    name = traced.engine_name(re.sub(r"^(\w+)\.(\d+)\.", lambda m: f"{m.group(1)}.0.", block) + ".weight")
    out = {}
    for what, table in (("init", derivation.forward), ("delta", derivation.delta)):
        m = table.get(name)
        if m is not None:
            out[what] = float(m.get(axis))
    return out


def canonical(name: str, depth: int, axis: str) -> str | None:
    """Along depth, a block index becomes first / last (others dropped)."""
    if axis != "depth":
        return name
    m = re.match(r"^(\w+)\.(\d+)\.(.*)$", name)
    if not m:
        return name
    i = int(m.group(2))
    if i not in (0, depth - 1):
        return None
    return f"{m.group(1)}.{'first' if i == 0 else 'last'}.{m.group(3)}"


def run(model: str, axis: str, values: list[int], arm: str, steps: int, seeds: int, batch: int, out=None):
    rep = _replicas()[model]
    data = text(rep.seq)
    table: dict[str, dict[int, list[tuple[float, float]]]] = {}
    for v in values:
        sizes = {**rep.defaults, axis: v}
        for seed in range(seeds):
            t0 = time.time()
            res = measure(model, arm, sizes, steps, seed, data, batch, LR[arm])
            for name, (r0, dr, loss) in res.items():
                key = canonical(name, sizes.get("depth", 1), axis)
                if key is not None:
                    table.setdefault(key, {}).setdefault(v, []).append((r0, dr))
            print(f"{model} {arm} {axis}={v} seed {seed}: loss {loss:.3f} ({time.time() - t0:.1f}s)", flush=True)
    x = np.log(np.array(values, dtype=float))
    traced, _, derivation = engine(model, arm)
    rows = []
    for name, per in table.items():
        if len(per) != len(values):
            continue
        slopes = {}
        predicted = _predicted(traced, derivation, name, axis)
        for i, what in ((0, "init"), (1, "delta")):
            ys = np.array([[per[v][s][i] for v in values] for s in range(seeds)])
            if (ys <= 0).any():
                continue
            fits = [float(np.polyfit(x, np.log(y), 1)[0]) for y in ys]
            slopes[what] = (float(np.mean(fits)), float(np.std(fits)))
        rows.append((name, {"measured": slopes, "engine": predicted}))
        cells = []
        for w, (m, s) in slopes.items():
            e = predicted.get(w)
            cells.append(f"{w} {m:+.2f}+-{s:.2f}" + ("" if e is None else f" (engine {e:+.2f})"))
        print(f"  {name:48s} " + "  ".join(cells), flush=True)
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"model": model, "arm": arm, "axis": axis, "values": values, "steps": steps,
                                "seeds": seeds, "slopes": {n: s for n, s in rows}}) + "\n")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--axis", default="width")
    ap.add_argument("--values", default="64,128,256")
    ap.add_argument("--arm", default="adam", choices=sorted(LR))
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run(args.model, args.axis, [int(v) for v in args.values.split(",")], args.arm, args.steps, args.seeds, args.batch,
        args.out)


if __name__ == "__main__":
    main()
