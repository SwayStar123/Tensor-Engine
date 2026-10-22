"""The engine's exponents against the Tensor Programs limit on the frontier replicas' block graphs (validation).

Each replica (`experiments/models/`: DeepSeek-V4, DeepSeek-V4.1-Flash, Kimi K3, and K3 with a plain residual stream) is
traced by the frontend, its rules derived for an optimizer, and the graph trained in the width limit
(`tensor_engine.tp`, every primitive's `limit`) under those rules. Every row where the limit's leading order differs from
the engine's exponent is printed with its quantity, tensor, step and both exponents (`tp.compare`): forward and
gradient scales, per-step changes, parameter updates. Nothing here feeds a derivation.

    python -m experiments.tp_frontier_check --model deepseek_v4 --optimizer adam --steps 2
"""
from __future__ import annotations

import argparse
import copy
import functools
import math
from dataclasses import dataclass, replace
from collections import Counter
from typing import Any

import torch

from tensor_engine import ADAM, MUON, SGD, derive_for, roles
from tensor_engine.frontend import trace
from tensor_engine.geometry import PRESETS
from tensor_engine.parameterize import parameterize
from tensor_engine.tp.compare import RELATIVE_TOLERANCE, compare

from experiments.models.frontier import REPLICAS

OPTIMIZERS = {"sgd": SGD, "adam": ADAM, "muon": MUON,
              **{name: preset.optimizer for name, preset in PRESETS.items() if name not in ("mup", "unit")}}
MAX_FILL = RELATIVE_TOLERANCE


@dataclass(frozen=True)
class RunConfig:
    model: str
    optimizer: str
    steps: int = 2
    batch: int = 1
    positions: int = 32
    virtual: int = 8
    sample: int = 256
    depth: float = 2.0
    base_lr: float = 0.02
    seed: int = 0
    robust: bool = False
    randomize: tuple[str, ...] = ()
    limit_kwargs: tuple[tuple[str, Any], ...] = ()

    def label(self, fill: float) -> str:
        fields = (("model", self.model), ("optimizer", self.optimizer), ("steps", self.steps),
                  ("batch", self.batch), ("positions", self.positions), ("virtual", self.virtual),
                  ("sample", self.sample), ("depth", self.depth), ("base_lr", self.base_lr),
                  ("seed", self.seed), ("robust", self.robust), ("randomize", self.randomize))
        rendered = [f"{name}={value!r}" for name, value in fields]
        rendered += [f"{name}={value!r}" for name, value in sorted(self.limit_kwargs)]
        rendered.append(f"fill={fill:.3f}")
        return " / ".join(rendered)


@functools.cache
def traced(model: str):
    rep = REPLICAS[model]
    torch.manual_seed(0)
    return trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"},
                 axes=rep.trace_axes)


def measured_fill(rows) -> float:
    fills = [row for row in rows if row.quantity == "limit" and row.name == "fill"]
    if not fills:
        return 0.0
    if len(fills) != 1:
        raise ValueError(f"expected at most one limit/fill row, got {len(fills)}")
    fill = fills[0].coef
    if isinstance(fill, bool) or not isinstance(fill, (int, float)) or not math.isfinite(fill) or fill < 0:
        raise ValueError(f"invalid Trace.fill value: {fill!r}")
    return float(fill)


def require_unsaturated(rows, config: RunConfig) -> float:
    """Refuse a comparison whose in-sample absorption reaches the verdicts' relative tolerance."""
    fill = measured_fill(rows)
    if fill >= MAX_FILL:
        required = math.floor(config.virtual * fill / MAX_FILL) + 1
        raise RuntimeError(f"{config.label(fill)}: Trace.fill must be below {MAX_FILL:.3f}; "
                           f"rerun with --virtual at least {required}")
    return fill


def limit_rows(config: RunConfig):
    """The comparison rows of one replica / optimizer: the limit of its graph at ``depth`` blocks per stack, trained
    ``steps`` steps from a fixed token batch, against `derive_for`'s exponents. Returns (rows, trace issues)."""
    t = traced(config.model)
    graph, opt = copy.deepcopy(t.graph), OPTIMIZERS[config.optimizer]
    for name, p in graph.params.items():          # zero-initialised parameters the variant draws at random instead
        if p.zero_init and any(name.endswith(s) for s in config.randomize):
            p.zero_init = False
    d = derive_for(graph, opt)
    at_init = derive_for(graph, opt, replace(d.assumptions, gradient_scale="init"))
    gauge = PRESETS[config.optimizer].gauge if config.optimizer in PRESETS else PRESETS["mup"].gauge
    rules = parameterize(d, opt, gauge)
    base = {name: t.base_sizes[name] for name in graph.dims}
    streams = roles.blocks(graph)
    gen = torch.Generator().manual_seed(config.seed)
    tokens = torch.randint(0, 256, (config.batch, config.positions), generator=gen)
    targets = torch.randint(0, 256, (config.batch, config.positions), generator=gen)
    ratios = {axis: config.depth for axis in set(t.stacks.values())}
    rows = compare(graph, d, rules, opt, base, tokens, targets, config.steps, base_depth={s: 1 for s in streams},
                   ratios=ratios, init_derivation=at_init, base_lr=config.base_lr, virtual=config.virtual,
                   sample=config.sample, seed=config.seed, robust=config.robust, **dict(config.limit_kwargs))
    return rows, d


def report(rows) -> str:
    """Rows that do not agree with the engine's claim, then those that agree only under a stated reading (a note)."""
    bad = [r for r in rows if r.verdict != "agree"]
    noted = [r for r in rows if r.verdict == "agree" and r.note]
    counts = Counter(r.verdict.split(";")[0] for r in rows if not (r.verdict == "agree" and r.note))
    counts["agree under a note"] = len(noted)
    lines = [f"{len(rows)} rows: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()) if v)]
    lines += [str(r) for r in bad]
    lines += ["-- agree under a stated reading:"] + [str(r) for r in noted] if noted else []
    return "\n".join(lines)


def print_report(config: RunConfig, rows) -> None:
    fill = measured_fill(rows)
    print(f"== {config.label(fill)}", flush=True)
    require_unsaturated(rows, config)
    print(report(rows) + "\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append")
    ap.add_argument("--optimizer", action="append")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--virtual", type=int, default=8)
    ap.add_argument("--positions", type=int, default=32)
    ap.add_argument("--sample", type=int, default=256)
    ap.add_argument("--depth", type=float, default=2.0)
    ap.add_argument("--base-lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--randomize", default="", help="comma-separated suffixes of zero-initialised parameters to initialise at random "
                    "instead (e.g. mHC's static gate biases: the replicas start with identical stream copies, a symmetric point)")
    ap.add_argument("--test-updates", action="store_true", help="test the update rules' inner products against zero like the "
                    "tape's sums (`LimitModel(test_updates=True)`); off by default: the test's resolution floor at few "
                    "particles moves 3-23 delta rows per K3 run to r^-1/2")
    ap.add_argument("--robust", action="store_true", help="re-run with a quarter of the particles and flag residues that "
                    "shrink like N^-1/2 (Monte Carlo noise of a moment that is exactly zero)")
    args = ap.parse_args()
    for model in args.model or sorted(REPLICAS):
        for name in args.optimizer or ("sgd", "adam"):
            config = RunConfig(model, name, args.steps, args.batch, args.positions, args.virtual, args.sample,
                               args.depth, args.base_lr, args.seed, args.robust,
                               tuple(x for x in args.randomize.split(",") if x),
                               (("test_updates", args.test_updates),))
            rows, _ = limit_rows(config)
            print_report(config, rows)


if __name__ == "__main__":
    main()
