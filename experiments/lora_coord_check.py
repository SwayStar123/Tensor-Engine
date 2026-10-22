"""Coordinate decomposition for fresh and pretrained LoRA bases through the shipped engine path.  Adapter-output
coordinate-median slopes must match the corresponding engine delta exponent within 0.25 in every seed; an RMS-only
discrepancy is outlier-confined only when the median passes and the max/RMS slope accounts for the excess RMS error.
Expected GPU runtime is 2--4 hours."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.models.lora import load_base, lora_gpt
from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.torch_optim import EngineOptimizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "lora_coord_check"
RANK, SEQ, HEAD, DEPTH = 8, 128, 32, 4
LR, EPS = 2.0 ** -8, 1e-8
ARMS = ("pretrained", "upstream-first", "fresh base", "full")


class CodeBytes:
    """The xarch LoRA task's training data (`xarch_common.python_source`, train split: the interpreter's standard
    library .py files with crc32(path) % 20 >= 2), as random byte windows. Kept here so this check does not import
    the xarch arms (and their reference optimizers)."""

    def __init__(self):
        import os
        import zlib
        lib = Path(os.__file__).parent
        parts = [p.read_bytes() + b"\n\n" for p in sorted(lib.rglob("*.py"))
                 if not p.relative_to(lib).as_posix().startswith("site-packages")
                 and zlib.crc32(p.relative_to(lib).as_posix().encode()) % 20 >= 2]
        self.data = torch.from_numpy(np.frombuffer(b"".join(parts), dtype=np.uint8).copy())

    def batch(self, gen: torch.Generator, n: int):
        starts = torch.randint(0, len(self.data) - SEQ - 1, (n,), generator=gen)
        s = self.data[starts[:, None] + torch.arange(SEQ + 1)].long()
        return (s[:, :-1],), s[:, 1:]


def build(width: int, depth: int, trained: bool = False):
    m = lora_gpt(width, RANK, n_layer=depth, block_size=SEQ, head_dim=HEAD)
    if trained:
        m.requires_grad_(True)
    return m


def engine(arm: str):
    """(traced, derivation, rules) of an arm."""
    pretrained = arm in ("pretrained", "upstream-first")
    t = trace(lambda w: build(w, 1, arm == "full"), lambda m: (torch.randint(0, 256, (2, SEQ)),), (64, 128),
              {"idx": "BT"}, stacks={"h": "depth"}, pretrained=True if pretrained else None)
    init = None
    if arm == "upstream-first":
        init = {name: Mono.of(width="-1/2") for name in t.graph.params if name.endswith(".A.weight")}
    d = derive_for(t.graph, ADAM, init=init)
    return t, d, parameterize(d, ADAM)


def bases_dir(path: str | None) -> Path:
    if path:
        return Path(path)
    for root in (ROOT, *ROOT.parents):
        p = root / "results" / "xarch_bases"
        if p.exists():
            return p
    raise FileNotFoundError("results/xarch_bases: pretrain the bases first (python -m experiments.xarch_pretrain)")


def run(arm: str, setup, width: int, seed: int, steps: int, data, bases: Path | None, batch: int) -> list[dict]:
    traced, d, rules = setup
    torch.manual_seed(seed)
    model = build(width, DEPTH, arm == "full")
    depths = {"depth": DEPTH}
    traced.init_(model, rules, width, depths)
    if arm != "fresh base" and bases is not None:
        load_base(model, torch.load(bases / f"gpt_w{width}_d{DEPTH}.pt", map_location="cpu"))
    groups = [g for g in traced.param_groups(model, rules, width, LR, EPS, depths, optimizer=ADAM)
              if g["params"][0].requires_grad]
    opt = EngineOptimizer(groups)
    outputs = {}
    hooks = [m.register_forward_hook(lambda mod, inp, out, name=name: outputs.__setitem__(name, out.detach()))
             for name, m in model.named_modules() if name and not list(m.children())]
    probe, _ = data.batch(torch.Generator().manual_seed(7), batch)
    gen = torch.Generator().manual_seed(seed)

    def snapshot():
        with torch.no_grad():
            model(*probe)
        return dict(outputs)

    prev, changes = snapshot(), []
    for _ in range(steps):
        (idx,), target = data.batch(gen, batch)
        loss = torch.nn.functional.cross_entropy(model(idx).flatten(0, 1), target.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        cur = snapshot()
        record = {k: (cur[k] - prev[k]).double().pow(2).mean().sqrt().item() for k in cur
                  if cur[k].is_floating_point()}
        for k in cur:
            if cur[k].is_floating_point() and (k.startswith(f"h.{DEPTH - 1}.") or k == "ln_f"):
                delta = (cur[k] - prev[k]).double().flatten(0, -2)
                coordinate = delta.pow(2).mean(0).sqrt()
                record[f"coord-median {k}"] = coordinate.median().item()
                record[f"coord-max/rms {k}"] = (coordinate.max() / coordinate.pow(2).mean().sqrt()).item()
                record[f"scale {k}"] = cur[k].double().pow(2).mean().sqrt().item()
        changes.append(record)
        prev = cur
    for h in hooks:
        h.remove()
    return changes


def watched(name: str) -> bool:
    if name in ("lm_head", "ln_f"):
        return True
    return any(name.startswith(f"h.{i}.") for i in (0, DEPTH - 1)) and (name.endswith(".A") or name.endswith(".B"))


def engine_name(module: str) -> str:
    return "h.0." + module.split(".", 2)[2] + ".weight" if module.startswith("h.") else module + ".weight"


def metric_module(metric: str) -> str:
    """Return the producing module recorded by a raw or derived output metric."""
    for prefix in ("coord-median ", "coord-max/rms ", "scale "):
        if metric.startswith(prefix):
            return metric[len(prefix):]
    return metric


def expected_exponent(derivation, metric: str):
    module = metric_module(metric)
    parameter = derivation.params.get(engine_name(module))
    if parameter is None:
        return None
    output = next((op.output.name for op in derivation.graph.ops if op.param is parameter.param), None)
    table = derivation.forward if metric.startswith("scale ") else derivation.delta
    exponent = None if output is None else table.get(output)
    return None if exponent is None else float(exponent.get("width"))


def analyse_metric(values, widths, seeds, expected):
    slopes = []
    for seed in seeds:
        ys = [values[seed][width] for width in widths]
        slopes.append(float(np.polyfit(np.log2(widths), np.log2(ys), 1)[0])
                      if min(ys) > 0 else math.nan)
    return {"expected": expected, "slopes": slopes,
            "accept": expected is not None and all(math.isfinite(x) and abs(x - expected) <= 0.25 for x in slopes)}


def analyse_concentration(values, widths, seeds, rms, expected):
    """Check whether max/RMS tail concentration accounts for each RMS slope error."""
    slopes = analyse_metric(values, widths, seeds, None)["slopes"]
    supports = expected is not None and all(
        math.isfinite(tail)
        and math.isfinite(rms_slope)
        and tail * (rms_slope - expected) > 0
        and abs(tail) >= abs(rms_slope - expected) - 0.25
        for tail, rms_slope in zip(slopes, rms["slopes"])
    )
    return {"slopes": slopes, "supports_rms_error": supports}


def decision(res, derivation, widths, seeds, step):
    """Evaluate coordinate and RMS slopes, mapping derived metrics to their producing engine tensor."""
    metrics = set.intersection(*(set(res[s][w][step]) for s in seeds for w in widths))
    report = {}
    for module in sorted({metric_module(k) for k in metrics if k.startswith("coord-median ")}):
        expected = expected_exponent(derivation, f"coord-median {module}")
        median = analyse_metric({s: {w: res[s][w][step][f"coord-median {module}"] for w in widths}
                                 for s in seeds}, widths, seeds, expected)
        rms = analyse_metric({s: {w: res[s][w][step][module] for w in widths}
                              for s in seeds}, widths, seeds, expected)
        concentration = analyse_concentration(
            {s: {w: res[s][w][step][f"coord-max/rms {module}"] for w in widths} for s in seeds},
            widths, seeds, rms, expected,
        )
        report[module] = {
            "median": median,
            "rms": rms,
            "concentration": concentration,
            "outlier_confined": median["accept"] and not rms["accept"]
            and concentration["supports_rms_error"],
        }
    return report


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="128,256,512,1024")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--report", default="1,2,5,10")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--bases", default=None)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run with freshly initialized bases")
    args = ap.parse_args()
    OUT = Path(args.out)
    if args.smoke:
        args.widths = "32,64"
        args.seeds = "0"
        args.arms = "fresh base"
        args.steps = 1
        args.report = "1"
        args.batch = 1
    torch.set_num_threads(4)
    data = CodeBytes()
    bases = None if args.smoke else bases_dir(args.bases)
    widths = [int(w) for w in args.widths.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    report = [int(t) for t in args.report.split(",") if int(t) <= args.steps]
    lw = np.log2(widths)
    OUT.mkdir(parents=True, exist_ok=True)
    for arm in args.arms.split(","):
        setup = engine(arm)
        _, d, rules = setup
        res = {s: {w: run(arm, setup, w, s, args.steps, data, bases, args.batch) for w in widths} for s in seeds}
        (OUT / f"{arm.replace(' ', '_')}.json").write_text(json.dumps({str(s): {str(w): v for w, v in r.items()}
                                                                       for s, r in res.items()}))
        decisions = {str(t): decision(res, d, widths, seeds, t - 1) for t in report}
        (OUT / f"{arm.replace(' ', '_')}_report.json").write_text(json.dumps(decisions, indent=2))
        print(f"\n=== {arm}: engine issues {d.issues or 'none'}; lazy {sorted(d.lazy()) or 'none'}")
        print(f"  {'module':18s} {'engine':>7s}  " + "  ".join(f"slope s{t:<5d}" for t in report)
              + f"   RMS change at step {report[-1]}, per width", flush=True)
        names = [k for k in res[seeds[0]][widths[0]][0] if watched(k) or k.startswith(("coord-", "scale "))]
        for k in names:
            expected = expected_exponent(d, k)
            claim = "-" if expected is None else f"{expected:+.2f}"
            cells = []
            for t in report:
                per_seed = []
                for s in seeds:
                    ys = [res[s][w][t - 1][k] for w in widths]
                    per_seed.append(np.polyfit(lw, np.log2(ys), 1)[0] if min(ys) > 0 else math.nan)
                cells.append(f"{np.mean(per_seed):+.2f}±{np.std(per_seed):.2f}")
            last = [np.mean([res[s][w][report[-1] - 1][k] for s in seeds]) for w in widths]
            print(f"  {k:18s} {claim:>7s}  " + "  ".join(cells) + "   " + " ".join(f"{x:.2e}" for x in last), flush=True)


if __name__ == "__main__":
    main()
