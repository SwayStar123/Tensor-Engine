"""Measure per-coordinate LoRA output changes and final-MLP/hidden RMS after pretraining; the prediction is each
engine-predicted width exponent, with max-to-RMS coordinate concentration reported alongside the derived slopes, and
the null is rejected when a three-seed slope misses that exponent by more than 0.25 (one octave over the 16x width
range); expected GPU runtime is about 4 hours for three seeds and four arms."""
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
    if arm in ("pretrained", "upstream-first"):
        pretrained = True
        trained = False
    elif arm == "fresh base":
        pretrained = False
        trained = False
    elif arm == "full":
        pretrained = False
        trained = True
    else:
        raise ValueError(f"unknown LoRA coordinate-check arm: {arm}")
    t = trace(lambda w: build(w, 1, trained), lambda m: (torch.randint(0, 256, (2, SEQ)),), (64, 128),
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
    if arm != "fresh base" and bases is None:
        raise ValueError(f"LoRA coordinate-check arm {arm!r} requires a pretrained-base checkpoint directory")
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


def analyse_concentration(values, widths, seeds):
    """Measure width scaling of the maximum-to-RMS coordinate ratio."""
    slopes = analyse_metric(values, widths, seeds, None)["slopes"]
    return {"slopes": slopes, "max_rms_increases": all(math.isfinite(slope) and slope > 0 for slope in slopes)}


def required_metrics(derivation):
    """Return the preregistered last-block coordinate measurements."""
    modules = set()
    for name in derivation.params:
        module = name.removesuffix(".weight").removesuffix(".bias")
        if module.startswith("h.0."):
            module = f"h.{DEPTH - 1}." + module[len("h.0."):]
        if (module.startswith(f"h.{DEPTH - 1}.") or module == "ln_f") and expected_exponent(
                derivation, f"coord-median {module}") is not None:
            modules.add(module)
    return {metric for module in modules
            for metric in (module, f"coord-median {module}", f"coord-max/rms {module}")}


def validate_results(res, widths, seeds, steps, required):
    if len(widths) < 2 or len(set(widths)) != len(widths):
        raise ValueError("LoRA coordinate check requires at least two distinct widths")
    if len(set(seeds)) != len(seeds):
        raise ValueError("LoRA coordinate check requires distinct seeds")
    if not required:
        raise ValueError("LoRA coordinate check has no preregistered metrics")
    for seed in seeds:
        if seed not in res:
            raise ValueError(f"missing seed {seed}")
        for width in widths:
            if width not in res[seed]:
                raise ValueError(f"missing seed {seed}, width {width}")
            records = res[seed][width]
            for step in steps:
                if step < 0 or step >= len(records):
                    raise ValueError(f"missing step {step + 1} for seed {seed}, width {width}")
                missing = required - records[step].keys()
                if missing:
                    raise ValueError(f"missing metrics for seed {seed}, width {width}: {sorted(missing)}")
                for metric in required:
                    value = records[step][metric]
                    if not math.isfinite(value) or value <= 0:
                        raise ValueError(
                            f"metric {metric} for seed {seed}, width {width} must be finite and positive"
                        )


def validate_configuration(widths, seeds, arms, batch, smoke):
    if len(arms) != len(set(arms)):
        raise ValueError("LoRA coordinate-check arms must be distinct")
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        raise ValueError(f"unknown LoRA coordinate-check arm: {unknown[0]}")
    if not smoke and (len(seeds) != 3 or len(set(seeds)) != 3):
        raise ValueError("production LoRA coordinate checks require exactly three distinct seeds")
    if any(width <= 0 for width in widths) or len(widths) < 2 or len(set(widths)) != len(widths):
        raise ValueError("LoRA coordinate checks require at least two distinct positive widths")
    if batch <= 0:
        raise ValueError("--batch must be positive")


def validate_report_schedule(steps: int, report: str) -> list[int]:
    """Parse a reporting schedule that the run can satisfy exactly."""
    if steps <= 0:
        raise ValueError("--steps must be positive")
    if not report:
        raise ValueError("--report must contain at least one step")
    try:
        schedule = [int(value) for value in report.split(",")]
    except ValueError as error:
        raise ValueError("--report must be a comma-separated list of integers") from error
    if len(schedule) != len(set(schedule)):
        raise ValueError("--report steps must be distinct")
    if any(step < 1 or step > steps for step in schedule):
        raise ValueError(f"--report steps must be within 1..{steps}")
    return schedule


def parse_integers(value: str, option: str) -> list[int]:
    if not value:
        raise ValueError(f"{option} must contain at least one integer")
    try:
        return [int(item) for item in value.split(",")]
    except ValueError as error:
        raise ValueError(f"{option} must be a comma-separated list of integers") from error


def decision(res, derivation, widths, seeds, step):
    """Evaluate coordinate and RMS slopes, mapping derived metrics to their producing engine tensor."""
    metrics = required_metrics(derivation)
    validate_results(res, widths, seeds, [step], metrics)
    report = {}
    for module in sorted({metric_module(k) for k in metrics if k.startswith("coord-median ")}):
        expected = expected_exponent(derivation, f"coord-median {module}")
        median = analyse_metric({s: {w: res[s][w][step][f"coord-median {module}"] for w in widths}
                                 for s in seeds}, widths, seeds, expected)
        rms = analyse_metric({s: {w: res[s][w][step][module] for w in widths}
                              for s in seeds}, widths, seeds, expected)
        concentration = analyse_concentration(
            {s: {w: res[s][w][step][f"coord-max/rms {module}"] for w in widths} for s in seeds}, widths, seeds)
        report[module] = {
            "median": median,
            "rms": rms,
            "concentration": concentration,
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
    try:
        requested_report = validate_report_schedule(args.steps, args.report)
        requested_arms = args.arms.split(",")
        requested_widths = parse_integers(args.widths, "--widths")
        requested_seeds = parse_integers(args.seeds, "--seeds")
        validate_configuration(requested_widths, requested_seeds, requested_arms, args.batch, False)
    except ValueError as error:
        ap.error(str(error))
    if args.smoke:
        args.widths = "32,64"
        args.seeds = "0"
        args.arms = "fresh base"
        args.steps = 1
        args.report = "1"
        args.batch = 1
    report = validate_report_schedule(args.steps, args.report) if args.smoke else requested_report
    arms = args.arms.split(",")
    try:
        widths = parse_integers(args.widths, "--widths")
        seeds = parse_integers(args.seeds, "--seeds")
        validate_configuration(widths, seeds, arms, args.batch, args.smoke)
    except ValueError as error:
        ap.error(str(error))
    torch.set_num_threads(4)
    data = CodeBytes()
    bases = bases_dir(args.bases) if any(arm != "fresh base" for arm in arms) else None
    lw = np.log2(widths)
    OUT.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        setup = engine(arm)
        _, d, rules = setup
        res = {s: {w: run(arm, setup, w, s, args.steps, data, bases, args.batch) for w in widths} for s in seeds}
        decisions = {str(t): decision(res, d, widths, seeds, t - 1) for t in report}
        (OUT / f"{arm.replace(' ', '_')}.json").write_text(json.dumps({str(s): {str(w): v for w, v in r.items()}
                                                                       for s, r in res.items()}))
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
