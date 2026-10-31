"""Coordinate check for HDiT along four independent axes (CPU), through the public API only.

Axes: width_outer, width_mid, depth_outer, depth_mid. Each is varied alone and each pair of axes is grown together by
the same ratio (ratios 1, 2, 4, 8 of the bases 32 / 64 / 1 / 1). Two arms train a few Adam steps on CIFAR-10
diffusion: ``engine`` (the traced rules: `Traced.init_`, `apply_multipliers`, `param_groups`) and ``standard`` (the
model's own PyTorch init, one lr). Every module's RMS output change on a fixed probe batch, and its RMS output at init,
are recorded per run; ``analyze`` fits their exponents over the ratios.

Pass criterion, declared before any run (``EXPONENT_TOLERANCE``): for the engine arm, |slope| <= 0.2 for every module
whose change is not structurally zero, judged on the seed-mean. The slope is the exponent p of change ~ ratio^p, a
least-squares fit of log2(change) on log2(ratio) over the seed-mean. A module whose per-seed slopes straddle the
threshold (some seed within it, some beyond) is reported noise-limited. A module whose change is exactly zero in every
run is structurally zero and not judged; one that is zero in only some runs has no slope and counts as failing. Block
changes in a depth stack are pooled by RMS over the stack's blocks (`down.0.x`, `down.1.x` -> `down.*.x`), reported as
measured. A module owning a parameter whose derived lr depends on a varied depth axis is flagged: the engine predicts
that module's per-block change is not Theta(1) in depth, and the flag shows the lr exponent. Flagged modules are
listed, not dropped: the verdict is given with and without them. The last-doubling slope (ratio 4 to 8) separates a
finite-width transient from a wrong exponent. `conformance` checks the engine's own per-quantity predictions along each
single axis.

    python -m experiments.coord_check_axes run --data /workspace/data/cifar-10-batches-py --out results/coord_check_axes
    python -m experiments.coord_check_axes analyze --out results/coord_check_axes
    python -m experiments.coord_check_axes conformance --out results/coord_check_axes
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from tensor_engine import ADAM, validate
from experiments.hdit_diffusion import (BASES, DEFAULT_ROOT, build_hdit, eval_batch, example, hdit_engine, load_cifar,
                                        loss_fn, train_batch)

EXPONENT_TOLERANCE = 0.2
CONFORMANCE_TOLERANCE = 0.4
AXES = tuple(BASES)
CONDITIONS = [(a,) for a in AXES] + list(itertools.combinations(AXES, 2))
RATIOS = (1, 2, 4, 8)
ARMS = ("engine", "standard")
STEPS, LR, BATCH, SEEDS = 10, 2 ** -8, 32, 3
PROBE_BATCH, PROBE_SEED = 8, 7
BETAS, EPS = (0.9, 0.99), 1e-12
FOCUS = ("merge.proj", "split.proj", "split")
SCHEMA = 1
FIELDS = {"schema", "arm", "condition", "ratio", "seed", "steps", "lr", "batch", "axes", "seconds", "losses",
          "stacks", "lrs", "init_rms", "delta"}


def name_of(condition):
    return "+".join(condition)


def axes_at(condition, ratio):
    """The four axis values when the condition's axes are scaled by ``ratio``."""
    return {axis: base * ratio if axis in condition else base for axis, base in BASES.items()}


# ------------------------------------------------------------------------------------------------ running

def probe(model, batch, reference=None):
    """RMS of every module's output on ``batch``; with ``reference`` (an earlier call's outputs), of the change."""
    outputs = {}

    def record(name):
        def hook(module, args, output):
            outputs[name] = output.detach() if reference is None else (output.detach() - reference[name])
        return hook

    handles = [m.register_forward_hook(record(name)) for name, m in model.named_modules()
               if name and "parametrizations" not in name.split(".")]
    try:
        with torch.no_grad():
            model(*batch)
    finally:
        for handle in handles:
            handle.remove()
    return outputs


def rms(tensors):
    return {name: t.double().pow(2).mean().sqrt().item() for name, t in tensors.items()}


def run_one(images, engine, arm, condition, ratio, seed, steps=STEPS, lr=LR, batch=BATCH, probe_batch=PROBE_BATCH):
    """Train one model for ``steps`` Adam steps; the record of every module's init RMS and RMS output change."""
    started = time.time()
    traced, derivation, rules = engine
    scale = axes_at(condition, ratio)
    torch.manual_seed(seed)
    model = build_hdit(**scale)
    if arm == "engine":
        traced.init_(model, rules, scale)
        groups = traced.param_groups(model, rules, scale, lr, base_eps=EPS, base_betas=BETAS)
        traced.apply_multipliers(model, rules, scale, factors=derivation.factors)
        optimizer = torch.optim.Adam(groups, betas=BETAS)
        lrs = {group["name"]: group["lr"] for group in groups}
    elif arm == "standard":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=BETAS, eps=EPS)
        lrs = {name: lr for name, _ in model.named_parameters()}
    else:
        raise ValueError(f"unknown arm {arm!r}")
    probe_inputs, _ = eval_batch(images, "val", probe_batch, PROBE_SEED)
    before = probe(model, probe_inputs)
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(steps):
        inputs, target = train_batch(images, rng, batch)
        loss = loss_fn(model(*inputs), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    delta = rms(probe(model, probe_inputs, reference=before))
    return {"schema": SCHEMA, "arm": arm, "condition": list(condition), "ratio": ratio, "seed": seed, "steps": steps,
            "lr": lr, "batch": batch, "axes": scale, "seconds": time.time() - started, "losses": losses,
            "stacks": sorted(traced.stacks), "lrs": lrs, "init_rms": rms(before), "delta": delta}


def record_path(out, arm, condition, ratio, seed):
    return Path(out) / f"{arm}__{name_of(condition)}__r{ratio}__s{seed}.json"


def write_record(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record))
    os.replace(temporary, path)


def load_records(out):
    records = []
    for path in sorted(Path(out).glob("*.json")):
        record = json.loads(path.read_text())
        if record.get("schema") != SCHEMA or set(record) != FIELDS:
            raise ValueError(f"{path}: not a schema-{SCHEMA} record")
        records.append(record)
    return records


def run_sweep(images, out, engine, conditions=CONDITIONS, ratios=RATIOS, seeds=SEEDS, arms=ARMS, log=print, **options):
    """Run every missing (arm, condition, ratio, seed); returns how many runs were executed."""
    done = 0
    for condition, ratio, seed, arm in itertools.product(conditions, ratios, range(seeds), arms):
        path = record_path(out, arm, condition, ratio, seed)
        if path.exists():
            continue
        record = run_one(images, engine, arm, condition, ratio, seed, **options)
        write_record(path, record)
        done += 1
        log(f"{arm:8s} {name_of(condition):26s} r{ratio} s{seed}: {record['seconds']:6.1f}s loss {record['losses'][-1]:.4f}")
    return done


# ------------------------------------------------------------------------------------------------ analysis

def slope(ratios, values):
    """The exponent p of values ~ ratios^p (least squares in log2-log2)."""
    return float(np.polyfit(np.log2(ratios), np.log2(values), 1)[0])


def canonical(name, stacks):
    """Pool the blocks of a depth stack: ``down.3.attn.out_proj`` -> ``down.*.attn.out_proj``."""
    for prefix in stacks:
        name = re.sub(rf"^{re.escape(prefix)}\.\d+(?=\.|$)", f"{prefix}.*", name)
    return name


@dataclass
class Fit:
    status: str                       # fit | structural_zero | zero_in_some_runs | non_finite
    slope: float | None = None        # on the seed-mean
    seed_slopes: tuple = ()
    last: float | None = None         # ratio 4 -> 8 on the seed-mean

    @property
    def noise_limited(self):
        inside = [abs(s) <= EXPONENT_TOLERANCE for s in self.seed_slopes]
        return any(inside) and not all(inside)

    @property
    def judged(self):
        return self.status != "structural_zero"

    @property
    def passes(self):
        return self.status == "fit" and abs(self.slope) <= EXPONENT_TOLERANCE


def fit_module(by_ratio):
    """``by_ratio``: {ratio: [per-seed value]} of one module."""
    ratios = sorted(by_ratio)
    values = np.array([by_ratio[r] for r in ratios], float)            # (ratio, seed)
    if not np.isfinite(values).all():
        return Fit("non_finite")
    if (values == 0).all():
        return Fit("structural_zero")
    if (values == 0).any():
        return Fit("zero_in_some_runs")
    mean = values.mean(axis=1)
    return Fit("fit", slope(ratios, mean), tuple(slope(ratios, values[:, s]) for s in range(values.shape[1])),
               slope(ratios[-2:], mean[-2:]))


def pooled(records, quantity):
    """{module: {ratio: [per-seed value]}} of one (arm, condition): blocks pooled by RMS, seeds in ascending order."""
    stacks = records[0]["stacks"]
    table = {}
    for record in sorted(records, key=lambda r: r["seed"]):
        blocks = {}
        for name, value in record[quantity].items():
            blocks.setdefault(canonical(name, stacks), []).append(value)
        for name, values in blocks.items():
            table.setdefault(name, {}).setdefault(record["ratio"], []).append(math.sqrt(np.mean(np.square(values))))
    return table


def group(records):
    """{(arm, condition): records}, each complete: every ratio of ``RATIOS`` with the same seeds."""
    groups = {}
    for record in records:
        groups.setdefault((record["arm"], tuple(record["condition"])), []).append(record)
    for key, rs in groups.items():
        seeds = {r["seed"] for r in rs}
        missing = [(ratio, seed) for ratio in RATIOS for seed in sorted(seeds)
                   if not any(r["ratio"] == ratio and r["seed"] == seed for r in rs)]
        if missing or len(rs) != len(RATIOS) * len(seeds):
            raise ValueError(f"{key}: incomplete or duplicated runs (ratio, seed) {missing}")
    return groups


def depth_scaled(traced, rules, condition):
    """{canonical module: lr exponents along the condition's depth axes} for modules owning a parameter with one."""
    rates = {axis: Fraction(1) for axis in condition if axis in set(traced.stacks.values())}
    flagged = {}
    for name, rule in rules.items():
        exponent = rule.lr.at(rates) if rule.lr is not None else 0
        if exponent != 0:
            module = canonical(name.rsplit(".", 1)[0], list(traced.stacks))
            flagged.setdefault(module, set()).add(str(exponent))
    return {module: "/".join(sorted(e)) for module, e in flagged.items()}


def describe(name, fit, flags):
    seeds = f"[{min(fit.seed_slopes):+.2f},{max(fit.seed_slopes):+.2f}]" if fit.seed_slopes else "[]"
    tags = (" noise-limited" if fit.noise_limited else "") + (f" depth-scaled lr^{flags[name]}" if name in flags else "")
    if fit.status != "fit":
        return f"{name} {fit.status}{tags}"
    return f"{name} {fit.slope:+.2f} seeds {seeds} last {fit.last:+.2f}{tags}"


def condition_lines(arm, condition, records, flags):
    """The report block of one (arm, condition)."""
    seconds = sum(r["seconds"] for r in records)
    lines = [f"{arm:8s} {name_of(condition)}  ({len(records)} runs, {seconds:.0f}s)"]
    for quantity, label in (("delta", "change"), ("init_rms", "init rms")):
        fits = {name: fit_module(by_ratio) for name, by_ratio in pooled(records, quantity).items()}
        judged = {n: f for n, f in fits.items() if f.judged}
        slopes = [f.slope for f in judged.values() if f.status == "fit"]
        failing = {n: f for n, f in judged.items() if not f.passes}
        worst = sorted((n for n, f in judged.items() if f.status == "fit"), key=lambda n: -abs(judged[n].slope))[:4]
        line = (f"  {label}: {len(fits)} modules, {len(fits) - len(judged)} structurally zero, {len(slopes)} fitted, "
                f"{len(failing)} fail |slope|>{EXPONENT_TOLERANCE}")
        if slopes:
            line += f", median slope {np.median(slopes):+.2f}, median |slope| {np.median(np.abs(slopes)):.2f}"
        lines.append(line)
        lines.append("    worst: " + "; ".join(describe(n, judged[n], flags if quantity == "delta" else {}) for n in worst))
        if quantity == "delta":
            flagged = [n for n in failing if n in flags]
            lines.append(f"    failing: {len(failing)} ({len(flagged)} depth-scaled, "
                         f"{sum(failing[n].noise_limited for n in failing)} noise-limited); "
                         f"without depth-scaled: {len(failing) - len(flagged)}")
            if arm == "engine":
                others = [describe(n, f, flags) for n, f in failing.items() if n not in flags and f.status == "fit"]
                lines.append("    failing, not depth-scaled: " + ("; ".join(others) or "none"))
                lines.append("    criterion: " + ("PASS" if not failing else "FAIL")
                             + ("; PASS without depth-scaled" if failing and len(failing) == len(flagged) else ""))
            lines.append("    focus: " + "; ".join(describe(n, fits[n], flags) for n in FOCUS if n in fits))
            unfit = [describe(n, f, flags) for n, f in failing.items() if f.status != "fit"]
            if unfit:
                lines.append("    no slope: " + "; ".join(unfit))
    return lines


def analysis_text(records, engine):
    traced, _, rules = engine
    lines = [f"exponent tolerance {EXPONENT_TOLERANCE}; slopes are exponents of change ~ ratio^p over ratios {RATIOS}"]
    for (arm, condition), rs in sorted(group(records).items(), key=lambda kv: (ARMS.index(kv[0][0]), CONDITIONS.index(kv[0][1]))):
        flags = depth_scaled(traced, rules, condition) if arm == "engine" else {}
        lines += condition_lines(arm, condition, rs, flags)
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ conformance

def conformance_text():
    traced, derivation, rules = hdit_engine()
    result = validate.module_conformance(build_hdit, example, traced, derivation, rules, ADAM, ratios=(1, 2, 4),
                                         seeds=3, allow_unobservable=True, device="cpu")
    lines = []
    roots = {name.split(".")[0] for name in FOCUS}
    for axis, checks in result.items():
        failures = [c for c in checks if c.exceeds(CONFORMANCE_TOLERANCE)]
        lines.append(f"{axis}: {len(checks)} checks, {len(failures)} exceed {CONFORMANCE_TOLERANCE}")
        lines += [f"  {c} error {c.error:+.2f}" for c in failures]
        lines += [f"  focus {c} error {c.error:+.2f}" for c in checks if c.name.split(".")[0] in roots]
    lines.append(f"unobservable: {len(result.unobservable)}")
    return "\n".join(lines)


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("run", "analyze", "conformance"))
    parser.add_argument("--data", default=DEFAULT_ROOT)
    parser.add_argument("--out", default="results/coord_check_axes")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--seeds", type=int, default=SEEDS)
    args = parser.parse_args()
    if args.command == "run":
        run_sweep(load_cifar(args.data), args.out, hdit_engine(), seeds=args.seeds, steps=args.steps)
        return
    text = analysis_text(load_records(args.out), hdit_engine()) if args.command == "analyze" else conformance_text()
    print(text)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"{args.command}.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
