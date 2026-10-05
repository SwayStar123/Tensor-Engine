"""The LoRA gap: why do hyperp / anytime lose to tuned sp / mup on the LoRA task (`xarch_common` task "lora")?

Hypotheses (lead): (H1) the lr-free level is too low because DoG measures distance only on sphere matrices
(adapter A, whose motion is gated by the B = 0 saddle), not on B, which carries the function change;
(H2) the sphere on A hurts: it fixes A's radius at its tiny init norm and / or the per-group constant between
A's angle and B's lr is wrong.

Each VARIANT is a dict of modifications of one arm of `xarch_common.make_arm` (the shipped code path):
  method   sp / mup / hyperp / anytime                    lr     log2 base lr (tuned methods)
  mult_A, mult_B   multiply the lr (anytime: the ratio) of every group whose parameter name contains ".A." / ".B."
  init_A   multiply A's initial weights (after init and base loading, before the optimizer is built: on hyperp the
           sphere radius is the init norm)
  free_A   (hyperp / anytime) A off the sphere: raw Adam with mup's ratio and eps for that parameter
           (a control: "mup through EngineOptimizer"); impossible for anytime (no sphere matrix left to measure)
  eps_mup  (hyperp, with free_A) every group takes mup's eps (default: the sphere arms' 1e-12)
  anytime only: level (multiply eta0 at the step the confinement detector fires), force_t0 (the detector never
  fires; the switch is forced at that step, as `anytime_eval`), alpha (decay exponent after the switch).

Groups (``--variants``, comma list of names and / or group names): tuned_grid, group_mults, anytime_probe, controls.
A variant name is canonical (`name_of`): any spec can be named on the command line without being in a group,
e.g. ``hyperp_lr-3.5_multB2_initA4``, ``anytime_level2``.

    python -m experiments.lora_gap --variants tuned_grid --out results/lora_gap.jsonl
    python -m experiments.lora_gap --describe hyperp_lr-3.5_initA4      # what the variant builds (no training)
    python -m experiments.lora_gap --report --out results/lora_gap.jsonl

Records: one json line per (variant, width, depth, seed, steps); resumable.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from tensor_engine import Mono
from experiments import xarch_common as xc
from experiments.models.lora import TARGETS
from tensor_engine.torch_optim import EngineOptimizer

METHODS = ("sp", "mup", "hyperp", "anytime")
LOG_EVERY = 50
KEYS = ("method", "lr", "mult_A", "mult_B", "init_A", "free_A", "eps_mup", "level", "force_t0", "alpha")


# ----- variants as data -----------------------------------------------------------------------------------

def number(x) -> str:
    return f"{x:g}"


def name_of(spec: dict) -> str:
    """Canonical name of a spec: method, then lr (log2), multA, multB, initA, freeA, epsmup, level, t0, alpha."""
    parts = [spec["method"]]
    if spec.get("lr") is not None:
        parts.append(f"lr{number(spec['lr'])}")
    for key, tag in (("mult_A", "multA"), ("mult_B", "multB"), ("init_A", "initA")):
        if spec.get(key, 1) != 1:
            parts.append(f"{tag}{number(spec[key])}")
    if spec.get("free_A"):
        parts.append("freeA")
    if spec.get("eps_mup"):
        parts.append("epsmup")
    if spec.get("level", 1) != 1:
        parts.append(f"level{number(spec['level'])}")
    if spec.get("force_t0") is not None:
        parts.append(f"t0f{spec['force_t0']}")
    if spec.get("alpha") is not None:
        parts.append(f"alpha{number(spec['alpha'])}")
    return "_".join(parts)


def parse_name(name: str) -> dict:
    """Inverse of `name_of`."""
    method, *parts = name.split("_")
    spec: dict = {"method": method}
    for part in parts:
        for prefix, key in (("multA", "mult_A"), ("multB", "mult_B"), ("initA", "init_A"), ("level", "level"),
                            ("alpha", "alpha"), ("epsmup", "eps_mup"), ("freeA", "free_A"), ("lr", "lr"),
                            ("t0f", "force_t0")):
            if part.startswith(prefix):
                rest = part[len(prefix):]
                spec[key] = True if key in ("free_A", "eps_mup") else int(rest) if key == "force_t0" else float(rest)
                break
        else:
            raise ValueError(f"cannot parse {part!r} in variant name {name!r}")
    validate(spec)
    return spec


def validate(spec: dict) -> None:
    unknown = set(spec) - set(KEYS)
    if unknown:
        raise ValueError(f"unknown variant keys {sorted(unknown)}")
    method = spec["method"]
    if method not in METHODS:
        raise ValueError(f"method {method!r} not in {METHODS}")
    if (method in xc.TUNED) != (spec.get("lr") is not None):
        raise ValueError(f"{name_of(spec)}: tuned methods {xc.TUNED} take lr, anytime does not")
    if spec.get("free_A") and method not in ("hyperp", "anytime"):
        raise ValueError(f"{name_of(spec)}: free_A is for hyperp / anytime")
    if spec.get("free_A") and method == "anytime":
        raise ValueError(f"{name_of(spec)}: free_A with anytime leaves no sphere matrix (adapter B is never on the "
                         "sphere), so DoG has nothing to measure: impossible")
    if spec.get("eps_mup") and not spec.get("free_A"):
        raise ValueError(f"{name_of(spec)}: eps_mup is a control for free_A")
    if method != "anytime" and any(spec.get(k) is not None for k in ("level", "force_t0", "alpha")):
        raise ValueError(f"{name_of(spec)}: level / force_t0 / alpha are for anytime")


def grid(method, lrs, **extra):
    return [dict(method=method, lr=lr, **extra) for lr in lrs]


def frange(lo, hi, step=0.5):
    n = int(round((hi - lo) / step))
    return [lo + i * step for i in range(n + 1)]


BEST = {"sp": -6.0, "mup": -4.5, "hyperp": -3.5}


def group_mults():
    out = []
    for method, lr in BEST.items():
        out += [dict(method=method, lr=lr, mult_B=m) for m in (0.25, 0.5, 2, 4, 8)]
        out += [dict(method=method, lr=lr, mult_A=m) for m in (0.25, 0.5, 2, 4)]
    for lr in (-3.5, -4.5):
        out += [dict(method="hyperp", lr=lr, init_A=k) for k in (4, 16)]
    return out


GROUPS = {
    "tuned_grid": (grid("sp", frange(-7, -5)) + grid("mup", frange(-5.5, -3.5)) + grid("hyperp", frange(-4.5, -2))
                   + grid("hyperp", frange(-5.5, -3.5), free_A=True)),
    "group_mults": group_mults(),
    "anytime_probe": ([dict(method="anytime")]
                      + [dict(method="anytime", level=k) for k in (2, 4, 8)]
                      + [dict(method="anytime", mult_B=k) for k in (2, 4, 8)]
                      + [dict(method="anytime", mult_A=k) for k in (2, 4)]
                      + [dict(method="anytime", force_t0=t) for t in (100, 500)]
                      + [dict(method="anytime", init_A=4)]
                      + [dict(method="anytime", alpha=a) for a in (0.75, 0.25)]),
    # not asked for: the mup-through-EngineOptimizer control with mup's eps as well
    "controls": grid("hyperp", (-4.5, -4.0), free_A=True, eps_mup=True),
}
for _specs in GROUPS.values():
    for _spec in _specs:
        validate(_spec)


def resolve(names: str) -> list[dict]:
    out, seen = [], set()
    for item in names.split(","):
        specs = GROUPS[item] if item in GROUPS else [parse_name(item)]
        for spec in specs:
            if name_of(spec) not in seen:
                seen.add(name_of(spec))
                out.append(spec)
    return out


# ----- building an arm with the modifications ----------------------------------------------------------------

def adapter_type(name: str) -> str:
    return next(t for t in TARGETS if t in name.split("."))


def is_A(name: str) -> bool:
    return ".A." in name


def is_B(name: str) -> bool:
    return ".B." in name


def lr_mult(spec: dict, name: str) -> float:
    return spec.get("mult_A", 1) if is_A(name) else spec.get("mult_B", 1) if is_B(name) else 1


class _Build:
    """State shared by the patched hooks of one `make_arm` call."""

    def __init__(self, spec, width, depth, task):
        self.spec, self.width, self.depth, self.task = spec, width, depth, task
        self.model = None


_ACTIVE: list[_Build] = []


class HookedEngineOptimizer(EngineOptimizer):
    """EngineOptimizer whose groups are modified before it reads them (its radius / anchors / ratios / null models are
    all built from the groups at construction): free_A, then the lr multipliers."""

    def __init__(self, groups, **kwargs):
        if _ACTIVE:
            modify_engine_groups(groups, _ACTIVE[-1], lr_free=kwargs.get("lr_free", False))
        super().__init__(groups, **kwargs)


def modify_engine_groups(groups, build: _Build, lr_free: bool) -> None:
    spec, model = build.spec, build.model
    names = {id(p): n for n, p in model.named_parameters()}
    for g in groups:
        g["name"] = names[id(g["params"][0])]
    if spec.get("free_A"):
        traced, rules, _ = xc.engine(build.task.name, "mup")
        depths = {a: build.depth for a in set(build.task.stacks.values())}
        mup = {g["name"]: g for g in xc.trainable(traced.param_groups(model, rules, build.width, 1.0, xc.ADAM_EPS, depths))}
        base_lr = 1.0 if lr_free else 2.0 ** spec["lr"]
        for g in groups:
            if is_A(g["name"]):
                g["sphere"], g["step"] = False, "raw"
                g["lr"] = base_lr * mup[g["name"]]["lr"]
                g["eps"] = mup[g["name"]]["eps"]
            elif spec.get("eps_mup"):
                g["eps"] = mup[g["name"]]["eps"]
    for g in groups:
        g["lr"] *= lr_mult(spec, g["name"])


@contextlib.contextmanager
def building(spec, width, depth, task):
    """Patch `xarch_common` for one `make_arm` call: A is scaled by init_A right after the base loads (before any
    optimizer exists), and EngineOptimizer applies the group modifications."""
    build = _Build(spec, width, depth, task)
    original_load, original_opt = xc.load_pretrained, xc.EngineOptimizer

    def load_pretrained(model, w, d, allow_random=False):
        original_load(model, w, d, allow_random)
        build.model = model
        k = spec.get("init_A", 1)
        if k != 1:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if is_A(n):
                        p.mul_(k)

    xc.load_pretrained, xc.EngineOptimizer = load_pretrained, HookedEngineOptimizer
    _ACTIVE.append(build)
    try:
        yield build
    finally:
        _ACTIVE.pop()
        xc.load_pretrained, xc.EngineOptimizer = original_load, original_opt


def build_arm(spec: dict, width: int, depth: int, seed: int, allow_random_base: bool = False) -> xc.Arm:
    validate(spec)
    task = xc.TASKS["lora"]
    method = spec["method"]
    lr = None if spec.get("lr") is None else 2.0 ** spec["lr"]
    with building(spec, width, depth, task) as build:
        arm = xc.make_arm(task, method, width, depth, seed, lr, allow_random_base=allow_random_base)
    model, opt = arm.model, arm.opt
    names = {id(p): n for n, p in model.named_parameters()}
    if method == "sp":
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        groups = [{"params": [p for n, p in trainable if is_A(n)], "name": "A", "lr": lr * spec.get("mult_A", 1)},
                  {"params": [p for n, p in trainable if is_B(n)], "name": "B", "lr": lr * spec.get("mult_B", 1)}]
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.99), eps=xc.ADAM_EPS, weight_decay=0.0)
        arm = xc.Arm(model, opt, xc.scaled_schedule(opt, xc.cosine))
    elif method == "mup":
        for g in opt.param_groups:
            g["name"] = names[id(g["params"][0])]
            g["lr"] *= lr_mult(spec, g["name"])
        arm.schedule = xc.scaled_schedule(opt, xc.cosine)     # (the schedule's base lrs are read at construction)
    elif method == "hyperp":
        arm.schedule = xc.scaled_schedule(opt, xc.cosine)     # (the groups were modified before construction)
    if method == "anytime":
        if spec.get("alpha") is not None:
            opt.duration_rules = dataclasses.replace(opt.duration_rules, lr=Mono.of(tokens=-spec["alpha"]))
        arm.info = dict(first_start=opt.first_start, window=opt.window, check_every=opt.check_every,
                        sphere_matrices=len(opt.anchors))       # the detector's schedule (before it is disabled)
        if spec.get("force_t0") is not None:
            opt.window = 10 ** 9                       # the detector never fires: the switch is forced
    return arm


# ----- diagnostics ----------------------------------------------------------------------------------------------

def adapters(model):
    """name -> parameter, for A and B."""
    return {n: p for n, p in model.named_parameters() if is_A(n) or is_B(n)}


def chord_angle(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return 2 * math.asin(min((a / a.norm() - b / b.norm()).norm().item() / 2, 1.0))


class Diagnostics:
    def __init__(self, model):
        self.params = adapters(model)
        self.A0 = {n: p.detach().clone() for n, p in self.params.items() if is_A(n)}

    def by_type(self, values: dict[str, float], select) -> dict:
        out = {"all": float(np.mean([v for n, v in values.items() if select(n)]))}
        for t in TARGETS:
            vals = [v for n, v in values.items() if select(n) and adapter_type(n) == t]
            if vals:
                out[t] = float(np.mean(vals))
        return out

    @torch.no_grad()
    def snapshot(self) -> dict:
        a_growth = {n: p.norm().item() / self.A0[n].norm().item() for n, p in self.params.items() if is_A(n)}
        a_angle = {n: chord_angle(p, self.A0[n]) for n, p in self.params.items() if is_A(n)}
        b_norm = {n: p.norm().item() for n, p in self.params.items() if is_B(n)}
        return {"A_growth": self.by_type(a_growth, is_A), "A_angle": self.by_type(a_angle, is_A),
                "B_norm": self.by_type(b_norm, is_B)}


def describe_arm(arm: xc.Arm, spec: dict) -> list[str]:
    """Human-readable summary of the groups (used by --describe and the smoke tests)."""
    opt, names = arm.opt, {id(p): n for n, p in arm.model.named_parameters()}
    lines = []
    seen = set()
    for i, g in enumerate(opt.param_groups):
        name = g.get("name") or names[id(g["params"][0])]
        kind = (adapter_type(name) + (".A" if is_A(name) else ".B")) if (is_A(name) or is_B(name)) else name
        if len(opt.param_groups) > 30 and kind in seen:
            continue
        seen.add(kind)
        ratio = opt.ratios[i] if getattr(opt, "lr_free", False) else None
        extra = "" if "transform" not in g else f" transform={g['transform'].name} sphere={g['sphere']} step={g['step']}"
        radius = ""
        if len(opt.state[g["params"][0]]) and "radius" in opt.state[g["params"][0]]:
            radius = f" radius={float(opt.state[g['params'][0]]['radius']):.4g}"
        lines.append(f"  {name:<22} lr={g['lr']:.5g}" + (f" ratio={ratio:.5g}" if ratio is not None else "")
                     + f" eps={g.get('eps', float('nan')):.3g} |p|={g['params'][0].norm().item():.4g}{extra}{radius}")
    o = arm.opt
    if isinstance(o, EngineOptimizer) and o.lr_free and o.anytime:
        first = next(t for t in range(0, 10 ** 6, o.check_every) if t >= o.window + o.first_start and t > 0)
        lines.append(f"  anytime: window={o.window} check_every={o.check_every} first_start={o.first_start} "
                     f"first possible check at step {first}; sphere matrices {len(o.anchors)}")
    return lines


# ----- running ----------------------------------------------------------------------------------------------------

def run_variant(spec: dict, width: int, depth: int, seed: int, steps: int, data=None, allow_random_base: bool = False,
                batch_size: int | None = None) -> dict:
    task = xc.TASKS["lora"]
    data = data or xc.dataset(task.data)
    name = name_of(spec)
    t_start = time.time()
    arm = build_arm(spec, width, depth, seed, allow_random_base)
    model, opt = arm.model, arm.opt
    anytime = spec["method"] == "anytime"
    engine_opt = isinstance(opt, EngineOptimizer)
    diag = Diagnostics(model)
    gen = torch.Generator().manual_seed(1000 + seed)
    bs = batch_size or task.batch_size
    record = dict(variant=name, spec=spec, task="lora", method=spec["method"], lr=spec.get("lr"), width=width,
                  depth=depth, seed=seed, steps=steps, batch_size=bs, device=xc.DEVICE)
    if anytime:
        record.update(arm.info)
    model.train()
    train_loss, interval, curve = [], [], []
    scaled, eta0_dog = False, None
    for t in range(steps):
        arm.schedule(t, steps)
        inputs, target = data.batch(gen, bs)
        loss = task.loss(model(*inputs), target)
        if not torch.isfinite(loss):
            record.update(diverged=t, val_loss=float("inf"), test_loss=float("inf"), seconds=time.time() - t_start,
                          curve=curve)
            return record
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        interval.append(loss.item())
        if t >= steps - max(1, steps // 20):
            train_loss.append(interval[-1])
        if anytime:
            if spec.get("force_t0") is not None and opt.t == spec["force_t0"]:
                opt.t0, opt.eta0 = opt.t, opt.etas[-1]
            if opt.t0 is not None and not scaled:      # the switch happened at this step
                eta0_dog, scaled = opt.eta0, True
                opt.eta0 = eta0_dog * spec.get("level", 1)
        if (t + 1) % LOG_EVERY == 0 or t + 1 == steps:
            row = {"step": t + 1, "train_loss": float(np.mean(interval)), **diag.snapshot()}
            if getattr(opt, "lr_free", False):
                row["eta"] = float(opt.angle)
                row["displacement"] = float(opt.displacement())
            else:
                row["lr_factor"] = float(opt.param_groups[0]["lr"])
            curve.append(row)
            interval = []
    record["train_loss"] = float(np.mean(train_loss))
    final = diag.snapshot()
    evals = {}
    for label, context in arm.evaluations():
        with context:
            evals[label] = {split: xc.evaluate(task, model, data, split) for split in ("val", "test")}
    label = min(evals, key=lambda k: evals[k]["val"]["loss"]) if arm.averages else "last"
    finite = all(math.isfinite(evals[k]["val"]["loss"]) for k in evals)
    record.update(choice=label, evals=evals, seconds=time.time() - t_start, diverged=None if finite else steps,
                  diag=final, curve=curve,
                  **{f"{s}_{m}": v for s in ("val", "test") for m, v in evals[label][s].items()})
    if anytime:
        record.update(t0=opt.t0, eta0_dog=eta0_dog, eta0=opt.eta0, checks=[list(c) for c in opt.checks],
                      steps_after_switch=None if opt.t0 is None else steps - opt.t0)
    return record


def load_records(path) -> list[dict]:
    return xc.load(path)


def key_of(r: dict) -> tuple:
    return (r["variant"], r["width"], r["depth"], r["seed"], r["steps"])


def run_all(specs, width, depth, seeds, steps, out, **kwargs):
    done = {key_of(r) for r in load_records(out)}
    total = len(specs) * len(seeds)
    n = 0
    for spec in specs:
        for seed in seeds:
            n += 1
            name = name_of(spec)
            if (name, width, depth, seed, steps) in done:
                continue
            t = time.time()
            r = run_variant(spec, width, depth, seed, steps, **kwargs)
            xc.append(out, r)
            extra = f" t0={r.get('t0')}" if spec["method"] == "anytime" else ""
            print(f"[{n}/{total}] {name} seed {seed}: val {r['val_loss']:.4f} test {r['test_loss']:.4f}{extra} "
                  f"({time.time() - t:.0f}s)", flush=True)


# ----- report -----------------------------------------------------------------------------------------------------

def ms(values) -> str:
    return f"{np.mean(values):.4f} +- {np.std(values, ddof=1) if len(values) > 1 else 0.0:.4f}"


def report(path, width, depth, steps) -> str:
    records = [r for r in load_records(path) if (r["width"], r["depth"], r["steps"]) == (width, depth, steps)]
    by: dict[str, list[dict]] = {}
    for r in records:
        by.setdefault(r["variant"], []).append(r)
    rows = []
    for name, rs in by.items():
        test = [r["test_loss"] for r in rs]
        rows.append((float(np.mean(test)), name, rs))
    rows.sort(key=lambda x: x[0])
    tuned = [m for m, name, rs in rows if rs[0]["method"] in xc.TUNED and math.isfinite(m)]
    best = min(tuned) if tuned else float("nan")
    best_name = next((n for m, n, rs in rows if m == best), "")
    lines = [f"LoRA gap, width {width} depth {depth} steps {steps}: {len(records)} runs, {len(by)} variants",
             f"best tuned variant: {best_name} test {best:.4f}; gap = test mean - that",
             f"{'variant':<44}{'seeds':>6}  {'test':<17}{'val mean':>9}{'gap':>9}  diagnostics"]
    for m, name, rs in rows:
        val = [r["val_loss"] for r in rs]
        diverged = [r["seed"] for r in rs if r.get("diverged") is not None]
        text = f"{name:<44}{len(rs):>6}  {ms([r['test_loss'] for r in rs]):<17}{np.mean(val):>9.4f}{m - best:>+9.4f}  "
        notes = []
        if diverged:
            notes.append(f"DIVERGED seeds {diverged}")
        finals = [r["diag"] for r in rs if "diag" in r]
        if finals:
            notes.append(f"A growth {np.mean([d['A_growth']['all'] for d in finals]):.3f}")
            notes.append(f"A angle {np.mean([d['A_angle']['all'] for d in finals]):.3f}")
            notes.append(f"|B| {np.mean([d['B_norm']['all'] for d in finals]):.3f}")
        if rs[0]["method"] == "anytime":
            notes.append("t0 " + "/".join(str(r.get("t0")) for r in rs))
            eta = [r["eta0"] for r in rs if r.get("eta0")]
            if eta:
                notes.append(f"eta0 2^{np.mean(np.log2(eta)):.2f}")
            notes.append("r " + "/".join(str(r.get("choice")).replace("r=", "") for r in rs))
        lines.append(text + "; ".join(notes))
    return "\n".join(lines)


# ----- CLI --------------------------------------------------------------------------------------------------------

def describe(names, width, depth, seed, allow_random_base):
    task = xc.TASKS["lora"]
    data = xc.dataset(task.data)
    for spec in resolve(names):
        arm = build_arm(spec, width, depth, seed, allow_random_base)
        print(f"{name_of(spec)}  {spec}")
        # one training step: the sphere radius is recorded at the first step
        gen = torch.Generator().manual_seed(1000 + seed)
        inputs, target = data.batch(gen, task.batch_size)
        arm.schedule(0, 100)
        task.loss(arm.model(*inputs), target).backward()
        arm.opt.step()
        print("\n".join(describe_arm(arm, spec)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="tuned_grid", help=f"names and / or groups {sorted(GROUPS)}, comma-separated")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results/lora_gap.jsonl")
    ap.add_argument("--report", action="store_true", help="print the report of --out instead of running")
    ap.add_argument("--describe", default=None, help="variants to build and take one step of (no run); prints groups")
    ap.add_argument("--list", action="store_true", help="print the groups' variant names and run counts")
    ap.add_argument("--eval-windows", type=int, default=None, help="smoke tests only: fewer evaluation windows")
    ap.add_argument("--allow-random-base", action="store_true", help="smoke tests only: no pretrained base needed")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.list:
        for g, specs in GROUPS.items():
            print(f"{g}: {len(specs)} variants x {len(seeds)} seeds = {len(specs) * len(seeds)} runs")
            for s in specs:
                print("   ", name_of(s))
        return
    if args.report:
        print(report(args.out, args.width, args.depth, args.steps))
        return
    if args.describe:
        describe(args.describe, args.width, args.depth, seeds[0], args.allow_random_base)
        return
    data = xc.dataset(xc.TASKS["lora"].data)
    if args.eval_windows:
        data.eval_windows = args.eval_windows
    run_all(resolve(args.variants), args.width, args.depth, seeds, args.steps, args.out, data=data,
            allow_random_base=args.allow_random_base)


if __name__ == "__main__":
    main()
