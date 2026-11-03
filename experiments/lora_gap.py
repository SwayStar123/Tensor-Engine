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
Variants are named data; `--list` prints every accepted name,
e.g. ``hyperp_lr-3.5_multB2`` or ``anytime_level2``.

    python -m experiments.lora_gap --variants tuned_grid --out results/lora_gap.jsonl
    python -m experiments.lora_gap --describe hyperp_lr-3.5_multB2      # what the variant builds (no training)
    python -m experiments.lora_gap --report --out results/lora_gap.jsonl

Records: one json line per (variant, width, depth, seed, steps); resumable.
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

from experiments import xarch_common as xc
from experiments.anytime_eval import force_switch, scale_level, set_alpha
from experiments.models.lora import TARGETS
from tensor_engine.torch_optim import EngineOptimizer

LOG_EVERY = 50


# ----- variants as data -----------------------------------------------------------------------------------

def variant(name: str, method: str, **changes) -> dict:
    """A named experiment specification; CLI names are data, not a parsed serialization."""
    return {"name": name, "method": method, **changes}


def grid(method, lrs, **extra):
    suffix = "_" + "_".join(k.replace("_", "") for k, value in extra.items() if value) if extra else ""
    return [variant(f"{method}_lr{lr:g}{suffix}", method, lr=lr, **extra) for lr in lrs]


def frange(lo, hi, step=0.5):
    n = int(round((hi - lo) / step))
    return [lo + i * step for i in range(n + 1)]


BEST = {"sp": -6.0, "mup": -4.5, "hyperp": -3.5}


def group_mults():
    out = []
    for method, lr in BEST.items():
        out += [variant(f"{method}_lr{lr:g}_multB{m:g}", method, lr=lr, mult_B=m) for m in (0.25, 0.5, 2, 4, 8)]
        out += [variant(f"{method}_lr{lr:g}_multA{m:g}", method, lr=lr, mult_A=m) for m in (0.25, 0.5, 2, 4)]
    for lr in (-3.5, -4.5):
        out += [variant(f"hyperp_lr{lr:g}_initA{k}", "hyperp", lr=lr, init_A=k) for k in (4, 16)]
    return out


RADII = (1, 4, 8, 16, 32, 64)


def radius_grid():
    """Return half-octave grids centred at each radius-adjusted learning rate."""
    out = []
    for k in RADII:
        centre = -3.5 - math.log2(k) / 2
        for lr in frange(centre - 1.5, centre + 1.5):
            name = f"hyperp_lr{lr:g}" + (f"_initA{k:g}" if k != 1 else "")
            out.append(variant(name, "hyperp", lr=lr, **({"init_A": float(k)} if k != 1 else {})))
    return out


GROUPS = {
    "radius": radius_grid(),
    "baselines_wide": grid("sp", frange(-9.5, -5.5)) + grid("mup", frange(-6.5, -3.5))
                      + grid("hyperp", frange(-6, -3.5), free_A=True),
    "anytime_radius": ([variant("anytime", "anytime"), variant("anytime_multB16", "anytime", mult_B=16.0),
                        variant("anytime_multB32", "anytime", mult_B=32.0)]
                       + [variant(f"anytime_multB{k}_level2", "anytime", mult_B=float(k), level=2.0) for k in (4, 8, 16, 32)]),
    "followups": [
        variant("anytime_multB16", "anytime", mult_B=16.0),
        variant("anytime_multB32", "anytime", mult_B=32.0),
        variant("anytime_multB8_level2", "anytime", mult_B=8.0, level=2.0),
        variant("anytime_multB16_level0.5", "anytime", mult_B=16.0, level=0.5),
        variant("anytime_multB8_t0f500", "anytime", mult_B=8.0, force_t0=500),
        variant("hyperp_lr-5.5_initA4", "hyperp", lr=-5.5, init_A=4.0),
        variant("hyperp_lr-5_initA4", "hyperp", lr=-5.0, init_A=4.0),
        variant("hyperp_lr-4_initA4", "hyperp", lr=-4.0, init_A=4.0),
        variant("hyperp_lr-5.5_initA8", "hyperp", lr=-5.5, init_A=8.0),
        variant("hyperp_lr-5_initA8", "hyperp", lr=-5.0, init_A=8.0),
        variant("hyperp_lr-4.5_initA8", "hyperp", lr=-4.5, init_A=8.0),
    ],
    "tuned_grid": (grid("sp", frange(-7, -5)) + grid("mup", frange(-5.5, -3.5)) + grid("hyperp", frange(-4.5, -2))
                   + grid("hyperp", frange(-5.5, -3.5), free_A=True)),
    "group_mults": group_mults(),
    "anytime_probe": ([variant("anytime", "anytime")]
                      + [variant(f"anytime_level{k}", "anytime", level=k) for k in (2, 4, 8)]
                      + [variant(f"anytime_multB{k}", "anytime", mult_B=k) for k in (2, 4, 8)]
                      + [variant(f"anytime_multA{k}", "anytime", mult_A=k) for k in (2, 4)]
                      + [variant(f"anytime_t0f{t}", "anytime", force_t0=t) for t in (100, 500)]
                      + [variant("anytime_initA4", "anytime", init_A=4)]
                      + [variant(f"anytime_alpha{a:g}", "anytime", alpha=a) for a in (0.75, 0.25)]),
    "controls": grid("hyperp", (-4.5, -4.0), free_A=True, eps_mup=True),
}
VARIANTS = {spec["name"]: spec for specs in GROUPS.values() for spec in specs}


def resolve(names: str) -> list[dict]:
    out = []
    for item in names.split(","):
        candidates = GROUPS.get(item, [VARIANTS[item]] if item in VARIANTS else [])
        if not candidates:
            raise ValueError(f"unknown variant {item!r}; choose a group or a listed variant")
        for spec in candidates:
            if spec not in out:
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


def modify_engine_groups(groups, model, spec: dict, width: int, depth: int, task, lr_free: bool) -> None:
    names = {id(p): n for n, p in model.named_parameters()}
    for g in groups:
        g["name"] = names[id(g["params"][0])]
    if spec.get("free_A"):
        traced, rules, _ = xc.engine(task.name, "mup")
        depths = {a: depth for a in set(task.stacks.values())}
        scale = {"width": width, **depths}
        mup = {g["name"]: g for g in xc.trainable(traced.param_groups(model, rules, scale, 1.0, xc.ADAM_EPS,
                                                                      base_betas=(0.9, 0.99)))}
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


def build_arm(spec: dict, width: int, depth: int, seed: int, allow_random_base: bool = False) -> xc.Arm:
    task = xc.TASKS["lora"]
    method = spec["method"]
    lr = None if spec.get("lr") is None else 2.0 ** spec["lr"]
    def model_hook(model):
        k = spec.get("init_A", 1)
        if k != 1:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if is_A(name):
                        parameter.mul_(k)

    def groups_hook(groups, model, lr_free):
        modify_engine_groups(groups, model, spec, width, depth, task, lr_free)

    arm = xc.make_arm(task, method, width, depth, seed, lr, allow_random_base=allow_random_base,
                      model_hook=model_hook, groups_hook=groups_hook)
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
            set_alpha(opt, spec["alpha"])
        arm.info = dict(first_start=opt.first_start, window=opt.window, check_every=opt.check_every,
                        sphere_matrices=len(opt.anchors))       # the detector's schedule (before it is disabled)
        force_switch(opt, spec.get("force_t0"))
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
    name = spec["name"]
    t_start = time.time()
    arm = build_arm(spec, width, depth, seed, allow_random_base)
    model, opt = arm.model, arm.opt
    anytime = spec["method"] == "anytime"
    diag = Diagnostics(model)
    gen = torch.Generator().manual_seed(1000 + seed)
    bs = batch_size or task.batch_size
    record = dict(variant=name, spec={k: v for k, v in spec.items() if k != "name"}, task="lora", method=spec["method"], lr=spec.get("lr"), width=width,
                  depth=depth, seed=seed, steps=steps, batch_size=bs, device=xc.DEVICE)
    if anytime:
        record.update(arm.info)
    model.train()
    train_loss, interval, curve = [], [], []
    eta0_dog = None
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
            force_switch(opt, spec.get("force_t0"))
            scaled_eta = scale_level(opt, spec.get("level", 1))
            if scaled_eta is not None:
                eta0_dog = scaled_eta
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
            name = spec["name"]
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
    return f"{np.mean(values):.4f}" if len(values) == 1 else f"{np.mean(values):.4f} +- {np.std(values, ddof=1):.4f}"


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
    tuned = [(float(np.mean([r["val_loss"] for r in rs])), name, m)
             for m, name, rs in rows if rs[0]["method"] in xc.TUNED]
    _, best_name, best = min(tuned) if tuned else (float("nan"), "", float("nan"))
    lines = [f"LoRA gap, width {width} depth {depth} steps {steps}: {len(records)} runs, {len(by)} variants",
             f"best tuned variant on validation: {best_name}; its test mean {best:.4f}; gap = test mean - that",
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
        print(f"{spec["name"]}  {spec}")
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
                print("   ", s["name"])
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
