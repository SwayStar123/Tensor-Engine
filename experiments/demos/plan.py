"""The demos' plan (PROTOCOL.md): variants, pairs, and every phase's runs as release `RunConfig`s, their job lists and
their cost.

    python -m experiments.demos.plan jobs PHASE --root ROOT      # ROOT/configs/*.json and ROOT/jobs/PHASE.txt
    python -m experiments.demos.plan cost [--usd-per-gpu-hour X]  # the planned GPU-hours (PROTOCOL "Compute")
    python -m experiments.demos.plan mfu --root ROOT              # the smoke runs' measured MFU against the assumed

A phase's runs follow from the finished runs under ROOT (`finished`); a run already finished is not listed again.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from experiments import verdicts
from experiments.release import analyze, sweep
from experiments.release.config import RunConfig

VARIANTS = {
    "qk": {"mixer": "attention", "qk_norm": True, "granularity": 0},
    "noqk": {"mixer": "attention", "qk_norm": False, "granularity": 0},
    "gdn": {"mixer": "gdn", "qk_norm": False, "granularity": 0},
    "kda": {"mixer": "kda", "qk_norm": False, "granularity": 0},
    "moe1": {"mixer": "attention", "qk_norm": True, "granularity": 1},
    "moe4": {"mixer": "attention", "qk_norm": True, "granularity": 4},
}
PAIRS = {"qk_norm": ("qk", "noqk"), "decay": ("gdn", "kda"), "granularity": ("moe1", "moe4")}    # (A, B)
ARMS = ("engine", "sp", "mup")
WIDTHS = (256, 512, 1024, 2048)
PROXY = WIDTHS[0]
DEPTH = 4
TOKENS = 2**28                         # every run's training tokens, at batch 256 x 1024 (1024 steps)
GRANULARITY_TRACE = [1, 2]             # the routed variants' traced granularity axis
POINTS = {"proxy": 9, "width": 7}      # half-octave lr grid points
PROXY_SEEDS = (1, 2, 3)
COMPARED = sweep.w_compared_seeds()    # gate 2.1's compared seeds 2..17, on seed 1's finite block
ARM_D_SEEDS = COMPARED[:3]             # arm (d)'s repeats (PROTOCOL "Arm (d)")
ARM_D_SCAN = (-2, -1, 0, 1, 2)         # arm (d)'s per-group scan: log2 multipliers of a group's lr
ARM_D_GRID = 7                         # d1's half-octave grid points
TAU = verdicts.drift_tolerance(math.log2(WIDTHS[-1] / PROXY))    # ±τ octaves per doubling over the 3 doublings
SMOKE_STEPS = 40
PHASES = ("smoke", "P", "Px", "W1", "Wx", "W2", "X")
CONTINGENCY = sweep.PROTOCOL["contingency"]


class Diverged(ValueError):
    """Every seed-1 run of a grid diverged: the cell is undetermined (a result, not an error)."""


def best(values, what):
    """The index of the least of ``values``; `Diverged` when none is finite."""
    if not any(math.isfinite(value) for value in values):
        raise Diverged(f"{what}: every run diverged")
    return min(range(len(values)), key=values.__getitem__)


def config(variant, arm, width, log2_lr, seed):
    """One run of ``variant``'s ``arm``: the release's W-stage Llama run (`sweep.base_config`, one GPU) at DEPTH and
    TOKENS, the variant's mixer / QK-norm / FFN, μP's base width the proxy's. Its micro-batch is the release's memory
    model's (attention Llama, 80 GiB), halved for the delta mixers and routed experts, whose activations it does not
    model (assumed; the smoke phase measures the peak)."""
    c = sweep.base_config("small", "W", "llama", arm, width, DEPTH, log2_lr, seed, nodes=1, tokens=TOKENS)
    shape = VARIANTS[variant]
    c.update(shape, mup_base_width=PROXY, name=f"{variant}-{arm}-d{width}-lr{log2_lr:g}-s{seed}")
    c["trace_axes"] = {"width": c["trace_axes"]["width"],    # depth fixed at DEPTH, untraced (PROTOCOL "Model")
                       **({"granularity": GRANULARITY_TRACE} if shape["granularity"] else {})}
    if (shape["mixer"], shape["granularity"]) != ("attention", 0):
        c["micro_seqs"] = max(1, c["micro_seqs"] // 2)
    return c


def smoke(variant):
    """SMOKE_STEPS steps of the variant's engine arm at the largest width: throughput (MFU) and peak memory."""
    c = config(variant, "engine", WIDTHS[-1], sweep.PROTOCOL["centres"]["llama"]["engine"], 1)
    tokens = SMOKE_STEPS * c["batch_seqs"] * c["seq"]
    c.update(stage="smoke", name="smoke-" + c["name"], tokens=tokens, eval_every=0, final_eval_tokens=2**20,
             reference={"batch_seqs": c["batch_seqs"], "tokens": tokens})
    return c


def variant_of(row):
    found = [name for name, shape in VARIANTS.items() if all(row[key] == value for key, value in shape.items())]
    if not found:
        raise ValueError(f"{row['name']} is none of the demos' variants")
    return found[0]


def finished(root):
    """The final records of the finished runs under ``root``."""
    return sweep._results(Path(root) / "runs")


def losses(rows, variant, arm, width):
    """{(log2 lr, seed): val loss, inf where it diverged} of a curve's grid runs."""
    return {(row["log2_lr"], row["seed"]): analyze.measured_loss(row) for row in rows
            if row["stage"] == "W" and (variant_of(row), row["arm"], row["width"]) == (variant, arm, width)}


def registered(rows, variant, arm, width):
    """A curve's registered grid: POINTS["proxy"] around the arm's release centre at the proxy; elsewhere
    POINTS["width"] around the proxy optimum, its zero-shot transfer."""
    if width == PROXY:
        return sweep.half_grid(sweep.PROTOCOL["centres"]["llama"][arm], POINTS["proxy"])
    return sweep.half_grid(proxy_optimum(rows, variant, arm), POINTS["width"])


def seed_one(rows, variant, arm, width):
    """(seed 1's {lr: loss}, the registered grid); `verdicts.Pending` until the registered grid is in."""
    found = {lr: loss for (lr, seed), loss in losses(rows, variant, arm, width).items() if seed == 1}
    grid = registered(rows, variant, arm, width)
    if missing := [lr for lr in grid if lr not in found]:
        raise verdicts.Pending(f"{variant} {arm} d{width}: seed 1 lacks log2 lrs {missing}", missing)
    return found, grid


def extension(rows, variant, arm, width):
    """The two lrs beyond the registered grid's edge where seed 1's grid-only best lies on it (else none)."""
    found, grid = seed_one(rows, variant, arm, width)
    lowest = grid[best([found[lr] for lr in grid], f"{variant} {arm} d{width} seed 1")]
    if lowest == grid[0]:
        return [grid[0] - 1, grid[0] - 0.5]
    return [grid[-1] + 0.5, grid[-1] + 1] if lowest == grid[-1] else []


def curve(rows, variant, arm, width):
    """Seed 1's lrs (registered and extension) and losses; Pending while an extension it needs is absent."""
    found, grid = seed_one(rows, variant, arm, width)
    beyond = extension(rows, variant, arm, width)
    if missing := [lr for lr in beyond if lr not in found]:
        raise verdicts.Pending(f"{variant} {arm} d{width}: seed 1 lacks its extension {missing}", missing)
    lrs = sorted([*grid, *beyond])
    return lrs, [found[lr] for lr in lrs]


def proxy_optimum(rows, variant, arm):
    """Seed 1's best lr at the proxy, its extension included: the base constant every width receives zero-shot."""
    lrs, values = curve(rows, variant, arm, PROXY)
    return lrs[best(values, f"{variant} {arm} proxy seed 1")]


def block(rows, variant, arm, width):
    """Seed 1's finite block around its best point (`sweep.finite_block`): the lrs the compared seeds run."""
    return sweep.finite_block(*curve(rows, variant, arm, width))


def cells():
    return [(variant, arm) for variant in VARIANTS for arm in ARMS]


def _phase_runs(phase, rows, variant, arm):
    if phase == "P":
        return [config(variant, arm, PROXY, lr, seed) for lr in registered(rows, variant, arm, PROXY)
                for seed in PROXY_SEEDS]
    if phase == "Px":
        return [config(variant, arm, PROXY, lr, 1) for lr in extension(rows, variant, arm, PROXY)]
    if phase == "W1":
        return [config(variant, arm, width, lr, 1) for width in WIDTHS[1:]
                for lr in registered(rows, variant, arm, width)]
    if phase == "Wx":
        return [config(variant, arm, width, lr, 1) for width in WIDTHS[1:]
                for lr in extension(rows, variant, arm, width)]
    if phase == "W2":
        return [config(variant, arm, width, lr, seed) for width in WIDTHS for lr in block(rows, variant, arm, width)
                for seed in COMPARED]
    if phase == "X":    # B at A's proxy optimum and at its own, zero-shot at every width (most are on B's grid)
        return [config(variant, arm, width, proxy_optimum(rows, source, arm), seed)
                for a, b in PAIRS.values() if b == variant for source in (a, b) for width in WIDTHS
                for seed in (1, *COMPARED)]
    raise ValueError(f"unknown phase {phase!r}: one of {PHASES}")


def phase_configs(phase, rows):
    """(the phase's configs, notes): `verdicts.Pending` (every missing prerequisite) while a cell waits for runs; a cell
    the data leave undetermined (every seed-1 run of a grid diverged) gets a note and no runs."""
    if phase == "smoke":
        return [smoke(variant) for variant in VARIANTS], []
    configs, notes, pending = {}, [], []
    for variant, arm in cells():
        try:
            runs = _phase_runs(phase, rows, variant, arm)
        except verdicts.Pending as wait:
            pending.append(wait)
            continue
        except Diverged as undetermined:
            notes.append(f"{variant} {arm}: {undetermined}")
            continue
        configs.update((c["name"], c) for c in runs)
    if pending:
        raise verdicts.Pending("; ".join(map(str, pending)), [m for wait in pending for m in wait.missing])
    return list(configs.values()), notes


def write_jobs(root, phase):
    """Write the phase's unfinished configs to ROOT/configs and their paths to ROOT/jobs/PHASE.txt; a config already on
    disk must be the same (a changed plan never resumes an old run's checkpoint)."""
    root = Path(root)
    rows = finished(root)
    done = {row["name"] for row in rows}
    configs, notes = phase_configs(phase, rows)
    paths = []
    for c in configs:
        if c["name"] in done:
            continue
        path, run = root / "configs" / f"{c['name']}.json", RunConfig(**c)
        if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(asdict(run))):
            raise ValueError(f"{path} differs from the plan's config")
        run.dump(path)
        paths.append(path)
    jobs = root / "jobs" / f"{phase}.txt"
    jobs.parent.mkdir(parents=True, exist_ok=True)
    jobs.write_text("".join(f"{path}\n" for path in paths))
    return jobs, len(paths), notes


def planned():
    """(phase, config, runs) of every phase before extensions and divergences (CONTINGENCY covers them), X as B at A's
    proxy optimum off B's grid (B at its own is on it): its lr only labels the config."""
    lr = 0.0
    out = [("smoke", smoke(variant), 1) for variant in VARIANTS]
    for variant, arm in cells():
        proxy = config(variant, arm, PROXY, lr, 1)
        out.append(("P", proxy, POINTS["proxy"] * len(PROXY_SEEDS)))
        out.append(("W2", proxy, POINTS["proxy"] * len(set(COMPARED) - set(PROXY_SEEDS))))
        for width in WIDTHS[1:]:
            wide = config(variant, arm, width, lr, 1)
            out += [("W1", wide, POINTS["width"]), ("W2", wide, POINTS["width"] * len(COMPARED))]
    for _, b in PAIRS.values():
        out += [("X", config(b, arm, width, lr, 1), 1 + len(COMPARED)) for arm in ARMS for width in WIDTHS]
    return out


def cost_table(usd_per_gpu_hour):
    """The planned GPU-hours per variant and phase at `sweep`'s assumed MFU (`sweep.config_gpu_hours`)."""
    phases = [phase for phase in PHASES if phase not in ("Px", "Wx")]
    hours = {(variant, phase): 0.0 for variant in VARIANTS for phase in phases}
    for phase, c, runs in planned():
        hours[variant_of(c), phase] += sweep.config_gpu_hours(c) * runs
    lines = ["| variant | " + " | ".join(phases) + " | total |", "|---" * (len(phases) + 2) + "|"]
    for variant in VARIANTS:
        row = [hours[variant, phase] for phase in phases]
        lines.append(f"| {variant} | " + " | ".join(f"{h:.1f}" for h in row) + f" | {sum(row):.1f} |")
    total = sum(hours.values())
    with_margin = total * (1 + CONTINGENCY)
    lines.append(f"\nTotal {total:.0f} GPU-h; with {CONTINGENCY:.0%} contingency {with_margin:.0f} GPU-h, "
                 f"${with_margin * usd_per_gpu_hour:,.0f} at ${usd_per_gpu_hour:g} per GPU-hour. MFU assumed "
                 f"(`sweep._assumed_mfu`, H100 peak {sweep.PROTOCOL['peak_flops']:.3g} FLOP/s) until the smoke phase "
                 "measures it.")
    return "\n".join(lines)


def mfu_table(root):
    """The smoke runs' measured MFU and peak memory against the assumed MFU."""
    lines = ["| run | assumed MFU | measured MFU | peak GiB |", "|---|---|---|---|"]
    for row in finished(root):
        if row["stage"] == "smoke":
            measured = "n/a" if row["mfu"] is None else f"{row['mfu']:.3f}"
            lines.append(f"| {row['name']} | {sweep._assumed_mfu('llama', row['width']):.3f} | {measured} | "
                         f"{row['max_mem_gb']} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    jobs = sub.add_parser("jobs")
    jobs.add_argument("phase", choices=PHASES)
    jobs.add_argument("--root", required=True)
    cost = sub.add_parser("cost")
    cost.add_argument("--usd-per-gpu-hour", type=float, default=2.0)
    mfu = sub.add_parser("mfu")
    mfu.add_argument("--root", required=True)
    args = parser.parse_args(argv)
    if args.command == "jobs":
        path, count, notes = write_jobs(args.root, args.phase)
        print("\n".join([*notes, f"{path}: {count} runs"]))
    elif args.command == "cost":
        print(cost_table(args.usd_per_gpu_hour))
    else:
        print(mfu_table(args.root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
