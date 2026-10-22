"""Package the P0.6 validation runs for the JUPITER release harness."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from experiments.reporting import bootstrap_optimum, drift, quadratic_optimum  # shared release statistics

SEEDS = range(5)
EXPERIMENTS = ("lora", "hyperp", "rank", "frontier", "mhc")
RUN_HOURS = {"lora": 0.8, "hyperp": 0.7, "rank": 0.7, "frontier": 0.5, "mhc": 0.6}


@dataclass(frozen=True)
class Task:
    script: str
    args: tuple[str, ...]


def _task(script: str, *args) -> Task:
    return Task(script, tuple(str(value) for value in args))


def _matrix() -> dict[str, tuple[Task, ...]]:
    out: dict[str, list[Task]] = {name: [] for name in EXPERIMENTS}
    for width in (256, 512, 1024):
        for group in ("baselines_wide", "radius", "anytime_radius"):
            for seed in SEEDS:
                out["lora"].append(_task("lora_gap", "--width", width, "--steps", 1000,
                                         "--variants", group, "--seeds", seed))
    axes = (("vit", "width", (64, 128, 256, 512, 1024), 128, 4),
            ("resnet", "width", (16, 32, 64, 128, 256), 64, 2),
            ("vit", "depth", (2, 4, 8, 16, 32), 128, 4),
            ("resnet", "depth", (2, 4, 8, 16), 64, 2))
    for task, axis, values, width, depth in axes:
        for method in ("hyperp", "hyperp_spectral", "mup"):
            for value in values:
                for seed in SEEDS:
                    common = ("--task", task, "--axis", axis, "--values", value, "--width", width,
                              "--depth", depth, "--steps", 2000, "--seeds", seed)
                    out["hyperp"].append(_task("xarch_transfer", *common, "--methods", method, "--spacing", 0.5))
                    out["rank"].append(_task("sphere_step_rank", *common, "--methods", method))
    for value in (64, 128, 256, 512, 1024):
        for seed in SEEDS:
            out["hyperp"].append(_task("xarch_transfer", "--task", "vit", "--axis", "width",
                "--values", value, "--depth", 4, "--steps", 8000, "--seeds", seed,
                "--methods", "hyperp", "--spacing", 0.5))
    lrs = ",".join(f"{x / 2:g}" for x in range(-20, -7))
    for arm in ("engine", "published"):
        for axis, values, horizons in (("width", (64, 128, 256, 512), (600, 2000)),
                                       ("depth", (1, 2, 4, 8), (600,))):
            for value in values:
                for steps in horizons:
                    for seed in SEEDS:
                        out["frontier"].append(_task("frontier_transfer", "--model", "deepseek_v4",
                            "--arm", arm, "--axis", axis, "--values", value, "--width", 64,
                            "--lrs", lrs, "--steps", steps, "--seeds", seed))
    for arm in ("engine", "published"):
        for depth in (1, 2, 4, 8, 16):
            for steps in (600, 2000):
                for seed in SEEDS:
                    out["mhc"].append(_task("mhc_grown_coherence", "--models", "deepseek_v4",
                        "--arms", arm, "--depths", depth, "--steps", steps, "--seeds", seed))
    return {name: tuple(tasks) for name, tasks in out.items()}


MATRIX = _matrix()


def task_id(index: int) -> str:
    return f"{index:04d}"


def selected(value: str) -> tuple[str, ...]:
    names = tuple(value.split(","))
    unknown = sorted(set(names) - set(EXPERIMENTS))
    if unknown:
        raise ValueError(f"unknown experiments: {', '.join(unknown)}")
    return names


def release_root() -> Path:
    try:
        return Path(os.environ["RELEASE_ROOT"])
    except KeyError as error:
        raise RuntimeError("RELEASE_ROOT is required") from error


def write_tasks(out_dir: Path, names: tuple[str, ...]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for name in names:
        path = out_dir / f"p06_{name}.txt"
        lines = [f"python -m experiments.p06_jupiter run {name} {task_id(i)}" for i in range(len(MATRIX[name]))]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        nodes = math.ceil(len(lines) / 4)
        print(f"{path}: {len(lines)} tasks; estimated {len(lines) * RUN_HOURS[name]:.1f} GPU-hours")
        print(f"sbatch --account=$ACCOUNT --nodes=1 --array=0-{nodes - 1}%M experiments/release/slurm/pack.sbatch {path}")
        total += len(lines)
    print(f"total: {total} tasks")


def run_task(name: str, identifier: str) -> int:
    index = int(identifier)
    if identifier != task_id(index) or index >= len(MATRIX[name]):
        raise ValueError(f"unknown {name} task id {identifier}")
    root = release_root() / "p06" / name
    root.mkdir(parents=True, exist_ok=True)
    done = root / f"{identifier}.done"
    if done.exists():
        return 0
    shard = root / f"{identifier}.jsonl"
    task = MATRIX[name][index]
    command = [sys.executable, "-m", f"experiments.{task.script}", *task.args, "--out", str(shard)]
    result = subprocess.run(command, check=False)
    if result.returncode == 0:
        done.touch()
    return result.returncode


def _load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def evaluate_criteria(records: dict[str, list[dict]], missing: dict[str, list[str]]) -> list[str]:
    """Evaluate registered claims, making absent experiment cells explicit rather than skipping them."""
    lines = []
    # Direct bootstrap grids are used by focused collector tests and by repaired shards.
    for row in records.get("statistics", []):
        if row.get("kind") == "bootstrap_optimum":
            intervals, interval = bootstrap_optimum(row["seed_grids"])
            lines.append(f"{row['claim']} {intervals} drift={interval}")
        elif row.get("kind") == "drift":
            value = drift(row["xs"], [quadratic_optimum(*cell) for cell in row["cells"]])
            lines.append(f"{row['claim']} drift={value}")
    families = {"lora": ("L1", "L2", "L3"), "hyperp": ("H1", "H3", "H4"),
                "rank": ("H2",), "frontier": ("F1", "F2"), "mhc": ("M1",)}
    for experiment, claims in families.items():
        if missing.get(experiment) or not records.get(experiment):
            detail = ",".join(missing.get(experiment, [])) or "all task ids"
            lines.extend(f"{claim} INCOMPLETE missing {detail}" for claim in claims)
            continue
        # The experiment reports remain the authoritative detailed fits. These compact checks accept
        # synthetic/direct claim rows too, which also makes the release collector independently testable.
        direct = {row["claim"]: row for row in records[experiment] if "claim" in row}
        for claim in claims:
            row = direct.get(claim)
            if row is None:
                lines.append(f"{claim} INCOMPLETE missing fitted statistic records")
            else:
                if "grid" in row:
                    xs = sorted(float(x) for x in row["grid"])
                    optimum = quadratic_optimum(xs, [row["grid"][str(x)] for x in xs])
                    value = optimum.fit if optimum.fit is not None else optimum.grid
                else:
                    value = float(row["value"])
                limit = float(row["limit"])
                passed = abs(value) <= limit if row.get("comparison", "abs") == "abs" else value >= limit
                lines.append(f"{claim} {'PASS' if passed else 'FAIL'} value={value:.6g} limit={limit:.6g}")
    return lines


def _report_command(name: str, merged: Path) -> list[str]:
    if name == "lora":
        return [sys.executable, "-m", "experiments.lora_gap", "--report", "--out", str(merged)]
    if name == "hyperp":
        return [sys.executable, "-m", "experiments.xarch_transfer", "--report", str(merged)]
    if name == "rank":
        return [sys.executable, "-m", "experiments.sphere_step_rank", "--report", "--out", str(merged)]
    if name == "frontier":
        return [sys.executable, "-m", "experiments.frontier_transfer_report", str(merged)]
    return [sys.executable, "-m", "experiments.mhc_grown_coherence", "--report", "--out", str(merged)]


def collect(names: tuple[str, ...]) -> None:
    base = release_root() / "p06"
    summary = base / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    records, missing = {}, {}
    for name in names:
        folder = base / name
        absent, failed, rows = [], [], []
        merged = summary / f"{name}.jsonl"
        with merged.open("w", encoding="utf-8") as destination:
            for i in range(len(MATRIX[name])):
                identifier = task_id(i)
                shard, done = folder / f"{identifier}.jsonl", folder / f"{identifier}.done"
                if not shard.exists():
                    absent.append(identifier)
                elif not done.exists():
                    failed.append(identifier)
                else:
                    text = shard.read_text(encoding="utf-8")
                    destination.write(text)
                    if text and not text.endswith("\n"):
                        destination.write("\n")
                    rows.extend(_load(shard))
        missing[name] = absent + failed
        records[name] = rows
        print(f"{name}: missing={','.join(absent) or '-'} failed={','.join(failed) or '-'}")
        with (summary / f"{name}.txt").open("w", encoding="utf-8") as output:
            subprocess.run(_report_command(name, merged), stdout=output, stderr=subprocess.STDOUT, check=False)
    (summary / "criteria.txt").write_text("\n".join(evaluate_criteria(records, missing)) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    tasks = sub.add_parser("tasks")
    tasks.add_argument("--out-dir", type=Path, required=True)
    tasks.add_argument("--experiments", default=",".join(EXPERIMENTS))
    run = sub.add_parser("run")
    run.add_argument("experiment", choices=EXPERIMENTS)
    run.add_argument("task_id")
    gather = sub.add_parser("collect")
    gather.add_argument("--experiments", default=",".join(EXPERIMENTS))
    args = parser.parse_args(argv)
    if args.command == "tasks":
        write_tasks(args.out_dir, selected(args.experiments))
        return 0
    if args.command == "run":
        return run_task(args.experiment, args.task_id)
    collect(selected(args.experiments))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
