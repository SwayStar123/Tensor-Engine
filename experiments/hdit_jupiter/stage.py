"""The stage driver: asks the CPU sweep's schedule (a pure function of the run files) for the next batch of runs,
writes one config per run and one task line per GPU slot, and never runs anything itself.

    python -m experiments.hdit_jupiter.stage init  --out OUT --data DATA     # protocol, pin, budget, engine report
    python -m experiments.hdit_jupiter.stage next  --out OUT --data DATA --python "<python command>"
    python -m experiments.hdit_jupiter.stage smoke --out OUT --data DATA --python "<python command>"
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import shlex
import subprocess
from dataclasses import asdict
from pathlib import Path

from experiments import hdit_transfer as ht
from experiments import hf_transfer as hf
from experiments.hdit_jupiter.budget import run_seconds
from experiments.hdit_jupiter.config import JUPITER, RunConfig

GPUS = 4                    # slots per node; pack.sbatch gives each task line one GPU
SLOT_SECONDS = 3 * 3600     # estimated work per slot a round aims for
SAFETY = 3                  # a node's time limit is this multiple of its slowest slot's estimate, plus startup
STARTUP_SECONDS = 1200      # trace, derivation and data load of each slot's process
MAX_SECONDS = 12 * 3600
MAX_ATTEMPTS = 3            # rounds a point may be scheduled without producing its run file
SMOKE_STEPS = 30


def stage_dir(out) -> Path:
    return Path(out) / "stage"


def prepare(p: ht.Protocol, out, derived: ht.Derived) -> None:
    """Write (or check against) protocol.json, pin.json, budget.json and engine.txt. The pin is the checkout's HEAD and
    `tensor_engine/` tree; every run refuses another tree. The CPU budget rule (wall time on a shared box) does not
    apply: budget.json is the no-drop budget."""
    out = Path(out)
    if ht.engine_dirty():
        raise RuntimeError("tensor_engine/ has uncommitted changes: commit them, so the pin names the code")
    (out / "runs").mkdir(parents=True, exist_ok=True)
    done = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True)
    ht.write_once(out / "protocol.json", json.dumps(asdict(p), indent=1))
    ht.write_once(out / "pin.json", json.dumps({"commit": done.stdout.strip(), "tree": ht.tree_hash()}, indent=1))
    ht.write_once(out / "budget.json", json.dumps(asdict(ht.budget_for(1.0)), indent=1))
    ht.write_once(out / "engine.txt", derived.report)


def wanted(runs: ht.Runs, p: ht.Protocol, b: ht.Budget) -> tuple[str, list[ht.Point]]:
    """The phase and points of the next round: the proxy grids, then every sweep's schedule, then the transfer points,
    each phase complete before the next (as `ht.execute`)."""
    def unique(points):
        return list(dict.fromkeys(points))

    for phase, points in (
            ("proxy", lambda: ht.proxy_points(runs, p)),
            ("sweeps", lambda: unique(pt for s in p.sweeps for pt in ht.sweep_points(runs, p, b, s))),
            ("transfer", lambda: unique(pt for s in p.sweeps for pt in ht.transfer_points(runs, p, b, s)))):
        if found := points():
            return phase, found
    return "done", []


def assign(p: ht.Protocol, points: list[ht.Point], slots: int) -> list[list[ht.Point]]:
    """Longest-estimated-run-first onto the least loaded slot; empty slots are dropped."""
    loads, assigned = [0.0] * slots, [[] for _ in range(slots)]
    for point in sorted(points, key=lambda pt: -run_seconds(p, pt.cond)):
        slot = loads.index(min(loads))
        loads[slot] += run_seconds(p, point.cond)
        assigned[slot].append(point)
    return [a for a in assigned if a]


def hms(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def rounds(out) -> list[dict]:
    """The round log: {"round", "phase", "runs": [run names]} per submitted round."""
    log = stage_dir(out) / "rounds.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def attempts(out) -> dict[str, int]:
    """How many rounds scheduled each run (by name)."""
    counts: dict[str, int] = {}
    for entry in rounds(out):
        for name in entry["runs"]:
            counts[name] = counts.get(name, 0) + 1
    return counts


def submit_round(p: ht.Protocol, out, data, points: list[ht.Point], phase: str, python: str, max_nodes: int,
                 dry_run: bool = False) -> dict:
    """Write the round's configs and task file (one line per slot, one run after the other) unless `dry_run`; the plan
    is a dict of state, phase, tasks (the file), elements (array size), time and reason."""
    total = sum(run_seconds(p, pt.cond) for pt in points)
    nodes = min(max_nodes, max(1, math.ceil(total / (GPUS * SLOT_SECONDS))))
    slots = assign(p, points, nodes * GPUS)
    elements = math.ceil(len(slots) / GPUS)
    longest = max(sum(run_seconds(p, pt.cond) for pt in slot) for slot in slots)
    number = len(rounds(out)) + 1
    tasks = stage_dir(out) / f"hdit-{phase}-{number:02d}.tasks"
    plan = {"state": "submit", "phase": phase, "tasks": str(tasks), "elements": elements,
            "time": hms(min(MAX_SECONDS, SAFETY * longest + STARTUP_SECONDS)),
            "reason": f"round {number} ({phase}): {len(points)} runs on {len(slots)} slots in {elements} nodes, "
                      f"about {total / 3600:.1f} GPU-hours"}
    if dry_run:
        return plan
    (Path(out) / "configs").mkdir(parents=True, exist_ok=True)
    stage_dir(out).mkdir(exist_ok=True)
    lines = []
    for slot in slots:
        paths = []
        for point in slot:
            config = RunConfig.of(p, out, data, point)
            path = Path(out) / "configs" / f"{config.name}.json"
            config.dump(path)
            paths.append(shlex.quote(str(path)))
        lines.append(f"{python} -m experiments.hdit_jupiter.run {' '.join(paths)}")
    tasks.write_text("\n".join(lines) + "\n")
    with (stage_dir(out) / "rounds.jsonl").open("a") as log:
        names = [ht.run_path(Path(out), pt).stem for pt in points]
        log.write(json.dumps({"round": number, "phase": phase, "runs": names}) + "\n")
    return plan


def check_pin(out) -> None:
    pin = json.loads((Path(out) / "pin.json").read_text())
    if ht.engine_dirty() or ht.tree_hash() != pin["tree"]:
        raise RuntimeError(f"this checkout's tensor_engine/ is not the pinned tree {pin['tree']} (or is dirty)")


def next_round(out, data, python: str, max_nodes: int, dry_run: bool = False) -> dict:
    out = Path(out)
    p = hf.read_protocol(out, ht.Protocol)
    check_pin(out)
    runs = ht.load_runs(out, p)
    ht.check_trees(runs, ht.tree_hash())
    phase, points = wanted(runs, p, ht.read_budget(out))
    if phase == "done":
        return {"state": "done", "reason": "every registered sweep and transfer run is complete: analyze"}
    counts = attempts(out)
    stuck = [name for pt in points if counts.get(name := ht.run_path(out, pt).stem, 0) >= MAX_ATTEMPTS]
    if stuck:
        return {"state": "failed",
                "reason": f"scheduled {MAX_ATTEMPTS} times without a run file (see the logs): {stuck}"}
    return submit_round(p, out, data, points, phase, python, max_nodes, dry_run)


def smoke_points(p: ht.Protocol) -> list[ht.Point]:
    """The engine arm at the proxy and every sweep's target (the largest widths, depths and products), at the grid
    point of the proxy's centre."""
    conds = list(dict.fromkeys([p.proxy, *(ht.target(p, sweep) for sweep in p.sweeps)]))
    return [ht.Point("engine", cond, hf.grid_index(p.centre), 1) for cond in conds]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["init", "next", "smoke"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True, help="the CIFAR-10 python batches folder")
    ap.add_argument("--python", default="python", help="the command prefix of a task line")
    ap.add_argument("--max-nodes", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="next: print the plan, write nothing")
    args = ap.parse_args(argv)
    if args.command == "next":
        print(json.dumps(next_round(args.out, args.data, args.python, args.max_nodes, args.dry_run)))
        return
    p = dataclasses.replace(JUPITER, steps=SMOKE_STEPS) if args.command == "smoke" else JUPITER
    prepare(p, args.out, ht.derive_engine(p))
    if args.command == "smoke":
        print(json.dumps(submit_round(p, args.out, args.data, smoke_points(p), "smoke", args.python, 1)))


if __name__ == "__main__":
    main()
