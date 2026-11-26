"""The stage driver: asks the CPU sweep's schedule (a pure function of the run files) for the next batch of runs,
writes one config per run and one task line per GPU slot, and never runs anything itself.

    stage smoke        --root R --data D --python P    # the smoke stage's task files (PROTOCOL.md, "Stage S")
    stage smoke-report --root R                        # its gates, the time scale
    stage init   --out O --smoke R                     # protocol, pin, budget, time scale, engine report
    stage next   --out O --data D --python P           # the next round: configs, a task file, a pending record
    stage commit --out O --job J                       # the submitted round enters the log
    stage reset  --out O                               # after a stop and a fix: attempts count from here

The transfer phase waits for `O/ACCEPT_SEEDS` to hold the power rule's seed count n (PROTOCOL.md, "Verdicts and seeds").
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import shlex
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from experiments import hdit_transfer as ht
from experiments import hf_transfer as hf
from experiments.hdit_jupiter import budget, pin
from experiments.hdit_jupiter.config import JUPITER, RunConfig
from experiments.hdit_jupiter.probe import PROBES
from experiments.hdit_jupiter.run import EXECUTIONS, STOPS

# Scheduling constants (not the registered cost table): they size nodes and time limits, never what runs.
GPUS = 4                    # slots per node; pack.sbatch gives each task line one GPU
SLOT_SECONDS = 3 * 3600     # estimated work per slot a round aims for
SAFETY = 3                  # a node's time limit is this multiple of its slowest slot's estimate, plus startup
STARTUP_SECONDS = 1200      # trace, derivation and data load of each slot's process
MAX_SECONDS = 12 * 3600
MAX_ATTEMPTS = 3            # rounds a point may be scheduled without producing its run file

# Smoke gates (PROTOCOL.md, "Stage S")
MEMORY_GIB = 80
PARITY_TOLERANCE = 1e-4     # relative difference of val and test loss, GPU vs CPU, after PARITY_STEPS steps
PARITY_STEPS = 30
REQUEUE_STEPS, REQUEUE_RUNS, REQUEUE_LIMIT = 3000, 12, "00:11:00"    # USR1 arrives 60 s into the job
PARITY = dataclasses.replace(ht.Protocol(), steps=PARITY_STEPS, matmul="highest")     # the CPU proxy, CPU device
REQUEUE = dataclasses.replace(ht.Protocol(), steps=REQUEUE_STEPS, device="cuda")


def read_lines(path: Path) -> list[dict]:
    """The JSON lines of a log file; none if it does not exist."""
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def stage_dir(out) -> Path:
    return Path(out) / "stage"


def prepare(p: ht.Protocol, out, derived: ht.Derived, time_scale: float = 1.0) -> None:
    """Write (or check against) protocol.json, pin.json, budget.json, timing.json, engine.txt and refused.json. The CPU
    budget rule (wall time on a shared box) is not used: budget.json has no load factor and no drops."""
    out = Path(out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    ht.write_once(out / "protocol.json", json.dumps(asdict(p), indent=1))
    ht.write_once(out / "pin.json", json.dumps(pin.current(), indent=1))
    ht.write_once(out / "budget.json", json.dumps(asdict(ht.Budget(None, ht.SEEDS, ht.SEEDS)), indent=1))
    ht.write_once(out / "timing.json", json.dumps({"time_scale": time_scale}, indent=1))
    ht.write_once(out / "engine.txt", derived.report)
    ht.write_once(out / "refused.json", ht.refused_text(derived.refused))


def wanted(runs: ht.Runs, p: ht.Protocol, refused: ht.Refused, b: ht.Budget) -> tuple[str, list[ht.Point]]:
    """The first phase with points and its points; "done" when none has."""
    for phase in ht.PHASES:
        if points := ht.phase_points(phase, runs, p, refused, b):
            return phase, points
    return "done", []


def assign(points: list[ht.Point], slots: int, seconds: Callable[[ht.Point], float]) -> list[list[ht.Point]]:
    """Longest-estimated-run-first onto the least loaded slot; empty slots are dropped."""
    loads, assigned = [0.0] * slots, [[] for _ in range(slots)]
    for point in sorted(points, key=lambda pt: -seconds(pt)):
        slot = loads.index(min(loads))
        loads[slot] += seconds(point)
        assigned[slot].append(point)
    return [a for a in assigned if a]


def task_lines(p: ht.Protocol, out, data, slots: list[list[ht.Point]], python: str, module: str = "run") -> list[str]:
    """Write each point's config and return one task line per slot: its configs one after the other."""
    (Path(out) / "configs").mkdir(parents=True, exist_ok=True)
    lines = []
    for slot in slots:
        paths = []
        for point in slot:
            config = RunConfig.of(p, out, data, point)
            path = Path(out) / "configs" / f"{config.name}.json"
            config.dump(path)
            paths.append(shlex.quote(str(path)))
        lines.append(f"{python} -m experiments.hdit_jupiter.{module} {' '.join(paths)}")
    return lines


def hms(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


# ---------------------------------------------------------------- the round log

def log_entries(out) -> list[dict]:
    """Committed rounds ({"round", "phase", "runs", "job"}) and resets ({"reset": true}), in order."""
    return read_lines(stage_dir(out) / "rounds.jsonl")


def attempts(out) -> dict[str, int]:
    """How many committed rounds since the last reset scheduled each run (by name)."""
    counts: dict[str, int] = {}
    for entry in log_entries(out):
        if entry.get("reset"):
            counts.clear()
            continue
        for name in entry["runs"]:
            counts[name] = counts.get(name, 0) + 1
    return counts


def commit(out, job: str) -> None:
    """Enter the pending round, now submitted as `job`, into the log (a failed submission is never entered)."""
    pending = stage_dir(out) / "pending.json"
    with (stage_dir(out) / "rounds.jsonl").open("a") as f:
        f.write(json.dumps({**json.loads(pending.read_text()), "job": job}) + "\n")
    pending.unlink()


def reset(out) -> None:
    with (stage_dir(out) / "rounds.jsonl").open("a") as f:
        f.write(json.dumps({"reset": True}) + "\n")


# ---------------------------------------------------------------- rounds

def submit_round(p: ht.Protocol, out, data, points: list[ht.Point], phase: str, python: str, max_nodes: int,
                 scale: float = 1.0, dry_run: bool = False) -> dict:
    """The plan of a round (state, phase, tasks file, array size, time limit, reason); unless `dry_run`, also write its
    configs, its task file and its pending record. The estimate of a run is `scale` times the registered table's."""
    seconds = lambda pt: scale * budget.run_seconds(p, pt.cond)  # noqa: E731
    total = sum(map(seconds, points))
    nodes = min(max_nodes, max(1, math.ceil(total / (GPUS * SLOT_SECONDS))))
    slots = assign(points, nodes * GPUS, seconds)
    elements = math.ceil(len(slots) / GPUS)
    longest = max(sum(map(seconds, slot)) for slot in slots)
    if SAFETY * max(map(seconds, points)) + STARTUP_SECONDS > MAX_SECONDS:
        return {"state": "failed", "reason": f"a single run (estimated {max(map(seconds, points)):.0f} s) does not "
                                             f"fit the {MAX_SECONDS} s limit {SAFETY} times over"}
    number = sum(1 for e in log_entries(out) if not e.get("reset")) + 1
    tasks = stage_dir(out) / f"hdit-{phase}-{number:02d}.tasks"
    plan = {"state": "submit", "phase": phase, "tasks": str(tasks), "elements": elements,
            "time": hms(min(MAX_SECONDS, SAFETY * longest + STARTUP_SECONDS)),
            "reason": f"round {number} ({phase}): {len(points)} runs on {len(slots)} slots in {elements} nodes, "
                      f"about {total / 3600:.1f} GPU-hours of work"}
    if not dry_run:
        stage_dir(out).mkdir(exist_ok=True)
        tasks.write_text("\n".join(task_lines(p, out, data, slots, python)) + "\n")
        pending = {"round": number, "phase": phase, "runs": [ht.run_path(Path(out), pt).stem for pt in points]}
        (stage_dir(out) / "pending.json").write_text(json.dumps(pending))
    return plan


def unaccepted(out: Path, d: dict, points: list[ht.Point], seconds: Callable[[ht.Point], float]) -> str | None:
    """The stop reason while `out/ACCEPT_SEEDS` does not hold the power rule's n, else None: n sets every claim
    point's seeds and the transfer phase's cost, which can be large."""
    path = out / "ACCEPT_SEEDS"
    if path.exists() and path.read_text().split() == [str(d["seeds"])]:
        return None
    return (f"transfer: the power rule's seed count n = {d['seeds']} (Δ {d['delta']:.4g}, paired spread "
            f"{d['spread']:.4g}) sets {len(points)} runs, about {sum(map(seconds, points)) / 3600:.0f} GPU-hours: "
            f"accept with printf '{d['seeds']}\\n' > {shlex.quote(str(path))}, then stage.sh --reset")


def next_round(out, data, python: str, max_nodes: int, dry_run: bool = False) -> dict:
    out = Path(out)
    p = hf.read_protocol(out, ht.Protocol)
    pin.check(out)
    runs = ht.load_runs(out, p)
    ht.check_trees(runs, ht.tree_hash())
    phase, points = wanted(runs, p, ht.read_refused(out), ht.read_budget(out))
    d = ht.design(runs, p)
    if phase == "done":
        untested = f"; the paired claims are untested: {d['why']}" if d["why"] else ""
        return {"state": "done", "reason": f"every registered sweep and transfer run is complete: analyze{untested}"}
    scale = json.loads((out / "timing.json").read_text())["time_scale"]
    seconds = lambda pt: scale * budget.run_seconds(p, pt.cond)  # noqa: E731
    if phase == "transfer" and p.sequential and (stop := unaccepted(out, d, points, seconds)):
        return {"state": "failed", "reason": stop}
    counts = attempts(out)
    stuck = [name for pt in points if counts.get(name := ht.run_path(out, pt).stem, 0) >= MAX_ATTEMPTS]
    if stuck:
        return {"state": "failed",
                "reason": f"scheduled {MAX_ATTEMPTS} times without a run file (see the logs): {stuck}"}
    return submit_round(p, out, data, points, phase, python, max_nodes, scale, dry_run)


# ---------------------------------------------------------------- smoke

def smoke_points(p: ht.Protocol, refused: ht.Refused) -> list[ht.Point]:
    """The engine arm at the proxy and every sweep's target (SP where the engine refuses the target, which its other
    arms still run), at the proxy's centre grid point."""
    conds = list(dict.fromkeys([p.proxy, *(ht.target(p, sweep) for sweep in p.sweeps)]))
    return [ht.Point("sp" if cond in refused else "engine", cond, hf.grid_index(p.centre), 1) for cond in conds]


def parity_points() -> list[ht.Point]:
    return [ht.Point(arm, PARITY.proxy, hf.grid_index(PARITY.centre), 1) for arm in ("sp", "engine")]


def requeue_points() -> list[ht.Point]:
    return [ht.Point("sp", REQUEUE.proxy, k, 1) for k in range(-24, -24 + REQUEUE_RUNS)]


def smoke(root, data, python: str) -> dict:
    """Prepare the smoke directories under `root` and write the two task files: `hdit-smoke.tasks` (probes of the
    proxy and every target, the parity point on the GPU and on the CPU) and `hdit-requeue.tasks` (one slot of short
    runs, submitted with a short time limit)."""
    root = Path(root)
    probed = ht.derive_engine(JUPITER)
    prepare(JUPITER, root / "probe", probed)
    seconds = lambda pt: budget.run_seconds(JUPITER, pt.cond)  # noqa: E731
    points = smoke_points(JUPITER, probed.refused)
    lines = task_lines(JUPITER, root / "probe", data, assign(points, GPUS, seconds), python, "probe")
    parity = {"parity-gpu": dataclasses.replace(PARITY, device="cuda"), "parity-cpu": PARITY}
    derived = ht.derive_engine(PARITY)
    for name, p in parity.items():
        prepare(p, root / name, derived)
        lines += task_lines(p, root / name, data, [parity_points()], python)
    prepare(REQUEUE, root / "requeue", ht.Derived({}, {}, {}, "no engine arm\n"))
    requeue = task_lines(REQUEUE, root / "requeue", data, [requeue_points()], python)
    (root / "hdit-smoke.tasks").write_text("\n".join(lines) + "\n")
    (root / "hdit-requeue.tasks").write_text("\n".join(requeue) + "\n")
    return {"tasks": str(root / "hdit-smoke.tasks"), "elements": math.ceil(len(lines) / GPUS),
            "requeue_tasks": str(root / "hdit-requeue.tasks"), "requeue_time": REQUEUE_LIMIT}


def smoke_report(root) -> dict:
    """The smoke gates and the time scale, written to `root/report.json`: peak memory <= MEMORY_GIB at the proxy and
    every target; the parity point's val and test loss on the GPU within PARITY_TOLERANCE (relative) of the CPU's; the
    requeue slot stopped at least once and ran every run exactly once. The time scale is the largest measured step
    time over the table's (at least 1); it sizes limits only."""
    root = Path(root)
    probes = read_lines(root / "probe" / PROBES)
    expected = [ht.run_path(root / "probe", pt).stem
                for pt in smoke_points(JUPITER, ht.read_refused(root / "probe"))]
    peaks = {e["name"]: e["peak_gib"] for e in probes}
    fits = all(v is not None and v <= MEMORY_GIB for v in peaks.values())
    memory = {"max_gib": max((v for v in peaks.values() if v is not None), default=None),
              "pass": sorted(peaks) == sorted(expected) and fits}
    differences = {}
    for point in parity_points():
        runs = [json.loads(ht.run_path(root / name, point).read_text()) if ht.run_path(root / name, point).exists()
                else None for name in ("parity-gpu", "parity-cpu")]
        differences[point.arm] = None if None in runs else {
            field: abs(runs[0][field] - runs[1][field]) / abs(runs[1][field]) if runs[0][field] and runs[1][field]
            else math.inf for field in ("val", "test")}
    parity = {"relative_differences": differences,
              "pass": all(d is not None and max(d.values()) <= PARITY_TOLERANCE for d in differences.values())}
    names = [e["name"] for e in read_lines(root / "requeue" / EXECUTIONS)]
    wanted_names = [ht.run_path(root / "requeue", pt).stem for pt in requeue_points()]
    stops = read_lines(root / "requeue" / STOPS)
    requeue = {"stops": len(stops), "executions": len(names),
               "pass": bool(stops) and sorted(names) == sorted(wanted_names)
               and all(ht.run_path(root / "requeue", pt).exists() for pt in requeue_points())}
    ratios = [e["step_seconds"] / budget.step_seconds(JUPITER, tuple(e["cond"])) for e in probes]
    report = {"memory": memory, "parity": parity, "requeue": requeue, "time_scale": max([1.0, *ratios]),
              "pass": memory["pass"] and parity["pass"] and requeue["pass"]}
    (root / "report.json").write_text(json.dumps(report, indent=1))
    return report


def init(out, smoke_root) -> None:
    """Pin the sweep: refuses unless the smoke gates all passed; the smoke's time scale enters timing.json."""
    report = json.loads((Path(smoke_root) / "report.json").read_text())
    if not report["pass"]:
        raise RuntimeError(f"the smoke gates did not all pass: {json.dumps(report)}")
    prepare(JUPITER, out, ht.derive_engine(JUPITER), report["time_scale"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    args_of = {"smoke": ("root", "data", "python"), "smoke-report": ("root",), "init": ("out", "smoke"),
               "next": ("out", "data", "python"), "commit": ("out", "job"), "reset": ("out",)}
    for name, names in args_of.items():
        command = sub.add_parser(name)
        for arg in names:
            command.add_argument(f"--{arg}", required=True)
        if name == "next":
            command.add_argument("--max-nodes", type=int, default=8)
            command.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    args = ap.parse_args(argv)
    match args.command:
        case "smoke":
            print(json.dumps(smoke(args.root, args.data, args.python)))
        case "smoke-report":
            report = smoke_report(args.root)
            print(json.dumps(report, indent=1))
            raise SystemExit(0 if report["pass"] else 1)
        case "init":
            init(args.out, args.smoke)
        case "next":
            print(json.dumps(next_round(args.out, args.data, args.python, args.max_nodes, args.dry_run)))
        case "commit":
            commit(args.out, args.job)
        case "reset":
            reset(args.out)


if __name__ == "__main__":
    main()
