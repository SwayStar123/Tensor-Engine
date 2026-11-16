"""Decide the next release-ladder submission from durable results and log state."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from experiments import verdicts
from . import analyze, sweep
from .arms import TUNED_ROLES


@dataclass(frozen=True)
class Due:
    key: str
    stages: tuple[str, ...]
    phase: str


BASE = (
    Due("grid", ("W", "L", "D", "P"), "grid"),
    Due("extend", ("W", "L", "D", "P"), "extend"),
    Due("seeds", ("W", "L", "D", "P"), "seeds"),
    *(Due(f"w-{look}", ("W",), "w-seeds") for look in range(1, len(verdicts.DRIFT_LOOKS))),    # gate 2.1's later looks
    *(Due(f"kappa-{look}", ("P",), "kappa-seeds") for look in range(1, len(verdicts.LOOKS) + 1)),    # P's sequential looks
    Due("target", ("T",), "target"),
    Due("target-seeds", ("T",), "target-seeds"),
    Due("parity", ("T",), "parity"),
    Due("xglobal", ("X",), "xglobal"),
    Due("xglobal-seeds", ("X",), "xglobal-seeds"),
)
ROLES = tuple(Due(f"xroles-{role}", ("X",), "xroles") for role in TUNED_ROLES)
TAIL = (
    Due("xfinal", ("X",), "xfinal"),
    Due("xtransfer", ("X",), "xtransfer"),
    Due("xtransfer-seeds", ("X",), "xtransfer-seeds"),
)


STAGE_SCRIPT = {"small": "stage2.sh", "medium": "stage3.sh"}


def load_rows(root: Path) -> list[dict]:
    rows = []
    for path in (root / "runs").glob("*/final.json"):
        try:
            row = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        row["_path"] = str(path)
        rows.append(row)
    return rows


def submitted(root: Path, variant: str, kind: str) -> dict[str, list[str]]:
    """The jobs of the latest ``kind`` ("phase" or "followup") record per phase."""
    records = {}
    path = root / "advance" / "log.jsonl"
    if not path.exists():
        return records
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("variant") == variant and row.get("kind") == kind:
            records[row["phase"]] = [str(job) for job in row.get("jobs", ())]
    return records


def expected(due: Due, variant: str, root: Path) -> list[dict]:
    rows = []
    for stage in due.stages:
        rows.extend(sweep.generate(variant, stage, due.phase, root / "runs"))
    if due.key.startswith("xroles-") and rows:
        role = due.key.removeprefix("xroles-")
        if rows[0].get("scan_role") != role:
            return []
    if due.key.startswith("w-"):    # each look its own key: an arm due at a later look waits for that key
        look = int(due.key.removeprefix("w-"))
        added = verdicts.drift_seeds(look)[verdicts.DRIFT_LOOKS[look - 1]:]
        return [config for config in rows if config["seed"] in added]
    if due.key.startswith("kappa-"):    # the phase returns the due look's seeds: each look is its own key
        look = int(due.key.removeprefix("kappa-"))
        return [config for config in rows if config["seed"] in sweep.kappa_seeds(look)]
    return rows


def unaccepted_counts(root: Path, variant: str):
    """The stop reason while ``root/ACCEPT_SEEDS`` does not hold exactly the derived seed counts, else None: the target
    phase's runs and budget follow them, and they can be large."""
    designs = sweep.seed_designs(variant, root / "runs")
    wanted = "".join(f"{arch} {design['seeds']}\n" for arch, design in designs.items())
    path = root / "ACCEPT_SEEDS"
    if path.exists() and path.read_text().split() == wanted.split():
        return None
    accept = f"printf '{wanted}' > {shlex.quote(str(path))}".replace("\n", "\\n")
    designs = "; ".join(analyze.design_line(arch, design, sweep.run_gpu_hours(variant, "T", arch))
                        for arch, design in designs.items())
    return (
        f"target: the derived paired seed counts set its runs and the budget and need your approval ({designs}): accept them "
        f"with: {accept}, then rerun {STAGE_SCRIPT[variant]} --retry"
    )


def phases(variant: str, rows: list[dict]):
    """The ladder in order; xtarget is judged only once every phase before it is complete (``decide`` stops earlier)."""
    sequence = BASE + ROLES + TAIL
    if not sweep.PROTOCOL["variants"][variant]["parity"]:
        sequence = tuple(item for item in sequence if item.key != "parity")
    yield from sequence
    if sweep.qualifying_transfers(rows):
        yield Due("xtarget", ("XT",), "xtarget")


def decide(root: Path, variant: str, active_jobs=(), retry=False) -> tuple[str, Due | None, str, list[str]]:
    """The next step, and the active jobs a "waiting" follow-up depends on (none while a follow-up is queued).

    ``retry`` ignores STOPPED and resubmits a phase whose missing runs outlived its jobs instead of stopping."""
    stop = root / "advance" / "STOPPED"
    if stop.exists() and not retry:
        return "stopped", None, stop.read_text().strip(), []
    rows = load_rows(root)
    by_name = {row.get("name"): row for row in rows}
    history = submitted(root, variant, "phase")
    active = set(active_jobs)
    ladder = phases(variant, rows)
    while True:
        try:
            due = next(ladder, None)
        except ValueError as error:    # xtarget's qualification rests on P's Δ and n, which the data leave undetermined
            return "failed", None, f"xtarget: {error}", []
        if due is None:
            break
        try:
            configs = expected(due, variant, root)
        except ValueError as error:    # e.g. a curve where every run diverged
            return "failed", due, f"{due.key}: {error}", []
        missing = [config["name"] for config in configs if config["name"] not in by_name]
        # a diverged run is a result (loss = infinity); any other unfinished run crashed
        failed = [
            name
            for name in (config["name"] for config in configs)
            if name in by_name
            and by_name[name].get("finished") is not True
            and by_name[name].get("diverged") is None
        ]
        if failed:
            return (
                "failed",
                due,
                f"{due.key}: FAILED run {failed[0]} (to rerun it: remove {root / 'runs' / failed[0]}, then advance.sh --retry)",
                [],
            )
        if not missing:
            continue
        jobs = history.get(due.key)
        if jobs:
            running = sorted(active.intersection(jobs))
            if running:
                followups = {job for ids in submitted(root, variant, "followup").values() for job in ids}
                return "waiting", due, f"{due.key}: submitted jobs still active", [] if active & followups else running
            if not retry:
                return (
                    "failed",
                    due,
                    f"{due.key}: missing run {missing[0]} after submitted arrays ended (fix the cause, then advance.sh --retry)",
                    [],
                )
        if due.key == "target" and (unaccepted := unaccepted_counts(root, variant)):
            return "failed", due, unaccepted, []
        return "submit", due, f"{due.key}: {len(missing)} runs due", []
    return "complete", None, "all phases complete", []


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("small", "medium"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--active-job", action="append", default=[])
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args(argv)
    state, due, reason, jobs = decide(args.root, args.variant, args.active_job, args.retry)
    print(
        json.dumps(
            {
                "state": state,
                "phase": due.key if due else None,
                "sweep_phase": due.phase if due else None,
                "stages": due.stages if due else (),
                "reason": reason,
                "jobs": jobs,
            }
        )
    )


if __name__ == "__main__":
    main()
