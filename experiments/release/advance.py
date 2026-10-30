"""Decide the next release-ladder submission from durable results and log state."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from . import analyze
from . import sweep


@dataclass(frozen=True)
class Due:
    key: str
    stages: tuple[str, ...]
    phase: str


BASE = (
    Due("grid", ("W", "L", "D", "P"), "grid"),
    Due("extend", ("W", "L", "D", "P"), "extend"),
    Due("seeds", ("W", "L", "D", "P"), "seeds"),
    Due("target", ("T",), "target"),
    Due("target-seeds", ("T",), "target-seeds"),
    Due("parity", ("T",), "parity"),
    Due("xglobal", ("X",), "xglobal"),
)
ROLES = tuple(Due(f"xroles-{role}", ("X",), "xroles") for role in ("in", "hidden", "write", "out", "vector"))
TAIL = (
    Due("xfinal", ("X",), "xfinal"),
    Due("xtransfer", ("X",), "xtransfer"),
    Due("xtransfer-seeds", ("X",), "xtransfer-seeds"),
)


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
    return rows


def transfer_qualifies(rows: list[dict]) -> bool:
    """Exploratory step 5: either transfer's 3-seed mean is within the larger 3-seed range of own constants (one-sided)."""
    for gauge in ("mup", "unit"):
        runs = [
            row
            for row in rows
            if row.get("stage") == "X"
            and row.get("arch") == "deepseek"
            and row.get("gauge", "mup") == gauge
        ]
        own = [analyze.measured_loss(row, "test_loss") for row in runs if row.get("transfer_source") == "own"]
        if len(own) < 3:
            continue
        for source in ("llama-zero", "llama-retuned"):
            by_lr = {}
            for row in runs:
                if row.get("transfer_source") == source:
                    by_lr.setdefault(row["log2_lr"], []).append(analyze.measured_loss(row, "test_loss"))
            if any(len(values) >= 3 and analyze.within_seed_noise(values, own, one_sided=True) for values in by_lr.values()):
                return True
    return False


def phases(variant: str, rows: list[dict]) -> tuple[Due, ...]:
    sequence = BASE + ROLES + TAIL
    if variant == "medium":
        sequence = tuple(item for item in sequence if item.key != "parity")
    if transfer_qualifies(rows):
        sequence += (Due("xtarget", ("XT",), "xtarget"),)
    return sequence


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
    for due in phases(variant, rows):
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
