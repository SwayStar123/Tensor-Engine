"""The release's gate table (PROTOCOL "Validation ladder", Stages 2 and 3): per gate the run sets its verdict reads
(each complete before a verdict is written: `missing`), the gates that must pass before its runs launch, and an input
not built yet; per variant the gates its stage decides. `collect` writes no verdict and `advance.sh` launches no stage
(`launch`) that the table does not allow.

    python -m experiments.release.gates --launch VARIANT --root RELEASE_ROOT    # exit 1 with the reason if refused
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import sys

from . import analyze, sweep
from .arms import TUNED_ROLES
from .analyze import Pending

ARCHS = ("llama", "deepseek")


@dataclass(frozen=True)
class Gate:
    number: str
    inputs: tuple[str, ...]           # `RUN_SETS` complete before its verdict
    pending: str | None = None        # an input not built yet: why (MISSING, and no launch of a stage deciding it)
    accepts_flag: bool = False        # a FLAG the user accepted (ACCEPT_<number>) counts as passed for later stages


@dataclass(frozen=True)
class Stage:
    collect: str                      # `collect --stage` that writes its gates
    decides: tuple[str, ...]          # gates its runs feed
    after: str | None = None          # the variant whose stage's summary holds ``requires``
    requires: tuple[str, ...] = ()    # gates of that stage that must have passed
    approval: str | None = None       # a file under RELEASE_ROOT the user creates to approve the launch


STEP_PENDING = ("gate 2.1's step-conformance executor (the change across updates 1, 8, 16, 32 themselves on both "
                "release models) and #418's finite-size prediction validated there at ±1/8 are not built: PROTOCOL "
                "\"Gate 2.1, step conformance\", todo")
GATES = {gate.number: gate for gate in (
    Gate("2.1", ("p-tolerance", "w-regret"), pending=STEP_PENDING),
    Gate("2.2", ("parity",)),
    Gate("2.3", ("p-design", "t-grids", "t-references")),
    Gate("2.4", ("p-design", "t-beta"), accepts_flag=True),
    Gate("2.5", ("landscapes",)),
)}
STAGE_GATES = tuple(GATES)
STAGES = {
    "small": Stage("2", STAGE_GATES),
    "medium": Stage("3", STAGE_GATES, after="small", requires=STAGE_GATES, approval="GO_MEDIUM"),
}


def references(variant):
    """Gate 2.3's tuned comparators in ``variant`` as (name, `analyze.target_losses` label): tuned SP, and the
    retuned Engine where it runs (`sweep.RETUNED_VARIANTS`)."""
    retuned = [("retuned Engine", "retuned engine")] if variant in sweep.RETUNED_VARIANTS else []
    return [("tuned SP", "tuned sp"), *retuned]


def _designs(runs):
    """(per architecture `analyze.arch_design` where determined, the first reason one is pending); an undetermined
    architecture is absent: its target gates fail, so its target runs are no input."""
    designs, waiting = {}, None
    for arch in ARCHS:
        try:
            designs[arch] = analyze.arch_design(runs, arch)
        except Pending as error:
            waiting = waiting or str(error)
        except ValueError:    # undetermined: the verdict fails it, the input is complete
            pass
    return designs, waiting


def _tolerance(runs, root, variant):
    for arch in ARCHS:
        try:
            analyze.arch_tolerance(runs, arch)
        except Pending as error:
            return str(error)
        except ValueError:    # undetermined: a result
            pass
    return None


def _regret(runs, root, variant):
    for arch in ARCHS:
        walk = analyze.regret_walk(runs, arch)
        if walk.status == "MISSING":
            return f"{arch} engine regret: {walk.reason}"
    return None


def _parity(runs, root, variant):
    if not any(row.get("stage") == "parity" for row in runs):
        return "no parity run"
    return None if (Path(root) / "gpt2_reference.json").exists() else "no gpt2_reference.json"


def _design(runs, root, variant):
    return _designs(runs)[1]


def _target_rows(runs, arch):
    return [row for row in runs if row.get("stage") == "T" and row.get("arch") == arch
            and (row.get("finished") is True or row.get("diverged") is not None)]


def _grids(runs, root, variant):
    """Every registered seed-1 point of each tuned target grid reported (`analyze.grid_best`): an unreported point
    could still win."""
    designs, waiting = _designs(runs)
    if waiting:
        return waiting
    for arch in designs:
        rows = _target_rows(runs, arch)
        for _, label in references(variant):
            grid = [row for row in rows if row["seed"] == 1 and analyze.target_arm(row) == analyze.TARGET_GRIDS[label]]
            if analyze.grid_best(grid) is None:
                return f"{arch} target {label} grid: {len({row['log2_lr'] for row in grid})} of " \
                       f"{sweep.TARGET_GRID_POINTS} seed-1 points reported"
    return None


def _compared(labels):
    """The run set of seeds 2..n + 1 of the Engine and of each target arm ``labels(variant)`` names."""
    def complete(runs, root, variant):
        return _seeds(runs, ["engine", *labels(variant)])
    return complete


def _seeds(runs, labels):
    designs, waiting = _designs(runs)
    if waiting:
        return waiting
    for arch, design in designs.items():
        try:
            arms = analyze.target_losses(runs, arch)
        except ValueError:    # a duplicate seed: the verdict fails it
            return None
        for label in labels:
            if analyze.compared_seeds(arms.get(label, {}), design["seeds"]) is None and not no_baseline(runs, arch, label):
                return f"{arch} {label}: seeds 2..{design['seeds'] + 1} not all reported"
    return None


def no_baseline(runs, arch, label):
    """Every seed-1 point of the tuned target grid ``label`` reported and diverged: no compared seeds will run (gate 2.3
    fails, not a vacuous pass)."""
    if label not in analyze.TARGET_GRIDS:
        return False
    grid = [row for row in _target_rows(runs, arch) if row["seed"] == 1
            and analyze.target_arm(row) == analyze.TARGET_GRIDS[label]]
    return analyze.grid_best(grid) == []


def landscapes(runs):
    """Gate 2.5's run set as (missing reason or None, stable): every registered landscape curve present and complete
    around its seed-1 best (seeds 1..3; T and the retuned transfer: the whole seed-1 grid and seeds 2, 3 at its best),
    and whether each has a finite interior minimum, seed-1 and seed-averaged."""
    curves = {}
    for row in runs:
        if row.get("stage") not in ("W", "L", "D", "P", "T", "X"):
            continue
        scan_role = row.get("scan_role", "")
        role_lr = tuple(sorted((role, value) for role, value in row.get("role_lr", {}).items() if role != scan_role))
        key = (row["stage"], row["arch"], row["arm"], row["width"], row["depth"], row["tokens"], row["batch_seqs"],
               scan_role, role_lr, row.get("transfer_source", ""), row.get("duration_factor", 1.0))
        curves.setdefault(key, []).append(row)
    try:
        compared = range(2, analyze.arch_seed_count(runs, "deepseek") + 2)
    except ValueError:    # no seed count yet (Pending or undetermined): DeepSeek's one-lr curves cannot be complete
        compared = ()
    stable, complete, checked = True, True, 0
    for key, values in curves.items():

        def coordinate(row):
            return math.log2(row["role_lr"][key[7]]) if key[7] else row["log2_lr"]

        by_lr = {}
        for row in values:
            by_lr.setdefault(coordinate(row), []).append(analyze.measured_loss(row))
        xs = sorted(by_lr)
        stage, source = key[0], key[9]
        seeds = defaultdict(set)
        for row in values:
            seeds[row["seed"]].add(coordinate(row))
        if stage == "X" and source in ("own", "llama-zero"):    # one lr, at Llama's three seeds or DeepSeek's compared seeds
            needed = sweep.PROTOCOL["seeds"] if key[1] == "llama" else compared
            complete &= bool(needed) and all(seeds[seed] == set(xs) for seed in needed)
            continue
        if len(xs) < 3:
            continue
        checked += 1
        ys = [float(sum(losses) / len(losses)) for losses in map(by_lr.get, xs)]
        try:
            anchor = analyze.best_lr(values, coordinate)
        except ValueError:    # every seed-1 run diverged: no finite minimum
            stable = False
            continue
        if anchor is None:    # no seed-1 run yet
            complete = False
            continue
        best = xs.index(anchor)    # checked around the best seed-1 point, where the generator ran seeds 2 and 3
        neighbour_lrs = set(xs[max(0, best - 1) : min(len(xs), best + 2)])
        if stage in ("W", "L", "D", "P"):
            complete &= all(seeds[seed] >= neighbour_lrs for seed in (1, 2, 3))
        elif stage == "T" or source == "llama-retuned":    # seeds 2 and 3 at the best point: tuned SP, retuned transfer
            complete &= seeds[1] >= set(xs) and all(xs[best] in seeds[seed] for seed in (2, 3))
        else:
            complete &= seeds[1] >= set(xs)
        stable &= best not in (0, len(ys) - 1)
        stable &= all(math.isfinite(ys[index]) for index in range(max(0, best - 1), min(len(ys), best + 2)))
        stable &= analyze.interior_minimum(ys) is not None    # also required of the seed-averaged curve
    required = []
    for arch in ARCHS:
        for arm in ("sp", "mup", "engine"):
            required.extend(("W", arch, arm, width) for width in sweep.PROTOCOL["widths"])
            required.extend(("L", arch, arm, depth) for depth in sweep.PROTOCOL["depths"][arch])
            required.append(("P", arch, arm, None))
        for arm in ("sp", "engine"):
            required.extend(("D", arch, arm, factor) for factor in (0.25, 1.0, 4.0))
        required.append(("T", arch, "sp", None))
        required.extend(("X-role", arch, None, role) for role in TUNED_ROLES)
    required.append(("X-retuned", "deepseek", None, None))

    def present(item):
        kind, arch, value, detail = item
        if kind in ("W", "L"):
            index = 3 if kind == "W" else 4
            return any(key[0] == kind and key[1] == arch and key[2] == value and key[index] == detail for key in curves)
        if kind in ("P", "T"):
            return any(key[0] == kind and key[1] == arch and key[2] == value for key in curves)
        if kind == "D":
            return any(key[0] == "D" and key[1] == arch and key[2] == value and key[10] == detail for key in curves)
        if kind == "X-role":
            return any(key[0] == "X" and key[1] == arch and key[7] == detail for key in curves)
        return any(key[0] == "X" and key[1] == arch and key[9] == "llama-retuned" for key in curves)

    absent = [item for item in required if not present(item)]
    if absent or not checked or not complete:
        return (f"landscape curves absent: {absent[:3]}" if absent else
                "no landscape curve" if not checked else "a landscape curve lacks seeds around its best"), stable
    return None, stable


RUN_SETS = {
    "p-tolerance": _tolerance,
    "w-regret": _regret,
    "parity": _parity,
    "p-design": _design,
    "t-grids": _grids,
    "t-references": _compared(lambda variant: [label for _, label in references(variant)]),
    "t-beta": _compared(lambda variant: ["beta control"]),
    "landscapes": lambda runs, root, variant: landscapes(runs)[0],
}
"""What each input needs, as (runs, root, variant) -> the reason it is incomplete, or None."""


def missing(gate, runs, root, variant):
    """Why ``gate``'s verdict cannot be written yet (its pending input, then each incomplete run set), or []."""
    reasons = [gate.pending] if gate.pending else []
    return reasons + [reason for name in gate.inputs if (reason := RUN_SETS[name](runs, root, variant))]


def _summary_statuses(root, stage):
    path = Path(root) / "collect" / stage / "summary.md"
    if not path.exists():
        return None, path
    rows = [line for line in path.read_text().splitlines() if line.startswith("| ") and "**" in line]
    return {line[2:].split()[0]: (line.split("**")[1], line) for line in rows}, path


def launch(variant, root):
    """Why ``variant``'s stage cannot launch, or None: a required gate not passed (an accepted FLAG counts), the
    approval file absent, or a gate it decides with an input not built."""
    stage, root = STAGES[variant], Path(root)
    if stage.requires:
        source = STAGES[stage.after].collect
        statuses, path = _summary_statuses(root, source)
        if statuses is None:
            return f"Stage {stage.collect} requires {path}"
        unpassed = []
        for number in stage.requires:
            status, line = statuses.get(number, ("MISSING", None))
            accepted = root / f"ACCEPT_{number}"
            if status == "PASS" or (status == "FLAG" and GATES[number].accepts_flag and accepted.exists()
                                    and accepted.read_text().strip() == line):
                continue
            unpassed.append(number)
        if unpassed:
            accepts = [number for number in unpassed if GATES[number].accepts_flag]
            hint = "".join(f" (a {number} FLAG: review it, then accept this summary's row with: grep '^| "
                           f"{number.replace('.', chr(92) + '.')} ' \"{path}\" > \"{root / f'ACCEPT_{number}'}\")"
                           for number in accepts)
            return f"Stage {stage.collect} requires every Stage {source} gate to PASS, not {unpassed}{hint}"
    if stage.approval and not (root / stage.approval).exists():
        return f"Stage {stage.collect} requires explicit approval: touch {root / stage.approval}"
    pending = [f"gate {number}: {GATES[number].pending}" for number in stage.decides if GATES[number].pending]
    return f"no launch: {'; '.join(pending)}" if pending else None


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch", choices=sorted(STAGES), required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args(argv)
    if reason := launch(args.launch, args.root):
        sys.exit(reason)


if __name__ == "__main__":
    main()
