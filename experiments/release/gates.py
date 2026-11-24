"""The release's gate table (PROTOCOL "The gate table"): per gate the run sets its verdict reads (each complete before
a verdict is written: `missing`) and an input not built yet; per variant the gates its stage decides and the earlier
gates and approval its launch needs. `collect` writes no verdict, `analyze` labels no line a verdict, and `advance.sh`,
`sweep` and `train` launch, list or train no Stage 2 / 3 run (`launch`, `run_refusal`) that the table does not allow.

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
    Gate("2.1", ("p-tolerance", "w-regret", "step-conformance"), pending=STEP_PENDING),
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
    """Gate 2.3's tuned comparators in ``variant`` (`analyze.tuned_grids`) as (name, `analyze.target_losses` label)."""
    names = {"tuned sp": "tuned SP", "retuned engine": "retuned Engine"}
    return [(names[label], label) for label in analyze.tuned_grids(variant)]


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


def _grids(runs, root, variant):
    """Every registered seed-1 point of each tuned target grid with a terminal run (`analyze.tuned_best`): an unreported
    point could still win."""
    designs, waiting = _designs(runs)
    if waiting:
        return waiting
    for arch in designs:
        for label in analyze.tuned_grids(variant):
            if analyze.tuned_best(runs, arch, label, variant) is None:
                return f"{arch} target {label} grid: a registered seed-1 point has no finished or diverged run"
    return None


def _compared(labels):
    """The run set of seeds 2..n + 1 of the Engine and of each target arm ``labels(variant)`` names."""
    def complete(runs, root, variant):
        return _seeds(runs, ["engine", *labels(variant)], variant)
    return complete


def _seeds(runs, labels, variant):
    """Seeds 2..n + 1 of each target arm in ``labels`` reported, or why not."""
    designs, waiting = _designs(runs)
    if waiting:
        return waiting
    for arch, design in designs.items():
        try:
            arms = analyze.target_losses(runs, arch, variant)
        except ValueError:    # a duplicate seed: the verdict fails it
            return None
        for label in labels:
            if (analyze.compared_seeds(arms.get(label, {}), design["seeds"]) is None
                    and not no_baseline(runs, arch, label, variant)):
                return f"{arch} {label}: seeds 2..{design['seeds'] + 1} not all reported"
    return None


def no_baseline(runs, arch, label, variant):
    """Every registered seed-1 point of the tuned target grid ``label`` diverged: no compared seeds will run (gate 2.3
    fails, not a vacuous pass)."""
    return label in analyze.TARGET_GRIDS and analyze.tuned_best(runs, arch, label, variant) == []


def _registered(kind, runs, arch, arm, variant):
    """The registered seed-1 coordinates of a required landscape curve (log2 lr; a role scan's: log2 multiplier)."""
    if kind in ("W", "L", "P", "D"):
        return sweep.half_grid(sweep.PROTOCOL["centres"][arch][arm], sweep.PROTOCOL["grid_points"][kind])
    if kind == "T":
        return sweep.target_grid(runs, arch, "tuned sp", variant)
    if kind == "X-role":
        return list(sweep.ROLE_OCTAVES)
    return sweep.half_grid(sweep.proxy_lr(runs, "llama"), sweep.XTRANSFER_POINTS)


def landscapes(runs, variant):
    """Gate 2.5's run set as (missing reason or None, stable), on the terminal runs (`analyze.terminal`): every required
    curve holds a terminal seed-1 run at each point of its registered grid (`_registered`) and is complete around its
    seed-1 best (seeds 1..3; T and the retuned transfer: seeds 2, 3 at its best); stable: every curve's minimum is
    finite and interior, seed-1 and seed-averaged."""
    curves = {}
    for row in runs:
        if row.get("stage") not in ("W", "L", "D", "P", "T", "X") or not analyze.terminal(row):
            continue
        scan_role = row.get("scan_role", "")
        role_lr = tuple(sorted((role, value) for role, value in row.get("role_lr", {}).items() if role != scan_role))
        key = (row["stage"], row["arch"], row["arm"], row["width"], row["depth"], row["tokens"], row["batch_seqs"],
               scan_role, role_lr, row.get("transfer_source", ""), row.get("duration_factor", 1.0))
        curves.setdefault(key, []).append(row)

    def coordinate(key, row):
        return math.log2(row["role_lr"][key[7]]) if key[7] else row["log2_lr"]

    try:
        compared = range(2, analyze.arch_seed_count(runs, "deepseek") + 2)
    except ValueError:    # no seed count yet (Pending or undetermined): DeepSeek's one-lr curves cannot be complete
        compared = ()
    stable, complete = True, True
    for key, values in curves.items():
        by_lr = {}
        for row in values:
            by_lr.setdefault(coordinate(key, row), []).append(analyze.measured_loss(row))
        xs = sorted(by_lr)
        stage, source = key[0], key[9]
        seeds = defaultdict(set)
        for row in values:
            seeds[row["seed"]].add(coordinate(key, row))
        if stage == "X" and source in ("own", "llama-zero"):    # one lr, at Llama's three seeds or DeepSeek's compared seeds
            needed = sweep.PROTOCOL["seeds"] if key[1] == "llama" else compared
            complete &= bool(needed) and all(seeds[seed] == set(xs) for seed in needed)
            continue
        if len(xs) < 3:    # a registered curve this short fails its registered grid below
            continue
        ys = [float(sum(losses) / len(losses)) for losses in map(by_lr.get, xs)]
        try:
            anchor = analyze.best_lr(values, lambda row: coordinate(key, row))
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
            complete &= all(xs[best] in seeds[seed] for seed in (2, 3))
        stable &= best not in (0, len(ys) - 1)
        stable &= all(math.isfinite(ys[index]) for index in range(max(0, best - 1), min(len(ys), best + 2)))
        stable &= analyze.interior_minimum(ys) is not None    # also required of the seed-averaged curve
    required = []
    for arch in ARCHS:
        for arm in ("sp", "mup", "engine"):
            required.extend(("W", arch, arm, (3, width)) for width in sweep.PROTOCOL["widths"])
            required.extend(("L", arch, arm, (4, depth)) for depth in sweep.PROTOCOL["depths"][arch])
            required.append(("P", arch, arm, None))
        for arm in ("sp", "engine"):
            required.extend(("D", arch, arm, (10, factor)) for factor in (0.25, 1.0, 4.0))
        required.append(("T", arch, "sp", (9, "")))
        required.extend(("X-role", arch, "engine", (7, role)) for role in TUNED_ROLES)
    required.append(("X-retuned", "deepseek", "engine", (9, "llama-retuned")))
    for kind, arch, arm, detail in required:
        stage = kind.split("-")[0]
        matching = [key for key in curves if key[:3] == (stage, arch, arm) and (detail is None or key[detail[0]] == detail[1])]
        try:
            grid = set(_registered(kind, runs, arch, arm, variant))
        except ValueError as error:    # the grid derives from runs not in yet (P's or W's optima)
            return f"{kind} {arch} {arm}: {error}", stable
        if not any(grid <= {coordinate(key, row) for row in curves[key] if row["seed"] == 1} for key in matching):
            return f"{kind} {arch} {arm} {detail[1] if detail else ''}: a registered seed-1 point has no terminal run", stable
    return (None if complete else "a landscape curve lacks seeds around its best"), stable


RUN_SETS = {
    "p-tolerance": _tolerance,
    "w-regret": _regret,
    "parity": _parity,
    "p-design": _design,
    "t-grids": _grids,
    "t-references": _compared(lambda variant: [label for _, label in references(variant)]),
    "t-beta": _compared(lambda variant: ["beta control"]),
    "landscapes": lambda runs, root, variant: landscapes(runs, variant)[0],
    "step-conformance": lambda runs, root, variant: f"no step-conformance evidence: {STEP_PENDING}",
}
"""What each input needs, as (runs, root, variant) -> the reason it is incomplete, or None."""


def inputs(numbers, runs, root, variant):
    """{run set: why it is incomplete, or None} for every input of the gates ``numbers``, each evaluated once."""
    names = dict.fromkeys(name for number in numbers for name in GATES[number].inputs)
    return {name: RUN_SETS[name](runs, root, variant) for name in names}


def missing(gate, found):
    """Why ``gate``'s verdict cannot be written yet, from `inputs`' ``found``: its pending input, then each incomplete
    run set, or []."""
    return ([gate.pending] if gate.pending else []) + [found[name] for name in gate.inputs if found[name]]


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


GATED_STAGES = (*sweep.CALIBRATED_STAGES, "parity")    # the Stage 2 / 3 runs `run_refusal` decides


def run_refusal(config, root):
    """Why a Stage 2 / 3 run (``config``, a `GATED_STAGES` config) may not be listed or trained, or None: no variant it
    belongs to (`sweep.in_variant`; the parity run: the variants that run it) may launch. A run shared by the variants
    (P, D, X) may run once one of them may launch."""
    if config["stage"] == "parity":
        variants = [variant for variant in STAGES if sweep.PROTOCOL["variants"][variant]["parity"]]
    else:
        variants = [variant for variant in STAGES if sweep.in_variant(variant, config)]
    reasons = [launch(variant, root) for variant in variants]
    if variants and None in reasons:
        return None
    return "; ".join(reasons) or f"{config['name']} belongs to no launchable variant ({sorted(STAGES)})"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch", choices=sorted(STAGES), required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args(argv)
    if reason := launch(args.launch, args.root):
        sys.exit(reason)


if __name__ == "__main__":
    main()
