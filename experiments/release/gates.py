"""The release's gate table (PROTOCOL "The gate table"), the one place Stage 2 / 3 decisions are made:
- per gate the inputs its verdict reads (`RUN_SETS`, each evaluated once into a record: `record`), an input not built
  yet, and one pure verdict function (`DECIDERS`) from that record to a `Verdict`, which every report renders
  (`Verdict.text`: `collect`'s summary, `analyze`'s gates.md);
- per variant the gates its stage decides and the earlier gates and approval its launch needs (`launch`);
- `authorize`, run before any side effect of a Stage 2 / 3 run (`sweep` writing its task list, `run.sbatch` before its
  run directory or srun, `train` before its distributed start): the stage's launch and the seed counts' approval.

    python -m experiments.release.gates --launch VARIANT --root RELEASE_ROOT    # exit 1 with the reason if refused
    python -m experiments.release.gates --authorize CONFIG --root RELEASE_ROOT
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shlex
import sys
from typing import Any, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from experiments import verdicts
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
    script: str                       # the launcher the user reruns
    decides: tuple[str, ...]          # gates its runs feed
    after: str | None = None          # the variant whose stage's summary holds ``requires``
    requires: tuple[str, ...] = ()    # gates of that stage that must have passed
    approval: str | None = None       # a file under RELEASE_ROOT the user creates to approve the launch


STEP_PENDING = ("gate 2.1's step-conformance executor (the change across updates 1, 8, 16, 32 themselves on both "
                "release models) and #418's finite-size prediction validated there at ±1/8 are not built: PROTOCOL "
                "\"Gate 2.1, step conformance\", todo")
GATES = {gate.number: gate for gate in (
    Gate("2.1", ("p-tolerance", "w-regret", "step-conformance", "w-slopes"), pending=STEP_PENDING),
    Gate("2.2", ("parity",)),
    Gate("2.3", ("p-design", "t-grids", "t-references")),
    Gate("2.4", ("p-design", "t-beta"), accepts_flag=True),
    Gate("2.5", ("landscapes",)),
)}
STAGE_GATES = tuple(GATES)
STAGES = {
    "small": Stage("2", "stage2.sh", STAGE_GATES),
    "medium": Stage("3", "stage3.sh", STAGE_GATES, after="small", requires=STAGE_GATES, approval="GO_MEDIUM"),
}
GATED_STAGES = (*sweep.CALIBRATED_STAGES, "parity")    # the Stage 2 / 3 runs `authorize` decides
SEEDED_STAGES = ("T", "X", "XT")    # runs whose phases follow the paired seed counts (target, X's seeds): ACCEPT_SEEDS


class Input(NamedTuple):
    missing: str | None    # why the input is incomplete, or None
    value: Any = None      # what the verdict reads of it


@dataclass(frozen=True)
class Component:
    name: str
    status: str            # PASS / FAIL / FLAG / MISSING, or REPORTED (never decides)
    detail: str


@dataclass(frozen=True)
class Verdict:
    number: str
    status: str
    components: tuple[Component, ...]
    waiting: tuple[str, ...]    # the incomplete inputs: the verdict is MISSING whatever its components say

    def text(self):
        """The verdict as one report line's detail: each component, a decided one marked diagnostic while the gate
        is MISSING, then what it waits for."""
        def part(item):
            if item.status == "REPORTED":
                return f"{item.name} (reported): {item.detail}"
            label = f"diagnostic {item.status}, gate incomplete" if self.status == "MISSING" else item.status
            return f"{item.name}: {label}: {item.detail}"
        return "".join(f"; {part(item)}" for item in self.components) + "".join(f"; waiting: {w}" for w in self.waiting)


def _settle(number, components, waiting):
    """A gate's status from its components: MISSING while an input is incomplete or a component is; else FAIL, FLAG,
    PASS in that order."""
    statuses = {item.status for item in components}
    status = ("MISSING" if waiting or "MISSING" in statuses else "FAIL" if "FAIL" in statuses
              else "FLAG" if "FLAG" in statuses else "PASS")
    return Verdict(number, status, tuple(components), tuple(waiting))


def references(variant):
    """Gate 2.3's tuned comparators in ``variant`` (`analyze.tuned_grids`) as (name, `analyze.target_losses` label)."""
    names = {"tuned sp": "tuned SP", "retuned engine": "retuned Engine"}
    return [(names[label], label) for label in analyze.tuned_grids(variant)]


# ---- the inputs: (runs, root, variant) -> Input ----

def _tolerance(runs, root, variant):
    found = {}
    for arch in ARCHS:
        try:
            found[arch] = analyze.arch_tolerance(runs, arch)
        except Pending as error:
            return Input(str(error))
        except ValueError as error:    # undetermined: a result
            found[arch] = str(error)
    return Input(None, found)


def _regret(runs, root, variant):
    """Per architecture the regret walk and its reported transfer tolerance; a decided walk (a carried divergence
    included) is complete whatever else is missing."""
    found, missing = {}, None
    for arch in ARCHS:
        walk = analyze.regret_walk(runs, arch)
        try:
            tolerance = analyze.drift_report(runs, arch, "engine", walk.look) if walk.found else None
        except ValueError as error:    # Pending among them: a report only
            tolerance = str(error)
        found[arch] = (walk, tolerance)
        missing = missing or (f"{arch} engine regret: {walk.reason}" if walk.status == "MISSING" else None)
    return Input(missing, found)


def _slopes(runs, root, variant):
    found = {}
    for arch in ARCHS:
        try:
            found[arch] = analyze.slope_lines(runs, arch)
        except ValueError as error:    # Pending among them: a report only
            found[arch] = str(error)
    return Input(None, found)


def _step(runs, root, variant):
    """The step-conformance evidence, a `Component` (its status: every read and both planted controls; FAIL on any);
    none until its executor exists (gate 2.1's pending input)."""
    return Input("no step-conformance evidence")


PARITY_VARIANTS = tuple(variant for variant, spec in sweep.PROTOCOL["variants"].items() if spec["parity"])
def parity_recipes():
    """Gate 2.2's registered parity configs."""
    return [sweep.parity_config(variant) for variant in PARITY_VARIANTS]


def _parity(runs, root, variant):
    """The registered parity run's (`parity_recipes`) terminal result, its test-eval records and the reference."""
    rows = sweep.registered(runs, parity_recipes())
    if not rows or not all(analyze.terminal(row) for row in rows):
        return Input("no finished or diverged run of the registered parity recipe")
    path = Path(root) / "gpt2_reference.json"
    if not path.exists():
        return Input("no gpt2_reference.json")
    tests = [[event for event in log_events(row) if event.get("kind") == "eval" and event.get("split") == "test"]
             for row in rows]
    return Input(None, (rows, tests, json.loads(path.read_text())))


def log_events(row):
    """A run's log records (none without a log)."""
    path = row.get("path")
    log = Path(path) / "log.jsonl" if path else None
    if not log or not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


def _designs(runs):
    """(per architecture `analyze.arch_design`, or its undetermined reason; the first reason one is pending)."""
    designs, waiting = {}, None
    for arch in ARCHS:
        try:
            designs[arch] = analyze.arch_design(runs, arch)
        except Pending as error:
            waiting = waiting or str(error)
        except ValueError as error:    # undetermined: the verdict fails it, the input is complete
            designs[arch] = str(error)
    return designs, waiting


def _design(runs, root, variant):
    designs, waiting = _designs(runs)
    return Input(waiting, designs)


def _grids(runs, root, variant):
    """Every registered seed-1 point of each tuned target grid with a terminal run (`analyze.tuned_best`): an unreported
    point could still win. An undetermined architecture runs no target: no input."""
    designs, waiting = _designs(runs)
    if waiting:
        return Input(waiting)
    for arch, design in designs.items():
        for label in analyze.tuned_grids(variant):
            if isinstance(design, dict) and analyze.tuned_best(runs, arch, label, variant) is None:
                return Input(f"{arch} target {label} grid: a registered seed-1 point has no finished or diverged run")
    return Input(None)


def _compared(labels):
    """The input of the confirmation seeds (`sweep.confirmation_seeds`) of the Engine and of each target arm
    ``labels(variant)`` names, only those read: per architecture {label: {seed: test loss}} (or the reason a declared
    arm is invalid), and the tuned grids that diverged everywhere."""
    def compared(runs, root, variant):
        designs, waiting = _designs(runs)
        if waiting:
            return Input(waiting)
        found, missing = {}, None
        for arch, design in designs.items():
            if not isinstance(design, dict):
                continue
            declared = ["engine", *labels(variant)]
            try:
                arms = analyze.target_losses(runs, arch, variant, declared)
            except ValueError as error:    # a declared arm's seed with two runs: the verdict fails it
                found[arch] = str(error)
                continue
            seeds, lost, compared = {}, [], sweep.confirmation_seeds(design["seeds"])
            for label in declared:
                seeds[label] = analyze.compared_seeds(arms[label], compared)
                if seeds[label] is None:
                    if label in analyze.TARGET_GRIDS and analyze.tuned_best(runs, arch, label, variant) == []:
                        lost.append(label)    # every registered seed-1 point diverged: no baseline
                    else:
                        missing = missing or f"{arch} {label}: seeds {compared[0]}..{compared[-1]} not all reported"
            found[arch] = (seeds, lost)
        return Input(missing, found)
    return compared


def _landscapes(runs, root, variant):
    missing, stable, duplicated = landscapes(runs, variant)
    return Input(missing, (stable, duplicated))


RUN_SETS = {
    "p-tolerance": _tolerance,
    "w-regret": _regret,
    "w-slopes": _slopes,
    "step-conformance": _step,
    "parity": _parity,
    "p-design": _design,
    "t-grids": _grids,
    "t-references": _compared(lambda variant: [label for _, label in references(variant)]),
    "t-beta": _compared(lambda variant: ["beta control"]),
    "landscapes": _landscapes,
}
"""Each input, as (runs, root, variant) -> `Input`."""


def record(numbers, runs, root, variant):
    """{input: `Input`} for every input of the gates ``numbers``, each evaluated once."""
    names = dict.fromkeys(name for number in numbers for name in GATES[number].inputs)
    return {name: RUN_SETS[name](runs, root, variant) for name in names}


def missing(gate, found):
    """Why ``gate``'s verdict cannot be written yet, from a `record`: its pending input, then each incomplete one."""
    return ([gate.pending] if gate.pending else []) + [found[name].missing for name in gate.inputs if found[name].missing]


# ---- the verdicts: one pure function per gate, (record, variant) -> components ----

def _decide21(found, variant):
    components = []
    for arch, (walk, tolerance) in (found["w-regret"].value or {}).items():
        components.append(Component(f"{arch} engine regret", walk.status, _regret_text(arch, walk)))
        if walk.found:
            components.append(Component(f"{arch} transfer tolerance", "REPORTED", _tolerance_text(arch, tolerance)))
    step = found["step-conformance"]
    components.append(step.value if step.value else Component("step conformance", "MISSING", step.missing))
    for arch, lines in (found["w-slopes"].value or {}).items():
        components.append(Component(f"{arch} slopes", "REPORTED", lines if isinstance(lines, str) else "; ".join(
            f"{name} {'undetermined' if line['slope'] is None else format(line['slope'], '+.3g')} in "
            f"[{line['bounds'][0]:+.3g}, {line['bounds'][1]:+.3g}], below 0 "
            f"{'shown' if line['falls'] else 'not shown'}"
            for name, line in (("sp slope", lines[0]), ("sp − engine slope", lines[1])))))
    return components


def _regret_text(arch, walk):
    looks = f"look {walk.look} of {len(verdicts.DRIFT_LOOKS)} ({verdicts.DRIFT_LOOKS[walk.look]} seeds)"
    if walk.found is None:
        return f"{walk.reason} ({looks})"
    widths = ", ".join(f"d{width} {bound:+.3g}" for width, bound in zip(analyze.target_widths(arch), walk.found["bounds"]))
    outside = ", ".join(f"d{width} {lrs}" for width, lrs in zip(analyze.target_widths(arch), walk.found["excluded"]) if lrs)
    text = (f"carried log2 lr {walk.carried:g}, {looks}, upper bounds {widths} vs Δ {walk.found['delta']:.4g}; carried "
            f"divergence rate < {walk.found['divergence']:.3g} per width if passed; seed-1-finite lrs outside the rival "
            f"block: {outside or 'none'}")
    return text + (f"; {walk.reason}" if walk.reason else "")


def _tolerance_text(arch, tolerance):
    if isinstance(tolerance, str):
        return tolerance
    slope = "undetermined" if tolerance["slope"] is None else f"{tolerance['slope']:+.3g}"
    low, high = tolerance["bounds"]
    return (f"{slope} in [{low:+.3g}, {high:+.3g}], within ±τ {analyze.drift_tolerance(arch):.3g} "
            f"{'shown' if tolerance['fixed'] else 'not shown'}")


def _decide22(found, variant):
    if found["parity"].missing:
        return [Component("parity", "MISSING", found["parity"].missing)]
    rows, tests, reference = found["parity"].value
    if len(rows) != 1:
        return [Component("parity", "FAIL", f"{len(rows)} parity runs")]
    if not tests[0]:
        return [Component("parity", "FAIL", "the parity log has no test eval record")]
    split, expected = tests[0][-1].get("data"), reference.get("data")
    if not split or not expected:    # the split's identity is evidence on both records, never two absences agreeing
        return [Component("parity", "FAIL", "the parity eval record or the reference names no test split")]
    if tests[0][-1]["tokens"] != reference["tokens"] or split != expected:
        return [Component("parity", "FAIL", f"parity evaluated {tests[0][-1]['tokens']} test tokens of split "
                                            f"{tests[0][-1].get('data')}, the reference {reference['tokens']} of "
                                            f"{reference.get('data')}")]
    loss = analyze.measured_loss(rows[0], "test_loss")
    return [Component("parity", "PASS" if loss < reference["test_loss"] else "FAIL",
                      f"test loss {loss:.4g} vs the reference {reference['test_loss']:.4g}")]


def _paired(found, key, comparisons, failure):
    """Per architecture and comparison (name, label) a non-inferiority component at Δ; an undetermined architecture,
    a duplicated seed or a tuned grid that diverged everywhere fails."""
    components = []
    for arch, design in (found["p-design"].value or {}).items():
        if isinstance(design, str):
            components.append(Component(f"{arch} design", "FAIL", design))
            continue
        compared = (found[key].value or {}).get(arch)
        if compared is None:
            components.append(Component(f"{arch} target", "MISSING", found[key].missing or "no target runs"))
            continue
        if isinstance(compared, str):
            components.append(Component(f"{arch} target", "FAIL", compared))
            continue
        seeds, lost = compared
        confirmation = sweep.confirmation_seeds(design["seeds"])
        for name, label in comparisons:
            title = f"{arch} Engine vs {name}, seeds {confirmation[0]}..{confirmation[-1]}"
            if label in lost:
                components.append(Component(title, "FAIL", "every registered seed-1 point diverged: no baseline"))
                continue
            engine, reference = seeds["engine"], seeds[label]
            if engine is None or reference is None:
                components.append(Component(title, "MISSING", "seeds not all reported"))
                continue
            passed = verdicts.non_inferior(engine, reference, design["delta"])
            components.append(Component(title, "PASS" if passed else failure,
                                        analyze.paired_report(engine, reference, design["delta"])))
    return components


def _decide23(found, variant):
    return _paired(found, "t-references", references(variant), "FAIL")


def _decide24(found, variant):
    return _paired(found, "t-beta", [("β control", "beta control")], "FLAG")


def _decide25(found, variant):
    if found["landscapes"].missing:
        return [Component("landscapes", "MISSING", found["landscapes"].missing)]
    stable, duplicated = found["landscapes"].value
    if duplicated:
        return [Component("landscapes", "FAIL", "two terminal runs of one recipe")]
    return [Component("landscapes", "PASS" if stable else "FAIL",
                      "every registered curve's minimum finite and interior" if stable else "an unstable curve")]


DECIDERS = {"2.1": _decide21, "2.2": _decide22, "2.3": _decide23, "2.4": _decide24, "2.5": _decide25}


def verdict(number, found, variant):
    """Gate ``number``'s `Verdict` from a `record` holding its inputs: its decider's components, MISSING while an input
    is incomplete (`missing`)."""
    return _settle(number, DECIDERS[number](found, variant), missing(GATES[number], found))


def verdicts_of(variant, runs, root):
    """{gate: `Verdict`} of every gate ``variant``'s stage decides, its inputs evaluated once."""
    numbers = STAGES[variant].decides
    found = record(numbers, runs, root, variant)
    return {number: verdict(number, found, variant) for number in numbers}


# ---- landscapes: gate 2.5's input ----

LANDSCAPES = ("W", "L", "D", "P")    # curves with a registered grid, an extension and seeds 1..3 at best ± 1


class Curve(NamedTuple):
    """A curve gate 2.5 requires."""
    label: str
    select: Any         # its registered rows of a run set
    coordinate: Any     # a row's coordinate (log2 lr; a role scan's: log2 multiplier)
    grid: Any           # its registered seed-1 coordinates, or why they are not known yet
    kind: str           # "W" / "L" / "P" / "D" (best ± 1 at seeds 1..3), "T" (a target-like grid), "X" (a role scan)
    arch: str
    arm: str
    compared: Any = None    # a "T" curve's compared seeds at its best, from the seed count


def _on(template):
    """The rows on ``template``'s curve: its recipe but for lr and seed."""
    key = sweep.recipe_id(template, sweep.CURVE_FREE)
    return lambda rows: [row for row in rows if sweep.row_recipe(row, sweep.CURVE_FREE) == key]


def _required(runs, variant):
    """Gate 2.5's required `Curve`s, each selecting its rows by registered recipe."""
    def derived(compute):
        try:
            return compute()
        except ValueError as error:    # derived from runs not in yet (P's or W's optima, the role fits)
            return str(error)

    lr = lambda row: row["log2_lr"]
    curves = []
    for arch in ARCHS:
        def landscape(label, stage, arm, arch=arch, **coordinates):
            select = lambda rows: sweep.curve_rows(rows, stage, arch, arm, **coordinates)
            return Curve(label, select, lr, sweep.stage_grid(stage, arch, arm), stage, arch, arm)

        for arm in ("sp", "mup", "engine"):
            curves += [landscape(f"W {arch} {arm} d{width}", "W", arm, width=width) for width in sweep.PROTOCOL["widths"]]
            curves += [landscape(f"L {arch} {arm} L{depth}", "L", arm, depth=depth)
                       for depth in sweep.PROTOCOL["depths"][arch]]
            curves.append(landscape(f"P {arch} {arm}", "P", arm))
        for arm in ("sp", "engine"):
            curves += [landscape(f"D {arch} {arm} x{factor:g}", "D", arm, duration_factor=factor)
                       for factor in sweep.DURATION_FACTORS]
        for label in analyze.tuned_grids(variant):
            grid = derived(lambda label=label: sweep.target_grid(runs, arch, label, variant))
            template = derived(lambda label=label: next(
                c for c in sweep.phase_configs(variant, "T", "target", runs, (arch,))
                if c["seed"] == 1 and analyze.target_arm(c) == analyze.TARGET_GRIDS[label]))
            curves.append(Curve(f"T {arch} {label}", None if isinstance(template, str) else _on(template), lr,
                                template if isinstance(template, str) else grid, "T", arch,
                                sweep.TARGET_GRID_ARMS[label], sweep.confirmation_seeds))
        fixed = derived(lambda: sweep.fitted_role_lrs(runs, arch))
        for index, role in enumerate(TUNED_ROLES):
            if isinstance(fixed, str) or index > len(fixed):    # P's lr or an earlier role's multiplier not known yet
                curves.append(Curve(f"X {arch} {role} scan", None, None, fixed if isinstance(fixed, str) else
                                    f"the {TUNED_ROLES[len(fixed)]} scan is incomplete", "X", arch, "engine"))
                continue
            scan = sweep.shared(lambda v, role=role, index=index: sweep.role_scan_configs(
                v, runs, arch, role, dict(list(fixed.items())[:index])))
            curves.append(Curve(f"X {arch} {role} scan", lambda rows, scan=scan: sweep.registered(rows, scan),
                                lambda row, role=role: math.log2(row["role_lr"][role]), list(sweep.ROLE_OCTAVES), "X",
                                arch, "engine"))
    transfer = derived(lambda: [c for c in sweep.phase_configs(variant, "X", "xtransfer", runs)
                                if c["transfer_source"] == "llama-retuned"])
    curves.append(Curve("X deepseek llama-retuned", None if isinstance(transfer, str) else _on(transfer[0]), lr,
                        transfer if isinstance(transfer, str) else [c["log2_lr"] for c in transfer], "T", "deepseek",
                        "engine", sweep.exploratory_seeds))
    return curves


def landscapes(runs, variant):
    """Gate 2.5's input as (missing reason or None, stable, whether two read runs share a recipe), on terminal runs (`analyze.terminal`) at registered
    coordinates only: every required curve (`_required`, by identity: the β control is not the Engine's curve, a role
    scan's earlier roles at their fits) holds a terminal seed-1 run at each registered point, its extension included
    where seed 1's best is a grid edge (derived once the grid is complete), and is complete around its seed-1 best
    where its phases run seeds (W / L / D / P: seeds 1..3 at best ± 1, gate 2.1's arms within seed 1's finite block;
    T and the retuned transfer: their compared seeds at the best); the single-lr exploratory curves hold their seeds.
    Stable: every required curve's seed-1 best is interior with finite neighbours, and its seed-averaged curve has a
    finite interior minimum."""
    terminal = [row for row in runs if analyze.terminal(row)]
    try:
        counts = {arch: analyze.arch_seed_count(terminal, arch) for arch in ARCHS}
    except ValueError as error:    # Pending or undetermined: the seeded curves cannot be complete
        return f"the paired seed counts: {error}", True, False
    stable, read = True, {}
    for label, select, coordinate, grid, kind, arch, arm, compared in _required(terminal, variant):
        if isinstance(grid, str):
            return f"{label}: {grid}", stable, _duplicated(read)
        rows = select(terminal)
        first = [row for row in rows if row["seed"] == 1]
        if not set(grid) <= {coordinate(row) for row in first}:
            return f"{label}: a registered seed-1 point has no terminal run", stable, _duplicated(read)
        if kind in LANDSCAPES:    # the grid complete: its extension, if any, is registered too
            grid = sweep.registered_lrs(kind, arch, arm, first)
            if not set(grid) <= {coordinate(row) for row in first}:
                return f"{label}: its extension has no terminal seed-1 run", stable, _duplicated(read)
        by_point, seeds, losses = defaultdict(list), defaultdict(set), {}
        for row in rows:
            if coordinate(row) in grid:    # read: at a registered coordinate
                read[id(row)] = row
                by_point[coordinate(row)].append(analyze.measured_loss(row))
                seeds[row["seed"]].add(coordinate(row))
                if row["seed"] == 1:
                    losses[coordinate(row)] = analyze.measured_loss(row)
        xs = sorted(by_point)
        try:
            best = analyze.finite_min([losses[x] for x in xs], label)
        except ValueError:    # every seed-1 run diverged: no finite minimum
            stable = False
            continue
        if kind in LANDSCAPES:    # the seeds phase: seeds 1..3 at best ± 1 (gate 2.1's arms: within seed 1's finite block)
            needed, around = sweep.PROTOCOL["seeds"], set(xs[max(0, best - 1): best + 2])
            if kind == "W" and arm in sweep.W_COMPARED_ARMS:
                around &= set(sweep.finite_block(xs, [losses[x] for x in xs]))
        elif kind == "T":    # a target-seeds-like phase: the compared seeds at the best
            needed, around = compared(counts[arch]), {xs[best]}
        else:    # a role scan: seed 1 only
            needed, around = (), set()
        if not all(seeds[seed] >= around for seed in needed):
            return f"{label}: seeds {list(needed)} not all at its seed-1 best", stable, _duplicated(read)
        ys = [sum(by_point[x]) / len(by_point[x]) for x in xs]
        stable &= best not in (0, len(xs) - 1)
        stable &= all(math.isfinite(ys[index]) for index in range(max(0, best - 1), min(len(ys), best + 2)))
        stable &= analyze.interior_minimum(ys) is not None
    compared = sweep.exploratory_seeds(counts["deepseek"])
    single = [row for phase in ("xfinal", "xtransfer") for row in sweep.registered(
        terminal, sweep.shared(lambda v, phase=phase: sweep.derivable(lambda: sweep.phase_configs(v, "X", phase, terminal))))]
    read.update((id(row), row) for row in single)
    for arch, source, needed in (("llama", "own", sweep.PROTOCOL["seeds"]), ("deepseek", "own", compared),
                                 ("deepseek", "llama-zero", compared)):
        seeds = {row["seed"] for row in single if row["arch"] == arch and row["transfer_source"] == source}
        if not set(needed) <= seeds:
            return f"X {arch} {source}: seeds {list(needed)} not all in", stable, _duplicated(read)
    return None, stable, _duplicated(read)


def _duplicated(read):
    """Whether two of the rows gate 2.5 read ({id: row}) are terminal runs of one recipe (a crash and its rerun are
    one)."""
    recipes = [sweep.row_recipe(row) for row in read.values() if analyze.terminal(row)]
    return len(recipes) != len(set(recipes))


# ---- launch and authorization ----

VERDICTS = "verdicts.json"    # each collected stage's verdicts: {gate: {"status", "row": its summary row}}


def row(gate, criterion, status):
    """A gate's summary row (`collect`); an accepted FLAG (ACCEPT_<gate>) holds exactly this text."""
    return f"| {gate} | {criterion} | **{status}** |"


def _stage_verdicts(root, stage):
    """({gate: (status, row)} that `collect` persisted for ``stage``, or None; the file it reads)."""
    path = Path(root) / "collect" / stage / VERDICTS
    if not path.exists():
        return None, path
    return {number: (item["status"], item["row"]) for number, item in json.loads(path.read_text()).items()}, path


def launch(variant, root):
    """Why ``variant``'s stage cannot launch, or None: a required gate not passed (an accepted FLAG counts), the
    approval file or Stage 1b's micro-batch calibration absent, or a gate it decides with an input not built."""
    stage, root = STAGES[variant], Path(root)
    if stage.requires:
        source = STAGES[stage.after].collect
        statuses, path = _stage_verdicts(root, source)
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
            summary = path.parent / "summary.md"
            hint = "".join(f" (a {number} FLAG: review it, then accept this summary's row with: grep '^| "
                           f"{number.replace('.', chr(92) + '.')} ' \"{summary}\" > \"{root / f'ACCEPT_{number}'}\")"
                           for number in accepts)
            return f"Stage {stage.collect} requires every Stage {source} gate to PASS, not {unpassed}{hint}"
    if stage.approval and not (root / stage.approval).exists():
        return f"Stage {stage.collect} requires explicit approval: touch {root / stage.approval}"
    calibration = sweep.calibration(root)[0]
    if not calibration.exists():
        return f"no {calibration}: run bash experiments/release/slurm/stage1b.sh, then collect --stage 1b"
    pending = [f"gate {number}: {GATES[number].pending}" for number in stage.decides if GATES[number].pending]
    return f"no launch: {'; '.join(pending)}" if pending else None


def seed_acceptance(root, variant):
    """Why the target runs may not start, or None: ``root/ACCEPT_SEEDS`` must hold exactly the derived paired seed
    counts, which set the target runs and their budget."""
    root = Path(root)
    designs = sweep.seed_designs(variant, root / "runs")
    wanted = "".join(f"{arch} {design['seeds']}\n" for arch, design in designs.items())
    path = root / "ACCEPT_SEEDS"
    if path.exists() and path.read_text().split() == wanted.split():
        return None
    accept = f"printf '{wanted}' > {shlex.quote(str(path))}".replace("\n", "\\n")
    lines = "; ".join(analyze.design_line(arch, design, variant) for arch, design in designs.items())
    return (f"target: the derived paired seed counts set its runs and the budget and need your approval ({lines}): "
            f"accept them with: {accept}, then rerun {STAGES[variant].script} --retry")


def _unregistered(config, root, variant):
    """Why ``config`` is no run ``variant`` registers now, or None: Stage 1b's micro-batch for its shape, its recipe
    stamp true, and its recipe one the current upstream evidence registers (`sweep.curve_point` for W / L / D / P,
    `sweep.registered_configs` for T / X / XT: the approved counts, P's and W's optima, the role fits, XT's
    qualification)."""
    if config["stage"] in sweep.CALIBRATED_STAGES:
        path, calibration = sweep.calibration(root)
        if (calibration or {}).get(sweep.shape_key(config)) != config["micro_seqs"]:
            return f"{config['name']}: micro_seqs {config['micro_seqs']} is not {path}'s for its shape"
    try:
        recipe = sweep.recipe_id(config)
    except ValueError as error:
        return f"{config['name']}: {error}"
    if config.get("recipe") != recipe:
        return f"{config['name']}: its recipe stamp is not its recipe's id (edited after `sweep.generate`?)"
    rows = [row for row in sweep._results(Path(root) / "runs") if sweep.in_variant(variant, row)]
    if config["stage"] == "parity":
        registered = recipe in map(sweep.recipe_id, parity_recipes())
    elif config["stage"] in sweep.REGISTERED_PHASES:
        registered = recipe in map(sweep.recipe_id, sweep.registered_configs(variant, config["stage"], rows))
    else:
        registered = sweep.curve_point(config, rows, variant)    # W / L / D / P
    return None if registered else f"{config['name']} is no registered {config['stage']} run now"


def authorize(config, root):
    """Why the run ``config`` (the very config to be executed) may not be listed or trained, or None. Run before any
    side effect. A `GATED_STAGES` run needs a variant it belongs to (`sweep.in_variant`; the parity run: those that
    run it; P, D and X runs are shared) that may launch (`launch`), the seed counts' approval for a `SEEDED_STAGES`
    run, and to be a run that variant registers (`_unregistered`)."""
    if config["stage"] not in GATED_STAGES:
        return None
    if config["stage"] == "parity":
        variants = [variant for variant in STAGES if variant in PARITY_VARIANTS]
    else:
        variants = [variant for variant in STAGES if sweep.in_variant(variant, config)]
    reasons = []
    for variant in variants:
        reason = launch(variant, root)
        if reason is None and config["stage"] in SEEDED_STAGES:
            try:
                reason = seed_acceptance(root, variant)
            except ValueError as error:    # no seed counts yet
                reason = f"target: {error}"
        reason = reason or _unregistered(config, root, variant)
        if reason is None:
            return None
        reasons.append(reason)
    return "; ".join(reasons) or f"{config['name']} belongs to no launchable variant ({sorted(STAGES)})"


def main(argv=None):
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--launch", choices=sorted(STAGES))
    action.add_argument("--authorize", metavar="CONFIG", help="a run config about to be executed")
    parser.add_argument("--root", required=True)
    args = parser.parse_args(argv)
    if args.launch:
        reason = launch(args.launch, args.root)
    else:
        reason = authorize(json.loads(Path(args.authorize).read_text()), args.root)
    if reason:
        sys.exit(reason)


if __name__ == "__main__":
    main()
