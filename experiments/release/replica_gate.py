"""Execution validation of a release model's width conformance (`tests.coverage_replica.MODELS`, each on its shipped
derivation): measure its width conformance once (8 seeds by default) on the derivation with every sign read's P_eff
declared (`tests.coverage_replica.declared`), and gate every parameter's coverage cells against `tests.known_misses`'
group of the model: an unlisted failure fails, and so do a listed cell that no longer fails or has moved off its pinned
slope, a row whose coverage was lost (`gate`, `Cell.lost`), an underpowered cell (with the seeds that power it) and a
parameter with fewer than `MIN_IDENTIFIED` of its tested cells identified. Rows an open lr reaches (its branches move
apart along width, `open_lrs`) are read from the run past its meeting. Each run records its verdict on the clean tree it
measured (`record`); the release export requires a passing one on its own tree (`unverified`).

    python -m experiments.release.replica_gate --model deepseek_v41 [--widest 16] [--seeds 8]

Exits non-zero on any problem."""
import argparse
import dataclasses
import functools
import json
import math
import subprocess
import sys
from pathlib import Path

from tensor_engine import ADAM
from tensor_engine.assumptions import BALANCED_EXPOSURE
from tensor_engine import core
from tensor_engine.coverage import CONSISTENCY, READS, _outcome, coverage
from tensor_engine.effective_positions import INDEPENDENT_COTANGENTS, ISOTROPIC_ACTION_COTANGENTS, UNCORRELATED_INPUTS
from tensor_engine.errors import OpenBranchConstants
from tensor_engine.exponents import joint
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import AxisRatios
from tensor_engine.validate import DEFAULT_RATIOS, DEPARTURE, POWER, Check, module_conformance
from tensor_engine.verification import Outcome
from tests.coverage_replica import MODELS, _example_of, build_of, declared, derived, held, ratios_of
from tests.known_misses import listed, replica_group
from tests.slope_null import Mean

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "results" / "replica_gate"     # gitignored: one verdict per model, on the tree it measured
# the cells a powered check identifies (a listed failure included); the release requires at least this share of a
# parameter's identifiable cells (a derived coefficient some identifying quantity reads) identified
IDENTIFIED = frozenset({Outcome.PASSED, Outcome.BOUNDED, Outcome.ONSET, Outcome.FAILED})
IDENTIFYING = {coefficient: set(quantities) - set(CONSISTENCY) - {"signal"}
               for coefficient, quantities in READS.items()}
MIN_IDENTIFIED = 0.5
SEED_CAP = 4096     # the most seeds an underpowered cell's count is searched to
# what the sign reads' meetings rest on (`finite_width.counted`), which the replica's attention, token lookups and
# depth do not establish
PREMISES = (f"the dense meetings rest on the stated {UNCORRELATED_INPUTS.name} and {INDEPENDENT_COTANGENTS.name}, "
            f"the depth reads' on {ISOTROPIC_ACTION_COTANGENTS.name}, which the replica does not establish")


def listed_cells(model: str) -> dict:
    """The model's listed width cells: (parameter, coefficient) -> the slope its failing row pins (`Mean`)."""
    return listed(replica_group(model))


@functools.cache
def open_lrs(model: str, widths: tuple[float, ...] = tuple(DEFAULT_RATIOS)) -> tuple[str, ...]:
    """The parameters whose derived lr's branches move apart along width at a build of ``widths`` (`exponents.joint`;
    the others held as measured)."""
    _, _, rules = derived(model)
    found = []
    for name, rule in rules.items():
        if rule.lr is None or isinstance(rule.lr, Undetermined):
            continue
        for width in widths:
            try:
                joint(rule.lr, AxisRatios({**held(model), "width": width}), f"{name}.lr")
            except OpenBranchConstants:
                found.append(name)
                break
    return tuple(found)


def branched(result) -> set:
    """The parameters whose lr the run's past sweep executed on a branch its declared P_eff decides."""
    past = result.past.get("width")
    return set() if past is None else {name for name, coefficient in past.branches["width"] if coefficient == "lr"}


def _past_every_meeting(result) -> str:
    """The run's widths and its second sweep's choice (`ModuleConformance.sweeps`), for a coverage-lost reason."""
    widths = sorted({result.ratios["width"], *(r.ratios["width"] for r in result.past.values())})
    sweep = result.sweeps.get("width", "none: its first sweep crosses no located meeting")
    return f"the run measures width ratios {widths}; its second sweep: {sweep}; {PREMISES}"


def _rows(result) -> dict:
    """Every measured width row of the run, either sweep's, by its rendering (`Cell.checks`)."""
    past = result.past.get("width")
    return {str(c): c for c in (*result["width"], *(past["width"] if past is not None else ()))
            if isinstance(c, Check)}


def _pin(name: str, coefficient: str, cell, pinned, rows: dict, level: float) -> list[str]:
    """Why a listed failed cell is off its pin: its one failing row's slope outside the pinned slope's band."""
    failing = [c for s in cell.checks if (c := rows.get(s)) is not None and _outcome(c, level) is Outcome.FAILED]
    if not isinstance(pinned, Mean):
        return [f"listed miss {name} {coefficient} pins no slope"]
    if len(failing) != 1:
        return [f"listed miss {name} {coefficient} pins one row, {len(failing)} fail: {cell.reason}"]
    (row,) = failing
    if (Mean(row.measured, row.se, row.seeds - 1) - pinned).within(0.0):
        return []
    return [f"listed miss {name} {coefficient} moved off its pin {pinned.value:+.2f} ± {pinned.se:.3f}: {row}"]


def _seeds(name: str, coefficient: str, cell, rows: dict, level: float) -> str:
    """An underpowered cell's problem: the seeds that power its underpowered rows (`Check.seeds_for`)."""
    weak = [c for s in cell.checks if (c := rows.get(s)) is not None and _outcome(c, level) is Outcome.UNDERPOWERED]
    counts = [c.seeds_for(DEPARTURE, POWER, level, SEED_CAP) for c in weak]
    needed = f"more than {SEED_CAP}" if None in counts or not counts else f"{max(counts)} (--seeds {max(counts)})"
    return f"underpowered: {name} {coefficient}: powered at {needed} seeds: {cell.reason}"


def gate(model: str, name: str, cells, result) -> list[str]:
    """Why ``name``'s width cells break the gate: a listed cell missing, not failing or off its pinned slope (`_pin`),
    an unlisted failure, an underpowered cell (`_seeds`), a row measured but not read in either sweep (`Cell.lost`: its
    coverage lost, so no crossover, straddle or roundoff drop hides a row; it fails whatever the cell's status, so a
    listed failure hides no other row), a coefficient the theory leaves open, and fewer than `MIN_IDENTIFIED` of its
    identifiable cells identified (`IDENTIFYING`: one only consistency checks read, or whose rule the derivation
    refuses, is not identifiable)."""
    pins, rows = listed_cells(model), _rows(result)
    problems = [f"listed cell {name} {coefficient} is not covered" for n, coefficient in sorted(pins)
                if n == name and coefficient not in cells[name]]
    tested = identified = 0
    for coefficient, by_axis in cells[name].items():
        cell, is_listed = by_axis["width"], (name, coefficient) in pins
        problems += [f"coverage lost: {check} ({kind.value}) outside the measurable widths: "
                     f"{_past_every_meeting(result)}" for kind, check in cell.lost]
        if cell.status is Outcome.FAILED:
            problems += (_pin(name, coefficient, cell, pins[name, coefficient], rows, result.level) if is_listed
                         else [f"unlisted miss: {name} {coefficient}: {cell.reason}"])
        elif is_listed:
            problems.append(f"listed miss {name} {coefficient} does not fail ({cell.status.name}): {cell.reason}")
        elif cell.status is Outcome.UNDERPOWERED:
            problems.append(_seeds(name, coefficient, cell, rows, result.level))
        if cell.status is Outcome.UNDETERMINED and not cell.checks:
            problems.append(f"{name} {coefficient}: the theory leaves it open, so the release cannot apply it")
        elif cell.status is not Outcome.NOT_DERIVED and IDENTIFYING[coefficient]:
            tested += 1
            identified += cell.status in IDENTIFIED
    if identified < MIN_IDENTIFIED * tested:
        problems.append(f"{name}: {identified} of its {tested} identifiable cells identified, below {MIN_IDENTIFIED:g}")
    return problems


def sweep_gate(result) -> list[str]:
    """Why the run's second sweep breaks the gate whatever cells it reaches: refused (its builds not integral, or wider
    than ``--widest``), or its rows still crossing a meeting."""
    sweep = result.sweeps.get("width")
    return [] if sweep is None or not (sweep.refused or sweep.unplaced) else [
        f"second sweep {sweep}: {_past_every_meeting(result)}"]


def measure(model: str, widest: float | None, seeds: int = 8):
    """``model``'s width conformance at ``seeds``, with the run past every meeting its first sweep crosses up to ratio
    ``widest`` (`ModuleConformance.past`, its choice in `.sweeps`)."""
    traced, _, rules = derived(model)
    return module_conformance(build_of(model), _example_of(model), traced, declared(model), rules, ADAM,
                              ratios=ratios_of(model), seeds=seeds, allow_unobservable=True, axes=("width",),
                              past=True, past_widest=widest)


def _cells(model: str, name: str, result):
    return coverage(declared(model), {name: derived(model)[2][name]}, result, ("width",))


def _parameter(model: str, name: str, result) -> list[str]:
    """Every cell of ``name`` gated; an open lr executed on a branch is a decided numerical check on the declared
    premises at the trace's P_eff, which does not clear a release run's branch."""
    cells = _cells(model, name, result)
    problems = gate(model, name, cells, result)
    if name in branched(result):
        problems.append(f"{name}: its lr's branch is read at the trace's positions per step only; a release run's "
                        "decide its side, which the gate does not measure (findings 2026-12-31)")
        reason = cells[name]["lr"]["width"].reason
        if "past every meeting its first sweep crosses" not in reason or "sit after" not in reason:
            problems.append(f"{name}: past-sweep lr reason does not read the branch: {reason}")
        (update,) = (c for c in result.past["width"]["width"] if isinstance(c, Check) and (c.quantity, c.name) ==
                     ("update", name))
        if update.undetermined is not None or not math.isfinite(update.engine):
            problems.append(f"{name}: past-sweep update is not decided: {update}")
        if not {BALANCED_EXPOSURE, UNCORRELATED_INPUTS, INDEPENDENT_COTANGENTS} <= set(update.stated):
            problems.append(f"{name}: past-sweep update does not state its premises: {update.stated}")
    return problems


def _open_lrs(model: str, result) -> list[str]:
    """The lrs whose branches move apart at the run's own second-sweep ratios are the ones it executed on a branch; a
    first sweep reaching an open lr runs a second sweep."""
    problems = []
    if open_lrs(model, tuple(result.ratios["width"])) and "width" not in result.past:
        problems.append(f"{model}'s first sweep reaches an open lr but runs no second sweep")
    past = result.past.get("width")
    widths = () if past is None else tuple(past.ratios["width"])
    if set(open_lrs(model, widths)) != branched(result):
        problems.append(f"open lrs {sorted(open_lrs(model, widths))} are not the branched lrs "
                        f"{sorted(branched(result))}")
    return problems


def _planted(model: str, result) -> list[str]:
    """Two plants on an unlisted parameter's decided update row whose cells pass the gate as measured: moved a full
    exponent off its derivation at its own spread, it fails a cell reading it and the gate names exactly the failed
    cells as unlisted misses; moved as far at standard error 1.0 (no power at these seeds), the gate still fires on a
    cell reading it, and on no cell that does not."""
    opened = result.opened["width"]
    target = next((c for c in result["width"] if isinstance(c, Check) and c.quantity == "update"
                   and c.undetermined is None and math.isfinite(c.engine) and c.name in derived(model)[2]
                   and c.name not in {n for n, _ in listed_cells(model)} and ("update", c.name) not in opened
                   and gate(model, c.name, _cells(model, c.name, result), result) == []), None)
    if target is None:
        return ["no unlisted decided update row to plant a miss on"]
    found = []
    for se in (target.se, 1.0):
        moved = dataclasses.replace(target, measured=target.engine + 1.0, se=se)
        saved = result["width"]
        result["width"] = [moved if c is target else c for c in saved]
        try:
            planted = _cells(model, target.name, result)
            problems = gate(model, target.name, planted, result)
        finally:
            result["width"] = saved
        fired = {c for c in planted[target.name] if any(p.startswith((f"unlisted miss: {target.name} {c}: ",
                                                                      f"underpowered: {target.name} {c}: "))
                                                        for p in problems)}
        reading = {c for c, by_axis in planted[target.name].items() if str(moved) in by_axis["width"].checks}
        failed = {c for c, by_axis in planted[target.name].items() if by_axis["width"].status is Outcome.FAILED}
        if not (fired and fired <= reading and (se == 1.0 or fired == failed)):
            found.append(f"planted miss +1.0 se {se:.3g} on {target.name}: fired {sorted(fired)}, reading "
                         f"{sorted(reading)}, failed {sorted(failed)}: {problems}")
    return found


def problems(model: str, widest: float | None, seeds: int = 8) -> list[str]:
    if not core.available():
        return ["the verified core is not built: the derivation is the conservative one, not the shipped one"]
    result = measure(model, widest, seeds)
    found = [f"unresolved derivation issue: {issue}" for issue in derived(model)[1].unresolved]
    found += [p for name in derived(model)[2] for p in _parameter(model, name, result)]
    names = set(derived(model)[2])
    found += [f"listed cell for unknown parameter {n}" for n, _ in listed_cells(model) if n not in names]
    return found + _open_lrs(model, result) + sweep_gate(result) + _planted(model, result)


def tree(root: Path = ROOT) -> str | None:
    """HEAD's tree id when the work tree holds exactly it (no tracked change, no untracked file), else None."""
    git = ["git", "-C", str(root)]
    if subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip():
        return None
    return subprocess.run([*git, "rev-parse", "HEAD^{tree}"], capture_output=True, text=True, check=True).stdout.strip()


def record(model: str, found: list[str], seeds: int, widest: float | None, at: str | None) -> Path:
    """The run's verdict on ``model``, on the tree ``at`` it measured (None: a work tree off HEAD)."""
    RECORDS.mkdir(parents=True, exist_ok=True)
    path = RECORDS / f"{model.replace(' ', '_')}.json"
    path.write_text(json.dumps({"model": model, "tree": at, "seeds": seeds, "widest": widest, "problems": found},
                               indent=1) + "\n", encoding="utf-8")
    return path


def unverified(model: str, at: str) -> list[str]:
    """Why ``model``'s gate does not clear the release of tree ``at``: never run, run on another tree, or failed."""
    path = RECORDS / f"{model.replace(' ', '_')}.json"
    if not path.exists():
        return [f"never run ({path.relative_to(ROOT)} missing)"]
    verdict = json.loads(path.read_text(encoding="utf-8"))
    if verdict["tree"] != at:
        return [f"run on tree {verdict['tree']}, not {at}"]
    return verdict["problems"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--widest", type=float, default=16.0, help="widest second-sweep ratio built (inf: any)")
    parser.add_argument("--seeds", type=int, default=8)
    args = parser.parse_args(argv)
    at = tree()
    widest = None if math.isinf(args.widest) else args.widest
    found = problems(args.model, widest, args.seeds)
    at = at if tree() == at else None      # the tree changed under the run: it measured no one tree
    print(*(found or [f"{args.model}: every width cell is as listed"]), sep="\n")
    print(f"recorded in {record(args.model, found, args.seeds, widest, at)}"
          + ("" if at else " (work tree off HEAD: it clears no release)"))
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main())
