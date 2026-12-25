"""Execution validation of a release replica's width conformance (`tests.coverage_replica.MODELS`): measure its width
conformance once at 8 seeds on the derivation with every sign read's P_eff declared (`tests.coverage_replica.declared`),
and gate every parameter's coverage cells against `tests.known_misses`' replica groups: an unlisted failure or
unresolved cell fails, and so does a listed cell that no longer fails (or resolves) or a row whose coverage was lost
(`gate`, `Cell.lost`). Rows an open lr reaches
(its branches move apart along width, `open_lrs`) are read from the run past its meeting.

    python -m experiments.release.replica_gate --model deepseek_v41 [--widest 16]

Exits non-zero on any problem."""
import argparse
import dataclasses
import functools
import math
import sys

from tensor_engine import ADAM
from tensor_engine.assumptions import BALANCED_EXPOSURE
from tensor_engine.coverage import coverage
from tensor_engine.effective_positions import INDEPENDENT_COTANGENTS, ISOTROPIC_ACTION_COTANGENTS, UNCORRELATED_INPUTS
from tensor_engine.errors import OpenBranchConstants
from tensor_engine.exponents import joint
from tensor_engine.sde import Undetermined
from tensor_engine.validate import DEFAULT_RATIOS, Check, module_conformance
from tensor_engine.verification import Outcome
from tests.coverage_replica import DEPTH, MODELS, _example_of, _replicas, declared, derived
from tests.known_misses import listed, replica_group, replica_unresolved_group

# what the sign reads' meetings rest on (`finite_width.counted`), which the replica's attention, token lookups and
# depth do not establish
PREMISES = (f"the dense meetings rest on the stated {UNCORRELATED_INPUTS.name} and {INDEPENDENT_COTANGENTS.name}, "
            f"the depth reads' on {ISOTROPIC_ACTION_COTANGENTS.name}, which the replica does not establish")


# the cells a pass does not resolve: they fail unless listed in `replica_unresolved_group`
UNRESOLVED = (Outcome.UNDERPOWERED, Outcome.CONSISTENT, Outcome.UNCHECKED, Outcome.UNDETERMINED)


def listed_cells(model: str) -> set:
    return set(listed(replica_group(model)))


def listed_unresolved(model: str) -> set:
    return set(listed(replica_unresolved_group(model)))


def held(model: str) -> dict:
    """The measured builds' ratios on the axes width is not measured along: depth at its smallest stack."""
    traced, _, _ = derived(model)
    return {axis: DEPTH[axis][0] if axis in DEPTH else 1 for axis in traced.build_axes if axis != "width"}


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
                joint(rule.lr, {"width": width, **held(model)}, f"{name}.lr")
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


def gate(model: str, name: str, cells, result) -> list[str]:
    """Why ``name``'s width cells break the gate: a listed cell missing or not as listed (failing, or unresolved:
    `UNRESOLVED`), an unlisted failure or unresolved cell, or a cell with a row measured but not read in either sweep
    (`Cell.lost`: its coverage lost, so no crossover, straddle or roundoff drop hides a row). Lost coverage fails
    whatever the cell's status: a listed failure hides no other row."""
    failing, unresolved = listed_cells(model), listed_unresolved(model)
    problems = [f"listed cell {name} {coefficient} is not covered" for n, coefficient in sorted(failing | unresolved)
                if n == name and coefficient not in cells[name]]
    for coefficient, by_axis in cells[name].items():
        cell, key = by_axis["width"], (name, coefficient)
        lost = [f"coverage lost: {check} ({kind.value}) outside the measurable widths: {_past_every_meeting(result)}"
                for kind, check in cell.lost]
        if cell.status is Outcome.FAILED:
            problems += lost if key in failing else [f"unlisted miss: {name} {coefficient}: {cell.reason}", *lost]
        elif cell.status in UNRESOLVED:
            problems += lost if key in unresolved else [
                f"unlisted unresolved cell: {name} {coefficient} ({cell.status.name}): {cell.reason}", *lost]
        elif key in failing | unresolved:
            problems += lost or [f"listed cell {name} {coefficient} is {cell.status.name}: {cell.reason}"]
        else:
            problems += lost
    return problems


def sweep_gate(result) -> list[str]:
    """Why the run's second sweep breaks the gate whatever cells it reaches: refused (its builds not integral, or wider
    than ``--widest``), or its rows still crossing a meeting."""
    sweep = result.sweeps.get("width")
    return [] if sweep is None or not (sweep.refused or sweep.unplaced) else [
        f"second sweep {sweep}: {_past_every_meeting(result)}"]


def measure(model: str, widest: float | None):
    """``model``'s width conformance at 8 seeds, with the run past every meeting its first sweep crosses up to ratio
    ``widest`` (`ModuleConformance.past`, its choice in `.sweeps`)."""
    traced, _, rules = derived(model)
    return module_conformance(_replicas()[model].build, _example_of(model), traced, declared(model), rules, ADAM,
                              ratios=DEPTH, seeds=8, allow_unobservable=True, axes=("width",), past=True,
                              past_widest=widest)


def _cells(model: str, name: str, result):
    return coverage(declared(model), {name: derived(model)[2][name]}, result, ("width",))


def _parameter(model: str, name: str, result) -> list[str]:
    """Every cell of ``name`` gated; an open lr executed on a branch is a decided numerical check on the declared
    premises."""
    cells = _cells(model, name, result)
    problems = gate(model, name, cells, result)
    if name in branched(result):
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
        problems.append(f"open lrs {sorted(open_lrs(model, widths))} are not the branched lrs {sorted(branched(result))}")
    return problems


def _planted(model: str, result) -> list[str]:
    """An unlisted parameter's decided update row, its cells passing the gate as measured, moved a full exponent off its
    derivation fails a cell reading it, and the gate names exactly the failed cells as unlisted misses."""
    opened = result.opened["width"]
    target = next((c for c in result["width"] if isinstance(c, Check) and c.quantity == "update"
                   and c.undetermined is None and math.isfinite(c.engine) and c.name in derived(model)[2]
                   and c.name not in {n for n, _ in listed_cells(model)} and ("update", c.name) not in opened
                   and gate(model, c.name, _cells(model, c.name, result), result) == []), None)
    if target is None:
        return ["no unlisted decided update row to plant a miss on"]
    saved = result["width"]
    result["width"] = [dataclasses.replace(c, measured=c.engine + 1.0) if c is target else c for c in saved]
    try:
        planted = _cells(model, target.name, result)
        problems = gate(model, target.name, planted, result)
    finally:
        result["width"] = saved
    failed = {c for c, by_axis in planted[target.name].items() if by_axis["width"].status is Outcome.FAILED}
    named = {c for c in planted[target.name] if any(p.startswith(f"unlisted miss: {target.name} {c}: ")
                                                    for p in problems)}
    return [] if failed and named == failed else [f"planted miss on {target.name}: failed {sorted(failed)}, "
                                                  f"named {sorted(named)}: {problems}"]


def problems(model: str, widest: float | None) -> list[str]:
    result = measure(model, widest)
    found = [p for name in derived(model)[2] for p in _parameter(model, name, result)]
    names = set(derived(model)[2])
    found += [f"listed cell for unknown parameter {n}" for n, _ in listed_cells(model) | listed_unresolved(model)
              if n not in names]
    return found + _open_lrs(model, result) + sweep_gate(result) + _planted(model, result)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--widest", type=float, default=16.0, help="widest second-sweep ratio built (inf: any)")
    args = parser.parse_args(argv)
    found = problems(args.model, None if math.isinf(args.widest) else args.widest)
    print(*(found or [f"{args.model}: every width cell is as listed"]), sep="\n")
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main())
