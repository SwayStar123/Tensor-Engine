"""Execution validation of a release replica's width conformance (`tests.coverage_replica.MODELS`): measure its width
conformance once at 8 seeds on the derivation with every sign read's P_eff declared (`tests.coverage_replica.declared`),
and gate every parameter's coverage cells against `tests.known_misses`' replica group: an unlisted failure fails, and so
does a listed cell that no longer fails or a row whose coverage was lost (`gate`, `Cell.lost`).

The example measured is the first of `tests.coverage_replica.LATTICE` whose width sweep is past every located meeting
(`tensor_engine.regime.sweep`, `chosen`): a sign read meets at fan-in pi P_eff / 2 - 1, P_eff at most the rows it sums
per step, so fewer tokens per step bring every meeting below the narrowest build, and an open lr (its branches move
apart along width, `open_lrs`) executes the branch all the builds sit on. `same_rules` checks that the measured
example's rules are the release example's; `crossing` that no row of the run was read across a located meeting.

    python -m experiments.release.replica_gate --model deepseek_v41

Exits non-zero on any problem."""
import argparse
import dataclasses
import functools
import math
import sys

from tensor_engine import ADAM, regime
from tensor_engine.assumptions import BALANCED_EXPOSURE
from tensor_engine.coverage import coverage
from tensor_engine.effective_positions import INDEPENDENT_COTANGENTS, ISOTROPIC_ACTION_COTANGENTS, UNCORRELATED_INPUTS
from tensor_engine.errors import OpenBranchConstants
from tensor_engine.exponents import joint
from tensor_engine.sde import Undetermined
from tensor_engine.validate import DEFAULT_RATIOS, Check, module_conformance
from tensor_engine.verification import Outcome
from tests import coverage_replica
from tests.coverage_replica import DEPTH, LATTICE, MODELS, _example_of, _replicas
from tests.known_misses import listed, replica_group

# what the sign reads' meetings rest on (`finite_width.counted`), which the replica's attention, token lookups and
# depth do not establish
PREMISES = (f"the dense meetings rest on the stated {UNCORRELATED_INPUTS.name} and {INDEPENDENT_COTANGENTS.name}, "
            f"the depth reads' on {ISOTROPIC_ACTION_COTANGENTS.name}, which the replica does not establish")


@functools.cache
def chosen(model: str) -> regime.Sweep | regime.NoSweep:
    """The example ``model`` is measured on: `LATTICE`'s first whose width sweep, each stack held at `DEPTH`'s
    smallest, crosses no located meeting."""
    return regime.sweep(lambda sizes: coverage_replica.declared(model, **sizes), LATTICE, "width", DEFAULT_RATIOS,
                        held={axis: ratios[0] for axis, ratios in DEPTH.items()})


def derived(model: str):
    """``model``'s trace, derivation and rules on its `chosen` example."""
    return coverage_replica.derived(model, **chosen(model).sizes)


def declared(model: str):
    """``model``'s declared derivation on its `chosen` example (`tests.coverage_replica.declared`)."""
    return chosen(model).derivation


def same_rules(model: str) -> list[str]:
    """Why the measured example's rules are not the release example's: a rule of one only, or one differing in a
    compared field (`Rule`'s equality: every coefficient and what it rests on; where a located crossover sits is the
    example's to move)."""
    release, measured = coverage_replica.derived(model)[2], derived(model)[2]
    return [f"{name}: {measured.get(name)} on the measured example {dict(chosen(model).sizes)}, {release.get(name)} "
            "on the release example" for name in dict.fromkeys((*release, *measured))
            if measured.get(name) != release.get(name)]


def crossing(result) -> list[str]:
    """The rows of the run read across a located meeting (`Check.crossings`): the sweep `chosen` was to be past."""
    return [f"{check.quantity} {check.name} is measured across {c}" for check in result["width"]
            if isinstance(check, Check) for c in check.crossings if getattr(c, "crossover", None) is not None]


def listed_cells(model: str) -> set:
    return set(listed(replica_group(model)))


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
    """The parameters whose lr the run executed on a branch its declared P_eff decides."""
    return {name for name, coefficient in result.branches["width"] if coefficient == "lr"}


def gate(model: str, name: str, cells, result) -> list[str]:
    """Why ``name``'s width cells break the gate: a listed cell missing or not failing, an unlisted failure, or a cell
    not failing as listed with a row measured but not read (`Cell.lost`: its coverage lost, so no
    crossover, straddle or roundoff drop hides a row). A status the derivation sets (unchecked, refused, a coefficient
    the theory leaves open or a rule it does not derive for the run) or an underpowered row passes. Lost coverage fails
    whatever the cell's status: a listed failure hides no other row."""
    listed_set = listed_cells(model)
    problems = [f"listed cell {name} {coefficient} is not covered" for n, coefficient in sorted(listed_set)
                if n == name and coefficient not in cells[name]]
    for coefficient, by_axis in cells[name].items():
        cell, is_listed = by_axis["width"], (name, coefficient) in listed_set
        lost = [f"coverage lost: {check} ({kind.value}) at width ratios {tuple(result.ratios['width'])}: {PREMISES}"
                for kind, check in cell.lost]
        if cell.status is Outcome.FAILED:
            problems += lost if is_listed else [f"unlisted miss: {name} {coefficient}: {cell.reason}", *lost]
        else:
            problems += lost or ([f"listed miss {name} {coefficient} does not fail ({cell.status.name}): "
                                  f"{cell.reason}"] if is_listed else [])
    return problems


def measure(model: str):
    """``model``'s width conformance at 8 seeds on its `chosen` example."""
    traced, _, rules = derived(model)
    return module_conformance(_replicas()[model].build, _example_of(model, **chosen(model).sizes), traced,
                              declared(model), rules, ADAM, ratios=DEPTH, seeds=8, allow_unobservable=True,
                              axes=("width",))


def _cells(model: str, name: str, result):
    return coverage(declared(model), {name: derived(model)[2][name]}, result, ("width",))


def _parameter(model: str, name: str, result) -> list[str]:
    """Every cell of ``name`` gated; an open lr executed on a branch is a decided numerical check on the declared
    premises."""
    cells = _cells(model, name, result)
    problems = gate(model, name, cells, result)
    if name in branched(result):
        reason = cells[name]["lr"]["width"].reason
        if "sit after" not in reason:
            problems.append(f"{name}: its lr cell does not read the branch executed: {reason}")
        (update,) = (c for c in result["width"] if isinstance(c, Check) and (c.quantity, c.name) == ("update", name))
        if update.undetermined is not None or not math.isfinite(update.engine):
            problems.append(f"{name}: its branched update is not decided: {update}")
        if not {BALANCED_EXPOSURE, UNCORRELATED_INPUTS, INDEPENDENT_COTANGENTS} <= set(update.stated):
            problems.append(f"{name}: its branched update does not state its premises: {update.stated}")
    return problems


def _open_lrs(model: str, result) -> list[str]:
    """The lrs whose branches move apart at the run's ratios are the ones it executed on a branch."""
    found = sorted(open_lrs(model, tuple(result.ratios["width"])))
    return [] if set(found) == branched(result) else [
        f"open lrs {found} are not the branched lrs {sorted(branched(result))}"]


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


def problems(model: str) -> list[str]:
    if isinstance(found := chosen(model), regime.NoSweep):
        return [f"no example of {LATTICE} puts the width sweep past every located meeting: {found}"]
    result = measure(model)
    names = set(derived(model)[2])
    return (same_rules(model) + [p for name in derived(model)[2] for p in _parameter(model, name, result)]
            + [f"listed cell for unknown parameter {n}" for n, _ in listed_cells(model) if n not in names]
            + _open_lrs(model, result) + crossing(result) + _planted(model, result))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODELS)
    args = parser.parse_args(argv)
    found = problems(args.model)
    print(*(found or [f"{args.model}: every width cell is as listed"]), sep="\n")
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main())
