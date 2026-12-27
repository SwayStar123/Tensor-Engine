"""The suite's time budget, a ratchet: `tests/suite_budget.json` holds the suite's total worker-seconds (the sum of
`file_times.json`'s rows) and its projected wall on the reference box, and the run-to-run noise of unit times
measured on repeated runs of one tree. The post-merge full run lowers each to its measured value and never raises
it (`ratchet`); the tables may exceed it only within the noise band (`over`, `tests/test_file_times.py`), and a
train branch adding test cost beyond its band is refused (`costs`, `refused`: `tools/train.py`).

Noise model: a unit's time t varies run to run with standard deviation ``unit`` x t (pooled over the units), the
suite's total by ``total`` (the relative standard deviation of the runs' totals: load common to all units included).
A band is `Z` standard deviations: the refusal of an unchanged suite or branch has probability below 1e-3 (normal
tails). `python -m tests.suite_budget calibrate VERDICTS...` measures both from repeated runs of one tree."""
import json
import math
import statistics
import sys
from pathlib import Path

from tests import verdicts
from tests.schedule import FILE_MEMORY, FILE_TIMES, MARGIN_GIB, WORKERS, file_of, projected_run, read

BUDGET = Path(__file__).with_name("suite_budget.json")
Z = 3.09                # one-sided normal quantile of 1 - 1e-3
REFERENCE_GIB = 32.0    # the reference box's memory (an xlarge): its scheduler's budget is this less `MARGIN_GIB`
KEYS = ("worker_seconds", "wall")


def measured(times: dict, memory: dict) -> dict:
    """The tables' total worker-seconds and their projected wall at ``-n WORKERS`` on the reference box."""
    wall, _ = projected_run(times, memory, WORKERS, REFERENCE_GIB - MARGIN_GIB)
    return {"worker_seconds": round(sum(row[0] for row in times["seconds"].values()), 1), "wall": round(wall, 1)}


def ratchet(budget: dict, now: dict) -> dict:
    """``budget`` lowered to ``now`` where ``now`` is lower; never raised."""
    return {**budget, **{key: min(budget[key], now[key]) for key in KEYS}}


def over(budget: dict, now: dict) -> list[str]:
    """Each quantity of ``now`` above its budget by more than the total's noise band."""
    limit = 1 + Z * budget["noise"]["total"]
    return [f"{key} {now[key]:.1f} > budget {budget[key]:.1f} (+{Z} x {budget['noise']['total']:.4f} noise)"
            for key in KEYS if now[key] > budget[key] * limit]


def band(budget: dict, seconds) -> float:
    """The noise band of a difference between two runs of units taking ``seconds`` (each unit measured twice)."""
    return Z * budget["noise"]["unit"] * math.sqrt(2 * sum(s * s for s in seconds))


def costs(budget: dict, train: dict, master: dict, files: dict) -> dict:
    """Per branch, its test cost in worker-seconds and the noise band of that number: the units of the test files it
    adds or changes (``files``: branch → paths) as timed on the train, less the units of the files it changes or
    deletes as timed on master (``train``, ``master``: {unit: seconds}, one paired run each)."""
    found = {}
    for branch, paths in files.items():
        mine = [{unit: seconds for unit, seconds in run.items() if file_of(unit) in paths} for run in (train, master)]
        found[branch] = {"delta": round(sum(mine[0].values()) - sum(mine[1].values()), 1),
                         "band": round(band(budget, [*mine[0].values(), *mine[1].values()]), 1)}
    return found


def refused(found: dict) -> dict:
    """The branches whose cost exceeds its band, and why."""
    return {branch: f"adds {cost['delta']:.1f} worker-s of tests (noise band {cost['band']:.1f}): a branch adding "
                    f"test cost removes at least as much elsewhere"
            for branch, cost in found.items() if cost["delta"] > cost["band"]}


def unit_seconds(path: Path) -> dict:
    """The settled units of a verdicts file and their seconds (a unit's last line wins; no file: a run that had none
    of its files to run)."""
    found = {}
    if not path.exists():
        return found
    for line in verdicts.lines(path):
        if "unit" in line:
            found[line["unit"]] = line["seconds"] if line["settled"] else None
    return {unit: seconds for unit, seconds in found.items() if seconds is not None}


def calibrate(runs: list[dict]) -> dict:
    """The noise of repeated runs of one tree (each run: {unit: seconds}), over the units every run settled: ``unit``,
    the relative standard deviation c with each unit's variance c² t² that fits their summed variance (the variance
    `band` sums); ``total``, the relative standard deviation of the runs' totals."""
    if len(runs) < 3:
        raise ValueError(f"{len(runs)} runs: calibration needs at least 3")
    units = sorted(set.intersection(*(set(run) for run in runs)))
    samples = [[run[unit] for run in runs] for unit in units]
    totals = [sum(run[unit] for unit in units) for run in runs]
    return {"unit": round(math.sqrt(sum(map(statistics.variance, samples))
                                    / sum(statistics.mean(values) ** 2 for values in samples)), 4),
            "total": round(statistics.stdev(totals) / statistics.mean(totals), 4),
            "runs": len(runs), "units": len(units)}


def main() -> None:
    command, *paths = sys.argv[1:]
    budget = json.loads(BUDGET.read_text())
    if command == "calibrate":
        budget["noise"] = calibrate([unit_seconds(Path(path)) for path in paths])
    elif command == "ratchet":
        budget = ratchet(budget, measured(read(FILE_TIMES), read(FILE_MEMORY)))
    elif command == "costs":
        train, master, files = paths
        found = costs(budget, unit_seconds(Path(train)), unit_seconds(Path(master)),
                      json.loads(Path(files).read_text()))
        print(json.dumps({"costs": found, "refused": refused(found)}))
        return
    else:
        raise SystemExit("usage: python -m tests.suite_budget calibrate VERDICTS... | ratchet | costs TRAIN MASTER "
                         f"FILES (not {command})")
    BUDGET.write_text(json.dumps(budget, indent=1) + "\n")
    print(json.dumps(budget))


if __name__ == "__main__":
    main()
