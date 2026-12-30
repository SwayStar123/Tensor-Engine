"""The suite's time budget, a ratchet: `tests/suite_budget.json` holds the suite's total worker-seconds (the sum of
`file_times.json`'s rows) and its projected wall on the reference box, and the run-to-run noise of unit times
measured on repeated runs of one tree. The post-merge full run lowers each to its measured value and never raises
it (`ratchet`); the tables may exceed it only within the noise band (`over`, `tests/test_file_times.py`); a train
branch whose test files cost more than its band, or that raises the budget, is refused (`costs`, `raised`:
`tools/train.py`; a branch changing a shared test helper is not timed). A slowdown through code an unchanged test runs
shows at the post-merge run: master over budget.

Noise model: a unit's time t varies run to run with standard deviation ``unit`` x t (pooled over the units), the
suite's total by ``total`` (the relative standard deviation of the runs' totals: load common to all units included).
A band is `quantile` standard deviations: Student's t at the calibration's degrees of freedom, so an unchanged suite
or branch is refused with probability below `FALSE_REFUSAL`. `python -m tests.suite_budget calibrate VERDICTS...`
measures both from repeated runs of one tree and records which (tree, workers, cores)."""
import json
import math
import statistics
import sys
from pathlib import Path

from scipy import stats

from tests import verdicts
from tests.schedule import FILE_MEMORY, FILE_TIMES, MARGIN_GIB, WORKERS, file_of, projected_run, read, write

BUDGET = Path(__file__).with_name("suite_budget.json")
FALSE_REFUSAL = 1e-3
REFERENCE_GIB = 32.0    # the reference box's memory (an xlarge): its scheduler's budget is this less `MARGIN_GIB`
KEYS = ("worker_seconds", "wall")


def measured(times: dict, memory: dict) -> dict:
    """The tables' total worker-seconds and their projected wall at ``-n WORKERS`` on the reference box."""
    wall, _ = projected_run(times, memory, WORKERS, REFERENCE_GIB - MARGIN_GIB)
    return {"worker_seconds": round(sum(row[0] for row in times["seconds"].values()), 1), "wall": round(wall, 1)}


def ratchet(budget: dict, now: dict) -> dict:
    """``budget`` lowered to ``now`` where ``now`` is lower; never raised."""
    return {**budget, **{key: min(budget[key], now[key]) for key in KEYS}}


def quantile(budget: dict) -> float:
    return float(stats.t.ppf(1 - FALSE_REFUSAL, budget["noise"]["runs"] - 1))


def raised(old: dict, new: dict) -> list[str]:
    """What ``new`` raises over ``old``: a budget, or a band (a noise figure, or a quantile from fewer runs)."""
    pairs = [(key, old[key], new[key]) for key in KEYS]
    pairs += [(f"noise {key}", old["noise"][key], new["noise"][key]) for key in ("unit", "total")]
    pairs.append(("band quantile", round(quantile(old), 3), round(quantile(new), 3)))
    return [f"{key} {before} -> {after}" for key, before, after in pairs if after > before]


def over(budget: dict, now: dict) -> list[str]:
    """Each quantity of ``now`` above its budget by more than the total's noise band."""
    width = quantile(budget) * budget["noise"]["total"]
    return [f"{key} {now[key]:.1f} > budget {budget[key]:.1f} (+{width:.1%} noise band)"
            for key in KEYS if now[key] > budget[key] * (1 + width)]


def band(budget: dict, seconds) -> float:
    """The noise band of a difference of independent unit times ``seconds`` (both sides')."""
    return quantile(budget) * budget["noise"]["unit"] * math.sqrt(sum(s * s for s in seconds))


def costs(budget: dict, alone: dict, master: dict, files: dict) -> dict:
    """Per branch, its test cost in worker-seconds and the noise band of that number: the units of the test files it
    adds or changes (``files``: branch → paths) timed on the branch alone on master (``alone``: branch → {unit:
    seconds}), less the units of the files it changes or deletes timed on master, in one paired run."""
    found = {}
    for branch, paths in files.items():
        mine = [{unit: s for unit, s in run.items() if file_of(unit) in paths} for run in (alone[branch], master)]
        found[branch] = {"delta": round(sum(mine[0].values()) - sum(mine[1].values()), 1),
                         "band": round(band(budget, [*mine[0].values(), *mine[1].values()]), 1)}
    return found


def refused(found: dict) -> dict:
    """The branches whose cost exceeds its band, and why."""
    return {branch: f"adds {cost['delta']:.1f} worker-s of tests (noise band {cost['band']:.1f}): a branch adding "
                    f"test cost removes at least as much elsewhere"
            for branch, cost in found.items() if cost["delta"] > cost["band"]}


def adjusted(times: dict, alone: dict, master: dict) -> dict:
    """``times`` with each unit timed on both sides of a paired run moved by its measured difference (a unit a branch
    sped up or slowed down; new units' rows come from the verifying run)."""
    rows = dict(times["seconds"])
    for unit in alone.keys() & master.keys() & rows.keys():
        rows[unit] = [max(round(rows[unit][0] + alone[unit] - master[unit], 1), 0.1), rows[unit][1]]
    return {**times, "seconds": rows}


def unit_seconds(path: Path, settled: bool = True) -> dict:
    """The units of a verdicts file and their seconds, a unit's last line winning (``settled``: only those that
    settled; else every unit that ran, failing or skipped: its time is spent all the same)."""
    found = {}
    for line in verdicts.lines(path):
        if "unit" in line:
            found[line["unit"]] = line["seconds"] if line["settled"] or not settled else None
    return {unit: seconds for unit, seconds in found.items() if seconds is not None}


def ran(path: str) -> dict:
    """`unit_seconds` of every unit that ran (``-``: a run with none of its files there)."""
    return {} if path == "-" else unit_seconds(Path(path), settled=False)


def calibrate(paths: list[Path]) -> dict:
    """The noise of repeated runs of one tree, over the units every run settled: ``unit``, the relative standard
    deviation c with each unit's variance c² t² that fits their summed variance (the variance `band` sums);
    ``total``, the relative standard deviation of the runs' totals; the runs' identity."""
    if len(paths) < 3:
        raise ValueError(f"{len(paths)} runs: calibration needs at least 3")
    headers = [verdicts.lines(path)[0] for path in paths]
    identity = {key: headers[0][key] for key in ("tree", "workers", "cores")}
    if identity["tree"] is None or any({key: h[key] for key in identity} != identity for h in headers):
        raise ValueError(f"not runs of one clean tree on one configuration: {headers}")
    runs = [unit_seconds(path) for path in paths]
    units = sorted(set.intersection(*(set(run) for run in runs)))
    samples = [[run[unit] for run in runs] for unit in units]
    totals = [sum(run[unit] for unit in units) for run in runs]
    return {"unit": round(math.sqrt(sum(map(statistics.variance, samples))
                                    / sum(statistics.mean(values) ** 2 for values in samples)), 4),
            "total": round(statistics.stdev(totals) / statistics.mean(totals), 4),
            "runs": len(runs), "units": len(units), **identity}


def main() -> None:
    """`calibrate VERDICTS...`; `ratchet` (to the tables); `lower BUDGET` (to another budget's figures); `raised OLD
    NEW`; `check`
    (exit 1 when the tables are over budget); `costs FILES MASTER` (FILES: {branch: [its verdicts, its test files]});
    `adjust FILES MASTER` (the time table, by each branch's paired differences)."""
    command, *paths = sys.argv[1:]
    budget = json.loads(BUDGET.read_text())
    if command == "calibrate":
        budget["noise"] = calibrate([Path(path) for path in paths])
    elif command == "ratchet":
        budget = ratchet(budget, measured(read(FILE_TIMES), read(FILE_MEMORY)))
    elif command == "lower":
        budget = ratchet(budget, json.loads(Path(paths[0]).read_text()))
    elif command == "raised":
        print(json.dumps(raised(*(json.loads(Path(path).read_text()) for path in paths))))
        return
    elif command == "check":
        if found := over(budget, measured(read(FILE_TIMES), read(FILE_MEMORY))):
            print("; ".join(found))
            raise SystemExit(3)     # (`tools/train.py`'s ``OVER_EXIT``: any other failure is a crash)
        return
    elif command in ("costs", "adjust"):
        files = json.loads(Path(paths[0]).read_text())
        alone = {branch: ran(run) for branch, (run, _) in files.items()}
        master = ran(paths[1])
        if command == "adjust":
            times = read(FILE_TIMES)
            for branch, (_, tested) in files.items():
                times = adjusted(times, *({u: s for u, s in run.items() if file_of(u) in tested}
                                          for run in (alone[branch], master)))
            write(FILE_TIMES, times)
            return
        found = costs(budget, alone, master, {branch: tested for branch, (_, tested) in files.items()})
        print(json.dumps({"costs": found, "refused": refused(found)}))
        return
    else:
        raise SystemExit(f"unknown command {command}: {main.__doc__}")
    BUDGET.write_text(json.dumps(budget, indent=1) + "\n")
    print(json.dumps(budget))


if __name__ == "__main__":
    main()
