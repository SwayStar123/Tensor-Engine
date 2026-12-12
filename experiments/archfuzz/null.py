"""The referee's calibration: its band and false-positive rate on a null, and its power on planted controls.

    python -m experiments.archfuzz.null --out results/archfuzz/null
    python -m experiments.archfuzz.null --out results/archfuzz/null --controls results/archfuzz/master

Null population: the model zoo's plain families (`FAMILIES`: MLP, GPT, CNN, whose conformance the repository's tests
assert at their defaults; Llama is left out: #426 reports a RoPE gradient miss on it), each family at its stated
weight and its configurations equally likely. Design: stratified. Per family, a fixed number of configurations is
drawn without replacement for a selection and a holdout stratum (`units`), each with its own seeds. The unit of
inference is one architecture: the deployed procedure (`gate.referee` under every optimizer in the fuzzer's order,
later looks conditional as in `run.stages`) is replayed at each candidate band on cached looks, and its
outcome kept per candidate. A unit is eligible at a band if a calibrated optimizer's run is judged there, and fires
if one of those runs is a miss (the fuzzer's own rules). The band is the least of `CANDIDATES` at which, and at every
larger one, the selection strata's weighted fire rate is at most ALPHA: no monotone threshold is assumed. The
selection is then frozen (`gate.BAND`) and the holdout scored once: per family its fires and an exact binomial upper
bound at 1 - 0.05 / families (conservative for draws without replacement), and their weighted sum, a 95% bound on
the population's rate among eligible architectures (the ineligible are counted). The null has only width and depth
axes, and no judged run under an optimizer the measurement refuses: the fuzzer judges nothing else
(`gate.CALIBRATED_AXES`, `CALIBRATED_OPTIMIZERS`).
Controls: a rule exponent of a module that passed, moved by half a power or a whole one along one axis (`plant`); the
rate at which the referee then reports a miss is its power, per field and size.
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing
import random
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import torch
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from experiments.fuzz.gate import clopper_pearson

from tensor_engine import Mono, derive_for, parameterize, trace
from tensor_engine.model_zoo.torch_models import CNN, GPT, MLP
from tensor_engine.validate import SMALL_SIZES

from . import gate, run, synth

RATIOS = (2, 4, 8)      # of the traced base, as the synthesizer's width and depth axes
CANDIDATES = tuple(round(SMALL_SIZES + 0.05 * i, 2) for i in range(6))     # from the engine's stated allowance up
HALVES = ("selection", "holdout")
JUDGED = ("pass", "miss", "drifting", "finite_size", "underpowered")     # the referee's verdicts


def _mlp(width, d_in, d_out) -> synth.Case:
    return synth.Case(lambda width: MLP(width, d_in, d_out), lambda model: (torch.randn(8, d_in),), {"x": "BF"},
                      {"width": (width, 2 * width)}, {"width": RATIOS})


def _gpt(width, head_dim, tied, vocab, positions, depth) -> synth.Case:
    stacked = depth == "axis"

    def build(width, depth=depth):
        return GPT(width, n_layer=depth, vocab=vocab, block_size=positions, head_dim=head_dim, tied=tied)
    return synth.Case(build, lambda model: (torch.randint(0, vocab, (4, positions)),), {"idx": "BT"},
                      {"width": (width, 2 * width)} | ({"depth": (1, 2)} if stacked else {}),
                      {"width": RATIOS} | ({"depth": RATIOS} if stacked else {}))


def _cnn(width, classes, image) -> synth.Case:
    return synth.Case(lambda width: CNN(width, classes), lambda model: (torch.randn(4, 3, image, image),),
                      {"x": "BCHW"}, {"width": (width, 2 * width)}, {"width": RATIOS})


# family -> (its case, its weight in the population, its units per half, each option's values)
FAMILIES = {
    "mlp": (_mlp, Fraction(3, 8), (20, 40),
            {"width": (16, 32), "d_in": (8, 12, 16, 24, 32, 48, 64), "d_out": (4, 6, 8, 10, 16)}),
    "gpt": (_gpt, Fraction(3, 8), (20, 60),
            {"width": (16, 32), "head_dim": (8, 16), "tied": (False, True), "vocab": (32, 48, 64),
             "positions": (8, 12, 16), "depth": ("axis", 1, 2, 3)}),
    "cnn": (_cnn, Fraction(1, 4), (12, 12), {"width": (8, 16), "classes": (4, 6, 10, 16), "image": (8, 10, 12)}),
}


def units() -> list[tuple[int, str, dict, str]]:
    """The design's (index, family, configuration, half): per family, its units drawn without replacement from all
    its configurations, the selection stratum first."""
    drawn = []
    for family, (_, _, counts, options) in FAMILIES.items():
        configs = [dict(zip(options, values)) for values in itertools.product(*options.values())]
        sample = random.Random(f"archfuzz null {family}").sample(configs, sum(counts))
        drawn += [(family, config, HALVES[i >= counts[0]]) for i, config in enumerate(sample)]
    return [(index, *rest) for index, rest in enumerate(drawn)]


def unit(task: tuple[int, str, dict, str]) -> dict:
    """One architecture's row: per optimizer and candidate band, its verdict or the signature of what left it
    unjudged there. Every band replays the deployed order on the same looks (each measured once, on the unit's own
    seeds; a look that raises, raises again). An error that is no refusal aborts the calibration: the fuzzer would
    record a crash, and a null unit must not have one."""
    index, family, config, half = task
    torch.set_num_threads(1)
    case = FAMILIES[family][0](**config)
    traced = trace(case.build, case.example, None, case.layouts, axes=case.axes)
    cache, rendered, kinds = {}, {}, {name: {} for name in gate.OPTIMIZERS}

    def look(case, traced, derivation, rules, optimizer, **window):
        key = (optimizer.name, *sorted(window.items()))
        if key not in cache:
            try:
                cache[key] = gate.measure(case, traced, derivation, rules, optimizer, **window)
            except (*run.REFUSALS, gate.ZeroRow, gate.DeterministicMiss) as error:
                cache[key] = error
        if isinstance(cache[key], Exception):
            raise cache[key]
        return cache[key]

    for band in CANDIDATES:
        for name, optimizer in gate.OPTIMIZERS.items():
            try:
                if name not in rendered:
                    derivation = derive_for(traced.graph, optimizer)
                    rendered[name] = derivation, parameterize(derivation, optimizer)
                verdict = gate.referee(case, traced, *rendered[name], optimizer, band=band,
                                       first_seed=1000 * (index + 1), look=look)
                kinds[name][str(band)] = verdict.kind
            except gate.DeterministicMiss:
                kinds[name][str(band)] = "miss"         # the referee's verdict (`run.optimizer_outcome`)
            except gate.ZeroRow as zero:
                kinds[name][str(band)] = f"zero_row:{zero}"
            except run.REFUSALS as refusal:
                kinds[name][str(band)] = run.error_signature("measure", refusal)[1]
    return {"unit": index, "family": family, "config": config, "half": half, "kinds": kinds}


def judged(row: dict, band: float) -> list[str]:
    """The calibrated optimizers under which the unit is judged at ``band``: the runs the fuzzer would count."""
    return [name for name in gate.CALIBRATED_OPTIMIZERS if row["kinds"][name][str(band)] in JUDGED]


def fires(row: dict, band: float) -> bool:
    return any(row["kinds"][name][str(band)] == "miss" for name in judged(row, band))


def _strata(rows: list[dict], half: str, band: float) -> dict[str, tuple[int, int]]:
    """Per family, (fires, eligible units) of ``half`` at ``band``."""
    eligible = [r for r in rows if r["half"] == half and judged(r, band)]
    return {family: (sum(fires(r, band) for r in eligible if r["family"] == family),
                     sum(r["family"] == family for r in eligible)) for family in FAMILIES}


def _rate(k: int, n: int) -> float:
    if n == 0:
        raise ValueError("a family has no eligible selection unit: its fire rate is undefined")
    return k / n


def _weighted(strata: dict[str, tuple[int, int]], of=_rate) -> float:
    return float(sum(FAMILIES[family][1] * of(k, n) for family, (k, n) in strata.items()))


def select(rows: list[dict]) -> dict:
    """The band from the selection strata, then the holdout at it: per family its fires, eligible units and exact
    upper bound, and the weighted bound on the population's rate (see the module docstring)."""
    rates = {band: _weighted(_strata(rows, "selection", band)) for band in CANDIDATES}
    passing = [band for i, band in enumerate(CANDIDATES) if all(rates[b] <= gate.ALPHA for b in CANDIDATES[i:])]
    if not passing:
        raise ValueError(f"no candidate band holds the selection strata's weighted rate to {gate.ALPHA}: {rates}")
    band, level = passing[0], 0.05 / len(FAMILIES)
    holdout = _strata(rows, "holdout", band)

    def upper(k: int, n: int) -> float:
        return float(beta.ppf(1 - level, k + 1, n - k)) if k < n else 1.0
    drawn = {half: sum(r["half"] == half for r in rows) for half in HALVES}
    return {"unit": "one architecture under every calibrated optimizer", "band": band,
            "population": {family: str(weight) for family, (_, weight, _, _) in FAMILIES.items()},
            "selection_weighted_rate_by_band": {str(b): rate for b, rate in rates.items()},
            "selection": {f: list(kn) for f, kn in _strata(rows, "selection", band).items()},
            "holdout": {f: [k, n, upper(k, n)] for f, (k, n) in holdout.items()},
            "holdout_weighted_upper_95": _weighted(holdout, upper),
            "ineligible_units": {half: drawn[half] - sum(n for _, n in _strata(rows, half, band).values())
                                 for half in HALVES},
            "judged_runs_by_optimizer": {name: sum(r["kinds"][name][str(band)] in JUDGED for r in rows)
                                         for name in gate.OPTIMIZERS}}

SHIFTS = (Fraction(1, 2), Fraction(-1, 2), Fraction(1), Fraction(-1))
FIELDS = ("lr", "init_std")


def plant(rules: dict, axes, rng: random.Random):
    """A control: (description, edit) moving one stepped parameter's ``lr`` or ``init_std`` exponent by one of
    `SHIFTS` along one calibrated axis; None if no rule has a monomial there."""
    field, shift = rng.choice(FIELDS), rng.choice(SHIFTS)
    axis = rng.choice(sorted(set(axes) & set(gate.CALIBRATED_AXES)))
    names = sorted(n for n, r in rules.items() if isinstance(r.lr, Mono) and isinstance(getattr(r, field), Mono))
    if not names:
        return None
    name = rng.choice(names)

    def edit(rendered):
        rendered[name] = replace(rendered[name], **{field: getattr(rendered[name], field) + Mono.of(**{axis: shift})})
        return rendered
    return {"param": name, "field": field, "axis": axis, "shift": str(shift)}, edit


def control(task: tuple[dict, str]) -> dict | None:
    """Plant one control in a module that passed under an optimizer and referee it on fresh seeds."""
    record, optimizer = task
    torch.set_num_threads(1)
    rng = random.Random(f"{record['seed']}:{optimizer}")
    _, retraced = run.model(synth.from_json(record["spec"]))
    if retraced is None:        # it traced in the run: a timeout on a busier machine
        return None
    case, traced = retraced
    descriptor = gate.OPTIMIZERS[optimizer]
    planted = plant(parameterize(derive_for(traced.graph, descriptor), descriptor), traced.build_axes, rng)
    if planted is None:
        return None
    what, edit = planted
    result = run.optimizer_outcome(case, traced, optimizer, edit=edit, first_seed=1000)
    return what | {"seed": record["seed"], "optimizer": optimizer, "kind": result["kind"],
                   "findings": result.get("findings", [result.get("detail")])}


def controls(records: list[dict], count: int, jobs: int) -> list[dict]:
    """Controls in the first ``count`` (module, optimizer) runs that passed, optimizers taken in turn."""
    names = list(gate.CALIBRATED_OPTIMIZERS)
    traced = (r for r in records if r["model"]["kind"] == "ok")
    turns = ((record, names[i % len(names)]) for i, record in enumerate(traced))
    tasks = [(record, name) for record, name in turns if record["optimizers"][name]["kind"] == "pass"][:count]
    with multiprocessing.get_context(run.START).Pool(jobs, maxtasksperchild=5) as pool:
        return [row for row in pool.imap(control, tasks) if row is not None]


def power(rows: list[dict]) -> dict:
    """The rate at which planted controls the referee judged are reported as misses, per field and size of the shift;
    a control that ended otherwise (a refusal, a crash) is counted apart."""
    cells = {}
    for field in FIELDS:
        for size in sorted({abs(s) for s in SHIFTS}):
            selected = [r for r in rows if r["field"] == field and abs(Fraction(r["shift"])) == size]
            judged = [r for r in selected if r["kind"] in JUDGED]
            fired = sum(r["kind"] == "miss" for r in judged)
            cells[f"{field} +-{size}"] = {"fired": fired, "n": len(judged), "unjudged": len(selected) - len(judged),
                                          "cp": clopper_pearson(fired, len(judged)) if judged else None}
    return cells


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--controls", type=Path, help="a fuzz run's directory: plant controls in its passing modules")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.controls is None:
        with multiprocessing.get_context(run.START).Pool(args.jobs, maxtasksperchild=5) as pool:
            rows = list(pool.imap(unit, units()))
        report = {"units": rows, "selection": select(rows)}
        name = "null.json"
    else:
        rows = controls(run.read(args.controls), args.count, args.jobs)
        report = {"controls": rows, "power": power(rows)}
        name = "controls.json"
    (args.out / name).write_text(json.dumps(report, indent=1))
    print(json.dumps(report[("selection", "power")[args.controls is not None]], indent=1))
