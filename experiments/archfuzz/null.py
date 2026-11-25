"""The referee's calibration: its band and false-positive rate on a null, and its power on planted controls.

    python -m experiments.archfuzz.null --out results/archfuzz/null [--units 120]
    python -m experiments.archfuzz.null --out results/archfuzz/null --controls results/archfuzz/master

Null: architectures drawn from the model zoo's plain families (`FAMILIES`: MLP, GPT, CNN, whose conformance the
repository's tests assert at their defaults; Llama is left out, its RoPE miss is listed in `tests/known_misses.py`),
each a distinct configuration with its own seeds. The unit of inference is one architecture: the deployed procedure
(`gate.referee` under every optimizer in the fuzzer's order, later looks conditional and shared as in `run.stages`)
fires on it if any optimizer's run is a miss. Units alternate between a selection and a holdout half. The band is the
least of `CANDIDATES` at which, and at every larger one, at most ALPHA of the selection units fire: the verdict is
evaluated at each candidate, on cached looks, and no monotone threshold is assumed. The selection is then frozen
(`gate.BAND`) and the holdout scored once. The null has only width and depth axes, and no judged run under an
optimizer the measurement refuses: the fuzzer judges nothing else (`gate.CALIBRATED_AXES`, `CALIBRATED_OPTIMIZERS`).
Controls: a rule exponent of a module that passed, moved by half a power or a whole one along one axis (`plant`); the
rate at which the referee then reports a miss is its power, per field and size.
"""
from __future__ import annotations

import argparse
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
UNITS = 120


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


# family -> (its case, how often it is drawn, each option's values)
FAMILIES = {
    "mlp": (_mlp, 3, {"width": (16, 32), "d_in": (8, 12, 16, 24, 32, 48, 64), "d_out": (4, 6, 8, 10, 16)}),
    "gpt": (_gpt, 3, {"width": (16, 32), "head_dim": (8, 16), "tied": (False, True), "vocab": (32, 48, 64),
                      "positions": (8, 12, 16), "depth": ("axis", 1, 2, 3)}),
    "cnn": (_cnn, 2, {"width": (8, 16), "classes": (4, 6, 10, 16), "image": (8, 10, 12)}),
}


def units(count: int) -> list[tuple[int, str, dict]]:
    """``count`` distinct (index, family, configuration), drawn in order: a prefix of a longer draw."""
    rng, drawn = random.Random("archfuzz null"), []
    while len(drawn) < count:
        family = rng.choices(list(FAMILIES), [weight for _, weight, _ in FAMILIES.values()])[0]
        config = {option: rng.choice(values) for option, values in FAMILIES[family][2].items()}
        if (family, config) not in [unit[1:] for unit in drawn]:
            drawn.append((len(drawn), family, config))
    return drawn


def unit(task: tuple[int, str, dict]) -> dict:
    """One architecture's row: per optimizer its verdict at each candidate band, or the refusal that left it unjudged.
    Every band replays the deployed order on the same looks (each measured once, on the unit's own seeds)."""
    index, family, config = task
    torch.set_num_threads(1)
    case = FAMILIES[family][0](**config)
    traced = trace(case.build, case.example, None, case.layouts, axes=case.axes)
    cache, rendered, kinds = {}, {}, {}

    def look(case, traced, derivation, rules, optimizer, **window):
        key = (optimizer.name, *sorted(window.items()))
        if key not in cache:
            cache[key] = gate.measure(case, traced, derivation, rules, optimizer, **window)
        return cache[key]

    for band in CANDIDATES:
        looks = []
        for name, optimizer in gate.OPTIMIZERS.items():
            if "refusal" in kinds.get(name, {}):
                continue
            try:
                if name not in rendered:
                    derivation = derive_for(traced.graph, optimizer)
                    rendered[name] = derivation, parameterize(derivation, optimizer)
                verdict = gate.referee(case, traced, *rendered[name], optimizer, band=band, earlier=looks,
                                       first_seed=1000 * (index + 1), look=look)
                kinds.setdefault(name, {})[str(band)] = verdict.kind
            except (*run.REFUSALS, gate.ZeroRow) as refusal:
                kinds[name] = {"refusal": run.error_signature("measure", refusal)[1]}
    return {"unit": index, "family": family, "config": config, "half": HALVES[index % 2], "kinds": kinds}


def fires(row: dict, band: float) -> bool:
    return any(kinds.get(str(band)) == "miss" for kinds in row["kinds"].values())


def judged(row: dict) -> list[str]:
    """The optimizers under which the unit was judged."""
    return [name for name, kinds in row["kinds"].items() if "refusal" not in kinds]


def select(rows: list[dict]) -> dict:
    """The band from the selection half, then the holdout's fire rate at it with its Clopper-Pearson 95% upper bound
    (independent units: a binomial count). Units judged under no optimizer are counted apart."""
    halves = {half: [r for r in rows if r["half"] == half and judged(r)] for half in HALVES}
    fired = {band: sum(fires(r, band) for r in halves["selection"]) for band in CANDIDATES}
    allowed = int(gate.ALPHA * len(halves["selection"]))
    passing = [band for i, band in enumerate(CANDIDATES) if all(fired[b] <= allowed for b in CANDIDATES[i:])]
    if not passing:
        raise ValueError(f"no candidate band holds the selection half to {allowed} fires: {fired}")
    band, n = passing[0], len(halves["holdout"])
    k = sum(fires(r, band) for r in halves["holdout"])
    runs = {name: sum(name in judged(r) for r in rows) for name in gate.OPTIMIZERS}
    return {"unit": "one architecture under every optimizer", "band": band, "selection_units": len(halves["selection"]),
            "selection_fires_by_band": {str(b): count for b, count in fired.items()}, "holdout_units": n,
            "holdout_fires": k, "holdout_upper_95": float(beta.ppf(0.95, k + 1, n - k)) if k < n else 1.0,
            "unjudged_units": len(rows) - sum(map(len, halves.values())), "judged_runs_by_optimizer": runs,
            "units_by_family": {f: sum(r["family"] == f for r in rows) for f in FAMILIES}}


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


JUDGED = ("pass", "miss", "drifting", "finite_size", "underpowered")     # the referee's verdicts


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
    parser.add_argument("--units", type=int, default=UNITS)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.controls is None:
        with multiprocessing.get_context(run.START).Pool(args.jobs, maxtasksperchild=5) as pool:
            rows = list(pool.imap(unit, units(args.units)))
        report = {"units": rows, "selection": select(rows)}
        name = "null.json"
    else:
        rows = controls(run.read(args.controls), args.count, args.jobs)
        report = {"controls": rows, "power": power(rows)}
        name = "controls.json"
    (args.out / name).write_text(json.dumps(report, indent=1))
    print(json.dumps(report[("selection", "power")[args.controls is not None]], indent=1))
