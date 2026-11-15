"""The one-sided under-statement fuzzer: executed growth above the derivation, screened over random graphs, confirmed on
fresh seeds at a wider window, minimised.

An under-statement is a seed-mean slope above the engine's exponent beyond the band (X > 0, `growth`), decidable where
the derivation is a point or an upper bound; a lower bound cannot be under-stated. Shrinkage below a point or lower
bound is an over-statement (a precision loss, `shrinkage`, judged at the same band: the null is symmetric); an upper
bound's slack, or a lower bound's, is flagged on an agreeing verdict. A non-finite measurement is ``diverged``: growth
without bound is an under-statement candidate, screened and confirmed like ``under`` (re-measured, it must diverge
again, or fire ``under``); an unexpected zero RMS is a collapse below the derivation, an ``over``.

`OneSided` is `gate.Gate`'s sequential procedure (same looks and Bonferroni over quantities and looks) with these
verdicts. Its band is `gate.calibrate` on the one-sided excess (`UNDERSTATE`, `reselect`), its false-positive rate
measured on the held-out conformance cases (`held_out_rates`) and its seed-noise intervals checked on the fuzz's own
graphs (`seed_noise`). A hunt over many graphs multiplies tests: a screened flag fires only if a re-measurement at
`CONFIRM_SPAN` on fresh seeds fires ``under`` at level alpha / (screened flags) (`confirm`), since finite-size bias
decays with width and an exponent gap does not.

    python -m experiments.fuzz.understate hunt --seeds 0:200 --generator ops,arch --optimizers adam,sgd --out results/fuzz/understate
    python -m experiments.fuzz.understate summarize --out results/fuzz/understate
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind

from tensor_engine.bounds import LOWER, UPPER

from . import gate, run
from .gate import SlopeStat, Verdict, _level, _looks, half_width
from .graphs import OPTIMIZERS, REFUSALS, Recipe, axes, build, check, measure_kwargs, random_recipe, refusal_family
from .run import budgeted_shrink, failure_record, op_kinds, read_lines

CONFIRM_SPAN = 64           # the confirmation's ratios reach this multiple of the first
CONFIRM_OFFSET = 1000       # its seeds start here, disjoint from the screen's (0..LOOKS[-1]) and the minimal one's
MINIMAL_OFFSET = 2000
SHRINK_BUDGET = run.SHRINK_BUDGET
FLAGS = ("under", "diverged")
VERDICTS = ("agree", "under", "over", "diverged", "unresolved", "unobservable")
SEEDS_FILE, CONFIRMS_FILE, REPRODUCERS_FILE = "seeds.jsonl", "confirms.jsonl", "reproducers.jsonl"


def _arch(rng: random.Random) -> Recipe:
    return random_recipe(rng)


def _ops(rng: random.Random) -> Recipe:
    from . import ops       # imported on use: the op-level generator is optional
    return ops.random_ops_recipe(rng)


GENERATORS: dict[str, Callable[[random.Random], Recipe]] = {"arch": _arch, "ops": _ops}


# ----- the one-sided judge ----------------------------------------------------------------------------------------

def growth(s: SlopeStat, deviation: float) -> float:
    """A mean deviation's size as an under-statement: X, where the derivation can be exceeded (a point or an upper
    bound), else -inf."""
    return deviation if s.side in (None, UPPER) else -math.inf


def shrinkage(s: SlopeStat, deviation: float) -> float:
    """A mean deviation's size as an over-statement: -X, where the derivation can be undercut (a point or a lower
    bound), else -inf."""
    return -deviation if s.side in (None, LOWER) else -math.inf


@dataclass(frozen=True)
class Finding(Verdict):
    slack: bool = False     # an agreeing bound whose open side is beyond the band (`Verdict.side`)


@dataclass(frozen=True)
class OneSided(gate.Gate):
    """The verdicts under, over, agree (|growth|, |shrinkage| + h within the band; ``slack`` if the open side is
    beyond it), unresolved, unobservable and diverged."""

    def _one(self, s: SlopeStat, level: float) -> Finding:
        calibrated = s.axis in self.axes
        if s.reason is not None:
            verdict = {"mismatch": "over", "diverged": "diverged"}.get(s.failed, "unobservable")
            return Finding(s.quantity, s.name, s.step, verdict, None, None, None, None, self.tolerance, s.reason,
                           calibrated)
        for n, x in _looks(s, self.looks):
            dev, h = float(np.mean(x)), half_width(x, level)
            up, down = growth(s, dev), shrinkage(s, dev)
            verdict = ("under" if up - h > self.tolerance else "over" if down - h > self.tolerance else
                       "agree" if max(up, down) + h <= self.tolerance else "unresolved")
            if verdict != "unresolved":
                break
        opened = {UPPER: -dev, LOWER: dev}.get(s.side, -math.inf)
        slack = verdict == "agree" and opened - h > self.tolerance
        return Finding(s.quantity, s.name, s.step, verdict, s.engine, s.measured, dev, h, self.tolerance,
                       calibrated=calibrated, seeds=n, side=s.side, slack=slack)


def reselect() -> OneSided:
    """`gate.calibrate` on the one-sided excess over every run of the calibration half of the conformance cases."""
    runs = gate.case_runs(gate.split()[0])
    g = gate.calibrate({r.name: r.trusted_slopes() for r in runs}, looks=gate.LOOKS, closed=growth)
    return OneSided(g.tolerance, g.alpha, g.provenance, g.axes, g.looks)


def held_out_rates(judge: OneSided, seed_offset: int = gate.LOOKS[-1]) -> dict:
    """`gate.rates` of the held-out conformance runs (documented deviations removed) firing ``under`` at fresh seeds."""
    runs = gate.case_runs(gate.split()[1], seed_offset=seed_offset)
    return gate.rates({r.name: any(v.verdict in FLAGS for v in judge.judge(r.trusted_slopes(judge))) for r in runs})


# `reselect()`, checked by tests/test_fuzz_understate.py.
UNDERSTATE = OneSided(0.13, gate.ALPHA,
                      f"calibrate(closed=growth) on all runs of split()[0] at seeds 0..{gate.LOOKS[-1] - 1}",
                      frozenset({"compression", "depth", "experts", "groups", "width"}))


def seed_noise(recipes: Sequence[Recipe], optimizer, axis: str = "width", seeds: int = 16,
               level: float = 0.05) -> tuple[int, int]:
    """(covered, quantities): on the recipes at the fuzz's operating point, the quantities whose two disjoint seed
    halves' mean slopes differ within a Welch interval at ``level``: the seed-noise null of the judge's Student-t
    intervals, finite-size bias cancelling (same ratios). Refused recipes are skipped."""
    covered = total = 0
    half = seeds // 2
    for recipe in recipes:
        try:
            stats = gate.slopes(lambda: build(recipe), optimizer, axis, ratios=run.RATIOS, looks=(seeds,),
                                gradient_scale=run.GRADIENT_SCALE, **measure_kwargs(recipe))
        except REFUSALS:
            continue
        for s in stats:
            if s.reason is not None:
                continue
            a, b = s.estimates()[:half], s.estimates()[half:]
            p = ttest_ind(a, b, equal_var=False).pvalue
            covered += (np.isclose(a.mean(), b.mean(), atol=1e-12) if math.isnan(p) else p > level)
            total += 1
    return int(covered), total


# ----- screening and confirming -----------------------------------------------------------------------------------

def screen(recipe: Recipe, optimizer, axis: str, judge: OneSided = UNDERSTATE) -> list[Finding]:
    """The recipe's findings at the calibrated operating point, seeds added while a quantity is pending."""
    stats = gate.slopes(lambda: build(recipe), optimizer, axis, ratios=run.RATIOS, gate=judge,
                        gradient_scale=run.GRADIENT_SCALE, **measure_kwargs(recipe))
    return judge.judge(stats)


def confirm(recipe: Recipe, optimizer, axis: str, flags: int, seed_offset: int = CONFIRM_OFFSET,
            judge: OneSided = UNDERSTATE) -> list[Finding]:
    """Every quantity re-measured on fresh seeds at ratios to `CONFIRM_SPAN` and judged on its own at level
    alpha / ``flags`` (Bonferroni over looks), for the caller to pick the screened ones from."""
    stats = gate.slopes(lambda: build(recipe), optimizer, axis, ratios=gate.extended(run.RATIOS, CONFIRM_SPAN),
                        looks=judge.looks, seed_offset=seed_offset, gradient_scale=run.GRADIENT_SCALE,
                        **measure_kwargs(recipe))
    strict = replace(judge, alpha=judge.alpha / max(flags, 1))
    return [strict.judge([s])[0] for s in stats]


def confirms(screened: Finding, finding: Finding) -> bool:
    """Whether a confirmation's finding confirms a screened one: ``under`` (or ``diverged`` again, for a divergence)."""
    return finding.verdict == "under" or finding.verdict == screened.verdict == "diverged"


def still_under(quantity: str, kind: str | None, step: int, optimizer: str, axis: str):
    """Whether a recipe still screens a flag on (quantity, op kind of the tensor, step)."""
    def fails(recipe: Recipe) -> bool:
        if axis not in axes(recipe):
            return False
        kinds = op_kinds(build(recipe))
        return any(f.verdict in FLAGS and (f.quantity, kinds.get(f.name), f.step) == (quantity, kind, step)
                   for f in screen(recipe, OPTIMIZERS[optimizer], axis))
    return fails


# ----- the hunt ---------------------------------------------------------------------------------------------------

def planted(plant: str | None) -> AbstractContextManager:
    """The context of the control named ``plant`` (`controls.CONTROLS`) re-introducing its fixed bug on the engine; none
    for None and for a control whose bug is live on master. A name, so it crosses to spawned workers."""
    from . import controls      # imported on use: only a planted hunt needs it
    if plant is None:
        return nullcontext()
    control = next(c for c in controls.CONTROLS if c.name == plant)
    return nullcontext() if control.plant is None else control.plant()


def hunt_config(generators, optimizers, axes_, plant=None) -> dict:
    return {"plant": plant, "generators": list(generators), "optimizers": [o.name for o in optimizers],
            "axes": list(axes_),
            "ratios": list(run.RATIOS), "looks": list(UNDERSTATE.looks), "band": UNDERSTATE.tolerance}


def screen_seed(seed: int, generators: Sequence[str], optimizers, axes_: Sequence[str],
                plant: str | None = None) -> dict:
    with planted(plant):
        return _screen_seed(seed, generators, optimizers, axes_, plant)


def _screen_seed(seed, generators, optimizers, axes_, plant) -> dict:
    """One recipe from generator ``generators[seed % len]``: its outcome under each optimizer and, per derived
    optimizer and axis, its verdict counts and the non-agreeing findings. ``status``: "measured", "unbuilt" or
    "crashed" (reading the built graph, or the generator)."""
    start = time.time()
    name = generators[seed % len(generators)]
    record = {"seed": seed, "generator": name, "config": hunt_config(generators, optimizers, axes_, plant),
              "status": "measured", "op_kinds": {}, "outcomes": [], "runs": []}
    try:
        recipe = GENERATORS[name](random.Random(seed))
    except Exception as e:      # a generator bug is recorded, never dropped
        return {**record, "status": "crashed", **failure_record(e)}
    record["recipe"] = recipe.to_json()
    try:
        graph = build(recipe)
    except Exception:       # `check` records the build failure under every optimizer
        graph, record["status"] = None, "unbuilt"
    if graph is not None:
        try:
            record["op_kinds"] = op_kinds(graph)
        except Exception as e:
            record |= {"status": "crashed", **failure_record(e)}
    for outcome in check(recipe, optimizers):
        entry = {"optimizer": outcome.optimizer, "status": outcome.status, "message": outcome.message[:2000]}
        record["outcomes"].append(entry | ({} if outcome.status == "derived" else
                                           {"family": refusal_family(outcome.message)}))
        if outcome.status != "derived" or record["status"] != "measured":
            continue
        for axis in (a for a in axes(recipe) if a in axes_):
            try:
                found = screen(recipe, OPTIMIZERS[outcome.optimizer], axis)
                result = {"counts": dict(Counter(f.verdict for f in found)),
                          "slack": sum(f.slack for f in found),
                          "findings": [asdict(f) for f in found if f.verdict not in ("agree", "unobservable")]}
            except Exception as e:
                result = failure_record(e)
            record["runs"].append({"optimizer": outcome.optimizer, "axis": axis, **result})
    record["seconds"] = round(time.time() - start, 1)
    return record


def _screen_task(args):
    return screen_seed(*args)


def confirm_task(args) -> dict:
    """The confirmations of one (seed, optimizer, axis)'s screened flags, one record per flag."""
    record, optimizer, axis, flags, plant = args
    with planted(plant):
        return _confirm(record, optimizer, axis, flags)


def _confirm(record: dict, optimizer: str, axis: str, flags: int) -> dict:
    recipe = Recipe.from_json(record["recipe"])
    screened = [f for r in record["runs"] if (r["optimizer"], r["axis"]) == (optimizer, axis) and "findings" in r
                for f in r["findings"] if f["verdict"] in FLAGS]
    try:
        measured = {(f.quantity, f.name, f.step): f for f in confirm(recipe, OPTIMIZERS[optimizer], axis, flags)}
    except Exception as e:
        return {"seed": record["seed"], "optimizer": optimizer, "axis": axis, "flags": flags, "confirmations": [],
                **failure_record(e)}
    out = [{"screened": f, "confirmation": asdict(c := measured[f["quantity"], f["name"], f["step"]]),
            "confirmed": confirms(Finding(**f), c)} for f in screened]
    return {"seed": record["seed"], "optimizer": optimizer, "axis": axis, "flags": flags, "confirmations": out}


def reproducer_task(args) -> dict:
    """The minimal recipe of one confirmed group, re-confirmed on fresh seeds."""
    group, recipe_json, flags, budget, plant = args
    with planted(plant):
        return _reproduce(group, recipe_json, flags, budget)


def _reproduce(group: tuple, recipe_json: dict, flags: int, budget: int) -> dict:
    quantity, kind, step, optimizer, axis = group
    recipe = Recipe.from_json(recipe_json)
    shrunk = budgeted_shrink(recipe, still_under(*group), budget)
    out = {"group": list(group), "shrink": {k: v for k, v in shrunk.items() if k not in ("recipe", "describe")}}
    if "recipe" not in shrunk:
        return out
    minimal = Recipe.from_json(shrunk["recipe"])
    kinds = op_kinds(build(minimal))
    again = [f for f in confirm(minimal, OPTIMIZERS[optimizer], axis, flags, MINIMAL_OFFSET)
             if (f.quantity, kinds.get(f.name), f.step) == (quantity, kind, step)]
    best = max(again, key=lambda f: (f.verdict == "under", f.deviation or 0.0), default=None)
    return out | {"recipe": shrunk["recipe"], "describe": shrunk["describe"],
                  "reconfirmed": best is not None and best.verdict == "under",
                  "finding": None if best is None else asdict(best),
                  "executed": None if best is None or best.measured is None else
                  [best.measured, best.half_width]}


def hunt(seeds, generators: Sequence[str] = ("arch", "ops"), optimizers=tuple(OPTIMIZERS[n] for n in ("adam", "sgd")),
         axes_: Sequence[str] = ("width",), out: Path = None, *, workers: int = 1, budget: int = SHRINK_BUDGET,
         plant: str | None = None) -> None:
    """Screen the seeds not yet in ``out``, confirm every screened flag, minimise one recipe per confirmed group (each
    stage resumable, one JSON line per task); with ``plant`` (a `controls.CONTROLS` name) every stage runs under it."""
    out.mkdir(parents=True, exist_ok=True)
    config = hunt_config(generators, optimizers, axes_, plant)
    existing = read_lines(out / SEEDS_FILE)
    if mixed := [r["seed"] for r in existing if r["config"] != config]:
        raise ValueError(f"{out / SEEDS_FILE} holds seeds {mixed[:5]} run with another config than {config}: "
                         "use a new --out")
    have = {r["seed"] for r in existing}
    with (out / SEEDS_FILE).open("a") as f:
        todo = [(s, generators, optimizers, axes_, plant) for s in seeds if s not in have]
        for record in run._map(_screen_task, todo, workers):
            f.write(json.dumps(record) + "\n")
            f.flush()
    records = read_lines(out / SEEDS_FILE)
    flagged = [(r, entry["optimizer"], entry["axis"]) for r in records for entry in r["runs"]
               if any(x["verdict"] in FLAGS for x in entry.get("findings", ()))]
    flags = sum(x["verdict"] in FLAGS for r in records for entry in r["runs"] for x in entry.get("findings", ()))
    done = {(c["seed"], c["optimizer"], c["axis"]) for c in read_lines(out / CONFIRMS_FILE)}
    with (out / CONFIRMS_FILE).open("a") as f:
        todo = [(r, o, a, flags, plant) for r, o, a in flagged if (r["seed"], o, a) not in done]
        for result in run._map(confirm_task, todo, workers):
            f.write(json.dumps(result) + "\n")
            f.flush()
    by_seed = {r["seed"]: r for r in records}
    best: dict[tuple, tuple] = {}
    for c in read_lines(out / CONFIRMS_FILE):
        record = by_seed[c["seed"]]
        for x in c["confirmations"]:
            if x["confirmed"]:
                f = x["screened"]
                group = (f["quantity"], record["op_kinds"].get(f["name"]), f["step"], c["optimizer"], c["axis"])
                rank = (len(Recipe.from_json(record["recipe"]).steps), record["seed"])
                if group not in best or rank < best[group][0]:
                    best[group] = rank, record["recipe"]
    reproduced = {tuple(r["group"]) for r in read_lines(out / REPRODUCERS_FILE)}
    with (out / REPRODUCERS_FILE).open("a") as f:
        tasks = [(g, rec, flags, budget, plant) for g, (_, rec) in sorted(best.items(), key=str)
                 if g not in reproduced]
        for result in run._map(reproducer_task, tasks, workers):
            f.write(json.dumps(result) + "\n")
            f.flush()


# ----- the summary ------------------------------------------------------------------------------------------------

def summary(records: list[dict], confirmations: list[dict], reproducers: list[dict]) -> dict:
    counts, slack = Counter(), 0
    refusals, run_errors, over = Counter(), Counter(), Counter()
    for r in records:
        if r["status"] != "measured":
            refusals[(r["generator"], r["status"], r.get("family", "build"))] += 1
        for o in r["outcomes"]:
            if o["status"] != "derived":
                refusals[(r["generator"], o["status"], o["family"])] += 1
        for entry in r["runs"]:
            if "findings" not in entry:
                run_errors[(r["generator"], entry["status"], entry["family"])] += 1
                continue
            counts.update(entry["counts"])
            slack += entry["slack"]
            over.update((f["quantity"], r["op_kinds"].get(f["name"])) for f in entry["findings"]
                        if f["verdict"] == "over")
    confirmed = [x for c in confirmations for x in c["confirmations"] if x["confirmed"]]
    return {"seeds": len(records), "verdicts": {v: counts[v] for v in VERDICTS}, "slack": slack,
            "screened": sum(len(c["confirmations"]) for c in confirmations), "confirmed": len(confirmed),
            "confirmation_failures": [(c["seed"], c["status"], c["family"]) for c in confirmations if "status" in c],
            "reproducers": reproducers, "over": dict(over),
            "refusals": dict(refusals), "run_errors": dict(run_errors)}


def format_summary(s: dict) -> str:
    lines = [f"{s['seeds']} seeds; verdicts: " + ", ".join(f"{v} {n}" for v, n in s["verdicts"].items())
             + f"; slack {s['slack']}", f"under-statements: screened {s['screened']}, confirmed {s['confirmed']}"]
    lines += [f"  confirmation failed: seed {x[0]} {x[1]}: {x[2]}" for x in s["confirmation_failures"]]
    for r in s["reproducers"]:
        quantity, kind, step, optimizer, axis = r["group"]
        head = f"reproducer {quantity} @ {kind} step {step} ({optimizer}, {axis}): "
        if "recipe" not in r:
            lines.append(head + f"{r['shrink']['status']}")
            continue
        f = r["finding"]
        lines += [head + f"{'reconfirmed' if r['reconfirmed'] else 'NOT reconfirmed'}, {r['shrink']['status']}, "
                  f"{r['shrink']['steps_before']} -> {r['shrink']['steps_after']} steps",
                  "" if f is None else f"  tensor {f['name']}: derived {f['engine']:+.2f}, executed "
                  f"{r['executed'][0]:+.2f} +- {r['executed'][1]:.2f}", r["describe"]]
    lines += [f"over-statement {q} @ {k}: {n}" for (q, k), n in s["over"].items()]
    lines += [f"refused/crashed {g} {st}: {n} x {fam}" for (g, st, fam), n in s["refusals"].items()]
    lines += [f"measurement {g} {st}: {n} x {fam}" for (g, st, fam), n in s["run_errors"].items()]
    return "\n".join(line for line in lines if line)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    h = sub.add_parser("hunt")
    h.add_argument("--seeds", type=run._seeds, required=True, help="lo:hi")
    h.add_argument("--generator", default="arch,ops", help="comma-separated, alternated by seed")
    h.add_argument("--optimizers", default="adam,sgd")
    h.add_argument("--axes", default="width")
    h.add_argument("--workers", type=int, default=1)
    h.add_argument("--shrink-budget", type=int, default=SHRINK_BUDGET)
    h.add_argument("--plant", default=None, help="a controls.CONTROLS name: run every stage under its plant")
    h.add_argument("--out", type=Path, required=True)
    sub.add_parser("summarize").add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "hunt":
        hunt(args.seeds, tuple(args.generator.split(",")), tuple(OPTIMIZERS[n] for n in args.optimizers.split(",")),
             tuple(args.axes.split(",")), args.out, workers=args.workers, budget=args.shrink_budget,
             plant=args.plant)
    else:
        print(format_summary(summary(read_lines(args.out / SEEDS_FILE), read_lines(args.out / CONFIRMS_FILE),
                                     read_lines(args.out / REPRODUCERS_FILE))))


if __name__ == "__main__":
    main()
