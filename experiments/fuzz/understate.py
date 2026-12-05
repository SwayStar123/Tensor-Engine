"""The one-sided under-statement fuzzer: executed growth above the derivation, screened over random graphs, confirmed on
fresh seeds at a wider window, minimised.

An under-statement is a seed-mean slope above the engine's exponent beyond a band (X > 0, `growth`), decidable where
the derivation is a point or an upper bound; shrinkage below a point or lower bound is an over-statement (`shrinkage`).
A non-finite measurement is ``diverged``, screened and confirmed like ``under``. `OneSided` runs `gate.Gate`'s
sequential procedure on each side; `CONFIRMATION`'s bands are `gate.calibrate` on the calibration half of the
conformance cases at the `CONFIRM_SPAN` window (`reselect`), their false-positive rates measured on the held-out half
(`held_out_rates`, `pipeline_rates`), not on random graphs, which have no ground-truth null.

The screen (ratios to `gate.SPAN`) is an uncalibrated prefilter. A candidate is re-measured on fresh seeds at the wide
window, float32 rounding of exact zeros removed (`gate.rounded`), and confirmed if `CONFIRMATION` fires ``under`` at
alpha / candidates. That bounds confirmations of pure seed noise at alpha per hunt, not finite-size bias beyond the
band: a graph is falsely confirmed at about the per-run rate `pipeline_rates` measures, so a hunt expects that rate
times its measured graphs.

    python -m experiments.fuzz.understate hunt --seeds 0:200 --generator ops,arch --out results/fuzz/understate
    python -m experiments.fuzz.understate summarize --out results/fuzz/understate
"""
from __future__ import annotations

import argparse
import functools
import math
import random
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from tensor_engine import validate
from tensor_engine.bounds import LOWER, UPPER
from tensor_engine.checks import Fired
from tensor_engine.primitives import conformance_cases
from tensor_engine.torch_model import Shape

from . import controls, gate, ops, run
from .gate import SlopeStat, Verdict, _looks, half_width
from .graphs import OPTIMIZERS, Recipe, build, measure_kwargs, random_recipe, refusal_family
from .graphs import axes as recipe_axes
from .run import (SEEDS_FILE, append_lines, budgeted_shrink, check_config, decode_stat, encode_stat, failure_record,
                  op_kinds, read_lines)

CONFIRM_SPAN = 32           # the confirmation's ratios reach this multiple of the first (64: 16x the calibration cost)
CONFIRM_OFFSET = 1000       # its seeds start here, disjoint from the screen's (0..LOOKS[-1]) and the minimal one's
MINIMAL_OFFSET = 2000
# A recipe whose largest tensor at a window's top ratio has more elements than this is refused before it is run. Peak
# memory of one confirmation (ops seeds 20-49 at 32x, one thread): 0.74 GB with nothing, about +0.3 GB per 4M-element
# tensor, 2.7 GB for the one 67M-element tensor seen; 16M keeps four workers near 2 GB each on a 15 GB box.
ELEMENT_BUDGET = 2 ** 24
TASK_SECONDS = 1800         # the deadline of one isolated task (a screen of a seed, a confirmation, a reproducer)
FLAGS = ("under", "diverged")
VERDICTS = ("agree", "under", "over", "diverged", "unresolved", "unobservable")
CONFIRMS_FILE, REPRODUCERS_FILE = "confirms.jsonl", "reproducers.jsonl"
GENERATORS: dict[str, Callable[[random.Random], Recipe]] = {"arch": random_recipe, "ops": ops.random_ops_recipe}


# ----- the one-sided judge ----------------------------------------------------------------------------------------

def growth(s: SlopeStat, deviation: float) -> tuple[float, ...]:
    """A mean deviation's size as an under-statement: X beyond the crossovers' range (`SlopeStat.shift`; NaN:
    unresolved), where the derivation can be exceeded (a point or an upper bound), else none."""
    return (gate.beyond(deviation - s.shift[1]),) if s.side in (None, UPPER) else ()


def shrinkage(s: SlopeStat, deviation: float) -> tuple[float, ...]:
    """A mean deviation's size as an over-statement: -X beyond the crossovers' range, where the derivation can be
    undercut (a point or a lower bound), else none."""
    return (gate.beyond(s.shift[0] - deviation),) if s.side in (None, LOWER) else ()


@dataclass(frozen=True)
class Finding(Verdict):
    slack: bool = False     # an agreeing bound whose open side is beyond its band (`Verdict.side`)
    up: bool | None = None  # the under side's own state: fired, agreed (False) or open (None)
    up_deviation: float | None = None       # its deciding (or last) look's growth and half-width
    up_half_width: float | None = None

    @property
    def candidate(self) -> Fired:
        """Whether the quantity may be under-stated: it diverged, or its under side fired or is open with growth + h
        above the band at its own deciding look."""
        return self.verdict == "diverged" or (self.up is not False and self.up_deviation is not None
                                              and self.up_deviation + self.up_half_width > self.tolerance)

    @property
    def key(self) -> tuple[str, str, int]:
        return self.quantity, self.name, self.step


@dataclass(frozen=True)
class OneSided(gate.Gate):
    """Under (growth beyond ``tolerance``) and over (shrinkage beyond ``over_tolerance``) each decided on their own
    sequential rule; under wins if both fire. Agree: both sides closed; unresolved: one still open at the last look."""
    over_tolerance: float = field(kw_only=True)

    @staticmethod
    def _first(series: list[tuple[tuple[float, ...], float]], band: float) -> tuple[bool | None, int]:
        """(fired, index) of the first look of ``series`` (sizes, h) that fires or agrees (`gate.decide`); (None, the
        last) if neither."""
        for i, (sizes, h) in enumerate(series):
            if (found := gate.decide(sizes, h, band)) is not None:
                return found, i
        return None, len(series) - 1

    def _one(self, s: SlopeStat, level: float) -> Finding:
        calibrated = self.calibrated(s)
        if s.reason is not None:
            verdict = {"mismatch": "over", "diverged": "diverged"}.get(s.failed, "unobservable")
            return Finding(s.quantity, s.name, s.step, verdict, None, None, None, None, self.tolerance, s.reason,
                           calibrated)
        looks = _looks(s, self.looks)
        means = [float(np.mean(x)) for _, x, _ in looks]
        hs = [half_width(x, level, share) for _, x, share in looks]
        up, up_at = self._first([(growth(s, m), h) for m, h in zip(means, hs)], self.tolerance)
        down, down_at = self._first([(shrinkage(s, m), h) for m, h in zip(means, hs)], self.over_tolerance)
        verdict, at = (("under", up_at) if up else ("over", down_at) if down else
                       ("agree", max(up_at, down_at)) if up is False and down is False else
                       ("unresolved", len(looks) - 1))
        slack = verdict == "agree" and (-means[at] - hs[at] > self.over_tolerance if s.side == UPPER else
                                        means[at] - hs[at] > self.tolerance if s.side == LOWER else False)
        return Finding(s.quantity, s.name, s.step, verdict, s.engine, s.measured, means[at], hs[at], self.tolerance,
                       calibrated=calibrated, seeds=looks[at][0], side=s.side, slack=slack, up=up,
                       up_deviation=(growth(s, means[up_at]) or (None,))[0], up_half_width=hs[up_at])


def judge_entry(entry: dict, scale: int, judge: OneSided | None = None) -> Finding | None:
    """A stored confirmation's stat (None if it was not measured) judged on its own at level alpha / ``scale``
    (Bonferroni over looks): the candidates' count, times the tensors a reproducer confirms."""
    judge = judge or CONFIRMATION
    if entry["stat"] is None:
        return None
    return replace(judge, alpha=judge.alpha / max(scale, 1)).judge([decode_stat(entry["stat"])])[0]


def confirmation_kind(screened: Finding, found: Finding | None) -> str | None:
    """How a confirmation's finding confirms a screened candidate: ``under``, or ``diverged`` again for a divergence;
    None if it does not."""
    if found is None:
        return None
    if found.verdict == "under":
        return "under"
    return "diverged" if found.verdict == screened.verdict == "diverged" else None


def confirms(screened: Finding, found: Finding | None) -> Fired:
    return confirmation_kind(screened, found) is not None


# ----- calibration ------------------------------------------------------------------------------------------------

def window_runs(kinds: Sequence[str], span: float, seed_offset: int = 0) -> list[gate.Run]:
    """The conformance runs of ``kinds`` with ratios `gate.extended` to ``span`` and the fuzz's gradient scale."""
    return [replace(r, kwargs={**r.kwargs, "ratios": gate.extended(r.kwargs["ratios"], span),
                               "gradient_scale": run.GRADIENT_SCALE}) for r in gate.case_runs(kinds, seed_offset)]


def _window_task(args) -> tuple[int, str, list[SlopeStat]]:
    index, (kind, axis, optimizer), span, seed_offset, judge = args
    case_run = next(r for r in window_runs([kind], span, seed_offset) if (r.axis, r.optimizer) == (axis, optimizer))
    return index, case_run.name, case_run.trusted_slopes(judge)


def window_stats(kinds: Sequence[str], span: float, seed_offset: int = 0, judge: gate.Gate | None = None,
                 workers: int = 2) -> dict[str, list[SlopeStat]]:
    """{run name: its stats (documented deviations removed)} of the null runs (`gate.null`) of ``kinds`` at the window;
    sequential with a ``judge``."""
    null = {r.name for r in gate.null(gate.case_runs(kinds))}
    # Dispatch only run identities so case preparation also uses the workers' Torch settings.
    runs = (identity for _, identities in gate.case_run_groups(conformance_cases(), kinds) for identity in identities
            if "/".join(identity) in null)
    tasks = [(index, identity, span, seed_offset, judge) for index, identity in enumerate(runs)]
    return {name: stats for _, name, stats in sorted(run._map(_window_task, tasks, workers))}


def _provenance(span: float, left_out: dict[str, str]) -> str:
    return (f"calibrate(closed=growth, shrinkage) on the null runs of split()[0] at seeds 0..{gate.LOOKS[-1] - 1}, "
            f"ratios to {span}x, gradient scale {run.GRADIENT_SCALE}"
            + "".join(f"; left out {name}: {why}" for name, why in left_out.items()))


def unmeasurable(stats: dict[str, list[SlopeStat]]) -> dict[str, str]:
    """{run: its first failed measurement} of the runs a window cannot measure: left out of a calibration, and named
    in its provenance. The pool case's compression window is one: its block reaches 64 positions, over its 32, so
    nothing is pooled at ratio 32 and every update's change is exactly zero."""
    first = {name: next(s for s in found if s.failed) for name, found in sorted(stats.items())
             if any(s.failed for s in found)}
    return {name: f"{s.quantity} {s.name}: {s.reason.split(' [')[0]}" for name, s in first.items()}


def reselect(span: float, workers: int = 2) -> OneSided:
    """The two bands `gate.calibrate` selects on the one-sided excesses over the runs of the calibration half of the
    conformance cases, measured at every look on the window to ``span`` (`unmeasurable` ones left out)."""
    measured = window_stats(gate.split()[0], span, workers=workers)
    left_out = unmeasurable(measured)
    stats = {n: s for n, s in measured.items() if n not in left_out}
    under, over = (gate.calibrate(stats, looks=gate.LOOKS, closed=closed) for closed in (growth, shrinkage))
    return OneSided(under.tolerance, under.alpha, _provenance(span, left_out), under.axes, under.looks,
                    under.optimizers, over_tolerance=over.tolerance)


def held_out_rates(judge: OneSided, span: float, seed_offset: int = gate.HELD_OUT, workers: int = 2) -> dict:
    """{"under": rates, "over": rates} (`gate.rates`) of the held-out conformance runs firing each verdict, run
    sequentially at fresh seeds on the window to ``span`` at the conformance cases' own settings (not the fuzzed
    graphs'), "left_out": the `unmeasurable` ones, and "stats": the others' measurements."""
    measured = window_stats(gate.split()[1], span, seed_offset, judge, workers)
    left_out = unmeasurable(measured)
    stats = {n: s for n, s in measured.items() if n not in left_out}
    verdicts = {n: judge.judge(s) for n, s in stats.items()}
    return {side: gate.rates({n: any(v.verdict == side for v in vs) for n, vs in verdicts.items()})
            for side in ("under", "over")} | {"left_out": left_out, "stats": stats}


# `reselect(CONFIRM_SPAN)`, checked by tests/test_fuzz_understate_calibration.py.
_POOL_ZERO = "damped W_in: unexpected zero RMS"
CONFIRMATION = OneSided(0.09, gate.ALPHA, _provenance(CONFIRM_SPAN, {"pool/compression/adam": _POOL_ZERO,
                                                                    "pool/compression/muon": _POOL_ZERO}),
                        frozenset({"depth", "experts", "groups", "width"}), optimizers=frozenset({"adam", "muon"}),
                        over_tolerance=0.08)


class BudgetError(ValueError):
    """A recipe too large to run at a window's top ratio (a refusal, recorded with its family)."""


def largest_tensor(recipe: Recipe, axis: str, ratio: float) -> int:
    """The element count of the recipe's largest tensor along ``axis`` at ``ratio``: an activation with its batch and
    positions, or a parameter."""
    graph, kwargs = build(recipe), measure_kwargs(recipe)
    shape = Shape(kwargs["base"], validate._ratios(axis, ratio), kwargs["base_depth"])
    lead = kwargs["batch"] * validate._positions(kwargs["seq"], kwargs["positions"], shape.ratios)

    def size(dims) -> int:
        return math.prod(shape.size(graph, d.name) for d in dims)

    return max([lead * size(t.dims) for t in graph.tensors.values()]
               + [size(op.param.shape) for op in graph.ops if op.param is not None])


def check_budget(recipe: Recipe, axis: str, ratio: float) -> None:
    if (n := largest_tensor(recipe, axis, ratio)) > ELEMENT_BUDGET:
        raise BudgetError(f"largest tensor at ratio {ratio} has {n} elements, over the budget {ELEMENT_BUDGET}")


# ----- screening and confirming -----------------------------------------------------------------------------------

def screen(recipe: Recipe, optimizer, axis: str, judge: OneSided = CONFIRMATION) -> list[Finding]:
    """The recipe's findings at the screen's operating point, seeds added while a quantity is pending; `BudgetError` if
    it is too large at the top ratio."""
    check_budget(recipe, axis, run.RATIOS[-1])
    return judge.judge(run.stats(recipe, optimizer, axis, judge))


def confirm_stats(recipe: Recipe, optimizer, axis: str, seed_offset: int,
                  judge: OneSided = CONFIRMATION) -> list[SlopeStat]:
    """Every quantity re-measured on fresh seeds at every look, on the window to `CONFIRM_SPAN` (`BudgetError` if the
    recipe is too large at its top ratio)."""
    ratios = gate.extended(run.RATIOS, CONFIRM_SPAN)
    check_budget(recipe, axis, ratios[-1])
    stats = gate.slopes(lambda: build(recipe), optimizer, axis, ratios=ratios, looks=judge.looks,
                        seed_offset=seed_offset, gradient_scale=run.GRADIENT_SCALE, **measure_kwargs(recipe))
    return gate.rounded(stats, lambda: build(recipe), optimizer, axis, ratios=ratios, seed_offset=seed_offset,
                        **measure_kwargs(recipe))


def _entries(screened: list[Finding], stats: list[SlopeStat]) -> list[dict]:
    """Per candidate, its stored confirmation: the stat of its quantity (None if the re-measurement has none)."""
    by_key = {s.key: s for s in stats}
    return [{"screened": asdict(f), "stat": encode_stat(by_key[f.key]) if f.key in by_key else None}
            for f in screened]


@functools.cache
def calibrated_floor(axis: str) -> int:
    """The smallest base size of a dim growing along ``axis`` in the calibration runs the band is calibrated on (1 if
    none: depth grows by blocks, not by a dim)."""
    return min((case.kwargs["base"][d.name] for case in gate.case_runs(gate.split()[0]) if case.axis == axis
                for d in case.graph().dims.values() if dict(d.size.powers).get(axis, 0) > 0), default=1)


def above_floor(fails: Callable[[Recipe], bool], recipe: Recipe, axis: str) -> Callable[[Recipe], bool]:
    """``fails`` restricted to recipes whose growing dims keep their base size down to the `calibrated_floor` (or to
    their start in ``recipe``, if smaller): the shrink never leaves the sizes the band was calibrated at."""
    floor, start = calibrated_floor(axis), {d.name: d.base for d in recipe.dims}

    def held(candidate: Recipe) -> Fired:
        return all(d.base >= min(floor, start[d.name]) for d in candidate.dims
                   if d.base is not None and Fraction(dict(d.axes).get(axis, 0)) > 0) and fails(candidate)
    return held


def still_under(quantity: str, kind: str | None, step: int, optimizer: str, axis: str) -> Callable[[Recipe], bool]:
    """Whether a recipe still screens a candidate on (quantity, op kind of the tensor, step)."""
    def fails(recipe: Recipe) -> Fired:
        if axis not in recipe_axes(recipe):
            return False
        kinds = op_kinds(build(recipe))
        return any(f.candidate and (f.quantity, kinds.get(f.name), f.step) == (quantity, kind, step)
                   for f in screen(recipe, OPTIMIZERS[optimizer], axis))
    return fails


# ----- the hunt ---------------------------------------------------------------------------------------------------

def planted(plant: str | None) -> AbstractContextManager:
    """The context of the control named ``plant`` (`controls.CONTROLS`) re-introducing its fixed bug on the engine; none
    for None and for a control whose bug is live on master. A name, so it crosses to spawned workers."""
    if plant is None:
        return nullcontext()
    control = next(c for c in controls.CONTROLS if c.name == plant)
    return nullcontext() if control.plant is None else control.plant()


def hunt_config(generators, optimizers, axes, plant=None) -> dict:
    return {"plant": plant, "generators": list(generators), "optimizers": [o.name for o in optimizers],
            "axes": list(axes), "ratios": list(run.RATIOS), "looks": list(CONFIRMATION.looks),
            "band": [CONFIRMATION.tolerance, CONFIRMATION.over_tolerance]}


def blank_record(seed: int, generators: Sequence[str], optimizers, axes: Sequence[str], plant: str | None) -> dict:
    return {"seed": seed, "generator": generators[seed % len(generators)],
            "config": hunt_config(generators, optimizers, axes, plant), "status": "measured", "kinds": [],
            "op_kinds": {}, "axes": [], "outcomes": [], "runs": []}


def screen_seed(seed: int, generators: Sequence[str], optimizers, axes: Sequence[str],
                plant: str | None = None) -> dict:
    """One recipe from generator ``generators[seed % len]``: its outcome under each optimizer and, per derived
    optimizer and axis, its verdict counts and non-agreeing findings. ``status``: "measured", "unbuilt", "crashed"
    (the generator, or reading the built graph, raised: ``message`` and ``family``), or, from `isolated`, "timed_out"
    and "worker_lost" (``reason``)."""
    start = time.time()
    record = blank_record(seed, generators, optimizers, axes, plant)
    with planted(plant):
        try:
            _screen(record, optimizers, axes)
        except Exception as e:      # recorded, never dropped
            record |= {"status": "crashed", **failure_record(e)}
    record["seconds"] = round(time.time() - start, 1)
    return record


def _screen(record: dict, optimizers, axes: Sequence[str]) -> None:
    recipe = GENERATORS[record["generator"]](random.Random(record["seed"]))
    record["recipe"] = recipe.to_json()
    run.prepare(record, recipe, axes)

    def measure(optimizer, axis) -> dict:
        found = screen(recipe, optimizer, axis)
        return {"counts": dict(Counter(f.verdict for f in found)), "slack": sum(f.slack for f in found),
                "findings": [asdict(f) for f in found if f.verdict not in ("agree", "unobservable")]}

    run.measure_recipe(record, recipe, optimizers, measure)


def _screen_task(args) -> dict:
    return screen_seed(*args)


def candidates(run_entry: dict) -> list[Finding]:
    return [f for f in map(lambda raw: Finding(**raw), run_entry.get("findings", ())) if f.candidate]


def candidate_count(records: list[dict]) -> int:
    """The screened candidates of a hunt: the multiplicity the confirmations are judged at."""
    return sum(len(candidates(entry)) for r in records for entry in r["runs"])


def confirm_task(args) -> dict:
    """The stored confirmations of one (seed, optimizer, axis)'s screened candidates."""
    record, optimizer, axis, plant = args
    head = {"seed": record["seed"], "optimizer": optimizer, "axis": axis}
    try:
        with planted(plant):
            screened = next(candidates(e) for e in record["runs"] if (e["optimizer"], e["axis"]) == (optimizer, axis))
            stats = confirm_stats(Recipe.from_json(record["recipe"]), OPTIMIZERS[optimizer], axis, CONFIRM_OFFSET)
        return head | {"confirmations": _entries(screened, stats)}
    except Exception as e:      # recorded, never dropped
        return head | failure_record(e)


def confirmed(records: list[dict], confirmations: list[dict]) -> set[tuple]:
    """{(seed, quantity, tensor or parameter name, step, optimizer, axis)} of the candidates the stored confirmations
    confirm, judged at the current candidate count."""
    scale = candidate_count(records)
    return {(c["seed"], f.quantity, f.name, f.step, c["optimizer"], c["axis"])
            for c in confirmations for e in c.get("confirmations", ())
            if confirms(f := Finding(**e["screened"]), judge_entry(e, scale))}


def confirmed_groups(records: list[dict], confirmations: list[dict]) -> dict[tuple, dict]:
    """{(quantity, op kind, step, optimizer, axis): the smallest recipe (fewest steps, then lowest seed) of a seed
    with a `confirmed` candidate of it}: a reproducer's shrink renames tensors, so it keeps the op kind."""
    by_seed, best = {r["seed"]: r for r in records}, {}
    for seed, quantity, name, step, optimizer, axis in confirmed(records, confirmations):
        group = (quantity, by_seed[seed]["op_kinds"].get(name), step, optimizer, axis)
        rank = (len(Recipe.from_json(by_seed[seed]["recipe"]).steps), seed)
        if group not in best or rank < best[group][0]:
            best[group] = rank, by_seed[seed]["recipe"]
    return {group: recipe for group, (_, recipe) in best.items()}


def reproducer_task(args) -> dict:
    """The minimal recipe of one confirmed group with its re-confirmation (stored stats of the candidate tensors, on
    fresh seeds)."""
    group, recipe_json, budget, plant = args
    record = {"group": list(group)}
    try:
        with planted(plant):
            quantity, kind, step, optimizer, axis = group
            start = Recipe.from_json(recipe_json)
            shrunk = budgeted_shrink(start, above_floor(still_under(*group), start, axis), budget)
            record["shrink"] = {k: v for k, v in shrunk.items() if k not in ("recipe", "describe")}
            if "recipe" not in shrunk:
                return record
            minimal = Recipe.from_json(shrunk["recipe"])
            kinds = op_kinds(build(minimal))
            screened = [f for f in screen(minimal, OPTIMIZERS[optimizer], axis)
                        if f.candidate and (f.quantity, kinds.get(f.name), f.step) == (quantity, kind, step)]
            stats = confirm_stats(minimal, OPTIMIZERS[optimizer], axis, MINIMAL_OFFSET)
        return record | {"recipe": shrunk["recipe"], "describe": shrunk["describe"],
                         "confirmations": _entries(screened, stats)}
    except Exception as e:      # recorded, never dropped
        return record | failure_record(e)


def reproduced(reproducer: dict, scale: int) -> list[tuple[Finding, Finding, str]]:
    """(screened, confirmation, how) of a reproducer's candidate tensors that the fresh seeds confirm, each judged at
    level alpha / (``scale`` x the reproducer's tensors)."""
    entries = reproducer.get("confirmations", ())
    judged = [(Finding(**e["screened"]), judge_entry(e, scale * len(entries))) for e in entries]
    return [(f, c, kind) for f, c in judged if (kind := confirmation_kind(f, c))]


def isolated(fn, tasks: list, head: Callable, workers: int, seconds: float = TASK_SECONDS) -> Iterator[dict]:
    """``fn``'s record of each task, run in its own disposable process (`run.timed_record`), ``workers`` at a time as
    they complete. A deadline, a lost worker (an OOM kill) or a crash is that task's record, over ``head(task)``'s
    identity: never the hunt's end."""
    def one(task) -> dict:
        return {**head(task), **run.timed_record(fn, (task,), seconds)}

    with ThreadPoolExecutor(workers) as pool:
        yield from (future.result() for future in as_completed([pool.submit(one, task) for task in tasks]))


def hunt(seeds, out: Path, *, generators: Sequence[str] = ("arch", "ops"),
         optimizers=(OPTIMIZERS["adam"],), axes: Sequence[str] = ("width",), workers: int = 1,
         budget: int = run.SHRINK_BUDGET, plant: str | None = None, isolate: bool = False,
         seconds: float = TASK_SECONDS) -> None:
    """Screen the seeds not yet in ``out``, confirm every screened candidate, minimise one recipe per confirmed group
    (each stage resumable, one JSON line per task); with ``plant`` (a `controls.CONTROLS` name) every stage runs under
    it. With ``isolate`` (the CLI's default) each task runs in a disposable process with a deadline of ``seconds``
    (`isolated`); a lost or timed-out task is recorded, not retried."""
    def run_tasks(fn, tasks, head) -> Iterator[dict]:
        return isolated(fn, tasks, head, workers, seconds) if isolate else run._map(fn, tasks, workers)

    out.mkdir(parents=True, exist_ok=True)
    seeds_path = out / SEEDS_FILE
    have = check_config(read_lines(seeds_path), hunt_config(generators, optimizers, axes, plant), seeds_path)
    todo = [(s, generators, optimizers, axes, plant) for s in seeds if s not in have]
    append_lines(seeds_path, run_tasks(_screen_task, todo, lambda t: blank_record(t[0], t[1], t[2], t[3], t[4])))
    records = read_lines(seeds_path)
    done = {(c["seed"], c["optimizer"], c["axis"]) for c in read_lines(out / CONFIRMS_FILE)}
    todo = [(r, e["optimizer"], e["axis"], plant) for r in records for e in r["runs"]
            if candidates(e) and (r["seed"], e["optimizer"], e["axis"]) not in done]
    append_lines(out / CONFIRMS_FILE, run_tasks(confirm_task, todo, lambda t: {
        "seed": t[0]["seed"], "optimizer": t[1], "axis": t[2], "confirmations": []}))
    groups = confirmed_groups(records, read_lines(out / CONFIRMS_FILE))
    have = {tuple(r["group"]) for r in read_lines(out / REPRODUCERS_FILE)}
    todo = [(g, recipe, budget, plant) for g, recipe in sorted(groups.items(), key=str) if g not in have]
    append_lines(out / REPRODUCERS_FILE, run_tasks(reproducer_task, todo, lambda t: {"group": list(t[0])}))


# ----- the pipeline rate at the operating point ------------------------------------------------------------------

def _pipeline_task(args) -> dict[str, list[dict]]:
    """Per held-out run of a kind: the stored confirmations of its screened candidates, as the hunt makes them."""
    kind, seed_offset, judge = args
    wide = {r.name: r for r in window_runs([kind], CONFIRM_SPAN, CONFIRM_OFFSET)}
    out = {}
    for r in gate.null(window_runs([kind], gate.SPAN, seed_offset)):
        screened = [f for f in judge.judge(r.trusted_slopes(judge)) if f.candidate]
        if not screened:
            out[r.name] = []
            continue
        w = wide[r.name]
        kwargs = {k: v for k, v in w.kwargs.items() if k != "gradient_scale"}
        stats = gate.rounded(w.trusted_slopes(), w.graph, OPTIMIZERS[w.optimizer], w.axis, **kwargs)
        out[r.name] = _entries(screened, stats)
    return out


def pipeline_rates(judge: OneSided = CONFIRMATION, seed_offset: int = gate.HELD_OUT, workers: int = 2) -> dict:
    """The hunt pipeline (screen, candidates, wide re-measurement on fresh seeds, `judge_entry` at the candidate count
    the held-out runs produce) on every held-out conformance run, documented deviations removed: {"runs": `gate.rates`
    of the runs with a confirmed candidate, "candidates": their count, "confirmed": {how: count}}. Every confirmation
    here is a false positive: the hunt-level rate at the operating point, on conformance cases rather than random
    graphs."""
    done: dict[str, list[dict]] = {}
    for part in run._map(_pipeline_task, [(k, seed_offset, judge) for k in gate.split()[1]], workers):
        done |= part
    scale = sum(map(len, done.values()))
    how = {n: [confirmation_kind(Finding(**e["screened"]), judge_entry(e, scale, judge)) for e in entries]
           for n, entries in done.items()}
    return {"runs": gate.rates({n: any(kinds) for n, kinds in how.items()})["runs"], "candidates": scale,
            "confirmed": dict(Counter(k for kinds in how.values() for k in kinds if k))}


# ----- the summary ------------------------------------------------------------------------------------------------

def summary(records: list[dict], confirmations: list[dict], reproducers: list[dict]) -> dict:
    """Verdict counts, the candidates and their confirmations (judged at the current candidate count), reproducers
    (``current``: their group is still confirmed at it), over-statements and refusals or crashes by generator."""
    counts, slack = Counter(), 0
    refusals, run_errors, over = Counter(), Counter(), Counter()
    for r in records:
        if r["status"] in ("crashed", "timed_out", "worker_lost"):
            refusals[(r["generator"], r["status"], r.get("family") or refusal_family(r["reason"]))] += 1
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
    scale, current = candidate_count(records), set(confirmed_groups(records, confirmations))
    stored = [(Finding(**e["screened"]), e) for c in confirmations for e in c.get("confirmations", ())]
    kinds = [(f, confirmation_kind(f, judge_entry(e, scale))) for f, e in stored]
    how = Counter(kind for _, kind in kinds)
    return {"seeds": len(records), "verdicts": {v: counts[v] for v in VERDICTS}, "slack": slack,
            "candidates": scale, "confirmed": {k: how[k] for k in ("under", "diverged")},
            "uncalibrated": sum(kind is not None and not f.calibrated for f, kind in kinds),
            "confirmation_failures": [(c["seed"], c["status"], c.get("family") or refusal_family(c["reason"]))
                                      for c in confirmations if "status" in c],
            "reproducers": [{**r, "reproduced": reproduced(r, scale), "current": tuple(r["group"]) in current}
                            for r in reproducers],
            "over": dict(over), "refusals": dict(refusals), "run_errors": dict(run_errors)}


def format_summary(s: dict) -> str:
    lines = [f"{s['seeds']} seeds; verdicts: " + ", ".join(f"{v} {n}" for v, n in s["verdicts"].items())
             + f"; slack {s['slack']}", f"{s['candidates']} candidates screened, confirmed: "
             + ", ".join(f"{n} {k}" for k, n in s["confirmed"].items())
             + f" ({s['uncalibrated']} on an uncalibrated axis or optimizer)"]
    lines += [f"  confirmation failed: seed {x[0]} {x[1]}: {x[2]}" for x in s["confirmation_failures"]]
    for r in s["reproducers"]:
        quantity, kind, step, optimizer, axis = r["group"]
        head = f"reproducer {quantity} @ {kind} step {step} ({optimizer}, {axis}): "
        if "recipe" not in r:
            lines.append(head + r.get("status", r.get("shrink", {}).get("status", "")))
            continue
        unders = [(f, c) for f, c, how in r["reproduced"] if how == "under"]
        shrink = r["shrink"]
        lines.append(head + ("reconfirmed" if r["reproduced"] else "NOT reconfirmed")
                     + ("" if r["current"] else ", no longer confirmed at the current candidate count")
                     + f", {shrink['status']}, {shrink['steps_before']} -> {shrink['steps_after']} steps")
        if unders:
            _, c = max(unders, key=lambda fc: fc[1].deviation)
            lines.append(f"  tensor {c.name}: derived {c.engine:+.2f}, executed {c.measured:+.2f} +- "
                         f"{c.half_width:.2f} (X {c.deviation:+.2f})")
        lines += [f"  diverged tensor {c.name}: {c.reason}" for _, c, how in r["reproduced"] if how == "diverged"]
        lines.append(r["describe"])
    lines += [f"over-statement {q} @ {k}: {n}" for (q, k), n in s["over"].items()]
    lines += [f"refused/crashed {g} {st}: {n} x {fam}" for (g, st, fam), n in s["refusals"].items()]
    lines += [f"measurement {g} {st}: {n} x {fam}" for (g, st, fam), n in s["run_errors"].items()]
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    h = sub.add_parser("hunt")
    h.add_argument("--seeds", type=run._seeds, required=True, help="lo:hi")
    h.add_argument("--generator", default="arch,ops", help="comma-separated, alternated by seed")
    h.add_argument("--optimizers", default="adam", help="others than the calibration's are flagged uncalibrated")
    h.add_argument("--axes", default="width")
    h.add_argument("--workers", type=int, default=1)
    h.add_argument("--shrink-budget", type=int, default=run.SHRINK_BUDGET)
    h.add_argument("--in-process", action="store_true", help="no disposable process per task: a lost worker aborts")
    h.add_argument("--task-seconds", type=float, default=TASK_SECONDS)
    h.add_argument("--plant", default=None, help="a controls.CONTROLS name: run every stage under its plant")
    h.add_argument("--out", type=Path, required=True)
    sub.add_parser("summarize").add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "hunt":
        hunt(args.seeds, args.out, generators=tuple(args.generator.split(",")),
             optimizers=tuple(OPTIMIZERS[n] for n in args.optimizers.split(",")), axes=tuple(args.axes.split(",")),
             workers=args.workers, budget=args.shrink_budget, plant=args.plant, isolate=not args.in_process,
             seconds=args.task_seconds)
    else:
        print(format_summary(summary(read_lines(args.out / SEEDS_FILE), read_lines(args.out / CONFIRMS_FILE),
                                     read_lines(args.out / REPRODUCERS_FILE))))


if __name__ == "__main__":
    main()
