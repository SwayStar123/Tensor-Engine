"""The one-sided under-statement fuzzer: executed growth above the derivation, screened over random graphs, confirmed on
fresh seeds at a wider window, minimised.

An under-statement is a seed-mean slope above the engine's exponent beyond a band (X > 0, `growth`), decidable where the
derivation is a point or an upper bound; a lower bound cannot be under-stated. Shrinkage below a point or lower bound is
an over-statement (a precision loss, `shrinkage`, with its own calibrated band); an upper bound's slack, or a lower
bound's, is flagged on an agreeing verdict. A non-finite measurement is ``diverged``: growth without bound, screened
and confirmed like ``under`` (re-measured, it must diverge again or fire ``under``); an unexpected zero RMS is a
collapse below the derivation, an ``over``.

`OneSided` is `gate.Gate`'s sequential procedure (same looks, Bonferroni over quantities and looks) run on each side on
its own: a side stops at its first look that fires (size - h > band) or agrees (size + h <= band), which is exactly the
rule `gate.excess` inverts, so a band is the least one at which a run does not fire. `CONFIRMATION`'s bands are
`gate.calibrate` on the one-sided excesses of the calibration half of the conformance cases on the window to
`CONFIRM_SPAN` at the fuzz's gradient scale (`reselect`), their held-out false-positive rates measured at the
conformance cases' own settings, not on fuzzed graphs (`held_out_rates`). Runs the window cannot measure are left out
and named in the provenance (`unmeasurable`).

The screen is a sensitive prefilter and claims no error rate: it measures on the narrower window (ratios to
`gate.SPAN`) and judges with the confirmation's band, so finite-size bias there can exceed it. A quantity goes on to
confirmation if it screens ``under`` (or ``diverged``), or is unresolved with growth + h above the band: a candidate.
Calibrated on the narrow window the bands were 0.40 and 0.16, set by two pool/compression runs whose pooling is
degenerate there (their wide window is unmeasurable); without them they would be 0.10 and 0.16, against 0.09 and 0.14
at the wide window: the bias decays little with span (the next runs' excesses fall 5 to 15%), and one run
(depth_stack/depth/muon, excess 0.22 and 0.18 there, 0.23 and 0.19 here) is above the band at both.

Confirmation: a candidate is re-measured on fresh seeds at the wide window and is confirmed only if `CONFIRMATION`
fires ``under`` at level alpha / (candidates). It controls seed noise and the winner's curse of picking candidates
among many tests, at a band that absorbs the finite-size bias conformance cases show at that window. It does not
control a bias that outlasts the window, a bug in the shared executor, or the choice of graphs. Confirmations keep
their per-seed stats and are judged when read, with the current candidate count.

    python -m experiments.fuzz.understate hunt --seeds 0:200 --generator ops,arch --out results/fuzz/understate
    python -m experiments.fuzz.understate summarize --out results/fuzz/understate
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from tensor_engine.bounds import LOWER, UPPER

from . import controls, gate, ops, run
from .gate import SlopeStat, Verdict, _looks, half_width
from .graphs import OPTIMIZERS, Recipe, build, check, measure_kwargs, random_recipe, refusal_family
from .graphs import axes as recipe_axes
from .run import SEEDS_FILE, budgeted_shrink, decode_stat, encode_stat, failure_record, op_kinds, read_lines

CONFIRM_SPAN = 32           # the confirmation's ratios reach this multiple of the first (64: 16x the calibration cost)
CONFIRM_OFFSET = 1000       # its seeds start here, disjoint from the screen's (0..LOOKS[-1]) and the minimal one's
MINIMAL_OFFSET = 2000
FLAGS = ("under", "diverged")
VERDICTS = ("agree", "under", "over", "diverged", "unresolved", "unobservable")
CONFIRMS_FILE, REPRODUCERS_FILE = "confirms.jsonl", "reproducers.jsonl"
GENERATORS: dict[str, Callable[[random.Random], Recipe]] = {"arch": random_recipe, "ops": ops.random_ops_recipe}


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
    slack: bool = False     # an agreeing bound whose open side is beyond its band (`Verdict.side`)

    @property
    def candidate(self) -> bool:
        """Whether the quantity may be under-stated: flagged, or unresolved with growth + h above the band."""
        return self.verdict in FLAGS or (self.verdict == "unresolved" and self.side != LOWER
                                         and self.deviation + self.half_width > self.tolerance)

    @property
    def key(self) -> tuple[str, str, int]:
        return self.quantity, self.name, self.step


@dataclass(frozen=True)
class OneSided(gate.Gate):
    """Under (growth beyond ``tolerance``) and over (shrinkage beyond ``over_tolerance``) each decided on their own
    sequential rule; under wins if both fire. Agree: both sides closed; unresolved: one still open at the last look."""
    over_tolerance: float = field(kw_only=True)

    @staticmethod
    def _first(series: list[tuple[float, float]], band: float) -> tuple[bool | None, int]:
        """(fired, index) of the first look of ``series`` (size, h) that fires (size - h > band) or agrees
        (size + h <= band); (None, the last) if neither."""
        for i, (size, h) in enumerate(series):
            if size - h > band:
                return True, i
            if size + h <= band:
                return False, i
        return None, len(series) - 1

    def _one(self, s: SlopeStat, level: float) -> Finding:
        calibrated = s.axis in self.axes
        if s.reason is not None:
            verdict = {"mismatch": "over", "diverged": "diverged"}.get(s.failed, "unobservable")
            return Finding(s.quantity, s.name, s.step, verdict, None, None, None, None, self.tolerance, s.reason,
                           calibrated)
        looks = _looks(s, self.looks)
        means = [float(np.mean(x)) for _, x in looks]
        hs = [half_width(x, level) for _, x in looks]
        up, up_at = self._first([(growth(s, m), h) for m, h in zip(means, hs)], self.tolerance)
        down, down_at = self._first([(shrinkage(s, m), h) for m, h in zip(means, hs)], self.over_tolerance)
        verdict, at = (("under", up_at) if up else ("over", down_at) if down else
                       ("agree", max(up_at, down_at)) if up is False and down is False else
                       ("unresolved", len(looks) - 1))
        slack = verdict == "agree" and (-means[at] - hs[at] > self.over_tolerance if s.side == UPPER else
                                        means[at] - hs[at] > self.tolerance if s.side == LOWER else False)
        return Finding(s.quantity, s.name, s.step, verdict, s.engine, s.measured, means[at], hs[at],
                       self.over_tolerance if verdict == "over" else self.tolerance, calibrated=calibrated,
                       seeds=looks[at][0], side=s.side, slack=slack)


def judge_entry(entry: dict, scale: int, judge: OneSided | None = None) -> Finding | None:
    """A stored confirmation's stat (None if it was not measured) judged on its own at level alpha / ``scale``
    (Bonferroni over looks): the candidates' count, times the tensors a reproducer confirms."""
    judge = judge or CONFIRMATION
    if entry["stat"] is None:
        return None
    return replace(judge, alpha=judge.alpha / max(scale, 1)).judge([decode_stat(entry["stat"])])[0]


def confirms(screened: Finding, found: Finding | None) -> bool:
    """Whether a confirmation's finding confirms a screened candidate: ``under``, or ``diverged`` again for a
    divergence."""
    return found is not None and (found.verdict == "under" or found.verdict == screened.verdict == "diverged")


# ----- calibration ------------------------------------------------------------------------------------------------

def window_runs(kinds: Sequence[str], span: float, seed_offset: int = 0) -> list[gate.Run]:
    """The conformance runs of ``kinds`` with ratios `gate.extended` to ``span`` and the fuzz's gradient scale."""
    return [replace(r, kwargs={**r.kwargs, "ratios": gate.extended(r.kwargs["ratios"], span),
                               "gradient_scale": run.GRADIENT_SCALE}) for r in gate.case_runs(kinds, seed_offset)]


def _window_task(args) -> dict[str, list[SlopeStat]]:
    kind, span, seed_offset, judge = args
    return {r.name: r.trusted_slopes(judge) for r in window_runs([kind], span, seed_offset)}


def window_stats(kinds: Sequence[str], span: float, seed_offset: int = 0, judge: gate.Gate | None = None,
                 workers: int = 2) -> dict[str, list[SlopeStat]]:
    """{run name: its stats (documented deviations removed)} of ``kinds`` at the window; sequential with a ``judge``."""
    stats: dict[str, list[SlopeStat]] = {}
    for part in run._map(_window_task, [(k, span, seed_offset, judge) for k in kinds], workers):
        stats |= part
    return stats


def _provenance(span: float, left_out: dict[str, str]) -> str:
    return (f"calibrate(closed=growth, shrinkage) on the runs of split()[0] at seeds 0..{gate.LOOKS[-1] - 1}, "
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
                    over_tolerance=over.tolerance)


def held_out_rates(judge: OneSided, span: float, seed_offset: int = gate.LOOKS[-1], workers: int = 2) -> dict:
    """{"under": rates, "over": rates} (`gate.rates`) of the held-out conformance runs firing each verdict, run
    sequentially at fresh seeds on the window to ``span`` at the conformance cases' own settings (not the fuzzed
    graphs'), and "left_out": the `unmeasurable` ones."""
    measured = window_stats(gate.split()[1], span, seed_offset, judge, workers)
    left_out = unmeasurable(measured)
    verdicts = {n: judge.judge(s) for n, s in measured.items() if n not in left_out}
    return {side: gate.rates({n: any(v.verdict == side for v in vs) for n, vs in verdicts.items()})
            for side in ("under", "over")} | {"left_out": left_out}


# `reselect(CONFIRM_SPAN)`, checked by tests/test_fuzz_understate.py.
_POOL_ZERO = "delta W_in: unexpected zero RMS"
CONFIRMATION = OneSided(0.09, gate.ALPHA, _provenance(CONFIRM_SPAN, {"pool/compression/adam": _POOL_ZERO,
                                                                    "pool/compression/muon": _POOL_ZERO}),
                        frozenset({"depth", "experts", "groups", "width"}), over_tolerance=0.14)


# ----- screening and confirming -----------------------------------------------------------------------------------

def screen(recipe: Recipe, optimizer, axis: str, judge: OneSided = CONFIRMATION) -> list[Finding]:
    """The recipe's findings at the screen's operating point, seeds added while a quantity is pending."""
    stats = gate.slopes(lambda: build(recipe), optimizer, axis, ratios=run.RATIOS, gate=judge,
                        gradient_scale=run.GRADIENT_SCALE, **measure_kwargs(recipe))
    return judge.judge(stats)


def confirm_stats(recipe: Recipe, optimizer, axis: str, seed_offset: int,
                  judge: OneSided = CONFIRMATION) -> list[SlopeStat]:
    """Every quantity re-measured on fresh seeds at every look, on the window to `CONFIRM_SPAN`."""
    return gate.slopes(lambda: build(recipe), optimizer, axis, ratios=gate.extended(run.RATIOS, CONFIRM_SPAN),
                       looks=judge.looks, seed_offset=seed_offset, gradient_scale=run.GRADIENT_SCALE,
                       **measure_kwargs(recipe))


def _entries(screened: list[Finding], stats: list[SlopeStat]) -> list[dict]:
    """Per candidate, its stored confirmation: the stat of its quantity (None if the re-measurement has none)."""
    by_key = {s.key: s for s in stats}
    return [{"screened": asdict(f), "stat": encode_stat(by_key[f.key]) if f.key in by_key else None}
            for f in screened]


def still_under(quantity: str, kind: str | None, step: int, optimizer: str, axis: str):
    """Whether a recipe still screens a candidate on (quantity, op kind of the tensor, step)."""
    def fails(recipe: Recipe) -> bool:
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


def screen_seed(seed: int, generators: Sequence[str], optimizers, axes: Sequence[str],
                plant: str | None = None) -> dict:
    """One recipe from generator ``generators[seed % len]``: its outcome under each optimizer and, per derived
    optimizer and axis, its verdict counts and non-agreeing findings. ``status``: "measured", "unbuilt" or "crashed"
    (the generator, or reading the built graph, raised: ``message`` and ``family``)."""
    start = time.time()
    record = {"seed": seed, "generator": generators[seed % len(generators)],
              "config": hunt_config(generators, optimizers, axes, plant), "status": "measured", "op_kinds": {},
              "outcomes": [], "runs": []}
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
    try:
        graph = build(recipe)
    except Exception:       # `check` records the build failure under every optimizer
        graph, record["status"] = None, "unbuilt"
    if graph is not None:
        record["op_kinds"] = op_kinds(graph)
    for outcome in check(recipe, optimizers):
        entry = {"optimizer": outcome.optimizer, "status": outcome.status, "message": outcome.message[:2000]}
        record["outcomes"].append(entry | ({} if outcome.status == "derived" else
                                           {"family": refusal_family(outcome.message)}))
        if outcome.status != "derived" or record["status"] != "measured":
            continue
        for axis in (a for a in recipe_axes(recipe) if a in axes):
            try:
                found = screen(recipe, OPTIMIZERS[outcome.optimizer], axis)
                result = {"counts": dict(Counter(f.verdict for f in found)), "slack": sum(f.slack for f in found),
                          "findings": [asdict(f) for f in found if f.verdict not in ("agree", "unobservable")]}
            except Exception as e:
                result = failure_record(e)
            record["runs"].append({"optimizer": outcome.optimizer, "axis": axis, **result})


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


def confirmed_groups(records: list[dict], confirmations: list[dict]) -> dict[tuple, dict]:
    """{(quantity, op kind, step, optimizer, axis): the smallest recipe (fewest steps, then lowest seed) of a record
    with a confirmed candidate of it}, the confirmations judged at the current candidate count."""
    by_seed, scale = {r["seed"]: r for r in records}, candidate_count(records)
    best: dict[tuple, tuple] = {}
    for c in confirmations:
        record = by_seed[c["seed"]]
        for entry in c.get("confirmations", ()):
            f = Finding(**entry["screened"])
            if confirms(f, judge_entry(entry, scale)):
                group = (f.quantity, record["op_kinds"].get(f.name), f.step, c["optimizer"], c["axis"])
                rank = (len(Recipe.from_json(record["recipe"]).steps), record["seed"])
                if group not in best or rank < best[group][0]:
                    best[group] = rank, record["recipe"]
    return {group: recipe for group, (_, recipe) in best.items()}


def reproducer_task(args) -> dict:
    """The minimal recipe of one confirmed group with its re-confirmation (stored stats of the candidate tensors, on
    fresh seeds)."""
    group, recipe_json, budget, plant = args
    record = {"group": list(group)}
    try:
        with planted(plant):
            quantity, kind, step, optimizer, axis = group
            shrunk = budgeted_shrink(Recipe.from_json(recipe_json), still_under(*group), budget)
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


def reproduced(reproducer: dict, scale: int) -> list[tuple[Finding, Finding]]:
    """(screened, confirmation) of a reproducer's candidate tensors that the fresh seeds confirm, each judged at
    level alpha / (``scale`` x the reproducer's tensors)."""
    entries = reproducer.get("confirmations", ())
    judged = [(Finding(**e["screened"]), judge_entry(e, scale * len(entries))) for e in entries]
    return [(f, c) for f, c in judged if confirms(f, c)]


def _append(path: Path, fn, tasks: list, workers: int) -> None:
    """The results of ``fn`` over ``tasks``, one JSON line each, as they complete."""
    with path.open("a") as f:
        for result in run._map(fn, tasks, workers):
            f.write(json.dumps(result) + "\n")
            f.flush()


def hunt(seeds, out: Path, *, generators: Sequence[str] = ("arch", "ops"),
         optimizers=tuple(OPTIMIZERS[n] for n in ("adam", "sgd")), axes: Sequence[str] = ("width",), workers: int = 1,
         budget: int = run.SHRINK_BUDGET, plant: str | None = None) -> None:
    """Screen the seeds not yet in ``out``, confirm every screened candidate, minimise one recipe per confirmed group
    (each stage resumable, one JSON line per task); with ``plant`` (a `controls.CONTROLS` name) every stage runs under
    it."""
    out.mkdir(parents=True, exist_ok=True)
    config = hunt_config(generators, optimizers, axes, plant)
    existing = read_lines(out / SEEDS_FILE)
    if mixed := [r["seed"] for r in existing if r["config"] != config]:
        raise ValueError(f"{out / SEEDS_FILE} holds seeds {mixed[:5]} run with another config than {config}: "
                         "use a new --out")
    have = {r["seed"] for r in existing}
    _append(out / SEEDS_FILE, _screen_task,
            [(s, generators, optimizers, axes, plant) for s in seeds if s not in have], workers)
    records = read_lines(out / SEEDS_FILE)
    done = {(c["seed"], c["optimizer"], c["axis"]) for c in read_lines(out / CONFIRMS_FILE)}
    _append(out / CONFIRMS_FILE, confirm_task,
            [(r, e["optimizer"], e["axis"], plant) for r in records for e in r["runs"]
             if candidates(e) and (r["seed"], e["optimizer"], e["axis"]) not in done], workers)
    groups = confirmed_groups(records, read_lines(out / CONFIRMS_FILE))
    have = {tuple(r["group"]) for r in read_lines(out / REPRODUCERS_FILE)}
    _append(out / REPRODUCERS_FILE, reproducer_task,
            [(g, recipe, budget, plant) for g, recipe in sorted(groups.items(), key=str) if g not in have], workers)


# ----- the summary ------------------------------------------------------------------------------------------------

def summary(records: list[dict], confirmations: list[dict], reproducers: list[dict]) -> dict:
    """Verdict counts, the candidates and their confirmations (judged at the current candidate count), reproducers,
    over-statements and refusals or crashes by generator."""
    counts, slack = Counter(), 0
    refusals, run_errors, over = Counter(), Counter(), Counter()
    for r in records:
        if r["status"] == "crashed":
            refusals[(r["generator"], "crashed", r["family"])] += 1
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
    scale = candidate_count(records)
    stored = [e for c in confirmations for e in c.get("confirmations", ())]
    return {"seeds": len(records), "verdicts": {v: counts[v] for v in VERDICTS}, "slack": slack,
            "candidates": scale, "confirmed": sum(confirms(Finding(**e["screened"]), judge_entry(e, scale))
                                                  for e in stored),
            "confirmation_failures": [(c["seed"], c["status"], c["family"]) for c in confirmations if "status" in c],
            "reproducers": [{**r, "reproduced": reproduced(r, scale)} for r in reproducers], "over": dict(over),
            "refusals": dict(refusals), "run_errors": dict(run_errors)}


def format_summary(s: dict) -> str:
    lines = [f"{s['seeds']} seeds; verdicts: " + ", ".join(f"{v} {n}" for v, n in s["verdicts"].items())
             + f"; slack {s['slack']}", f"under-statements: {s['candidates']} candidates screened, "
             f"{s['confirmed']} confirmed"]
    lines += [f"  confirmation failed: seed {x[0]} {x[1]}: {x[2]}" for x in s["confirmation_failures"]]
    for r in s["reproducers"]:
        quantity, kind, step, optimizer, axis = r["group"]
        head = f"reproducer {quantity} @ {kind} step {step} ({optimizer}, {axis}): "
        if "recipe" not in r:
            lines.append(head + r.get("status", r.get("shrink", {}).get("status", "")))
            continue
        hit = max(r["reproduced"], key=lambda fc: fc[1].deviation, default=None)
        lines.append(head + f"{'reconfirmed' if hit else 'NOT reconfirmed'}, {r['shrink']['status']}, "
                     f"{r['shrink']['steps_before']} -> {r['shrink']['steps_after']} steps")
        if hit:
            f, c = hit
            lines.append(f"  tensor {c.name}: derived {c.engine:+.2f}, executed {c.measured:+.2f} +- "
                         f"{c.half_width:.2f} (X {c.deviation:+.2f})")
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
    h.add_argument("--optimizers", default="adam,sgd")
    h.add_argument("--axes", default="width")
    h.add_argument("--workers", type=int, default=1)
    h.add_argument("--shrink-budget", type=int, default=run.SHRINK_BUDGET)
    h.add_argument("--plant", default=None, help="a controls.CONTROLS name: run every stage under its plant")
    h.add_argument("--out", type=Path, required=True)
    sub.add_parser("summarize").add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "hunt":
        hunt(args.seeds, args.out, generators=tuple(args.generator.split(",")),
             optimizers=tuple(OPTIMIZERS[n] for n in args.optimizers.split(",")), axes=tuple(args.axes.split(",")),
             workers=args.workers, budget=args.shrink_budget, plant=args.plant)
    else:
        print(format_summary(summary(read_lines(args.out / SEEDS_FILE), read_lines(args.out / CONFIRMS_FILE),
                                     read_lines(args.out / REPRODUCERS_FILE))))


if __name__ == "__main__":
    main()
