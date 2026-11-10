"""The architecture fuzzer's driver: random recipes, derived under each optimizer, measured along every axis they
expose and judged by the calibrated gate; the Tensor Programs limit along width; mismatches and refusals shrunk.

``run`` writes one JSON line per recipe seed to ``seeds.jsonl`` (seeds already there are skipped), then shrinks one
representative of every mismatch group and refusal family not yet in ``shrinks.jsonl``. Records keep each quantity's
raw log RMS profiles (`gate.SlopeStat`), so ``summarize`` re-judges them with the `gate.CALIBRATED` of the day (on the
seeds the sequential measurement took at the band of the run's config).

    python -m experiments.fuzz.run run --seeds 0:40 --optimizers sgd,adam,muon,lion --out results/fuzz/arch
    python -m experiments.fuzz.run summarize --out results/fuzz/arch
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import pickle
import random
import re
import sys
import tempfile
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from experiments.tp_engine_check import base_lr
from tensor_engine import derive_in_limit_regime, limit_reference
from tensor_engine.primitives import KINDS
from tensor_engine.tp.compare import OPEN_KINDS, rank_regime_mismatches

from . import gate
from .graphs import (INIT_INDEPENDENT_OF, OPTIMIZERS, SWEEP_OPTIMIZERS, Recipe, axes, build, check, failure,
                     measure_kwargs, random_recipe, refusal_family)
from .shrink import describe, shrink_recipe

# The ratios of the gate's calibrated operating point (`gate.case_runs`' default ones, `gate.extended`)
RATIOS = gate.extended((1, 2, 4))
# Gradients are measured at init, where their sums are incoherent (CLT): compared with the engine's init-scale ones.
GRADIENT_SCALE = "init"
TP_SETTINGS = {"steps": 3, "robust": 2, "virtual": 32, "sample": 128}
TP_SECONDS = 120        # parent-enforced wall-clock deadline of one limit run
# predicate calls per shrink (a mismatch's is a gate run, a refusal's one derivation); one that runs out is "exhausted"
SHRINK_BUDGET, REFUSAL_SHRINK_BUDGET = 40, 400
SEEDS_FILE, SHRINKS_FILE = "seeds.jsonl", "shrinks.jsonl"
VERDICTS = ("agree", *gate.FIRES, "unresolved", "unobservable")


def op_kinds(graph) -> dict[str, str]:
    """Every tensor's and parameter's name -> the kind of the op producing (or first using) it; "input" for inputs."""
    kinds = {name: "input" for name, t in graph.tensors.items() if t.producer is None}
    for op in graph.ops:
        kinds[op.output.name] = op.kind
        if op.param is not None:
            kinds.setdefault(op.param.name, op.kind)
    return kinds


def blamed_kind(message: str, kinds: dict[str, str]) -> tuple[str | None, str | None]:
    """(builder, op kind) a refusal names: the builder of the step a build refusal names, else the kind of the first
    quoted tensor or parameter name of the graph (``kinds``, `op_kinds`) in the message."""
    if message.startswith("build:"):
        step = re.match(r"build: step \d+ (\w+):", message)
        return (step.group(1) if step else None), None
    quoted = (m.group(2) for m in re.finditer(r"(['\"])(.*?)\1", message))
    return None, next((kinds[n] for n in quoted if n in kinds), None)


def graph_kinds(recipe: Recipe) -> dict[str, str]:
    """`op_kinds` of the recipe's graph, empty when it does not build."""
    try:
        return op_kinds(build(recipe))
    except Exception:       # the build failure is the outcome `check` records
        return {}


def failure_record(error: Exception) -> dict:
    status, message = failure(error)
    return {"status": status, "message": message[:2000], "family": refusal_family(message)}


def stats(recipe: Recipe, optimizer, axis: str) -> list[gate.SlopeStat]:
    """The gate's slopes of the recipe's executed graph at the calibrated operating point, seeds added while
    `gate.CALIBRATED` leaves a quantity pending."""
    return gate.slopes(lambda: build(recipe), optimizer, axis, ratios=RATIOS, gate=gate.CALIBRATED,
                       gradient_scale=GRADIENT_SCALE, **measure_kwargs(recipe))


def encode_stat(s: gate.SlopeStat) -> dict:
    return asdict(s)


def decode_stat(raw: dict) -> gate.SlopeStat:
    def tupled(v):
        return tuple(map(tupled, v)) if isinstance(v, list) else v
    return gate.SlopeStat(**{f.name: tupled(raw[f.name]) for f in fields(gate.SlopeStat)})


class _Overtime(TimeoutError):
    """A disposable worker exceeded its parent's deadline."""


class WorkerLost(RuntimeError):
    """A disposable worker died without reporting (killed, or exited before its result): infrastructure, not the task."""


class Undecided(Exception):
    """A shrink predicate whose comparison did not run: the shrink stops with the reason."""


def _timed_worker(fn, args, path):
    try:
        _one_thread()
        outcome = (True, fn(*args))
    except BaseException as e:
        carried = e if isinstance(e, Exception) else None
        try:
            pickle.loads(pickle.dumps(carried))
        except Exception:       # an exception that cannot cross the pipe: its type name stays in the text
            carried = None
        outcome = (False, (carried, f"{type(e).__name__}: {e}", traceback.format_exc()))
    with open(path, "wb") as f:
        pickle.dump(outcome, f)


def _timed_call(fn, args, seconds: float):
    """Run a picklable task in a fresh process, including startup in its deadline."""
    if seconds <= 0:
        raise ValueError("a task deadline must be positive")
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="tp-task-") as directory:
        path = Path(directory) / "result.pickle"
        process = multiprocessing.get_context("spawn").Process(target=_timed_worker, args=(fn, args, path))
        try:
            process.start()
            process.join(max(0, seconds - (time.monotonic() - start)))
            if process.is_alive():
                raise _Overtime(f"over the {seconds} s deadline")
            if process.exitcode != 0 or not path.exists():
                raise WorkerLost(f"timed worker exited with code {process.exitcode} without a result")
            with path.open("rb") as f:
                ok, result = pickle.load(f)
            if ok:
                return result
            error, text, trace = result
            if error is None:
                raise RuntimeError(f"timed worker failed with an unpicklable {text}\n{trace}")
            error.add_note(f"in the timed worker:\n{trace}")
            raise error
        finally:
            if process.pid is not None:
                if process.is_alive():
                    process.terminate()
                    process.join(1)
                    if process.is_alive():
                        process.kill()
                process.join()
                process.close()


RETRIED = ("timed_out", "worker_lost")     # outcomes of the execution, not of the task: a resume runs them again


def timed_record(fn, args, seconds: float) -> dict:
    """``fn``'s record from a disposable worker; a deadline, a lost worker or the task's failure is a record too."""
    try:
        return _timed_call(fn, args, seconds)
    except _Overtime as e:
        return {"status": "timed_out", "reason": str(e)}
    except WorkerLost as e:
        return {"status": "worker_lost", "reason": str(e)}
    except Exception as e:
        return failure_record(e)


def tp_entry(recipe: Recipe, graph, optimizer, kinds: dict) -> dict:
    return {"optimizer": optimizer.name, **timed_record(_tp_entry, (recipe, graph, optimizer, kinds), TP_SECONDS)}


def _tp_entry(recipe: Recipe, graph, optimizer, kinds: dict) -> dict:
    """The gate's derivation, rederived in the limit regime when its rank reading differs."""
    mk = measure_kwargs(recipe)
    entry = {"optimizer": optimizer.name}
    try:
        _, derivation = gate.judged(graph, optimizer, **mk)
        mismatched = rank_regime_mismatches(derivation)
        if mismatched:
            entry["rederived"] = sorted(mismatched)
            derivation = derive_in_limit_regime(graph, optimizer, mk["base"], mk["base_depth"],
                                                init_independent_of=INIT_INDEPENDENT_OF)
        result = limit_reference(derivation, mk["base"], base_depth=mk["base_depth"],
                                 lr=base_lr(derivation.graph, optimizer), **TP_SETTINGS)
    except Exception as e:      # the limit failing outside its declared refusals: rejected or crashed
        return {**entry, **failure_record(e)}
    if not result.applicable:
        return {**entry, "status": "not_applicable", "reason": "; ".join(g.reason for g in result.out_of_reach)[:2000],
                "out_of_reach": [asdict(g) for g in result.out_of_reach]}
    rows = [{"quantity": r.quantity, "name": r.name, "step": r.step, "op_kind": kinds.get(r.name),
             "engine": None if r.engine is None else str(r.engine), "tp": None if r.tp is None else str(r.tp),
             "kind": r.kind, "verdict": r.verdict[:300], "note": r.note[:300]} for r in result.rows]
    return {**entry, "status": "ran", "rows": rows}


def run_config(optimizers, only_axes=None) -> dict:
    """What a record's measurements depend on; a results file holds one config."""
    return {"optimizers": [o.name for o in optimizers], "axes": None if only_axes is None else list(only_axes),
            "ratios": list(RATIOS), "looks": list(gate.CALIBRATED.looks), "band": gate.CALIBRATED.tolerance}


def run_seed(seed: int, optimizers, only_axes=None) -> dict:
    """One recipe: its outcome under each optimizer, a gate run per derived optimizer and axis, TP along width.
    ``status``: "measured", "unbuilt" (`check` carries the build failure) or "crashed" (reading the built graph)."""
    start = time.time()
    recipe = random_recipe(random.Random(seed))
    record = {"seed": seed, "config": run_config(optimizers, only_axes), "recipe": recipe.to_json(),
              "status": "measured", "kinds": [], "op_kinds": {}, "axes": [], "outcomes": [], "runs": [], "tp": []}
    try:
        graph = build(recipe)
    except Exception:       # `check` records the build failure under every optimizer
        graph, record["status"] = None, "unbuilt"
    if graph is not None:
        try:
            record["kinds"], record["op_kinds"] = sorted({op.kind for op in graph.ops}), op_kinds(graph)
            record["axes"] = [a for a in axes(recipe) if only_axes is None or a in only_axes]
        except Exception as e:
            record |= {"status": "crashed", "kinds": [], "op_kinds": {}, "axes": [], **failure_record(e)}
    for outcome in check(recipe, optimizers):
        entry = {"optimizer": outcome.optimizer, "status": outcome.status, "message": outcome.message[:2000]}
        if outcome.status != "derived":
            builder, kind = blamed_kind(outcome.message, record["op_kinds"])
            entry |= {"family": refusal_family(outcome.message), "builder": builder, "op_kind": kind}
        record["outcomes"].append(entry)
        if outcome.status != "derived":
            continue
        optimizer = OPTIMIZERS[outcome.optimizer]
        for axis in record["axes"]:
            try:
                run = {"stats": [encode_stat(s) for s in stats(recipe, optimizer, axis)]}
            except Exception as e:      # a measurement refusal or crash: recorded with its family
                run = failure_record(e)
            record["runs"].append({"optimizer": outcome.optimizer, "axis": axis, **run})
        if "width" in record["axes"]:
            record["tp"].append(tp_entry(recipe, graph, optimizer, record["op_kinds"]))
    record["seconds"] = round(time.time() - start, 1)
    return record


# ----- mismatch groups and their shrinks ---------------------------------------------------------------------------

def verdicts(run: dict, judge: gate.Gate) -> list[gate.Verdict]:
    return judge.judge(decode_stat(s) for s in run["stats"])


def mismatch_key(v: gate.Verdict, kinds: dict, optimizer: str, axis: str) -> tuple:
    """The group of a fired verdict: (quantity, op kind, step, verdict, sign of the deviation, optimizer, axis)."""
    sign = None if v.deviation is None else int(np.sign(v.deviation))
    return v.quantity, kinds.get(v.name), v.step, v.verdict, sign, optimizer, axis


def still_mismatches(key: tuple):
    """Whether a recipe still has a mismatch of the group ``key`` (`mismatch_key`) under the gate."""
    optimizer, axis = key[-2:]

    def fails(recipe: Recipe) -> bool:
        if axis not in axes(recipe):
            return False
        kinds = op_kinds(build(recipe))
        return any(v.verdict in gate.FIRES and mismatch_key(v, kinds, optimizer, axis) == key
                   for v in gate.CALIBRATED.judge(stats(recipe, OPTIMIZERS[optimizer], axis)))
    return fails


def still_refused(status: str, family: str, builder: str | None, op_kind: str | None, optimizer: str):
    """Whether a recipe is still refused (or crashes) under ``optimizer`` in the same family, at the same builder and
    op kind."""
    def fails(recipe: Recipe) -> bool:
        outcome, = check(recipe, (OPTIMIZERS[optimizer],))
        return (outcome.status == status and refusal_family(outcome.message) == family
                and blamed_kind(outcome.message, graph_kinds(recipe)) == (builder, op_kind))
    return fails


def budgeted_shrink(recipe: Recipe, fails, budget: int) -> dict:
    """`shrink_recipe` with at most ``budget`` predicate calls (later calls count as passing; "exhausted" if any was
    refused). `Undecided` stops the shrink; a candidate whose predicate raises anything else counts as passing, counted in ``predicate_errors`` with the first
    message; one that raises on ``recipe`` itself is "crashed". The minimal recipe is confirmed once, outside the
    budget."""
    calls, errors, first_error, cut = 0, 0, None, False

    def test(candidate: Recipe) -> bool:
        nonlocal calls, errors, first_error, cut
        if calls >= budget:
            cut = True
            return False
        calls += 1
        try:
            return fails(candidate)
        except Undecided:
            raise
        except Exception as e:      # a measurement error or refusal in a candidate: not the failure being shrunk
            errors += 1
            first_error = first_error or failure(e)[1][:500]
            return False

    def counts() -> dict:
        return {"calls": calls, "predicate_errors": errors, "first_error": first_error}
    try:
        small = shrink_recipe(recipe, test)
    except ValueError as e:
        crashed = errors > 0 and calls == 1
        return {"status": "crashed" if crashed else "not_reproduced", "message": first_error if crashed else str(e),
                **counts()}
    try:
        confirmed = fails(small)
    except Undecided:
        raise
    except Exception as e:
        confirmed, errors, first_error = False, errors + 1, first_error or failure(e)[1][:500]
    return {"status": "exhausted" if cut else "minimal", **counts(), "confirmed": confirmed,
            "steps_before": len(recipe.steps), "steps_after": len(small.steps), "recipe": small.to_json(),
            "describe": describe(small)}


def pending_shrinks(records: list[dict], done: set[str]) -> list[dict]:
    """One task per mismatch group (judged by today's gate) and refusal family not yet in ``done`` (keys as JSON), from
    its smallest recipe (fewest steps, then lowest seed); the most frequent groups first."""
    best, count = {}, Counter()

    def offer(key: str, record: dict, **what) -> None:
        count[key] += 1
        task = {"key": key, "seed": record["seed"], "recipe": record["recipe"], **what}
        rank = (len(Recipe.from_json(record["recipe"]).steps), record["seed"])
        if key not in best or rank < best[key][0]:
            best[key] = rank, task

    for record in records:
        for o in record["outcomes"]:
            if o["status"] != "derived":
                offer(json.dumps(["refusal", o["status"], o["family"]]), record,
                      refusal=[o["status"], o["family"], o["builder"], o["op_kind"], o["optimizer"]])
        for run in record["runs"]:
            if "stats" not in run:
                continue
            for v in verdicts(run, gate.CALIBRATED):
                if v.verdict in gate.FIRES:
                    group = mismatch_key(v, record["op_kinds"], run["optimizer"], run["axis"])
                    offer(json.dumps(["mismatch", *group]), record, mismatch=list(group))
    return [best[k][1] for k in sorted(best, key=lambda k: (-count[k], k)) if k not in done]


def run_shrink(task: dict, budget: int = SHRINK_BUDGET, refusal_budget: int = REFUSAL_SHRINK_BUDGET) -> dict:
    """One task's shrink record; any exception is recorded as "crashed" with its message."""
    start = time.time()
    try:
        recipe = Recipe.from_json(task["recipe"])
        if "refusal" in task:
            fails, budget = still_refused(*task["refusal"]), refusal_budget
        else:
            fails = still_mismatches(tuple(task["mismatch"]))
        out = budgeted_shrink(recipe, fails, budget)
    except Exception as e:
        return {"key": task["key"], "status": "crashed", "message": failure(e)[1][:2000]}
    return {"key": task["key"], "seed": task["seed"], "band": gate.CALIBRATED.tolerance,
            "seconds": round(time.time() - start, 1), **out}


# ----- files and the sweep -----------------------------------------------------------------------------------------

def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _one_thread():
    torch.set_num_threads(1)


def _seed_task(args):
    return run_seed(*args)


def _shrink_task(args):
    return run_shrink(*args)


def _map(fn, items, workers: int):
    if workers <= 1:
        _one_thread()
        yield from map(fn, items)
        return
    # Executor workers are non-daemonic, so a timed task can own a disposable child.
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_one_thread) as pool:
        yield from (future.result() for future in as_completed([pool.submit(fn, item) for item in items]))


def sweep(seeds, optimizers, out: Path, *, workers: int = 1, only_axes=None, budget: int = SHRINK_BUDGET,
          refusal_budget: int = REFUSAL_SHRINK_BUDGET) -> None:
    """Measure the seeds not yet in ``out``, then shrink what is pending (both resumable, one JSON line each)."""
    out.mkdir(parents=True, exist_ok=True)
    seeds_path, shrinks_path = out / SEEDS_FILE, out / SHRINKS_FILE
    config = run_config(optimizers, only_axes)
    existing = read_lines(seeds_path)
    if mixed := [r["seed"] for r in existing if r["config"] != config]:
        raise ValueError(f"{seeds_path} holds seeds {mixed[:5]} run with another config than {config}: use a new --out")
    have = {r["seed"] for r in existing}
    todo = [(s, optimizers, only_axes) for s in seeds if s not in have]
    with seeds_path.open("a") as f:
        for record in _map(_seed_task, todo, workers):
            f.write(json.dumps(record) + "\n")
            f.flush()
    tasks = pending_shrinks(read_lines(seeds_path), {s["key"] for s in read_lines(shrinks_path)})
    with shrinks_path.open("a") as f:
        for shrunk in _map(_shrink_task, [(t, budget, refusal_budget) for t in tasks], workers):
            f.write(json.dumps(shrunk) + "\n")
            f.flush()


# ----- the summary -------------------------------------------------------------------------------------------------

def coarse_key(key: tuple) -> tuple:
    """The triage group of a `mismatch_key`: (quantity, sign of X, axis)."""
    return key[0], key[4], key[6]


def findings(mismatches: dict) -> dict:
    """Mismatch groups merged at `coarse_key`, each with the recipe of its most frequent shrunk member."""
    merged = defaultdict(list)
    for key, g in mismatches.items():
        merged[coarse_key(key)].append((key, g))
    out = {}
    for coarse, members in merged.items():
        occ = [o for _, g in members for o in g["occurrences"]]
        dev = [o["deviation"] for o in occ if o["deviation"] is not None]
        shrunk = [(len(g["occurrences"]), key, g["shrunk"]) for key, g in members if g["shrunk"] is not None]
        best = max(shrunk, key=lambda t: t[0], default=None)
        out[coarse] = {"fine": sorted(map(str, (k for k, _ in members))), "count": len(occ),
                       "op_kinds": sorted({str(k[1]) for k, _ in members}),
                       "optimizers": sorted({k[5] for k, _ in members}), "steps": sorted({k[2] for k, _ in members}),
                       "seeds": sorted({o["seed"] for o in occ}),
                       "x_range": (min(dev), max(dev)) if dev else None,
                       "half_width": max((o["half_width"] for o in occ if o["half_width"] is not None), default=None),
                       "recipe_of": None if best is None else best[1], "recipe": None if best is None else best[2]}
    return out


def clusters(mismatches: dict) -> dict:
    """Per recipe seed, its fired (quantity, op kind, axis) set with the optimizers it fired under."""
    out = defaultdict(lambda: defaultdict(set))
    for key, g in mismatches.items():
        for seed in {o["seed"] for o in g["occurrences"]}:
            out[seed][(key[0], str(key[1]), key[6])].add(key[5])
    return {seed: {k: sorted(v) for k, v in sorted(fired.items())} for seed, fired in sorted(out.items())}


def _tp_key(v: gate.Verdict) -> tuple:
    """The `tp.compare` row a gate quantity corresponds to (TP counts forward and gradients at step 0)."""
    quantity, step = {"forward": ("forward", 0), "grad": ("grad", 0)}.get(v.quantity, (v.quantity, v.step))
    return quantity, v.name, step


def _gate_text(v: gate.Verdict | None) -> str:
    if v is None:
        return "no gate quantity"
    return v.verdict + ("" if v.measured is None else f" (measured {v.measured:+.2f}, engine {v.engine:+.2f})")


def _tp_match(record: dict, optimizer: str, v: gate.Verdict) -> str:
    """The limit's reading of a width mismatch's quantity: its row (engine and TP exponents, verdict) or why none."""
    entry = next((t for t in record["tp"] if t["optimizer"] == optimizer), None)
    if entry is None:
        return "no TP entry"
    if entry["status"] != "ran":
        return f"TP {entry['status']}: {entry.get('reason') or entry.get('message', '')}"[:200]
    row = next((r for r in entry["rows"] if (r["quantity"], r["name"], r["step"]) == _tp_key(v)), None)
    if row is None:
        return "no TP row for {} {} step {}".format(*_tp_key(v))
    rederived = f" (limit-regime derivation: {', '.join(entry['rederived'])})" if "rederived" in entry else ""
    return f"TP {row['tp']} engine {row['engine']}: {row['kind']}{rederived}"


def summary(records: list[dict], shrinks: list[dict], judge: gate.Gate = None) -> dict:
    """Everything the sweep found, re-judged with ``judge`` (default: today's `gate.CALIBRATED`)."""
    judge = judge or gate.CALIBRATED
    shrunk = {s["key"]: s for s in shrinks}
    measured = defaultdict(lambda: defaultdict(set))
    for r in records:
        for run in r["runs"]:
            if "stats" in run:
                measured[run["optimizer"]]["any"] |= set(r["kinds"])
                measured[run["optimizer"]][run["axis"]] |= set(r["kinds"])
    outcomes = Counter((o["optimizer"], o["status"]) for r in records for o in r["outcomes"])
    configs = {json.dumps(r["config"]) for r in records}
    if len(configs) > 1:
        raise ValueError(f"records of {len(configs)} configs: {sorted(configs)}")
    families = defaultdict(lambda: {"count": 0, "seeds": set(), "builders": set(), "op_kinds": set()})
    for r in records:
        for o in r["outcomes"]:
            if o["status"] != "derived":
                f = families[(o["status"], o["family"])]
                f["count"] += 1
                f["seeds"].add(r["seed"])
                f["builders"].add(o["builder"])
                f["op_kinds"].add(o["op_kind"])
    runs = Counter((run["optimizer"], run["axis"], "measured" if "stats" in run else run["status"])
                   for r in records for run in r["runs"])
    run_errors = Counter((run["status"], run["family"]) for r in records for run in r["runs"] if "stats" not in run)
    counts, uncalibrated, groups, width = Counter(), Counter(), defaultdict(list), defaultdict(dict)
    for r in records:
        for run in r["runs"]:
            if "stats" not in run:
                continue
            for v in verdicts(run, judge):
                counts[v.verdict] += 1
                uncalibrated[v.verdict] += not v.calibrated
                if run["axis"] == "width":
                    width[(r["seed"], run["optimizer"])][_tp_key(v)] = v
                if v.verdict in gate.FIRES:
                    key = mismatch_key(v, r["op_kinds"], run["optimizer"], run["axis"])
                    tp = _tp_match(r, run["optimizer"], v) if run["axis"] == "width" else None
                    groups[key].append({"seed": r["seed"], "verdict": v.verdict, "calibrated": v.calibrated,
                                        "name": v.name, "step": v.step, "engine": v.engine,
                                        "measured": v.measured, "deviation": v.deviation,
                                        "half_width": v.half_width, "reason": v.reason, "tp": tp})
    mismatches = {k: {"occurrences": g, "shrunk": shrunk.get(json.dumps(["mismatch", *k]))} for k, g in groups.items()}
    tp_status = Counter((t["optimizer"], t["status"]) for r in records for t in r["tp"])
    tp_rows = Counter((t["optimizer"], row["kind"]) for r in records for t in r["tp"]
                      for row in t.get("rows", []))
    tp_no_width = Counter(o["optimizer"] for r in records if "width" not in r["axes"]
                          for o in r["outcomes"] if o["status"] == "derived")
    tp_reasons = Counter((t["status"], refusal_family(t.get("reason") or t.get("message", "")))
                         for r in records for t in r["tp"] if t["status"] != "ran")
    tp_real, tp_open = defaultdict(list), []
    for r in records:
        for t in r["tp"]:
            for row in t.get("rows", []):
                if row["kind"] in OPEN_KINDS:
                    tp_open.append({"seed": r["seed"], "optimizer": t["optimizer"], "quantity": row["quantity"],
                                    "name": row["name"], "step": row["step"], "engine": row["engine"],
                                    "tp": row["tp"], "note": row["note"]})
                if row["kind"] == "real":
                    tp_real[(row["quantity"], row["op_kind"], t["optimizer"])].append(
                        {"seed": r["seed"], "name": row["name"], "step": row["step"], "engine": row["engine"],
                         "tp": row["tp"], "verdict": row["verdict"], "gate": _gate_text(
                             width[(r["seed"], t["optimizer"])].get((row["quantity"], row["name"], row["step"])))})
    return {
        "band": judge.tolerance, "provenance": judge.provenance, "axes": sorted(judge.axes), "seeds": len(records),
        "config": next((r["config"] for r in records), None),
        "record_status": dict(Counter(r["status"] for r in records)),
        "measured_kinds": {o: {axis: sorted(kinds) for axis, kinds in by_axis.items()}
                           for o, by_axis in sorted(measured.items())},
        "outcomes": dict(outcomes),
        "families": {k: {"count": f["count"], "seeds": sorted(f["seeds"]), "builders": sorted(map(str, f["builders"])),
                         "op_kinds": sorted(map(str, f["op_kinds"])),
                         "shrunk": shrunk.get(json.dumps(["refusal", *k]))} for k, f in families.items()},
        "runs": dict(runs), "run_errors": dict(run_errors), "verdicts": {v: counts[v] for v in VERDICTS},
        "uncalibrated": {v: uncalibrated[v] for v in VERDICTS},
        "mismatches": mismatches, "findings": findings(mismatches), "clusters": clusters(mismatches),
        "tp_status": dict(tp_status), "tp_rows": dict(tp_rows), "tp_no_width": dict(tp_no_width),
        "tp_not_run": dict(tp_reasons), "tp_real": dict(tp_real), "tp_open": tp_open,
    }


def _shrunk_text(s: dict | None) -> list[str]:
    if s is None:
        return ["    (no shrink recorded: pending, or the group is new under today's band)"]
    if "describe" not in s:
        return [f"    shrink {s['status']}: {s['message']}"]
    head = (f"    minimal ({s['status']}, {s['calls']} calls, {s['predicate_errors']} predicate errors"
            + (f" first: {s['first_error']}" if s["first_error"] else "")
            + f", {s['steps_before']} -> {s['steps_after']} steps, band {s['band']}, seed {s['seed']}, "
            + ("confirmed" if s["confirmed"] else "NOT confirmed by a final run") + "):")
    return [head, *("      " + line for line in s["describe"].splitlines())]


def _measured_text(measured: dict) -> list[str]:
    """Per optimizer, the primitive kinds never measured (a derived recipe's run with stats), overall and per axis."""
    lines = []
    for optimizer, by_axis in measured.items():
        axes_text = (f"{axis} {sorted(KINDS - set(kinds))}" for axis, kinds in sorted(by_axis.items()) if axis != "any")
        lines.append(f"measured kinds {optimizer}: {len(by_axis['any'])}/{len(KINDS)}, missing "
                     f"{sorted(KINDS - set(by_axis['any']))}; missing per axis: {'; '.join(axes_text)}")
    return lines


def _counts(counter: dict, key_text) -> str:
    return ", ".join(f"{key_text(k)} {n}" for k, n in sorted(counter.items()))


def _findings_text(s: dict) -> list[str]:
    lines = [f"findings: mismatch groups merged at (quantity, sign of X, axis), {len(s['findings'])} of "
             f"{len(s['mismatches'])} fine groups:"]
    for coarse, f in sorted(s["findings"].items(), key=lambda kv: -kv[1]["count"]):
        x = f["x_range"]
        lines += [f"  {coarse}: x{f['count']} in {len(f['fine'])} fine groups, seeds {f['seeds']}",
                  f"    op kinds {f['op_kinds']}; optimizers {f['optimizers']}; steps {f['steps']}"
                  + ("" if x is None else f"; X {x[0]:+.2f}..{x[1]:+.2f} (+- up to {f['half_width']:.2f})"),
                  "    recipe of " + ("(not shrunk)" if f["recipe"] is None else f"{f['recipe_of']}:")]
        if f["recipe"] is not None:
            lines += _shrunk_text(f["recipe"])
    lines.append("per recipe seed, fired (quantity, op kind, axis) with optimizers:")
    lines += [f"  seed {seed}: " + "; ".join(f"{k} {o}" for k, o in fired.items())
              for seed, fired in s["clusters"].items()]
    return lines


def _mismatches_text(s: dict) -> list[str]:
    lines = [f"mismatch groups {gate.FIRES} (quantity, op kind, step, verdict, sign of X, optimizer, axis; axes "
             f"outside {sorted(s['axes'])} uncalibrated):"]
    for key, g in sorted(s["mismatches"].items(), key=lambda kv: -len(kv[1]["occurrences"])):
        occ = g["occurrences"]
        dev = [o["deviation"] for o in occ if o["deviation"] is not None]
        lines.append(f"  {key}: x{len(occ)} in seeds {sorted({o['seed'] for o in occ})}"
                     + (f", mean X {np.mean(dev):+.2f}" if dev else ""))
        for o in occ[:3]:
            text = (o["reason"] if o["engine"] is None else
                    f"engine {o['engine']:+.2f} measured {o['measured']:+.2f} X {o['deviation']:+.2f} "
                    f"+- {o['half_width']:.2f}")
            lines.append(f"    seed {o['seed']} {o['verdict']} {o['name']} step {o['step']}: {text}"
                         + (f"; {o['tp']}" if o["tp"] else ""))
        lines += _shrunk_text(g["shrunk"])
    return lines


def _tp_text(s: dict) -> list[str]:
    pair = lambda k: f"{k[0]}/{k[1]}"
    lines = ["TP: " + _counts(s["tp_status"], pair)]
    if s["tp_no_width"]:
        lines.append("  TP not run (no width axis): " + _counts(s["tp_no_width"], str))
    lines.append("  TP rows: " + _counts(s["tp_rows"], pair))
    lines += [f"  TP {st} x{n}: {fam[:300]}" for (st, fam), n in sorted(s["tp_not_run"].items(), key=lambda kv: -kv[1])]
    lines.append("TP real disagreements (quantity, op kind, optimizer):")
    for key, rows in sorted(s["tp_real"].items(), key=lambda kv: -len(kv[1])):
        lines.append(f"  {key}: x{len(rows)} in seeds {sorted({r['seed'] for r in rows})}")
        lines += [f"    seed {r['seed']} {r['name']} step {r['step']}: {r['verdict'][:160]}; gate {r['gate']}"
                  for r in rows[:2]]
    lines.append(f"TP open rows (a stated mean below the limit's floor; an init forward checked from above only): "
                 f"{len(s['tp_open'])}")
    lines += [f"  seed {r['seed']} {r['optimizer']} {r['quantity']} {r['name']} step {r['step']} engine {r['engine']} "
              f"TP {r['tp']}: {r['note']}" for r in s["tp_open"]]
    return lines


def format_summary(s: dict) -> str:
    lines = [f"seeds {s['seeds']}; gate band {s['band']} ({s['provenance']})",
             f"config {s['config']}; records {s['record_status']}",
             *_measured_text(s["measured_kinds"]),
             "outcomes: " + _counts(s["outcomes"], lambda k: f"{k[0]}/{k[1]}"),
             "refusal / crash families:"]
    for (status, family), f in sorted(s["families"].items(), key=lambda kv: -kv[1]["count"]):
        lines.append(f"  [{status}] x{f['count']} seeds {f['seeds']} at builders {f['builders']} op kinds "
                     f"{f['op_kinds']}: {family[:300]}")
        lines += _shrunk_text(f["shrunk"])
    lines.append("runs: " + _counts(s["runs"], lambda k: "/".join(k)))
    lines += [f"  run {st} x{n}: {fam[:300]}" for (st, fam), n in sorted(s["run_errors"].items())]
    lines.append("verdicts: " + ", ".join(f"{v} {n}" for v, n in s["verdicts"].items())
                 + " (on uncalibrated axes: " + ", ".join(f"{v} {n}" for v, n in s["uncalibrated"].items()) + ")")
    return "\n".join([*lines, *_findings_text(s), *_mismatches_text(s), *_tp_text(s)])


def _seeds(text: str) -> range:
    lo, hi = map(int, text.split(":"))
    return range(lo, hi)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--seeds", type=_seeds, required=True, help="lo:hi")
    run.add_argument("--optimizers", default=",".join(o.name for o in SWEEP_OPTIMIZERS))
    run.add_argument("--axes", default=None, help="comma-separated; default every axis a recipe exposes")
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--shrink-budget", type=int, default=SHRINK_BUDGET)
    run.add_argument("--out", type=Path, required=True)
    summ = sub.add_parser("summarize")
    summ.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        sweep(args.seeds, tuple(OPTIMIZERS[n] for n in args.optimizers.split(",")), args.out, workers=args.workers,
              only_axes=None if args.axes is None else tuple(args.axes.split(",")), budget=args.shrink_budget)
    else:
        print(format_summary(summary(read_lines(args.out / SEEDS_FILE), read_lines(args.out / SHRINKS_FILE))))


if __name__ == "__main__":
    main()
