"""The Tensor Programs limit as the reference (`limit_reference`) over the zoo, the community corpus and the fuzzer's
random graphs, under SGD and Adam (the default `derive_for` derivation) and Muon (`derive_in_limit_regime`).

One JSON line per attempt in ``records.jsonl`` under ``--out``. A resume repeats only the attempts a deadline or a lost
worker cut short (`fuzz.run.RETRIED`, which includes a native crash or OOM kill) on every resume; an in-worker
exception is final for its code, settings and optimizer. Summaries use one observation per run identity.

    python -m experiments.tp_reference run --out results/tp_reference --workers 2
    python -m experiments.tp_reference summarize --out results/tp_reference
    python -m experiments.tp_reference shrink --out results/tp_reference     # the fuzz real groups, to shrinks.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import ADAM, MUON, SGD, derive_for, derive_in_limit_regime, limit_reference
from tensor_engine.model_zoo import models as M
from tensor_engine.onset import orders
from tensor_engine.primitives import of
from tensor_engine.torch_ops import ENCODINGS
from tensor_engine.tp.compare import OPEN_KINDS
from tensor_engine.tp.reference import POSITIONS

from .fuzz.graphs import build, measure_kwargs, random_recipe, refusal_family
from .fuzz.run import RETRIED, Undecided, _map, failure_record, op_kinds, read_lines, timed_record
from .regroup_bases import solve_bases
from .tp_engine_check import GRAPHS, base_lr

OPTIMIZERS = (SGD, ADAM, MUON)
SOURCES = ("zoo", "corpus", "fuzz")
SETTINGS = {"steps": 3, "robust": 2, "virtual": 32, "sample": 128}
SECONDS = 120           # parent-enforced deadline of one (graph, optimizer) task, including its build
FIXED, GROWING = 8, 16  # base size of a dim without one: fixed, or growing along any axis
STREAM_DEPTH = 2        # base blocks of every residual stream
FUZZ_SEEDS = range(40)
RECORDS, SHRINKS = "records.jsonl", "shrinks.jsonl"
SHRINK_BUDGET = 40      # limit runs per shrink (`fuzz.run.budgeted_shrink`)
# zoo builders `tools.desiderata_scan.MODEL_ZOO` (the zoo's variant registry) does not list, at their tested variants
EXTRA_ZOO = {"mlp_with_positions": M.mlp_with_positions, "parallel_block": M.parallel_block,
             "hourglass": M.hourglass, "readout_into_stack": M.readout_into_stack,
             "two_stage_stack": M.two_stage_stack, "prenorm_attention_block": M.prenorm_attention_block,
             "topk_moe_fixed_experts": lambda: M.topk_moe(False), "topk_moe_growing_experts": lambda: M.topk_moe(True)}


def generic_bases(graph) -> tuple[dict, dict]:
    """Declared extents and encoding counts, else defaults jointly adjusted to keep every regroup's entries."""
    base = {name: d.base_size if d.base_size is not None else GROWING if d.size.powers else FIXED
            for name, d in graph.dims.items()}
    fixed = {name for name, d in graph.dims.items() if d.base_size is not None}
    for t in graph.tensors.values():
        indices = ENCODINGS[t.encoding].indices(POSITIONS) if t.encoding else None
        if indices is not None and t.dims[0].base_size is None:
            name = t.dims[0].name
            if name in fixed and base[name] != indices:
                raise ValueError(f"{name}: conflicting input encoding extents")
            base[name] = indices
            fixed.add(name)
    regroups = [op for op in graph.ops if op.inputs and of(op).keeps_entries(op)]
    base = solve_bases(base, fixed, regroups)
    streams = {op.output.name: STREAM_DEPTH for op in graph.ops if of(op).stream_role == "start"}
    return base, streams


def fingerprint(graph) -> tuple:
    """The graph's ops (with their parameters), dims and depth ties: two builds with one fingerprint are one graph."""
    ops = tuple((op.kind, op.output.name, tuple(t.name for t in op.inputs), repr(op.param),
                 repr(sorted(op.attrs.items(), key=lambda kv: kv[0]))) for op in graph.ops)
    return ops, tuple((n, str(d.size), d.base_size) for n, d in graph.dims.items()), tuple(sorted(graph.depth_tied))


def zoo() -> dict:
    """Distinct builders from the reference graphs and the zoo's variant registries."""
    from tools.desiderata_scan import MODEL_ZOO
    out = {name: b for name, (b, _, _) in GRAPHS.items()}
    seen = {fingerprint(b()) for b, _, _ in GRAPHS.values()}
    for name, b in {**MODEL_ZOO, **EXTRA_ZOO}.items():
        graph = b()
        if fingerprint(graph) not in seen:
            seen.add(fingerprint(graph))
            out[name] = b
    return out


def corpus() -> dict:
    from tests.test_community_model_corpus import CASES
    return {case.name: case for case in CASES}


def graph_of(source: str, name: str):
    """(graph, base, base_depth) of a source's graph (a corpus model traced, a fuzz recipe built)."""
    if source == "zoo":
        if name in GRAPHS:
            b, base, base_depth = GRAPHS[name]
            return b(), base, base_depth
        from tools.desiderata_scan import MODEL_ZOO
        graph = {**MODEL_ZOO, **EXTRA_ZOO}[name]()
        base, base_depth = generic_bases(graph)
        return graph, base, base_depth
    if source == "corpus":
        from tensor_engine.frontend import trace
        case = corpus()[name]
        # the limit's rows are a cross-entropy's (`LimitModel.backward`), as the corpus models are scored
        traced = trace(case.build, case.example, (8, 16), case.layouts, **{"objective": CROSS_ENTROPY, **case.options})
        return traced.graph, traced.base_sizes, generic_bases(traced.graph)[1]
    recipe = random_recipe(random.Random(int(name)))
    mk = measure_kwargs(recipe)
    return build(recipe), mk["base"], mk["base_depth"]


def _entry(graph, base: dict, base_depth: dict, optimizer, settings: dict, limit_regime: bool) -> dict:
    times, kinds = {}, op_kinds(graph)
    try:
        start = time.time()
        if limit_regime:
            derivation = derive_in_limit_regime(graph, optimizer, base, base_depth)
        else:
            derivation = derive_for(graph, optimizer)
        times["derive"] = round(time.time() - start, 1)
        start = time.time()
        result = limit_reference(derivation, base, base_depth=base_depth, lr=base_lr(graph, optimizer), **settings)
        times["limit"] = round(time.time() - start, 1)
    except Exception as e:      # an engine refusal before the limit runs, or a crash: recorded with its family
        return {**failure_record(e), "stage": "limit" if "derive" in times else "derive", "seconds": times}
    fixed, fixed_error = None, None
    if result.rows:
        try:    # damping on, as `compare` reads it at the limit's BASE_EPS
            fixed = orders(derivation, optimizer).fixed_point()
        except Exception as e:      # the rows stay: only the fixed-point reading failed
            fixed_error = failure_record(e)["message"]
    rows = [{"quantity": r.quantity, "name": r.name, "step": r.step, "op_kind": kinds.get(r.name),
             "engine": None if r.engine is None else str(r.engine), "tp": None if r.tp is None else str(r.tp),
             "kind": r.kind, "verdict": r.verdict, "note": r.note} for r in result.rows]
    return {"status": "ran" if result.applicable else "out_of_reach", "seconds": times, "rows": rows,
            "out_of_reach": [asdict(g) for g in result.out_of_reach], "issues": derivation.issues,
            "fixed_point": fixed, "fixed_point_error": fixed_error}


def _graph_entry(source, name, optimizer, settings, limit_regime):
    try:
        graph, base, base_depth = graph_of(source, name)
    except Exception as e:      # the frontend's refusal (corpus) or a recipe's: no graph to run
        return {**failure_record(e), "stage": "frontend" if source == "corpus" else "build"}
    return _entry(graph, base, base_depth, optimizer, settings, limit_regime)


def run_task(task) -> dict:
    source, name, optimizer, settings, seconds, identity, limit_regime = task
    head = {"source": source, "graph": name, "optimizer": optimizer.name, "settings": settings, "run_id": identity}
    return {**head, **timed_record(_graph_entry, (source, name, optimizer, settings, limit_regime), seconds)}


def tasks(sources, seeds) -> list[tuple[str, str]]:
    out = []
    if "zoo" in sources:
        out += [("zoo", name) for name in zoo()]
    if "corpus" in sources:
        out += [("corpus", name) for name in corpus()]
    if "fuzz" in sources:
        out += [("fuzz", str(seed)) for seed in seeds]
    return out


ROOT = Path(__file__).resolve().parents[1]
SOURCE_TREES = ("tensor_engine", "experiments", "tools", "tests")     # everything a graph source or rule can import


def code_identity(root: Path = ROOT) -> str:
    """Hash the library versions, pyproject.toml and every ``*.py`` of the first-party source trees (uncommitted
    changes included), imported or not."""
    digest = hashlib.sha256()
    versions = (torch.__version__, np.__version__, scipy.__version__)
    digest.update("\0".join(versions).encode() + b"\0" + (root / "pyproject.toml").read_bytes() + b"\0")
    for path in sorted(p for tree in SOURCE_TREES for p in (root / tree).rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def run_identity(code: str, settings: dict, optimizer) -> str:
    config = {"code": code, "settings": settings,
              "optimizer": (type(optimizer).__module__, type(optimizer).__qualname__, repr(vars(optimizer)))}
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def record_key(record: dict) -> tuple:
    return record["source"], record["graph"], record["optimizer"], record.get("run_id")


def observations(records: list[dict]) -> list[dict]:
    """Use the latest identity per graph/optimizer, keeping its success or latest unsuccessful attempt."""
    current = {record_key(r)[:3]: r.get("run_id") for r in records}
    unique = {}
    for record in records:
        key = record_key(record)
        if key[3] != current[key[:3]]:
            continue
        if key not in unique or unique[key]["status"] != "ran":
            unique[key] = record
    return list(unique.values())


def sweep(out: Path, sources, seeds, settings: dict, seconds: int, workers: int, skip=frozenset()) -> None:
    """Run what has no final record under this code, settings and optimizer (a skip is final only while named)."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / RECORDS
    records = read_lines(path)
    final = {record_key(r) for r in records if r["status"] not in (*RETRIED, "skipped")}
    skipped = {record_key(r) for r in records if r["status"] == "skipped"}
    code = code_identity()
    identities = {o.name: run_identity(code, settings, o) for o in OPTIMIZERS}
    pending = [(s, n, o) for s, n in tasks(sources, seeds) for o in OPTIMIZERS
               if (s, n, o.name, identities[o.name]) not in final]
    todo = [(s, n, o, settings, seconds, identities[o.name], o is MUON) for s, n, o in pending
            if f"{s}/{n}" not in skip]
    new_skips = [{"source": s, "graph": n, "optimizer": o.name, "settings": settings, "run_id": identities[o.name],
                  "status": "skipped", "reason": "named in --skip"} for s, n, o in pending
                 if f"{s}/{n}" in skip and (s, n, o.name, identities[o.name]) not in skipped]
    with path.open("a") as f:
        for record in new_skips:
            f.write(json.dumps(record) + "\n")
        for record in _map(run_task, todo, workers):
            f.write(json.dumps(record) + "\n")
            f.flush()
            print(record["source"], record["graph"], record["optimizer"], record["status"], flush=True)


# ----- summary -----------------------------------------------------------------------------------------------------

def verdict_family(verdict: str) -> str:
    """A verdict without its per-row detail: the text before its first ';' or ':'."""
    return re.split(r"[;:]", verdict, maxsplit=1)[0].strip()


def summary(records: list[dict]) -> dict:
    """Run statuses and row kinds per (source, optimizer); out-of-reach entries and failures by (status, kind,
    reason family); real rows by (quantity, op kind, verdict family) with where they occur; the open rows one by one
    with their note (`compare.OPEN_KINDS`); the derivation's issues on each run with a real row; the runs ending before
    onset's fixed point; runs that ran with no row."""
    status, kinds = Counter(), Counter()
    reach, real, open_rows, flagged, short = Counter(), defaultdict(list), [], {}, {}
    cut_short, empty = defaultdict(list), []
    for r in observations(records):
        key = (r["source"], r["optimizer"])
        status[(*key, r["status"])] += 1
        if r["status"] == "ran" and not r["rows"]:
            empty.append(f"{r['source']}/{r['graph']}/{r['optimizer']}")
        if r.get("fixed_point_error"):
            reach[("fixed_point", "", refusal_family(r["fixed_point_error"]))] += 1
        if r.get("fixed_point") is not None and r["fixed_point"] > r["settings"]["steps"]:
            short[f"{r['source']}/{r['graph']}/{r['optimizer']}"] = r["fixed_point"]
        for g in r.get("out_of_reach", ()):
            reach[(g["triage"], g["kind"], refusal_family(g["reason"]))] += 1
        if r["status"] in RETRIED:
            cut_short[(r["status"], r["reason"])].append(f"{r['source']}/{r['graph']}/{r['optimizer']}")
        elif r["status"] not in ("ran", "out_of_reach"):
            reach[(r["status"], r.get("stage", ""), refusal_family(r.get("message") or r.get("reason", "")))] += 1
        for row in r.get("rows", ()):
            kinds[(*key, row["kind"])] += 1
            if row["kind"] == "real":
                real[(row["quantity"], row["op_kind"], verdict_family(row["verdict"]))].append(
                    f"{r['source']}/{r['graph']}/{r['optimizer']}: {row['name']} step {row['step']} "
                    f"engine {row['engine']} TP {row['tp']}")
            if row["kind"] == "real" and r.get("issues"):
                flagged[f"{r['source']}/{r['graph']}/{r['optimizer']}"] = r["issues"]
            if row["kind"] in OPEN_KINDS:
                open_rows.append(f"{r['source']}/{r['graph']}/{r['optimizer']}: {row['quantity']} {row['name']} step "
                                 f"{row['step']} engine {row['engine']} TP {row['tp']}: {row['note']}")
    return {"status": status, "kinds": kinds, "reach": reach, "real": real, "open": open_rows, "flagged": flagged,
            "short": short, "cut_short": cut_short, "empty": empty}


def format_summary(s: dict) -> str:
    lines = ["runs (source, optimizer, status):"]
    lines += [f"  {k}: {n}" for k, n in sorted(s["status"].items())]
    lines.append("cut short, not out of reach (status | reason with its deadline), repeated on resume:")
    for (status, reason), where in sorted(s["cut_short"].items()):
        lines.append(f"  x{len(where)} {status} | {reason}: {', '.join(sorted(where))}")
    lines.append("ran with no row (nothing compared):")
    lines += [f"  {run}" for run in sorted(s["empty"])]
    lines.append("rows (source, optimizer, kind):")
    lines += [f"  {k}: {n}" for k, n in sorted(s["kinds"].items())]
    lines.append("out of reach and not run (triage or status, kind or stage, reason family):")
    lines += [f"  x{n} {k[0]} | {k[1]} | {k[2][:300]}" for k, n in sorted(s["reach"].items(), key=lambda kv: -kv[1])]
    lines.append("real rows (quantity, op kind, verdict family):")
    for k, where in sorted(s["real"].items(), key=lambda kv: -len(kv[1])):
        lines.append(f"  x{len(where)} {k}")
        lines += [f"    {w}" for w in where]
    lines.append(f"open rows (`compare.OPEN_KINDS`, each with its note): "
                 f"{len(s['open'])}")
    lines += [f"  {w}" for w in s["open"]]
    lines.append("issues the engine flags on these runs (runs with a real row):")
    lines += [f"  {run}: {issue}" for run, issues in sorted(s["flagged"].items()) for issue in issues]
    lines.append("runs that stop before onset's fixed point (no row reads the rules' orders everywhere):")
    lines += [f"  {run}: fixed point at step {k}" for run, k in sorted(s["short"].items())]
    return "\n".join(lines)


# ----- shrinking the fuzz recipes' real groups ------------------------------------------------------------------------

def real_key(row: dict) -> tuple:
    return row["quantity"], row["op_kind"], verdict_family(row["verdict"])


def shrink_tasks(records: list[dict]) -> dict[str, dict]:
    """One task per fuzz real group (`real_key`), from its smallest recipe (fewest steps, then lowest seed, then the
    optimizer's order in `OPTIMIZERS`), run for as many steps as its earliest row needs, by its JSON key."""
    best = {}
    for r in observations(records):
        if r["source"] != "fuzz":
            continue
        for row in r.get("rows", ()):
            if row["kind"] != "real":
                continue
            key = json.dumps(real_key(row))
            steps = max(1, row["step"] + (row["quantity"] == "grad"))
            order = [o.name for o in OPTIMIZERS].index(r["optimizer"])
            rank = (len(random_recipe(random.Random(int(r["graph"]))).steps), int(r["graph"]), order, steps)
            if key not in best or rank < best[key][0]:
                best[key] = rank, {"key": key, "seed": int(r["graph"]), "optimizer": r["optimizer"], "steps": steps,
                                                "run_id": r.get("run_id")}
    return {k: task for k, (_, task) in best.items()}


def still_real(key: tuple, optimizer, settings: dict, seconds: int):
    """Whether a recipe's graph, at its own bases, still has a real row of the group ``key`` under ``optimizer``;
    `Undecided` when the run did not complete (deadline, lost worker, crash)."""
    def fails(recipe) -> bool:
        mk = measure_kwargs(recipe)
        args = (build(recipe), mk["base"], mk["base_depth"], optimizer, settings, optimizer is MUON)
        result = timed_record(_entry, args, seconds)
        if result["status"] in (*RETRIED, "crashed"):
            raise Undecided(f"{result['status']}: {result.get('message') or result.get('reason')}")
        return any(row["kind"] == "real" and real_key(row) == key for row in result.get("rows", ()))
    return fails


def run_shrink(args) -> dict:
    task, budget, seconds = args
    from .fuzz.run import budgeted_shrink
    key = json.loads(task["key"])
    optimizer = next(o for o in OPTIMIZERS if o.name == task["optimizer"])
    settings = {**SETTINGS, "steps": task["steps"], "robust": 0}
    recipe = random_recipe(random.Random(task["seed"]))
    fails = still_real(tuple(key), optimizer, settings, seconds)
    try:
        return {**task, "budget": budget, "settings": settings, **budgeted_shrink(recipe, fails, budget)}
    except Undecided as e:
        return {**task, "budget": budget, "settings": settings, "status": "undecided", "message": str(e)}


def shrink(out: Path, budget: int, seconds: int, workers: int) -> None:
    """Shrink every fuzz real group not yet decided in ``shrinks.jsonl`` under its source run and this budget
    (resumable, one JSON line each)."""
    path = out / SHRINKS
    done = {(s["key"], s.get("run_id"), s.get("budget")) for s in read_lines(path) if s["status"] != "undecided"}
    todo = [(t, budget, seconds) for k, t in shrink_tasks(read_lines(out / RECORDS)).items()
            if (k, t["run_id"], budget) not in done]
    with path.open("a") as f:
        for result in _map(run_shrink, todo, workers):
            f.write(json.dumps(result) + "\n")
            f.flush()
            print(result["key"], result["status"], result.get("steps_before"), "->", result.get("steps_after"),
                  flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--sources", default=",".join(SOURCES))
    run.add_argument("--seeds", default=f"{FUZZ_SEEDS.start}:{FUZZ_SEEDS.stop}", help="fuzz recipe seeds lo:hi")
    run.add_argument("--workers", type=int, default=2)
    run.add_argument("--seconds", type=int, default=SECONDS)
    run.add_argument("--skip", default="", help="comma-separated source/graph names not to run (one that hangs)")
    for k, v in SETTINGS.items():
        run.add_argument(f"--{k}", type=int, default=v)
    summ = sub.add_parser("summarize")
    summ.add_argument("--out", type=Path, required=True)
    small = sub.add_parser("shrink")
    small.add_argument("--out", type=Path, required=True)
    small.add_argument("--budget", type=int, default=SHRINK_BUDGET)
    small.add_argument("--seconds", type=int, default=SECONDS)
    small.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.command == "run":
        lo, hi = map(int, args.seeds.split(":"))
        sweep(args.out, args.sources.split(","), range(lo, hi), {k: getattr(args, k) for k in SETTINGS},
              args.seconds, args.workers, frozenset(filter(None, args.skip.split(","))))
    elif args.command == "shrink":
        shrink(args.out, args.budget, args.seconds, args.workers)
    else:
        print(format_summary(summary(read_lines(args.out / RECORDS))))


if __name__ == "__main__":
    main()
