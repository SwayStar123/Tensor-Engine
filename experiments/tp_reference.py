"""The Tensor Programs limit as the reference (`limit_reference`) over the zoo, the community corpus and the fuzzer's
random graphs, under SGD and Adam (the default `derive_for` derivation) and Muon (`derive_in_limit_regime`).

One JSON line per (source, graph, optimizer) in ``records.jsonl`` under ``--out`` (graphs already there are skipped):
what is out of the limit's reach, every row with its kind, the timings, or why the run was skipped or failed.

    python -m experiments.tp_reference run --out results/tp_reference --workers 2
    python -m experiments.tp_reference summarize --out results/tp_reference
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from tensor_engine import ADAM, MUON, SGD, derive_for, derive_in_limit_regime, limit_reference
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import of
from tensor_engine.tp.reference import POSITIONS, kind_of

from .fuzz.graphs import build, measure_kwargs, random_recipe, refusal_family
from .fuzz.run import _map, _Overtime, _time_cap, failure_record, op_kinds, read_lines
from .tp_engine_check import GRAPHS, LR

OPTIMIZERS = (SGD, ADAM, MUON)
SOURCES = ("zoo", "corpus", "fuzz")
SETTINGS = {"steps": 3, "robust": 2, "virtual": 32, "sample": 128}
SECONDS = 120           # wall-clock cap of one (graph, optimizer) run, derivation included: an overrun is "skipped"
FIXED, GROWING = 8, 16  # base size of a dim without one: fixed, or growing along any axis
STREAM_DEPTH = 2        # base blocks of every residual stream
FUZZ_SEEDS = range(40)
RECORDS = "records.jsonl"
# zoo builders `tools.desiderata_scan.MODEL_ZOO` (the zoo's variant registry) does not list, at their tested variants
EXTRA_ZOO = {"mlp_with_positions": M.mlp_with_positions, "parallel_block": M.parallel_block,
             "hourglass": M.hourglass, "readout_into_stack": M.readout_into_stack,
             "two_stage_stack": M.two_stage_stack, "prenorm_attention_block": M.prenorm_attention_block,
             "topk_moe_fixed_experts": lambda: M.topk_moe(False), "topk_moe_growing_experts": lambda: M.topk_moe(True)}
# base sizes a graph's construction fixes (a dim reshaped to a scalar) over `generic_bases`, as its tests use them
BASE_OVERRIDES = {"gated_residual_broadcast": {"one": 1}}


def generic_bases(graph) -> tuple[dict, dict]:
    """(base sizes, base depths): a dim's own base size, else POSITIONS for a position index, `GROWING` for a dim
    growing along any axis, `FIXED` otherwise; `STREAM_DEPTH` blocks per stream."""
    positions = {t.dims[0].name for t in graph.tensors.values() if t.producer is None and t.encoding == "position_index"}
    base = {name: d.base_size if d.base_size is not None else POSITIONS if name in positions
            else GROWING if d.size.powers else FIXED for name, d in graph.dims.items()}
    streams = {op.output.name: STREAM_DEPTH for op in graph.ops if of(op).stream_role == "start"}
    return base, streams


def fingerprint(graph) -> tuple:
    """The graph's ops (with their parameters), dims and depth ties: two builds with one fingerprint are one graph."""
    ops = tuple((op.kind, op.output.name, tuple(t.name for t in op.inputs), repr(op.param),
                 repr(sorted(op.attrs.items(), key=lambda kv: kv[0]))) for op in graph.ops)
    return ops, tuple((n, str(d.size), d.base_size) for n, d in graph.dims.items()), tuple(sorted(graph.depth_tied))


def zoo() -> dict:
    """name -> (build, base, base_depth): `tp_engine_check.GRAPHS` at their bases, then every other zoo graph
    (`MODEL_ZOO`, `EXTRA_ZOO`) at `generic_bases`."""
    from tools.desiderata_scan import MODEL_ZOO
    out = dict(GRAPHS)
    seen = {fingerprint(b()) for b, _, _ in GRAPHS.values()}
    for name, b in {**MODEL_ZOO, **EXTRA_ZOO}.items():
        graph = b()
        if fingerprint(graph) not in seen:
            seen.add(fingerprint(graph))
            base, base_depth = generic_bases(graph)
            out[name] = (b, {**base, **BASE_OVERRIDES.get(name, {})}, base_depth)
    return out


def corpus() -> dict:
    from tests.test_community_model_corpus import CASES
    return {case.name: case for case in CASES}


def graph_of(source: str, name: str):
    """(graph, base, base_depth) of a source's graph (a corpus model traced, a fuzz recipe built)."""
    if source == "zoo":
        b, base, base_depth = zoo()[name]
        return b(), base, base_depth
    if source == "corpus":
        from tensor_engine.frontend import trace
        case = corpus()[name]
        traced = trace(case.build, case.example, (8, 16), case.layouts, **case.options)
        return traced.graph, traced.base_sizes, generic_bases(traced.graph)[1]
    recipe = random_recipe(random.Random(int(name)))
    mk = measure_kwargs(recipe)
    return build(recipe), mk["base"], mk["base_depth"]


def entry(graph, base: dict, base_depth: dict, optimizer, settings: dict, seconds: int) -> dict:
    """One `limit_reference` run: out of reach, its rows, or why it was skipped (over ``seconds``), refused by the
    engine or failed."""
    times, kinds = {}, op_kinds(graph)
    try:
        with _time_cap(seconds):
            start = time.time()
            if optimizer is MUON:
                derivation, optimizer = derive_in_limit_regime(graph, optimizer, base, base_depth)
            else:
                derivation = derive_for(graph, optimizer)
            times["derive"] = round(time.time() - start, 1)
            start = time.time()
            result = limit_reference(derivation, optimizer, base, base_depth=base_depth, lr=LR[optimizer.name],
                                     **settings)
            times["limit"] = round(time.time() - start, 1)
    except _Overtime:
        return {"status": "skipped", "reason": f"over the {seconds} s cap", "seconds": times}
    except Exception as e:      # an engine refusal before the limit runs, or a crash: recorded with its family
        return {**failure_record(e), "stage": "limit" if "derive" in times else "derive", "seconds": times}
    rows = [{"quantity": r.quantity, "name": r.name, "step": r.step, "op_kind": kinds.get(r.name),
             "engine": None if r.engine is None else str(r.engine), "tp": None if r.tp is None else str(r.tp),
             "kind": kind_of(r), "verdict": r.verdict, "note": r.note} for r in result.rows]
    return {"status": "ran" if result.applicable else "out_of_reach", "seconds": times, "rows": rows,
            "out_of_reach": [asdict(g) for g in result.out_of_reach]}


def run_graph(task) -> list[dict]:
    """Every optimizer's record of one graph; a graph that does not build or trace is out of reach under each."""
    source, name, settings, seconds = task
    head = {"source": source, "graph": name, "settings": settings}
    try:
        with _time_cap(seconds):
            graph, base, base_depth = graph_of(source, name)
    except _Overtime:
        return [{**head, "optimizer": o.name, "status": "skipped", "reason": f"build over the {seconds} s cap"}
                for o in OPTIMIZERS]
    except Exception as e:      # the frontend's refusal (corpus) or a recipe's: no graph to run
        return [{**head, "optimizer": o.name, **failure_record(e), "stage": "frontend" if source == "corpus"
                 else "build"} for o in OPTIMIZERS]
    return [{**head, "optimizer": o.name, **entry(graph, base, base_depth, o, settings, seconds)}
            for o in OPTIMIZERS]


def tasks(sources, seeds) -> list[tuple[str, str]]:
    out = []
    if "zoo" in sources:
        out += [("zoo", name) for name in zoo()]
    if "corpus" in sources:
        out += [("corpus", name) for name in corpus()]
    if "fuzz" in sources:
        out += [("fuzz", str(seed)) for seed in seeds]
    return out


def sweep(out: Path, sources, seeds, settings: dict, seconds: int, workers: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / RECORDS
    done = {(r["source"], r["graph"]) for r in read_lines(path)}
    todo = [(s, n, settings, seconds) for s, n in tasks(sources, seeds) if (s, n) not in done]
    with path.open("a") as f:
        for records in _map(run_graph, todo, workers):
            for r in records:
                f.write(json.dumps(r) + "\n")
            f.flush()
            print(records[0]["source"], records[0]["graph"], [(r["optimizer"], r["status"]) for r in records],
                  flush=True)


# ----- summary -----------------------------------------------------------------------------------------------------

def verdict_family(verdict: str) -> str:
    """A verdict without its per-row detail: the text before its first ';' or ':'."""
    return re.split(r"[;:]", verdict, maxsplit=1)[0].strip()


def summary(records: list[dict]) -> dict:
    """Run statuses and row kinds per (source, optimizer); out-of-reach entries and failures by (status, kind,
    reason family); real rows by (quantity, op kind, verdict family) with where they occur."""
    status, kinds = Counter(), Counter()
    reach, real = Counter(), defaultdict(list)
    for r in records:
        key = (r["source"], r["optimizer"])
        status[(*key, r["status"])] += 1
        for g in r.get("out_of_reach", ()):
            reach[(g["triage"], g["kind"], refusal_family(g["reason"]))] += 1
        if r["status"] not in ("ran", "out_of_reach"):
            reach[(r["status"], r.get("stage", ""), refusal_family(r.get("message") or r.get("reason", "")))] += 1
        for row in r.get("rows", ()):
            kinds[(*key, row["kind"])] += 1
            if row["kind"] == "real":
                real[(row["quantity"], row["op_kind"], verdict_family(row["verdict"]))].append(
                    f"{r['source']}/{r['graph']}/{r['optimizer']}: {row['name']} step {row['step']} "
                    f"engine {row['engine']} TP {row['tp']}")
    return {"status": status, "kinds": kinds, "reach": reach, "real": real}


def format_summary(s: dict) -> str:
    lines = ["runs (source, optimizer, status):"]
    lines += [f"  {k}: {n}" for k, n in sorted(s["status"].items())]
    lines.append("rows (source, optimizer, kind):")
    lines += [f"  {k}: {n}" for k, n in sorted(s["kinds"].items())]
    lines.append("out of reach and not run (triage or status, kind or stage, reason family):")
    lines += [f"  x{n} {k[0]} | {k[1]} | {k[2][:300]}" for k, n in sorted(s["reach"].items(), key=lambda kv: -kv[1])]
    lines.append("real rows (quantity, op kind, verdict family):")
    for k, where in sorted(s["real"].items(), key=lambda kv: -len(kv[1])):
        lines.append(f"  x{len(where)} {k}")
        lines += [f"    {w}" for w in where]
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--sources", default=",".join(SOURCES))
    run.add_argument("--seeds", default=f"{FUZZ_SEEDS.start}:{FUZZ_SEEDS.stop}", help="fuzz recipe seeds lo:hi")
    run.add_argument("--workers", type=int, default=2)
    run.add_argument("--seconds", type=int, default=SECONDS)
    for k, v in SETTINGS.items():
        run.add_argument(f"--{k}", type=int, default=v)
    summ = sub.add_parser("summarize")
    summ.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        lo, hi = map(int, args.seeds.split(":"))
        sweep(args.out, args.sources.split(","), range(lo, hi), {k: getattr(args, k) for k in SETTINGS},
              args.seconds, args.workers)
    else:
        print(format_summary(summary(read_lines(args.out / RECORDS))))


if __name__ == "__main__":
    main()
