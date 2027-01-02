"""Prototype measurement: solve._propagate iterated to the streams' fixed point, Python vs the Lean model in the core.

python bench_sweep.py <graph> [optimizer]   (graph: a derivation-grid name, or kimi / hf)
Asserts the core's answer equals the rulecheck harness's expected answer (solve's own run), then times both."""
import os
import statistics
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402

torch.set_num_threads(1)

from tensor_engine import core, provenance, rule_memo, solve  # noqa: E402
from tensor_engine.defn import memo as structural  # noqa: E402
from tensor_engine import exponents  # noqa: E402
from tests import rulecheck_differential_shared as rd  # noqa: E402


def graph_and_opt(name, opt):
    if name in ("kimi", "hf"):
        import run_case
        return getattr(run_case, name)()
    from tests.derivation_grid import GRAPHS, OPTIMIZERS
    return GRAPHS[name](), OPTIMIZERS[opt]


def clear_python_caches():
    for f in (exponents._combine, exponents._negated, exponents._scaled, exponents._positive_ray):
        f.cache_clear()


def py_sweeps(calls, graph, fresh: bool):
    """Replays the recorded `_propagate` calls of the final round (the sweeps the Lean model runs), in a fresh rule
    memo (``fresh``) or the enclosing one; the structural scopes (provenance, defn facts) stay open, as in a derive."""
    t0 = time.perf_counter()
    with rule_memo.scope(fresh=fresh):
        for scales, ctx, streams, _ in calls:
            solve._propagate(graph, scales, ctx, dict(streams))
    return time.perf_counter() - t0


def timed(f, n):
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        out.append(time.perf_counter() - t0)
    return out


def main(name, opt="adam"):
    from tensor_engine import Assumptions
    graph, optimizer = graph_and_opt(name, opt)
    args = rd._pinned(rd._final_evaluation(graph, optimizer, Assumptions()))
    all_calls = rd._propagate_calls(args)
    try:
        cases = [(args, all_calls)]
        rd._sweep_query(args, calls=all_calls)
    except rd.rf.Piecewise:
        cases = []
        rays = rd._rays(rd._evaluation_axes(all_calls))
        for rates in rays[:int(os.environ.get("BENCH_RAYS", len(rays)))]:     # each ray rebuilds its graph
            along = rd._pinned(rd._along_args(args, rates))
            cases.append((along, rd._propagate_calls(along)))
    rows = []
    for case_args, calls in cases:
        query, (_, expected) = rd._sweep_query(case_args, calls=calls)
        reply = core.request("rulecheck\n" + query)
        assert reply == "ok " + expected, (reply[:300], expected[:300])
        final = [c for c in calls if c[1].deviations is calls[-1][1].deviations]
        g = case_args[0]
        n_sweeps = len(final)
        # Python: the same sweeps, cold (fresh rule memo, cleared algebra caches) and warm (memo kept)
        with provenance.memoized({}), structural.scope(), rule_memo.scope():
            py_sweeps(final, g, fresh=False)        # structural facts computed once per derivation
            cold = []
            for _ in range(3):
                clear_python_caches()
                cold.append(py_sweeps(final, g, fresh=True))
            warm = [py_sweeps(final, g, fresh=False) for _ in range(3)]
        lean_call = timed(lambda: core.request("rulecheck\n" + query), 5)
        k = 20
        b1 = timed(lambda: core.request(f"sweep-bench\n1\n{query}"), 5)
        bk = timed(lambda: core.request(f"sweep-bench\n{k}\n{query}"), 3)
        per_eval = (min(bk) - min(b1)) / (k - 1)
        rows.append((len(g.ops), n_sweeps, len(query), min(cold), min(warm), min(lean_call), min(b1), per_eval))
    print(f"{name}/{opt}: {len(cases)} sweep queries (core={core.available()})", flush=True)
    print("ops sweeps query_bytes py_cold_s py_warm_memo_s lean_call_s lean_parse+1eval_s lean_eval_s "
          "speedup_cold_vs_call speedup_cold_vs_eval")
    for r in rows:
        print(" ".join(f"{x:.5f}" if isinstance(x, float) else str(x) for x in r),
              f"{r[3] / r[5]:.1f}x {r[3] / r[7]:.1f}x")
    tot = [sum(r[i] for r in rows) for i in range(3, 8)]
    print(f"TOTAL py_cold={tot[0]:.4f}s py_warm={tot[1]:.4f}s lean_call={tot[2]:.4f}s lean_eval={tot[4]:.4f}s "
          f"speedup cold/call={tot[0] / tot[2]:.1f}x cold/eval={tot[0] / tot[4]:.1f}x")


if __name__ == "__main__":
    main(*sys.argv[1:])
