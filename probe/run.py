"""python -m probe.run CASE OPTIMIZER -> one JSON line (fresh process per case)."""
import json
import os
import sys
import time

from probe import instrument

if not os.environ.get("PROBE_OFF"):
    instrument.install()
if os.environ.get("PROBE_NOTYPEDMEMO"):    # typed delta rules always computed, never recorded or replayed
    from tensor_engine import rule_memo as _rm
    _rm.typed_delta = lambda typed, op, xs, change, live, frozen, ctx, zero_inits: typed(ctx)
if os.environ.get("PROBE_NOMEMO"):        # every rule memo off: rules always computed
    from tensor_engine import rule_memo as _rm
    _rm.must_run = lambda: True
if os.environ.get("PROBE_BUDGET"):         # the atlas's region budget (`solve.PARAMETRIC_REGION_BUDGET`)
    from tensor_engine import solve as _solve
    _solve.PARAMETRIC_REGION_BUDGET = int(os.environ["PROBE_BUDGET"])
if os.environ.get("PROBE_DENSE"):          # denser ray grid in `_couplings` (piece-stability check)
    from tensor_engine import solve as _solve
    _rays = _solve._rays
    _DENSE = {(1, 2, 4): (1, 2, 3, 4, 5), (0, 1, 2): (0, 1, 2, 3), (1, 2): (1, 2, 3)}
    _solve._rays = lambda k, levels: _rays(k, _DENSE.get(tuple(levels), levels))

from tensor_engine import Graph, Mono, derive_for  # noqa: E402
from tensor_engine.objectives import CROSS_ENTROPY  # noqa: E402

KINDS = ("attn", "gelu", "relu", "glu", "tanh", "silu")


def stack(K, distinct=True, axes=("width", "depth")):
    """One pre-norm stream with K sub-blocks per period (all kinds distinct, or all MLP gelu), depth collapsed."""
    g = Graph(positions=Mono.of(positions=1) if "positions" in axes else Mono())
    vocab = g.dim("vocab", vocab=1) if "vocab" in axes else g.dim("vocab")
    d = g.dim("d_model", width=1)
    d_ff = g.dim("d_ff", ffn=1) if "ffn" in axes else g.dim("d_ff", width=1)
    heads = g.dim("heads", heads=1) if "heads" in axes else g.dim("heads")
    head_dim = g.dim("head_dim", width=1)
    d_attn = g.dim("d_attn", width=1, heads=1) if "heads" in axes else d
    x = g.linear(g.input("tokens", vocab), d, "embed")
    h = g.stream(x, "stream", depth=Mono.of(depth=1)) if "depth" in axes else x
    for k in range(K):
        kind = KINDS[k % len(KINDS)] if distinct else "gelu"
        a = g.norm(h, f"ln{k}")
        if kind == "attn":
            q, kk, v = (g.linear(a, (heads, head_dim), f"W_{c}{k}") for c in "qkv")
            s = g.contract(q, kk, over=head_dim, name=f"scores{k}", scale=None, free_axes=("width",))
            o = g.attend(g.softmax(s, f"probs{k}"), v, f"attn{k}")
            y = g.linear(g.reshape(o, (d_attn,), f"merge{k}"), d, f"W_o{k}")
        elif kind == "glu":
            u = g.mul(g.act(g.linear(a, d_ff, f"W_gate{k}"), "silu", name=f"gate{k}"), g.linear(a, d_ff, f"W_up{k}"),
                      f"glu{k}")
            y = g.linear(u, d, f"W_down{k}")
        else:
            y = g.linear(g.act(g.linear(a, d_ff, f"W_up{k}"), kind, name=f"act{k}"), d, f"W_down{k}")
        h = g.residual(h, y, f"res{k}") if "depth" in axes else g.add(h, y, f"res{k}")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def replica(model, tier="reduced", **over):
    import torch
    from experiments.models.frontier import REDUCED, REPLICAS
    from tensor_engine.frontend import trace
    rep = {"full": REPLICAS, "reduced": REDUCED}[tier][model]
    axes = dict(rep.trace_axes)
    if "axes" in over:
        keep = over.pop("axes").split("+")
        fixed = {a: rep.defaults[a] if a != "depth" else 1 for a in axes if a not in keep}
        axes = {a: v for a, v in axes.items() if a in keep}
    else:
        fixed = {}
    for a, v in over.items():       # base value of an axis: (v, 2v)
        v = int(v)
        if a in axes:
            axes[a] = (v, 2 * v)
        else:
            fixed[a] = v
    torch.manual_seed(0)
    build = (lambda **kw: rep.build(**fixed, **kw))
    t0 = time.perf_counter()
    t = trace(build, lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"}, axes=axes,
              objective=CROSS_ENTROPY)
    return t.graph, time.perf_counter() - t0


def graph_of(case):
    kind, *args = case.split(":")
    if kind == "grid":
        from tests.derivation_grid import GRAPHS
        return GRAPHS[args[0]](), 0.0
    if kind == "mlp":
        from tensor_engine.model_zoo import models as M
        return M.mlp(int(args[0])), 0.0
    if kind == "tf":
        from tensor_engine.model_zoo import models as M
        return M.transformer(int(args[0])), 0.0
    if kind == "stack":
        K, distinct = int(args[0]), args[1] == "distinct"
        axes = tuple(args[2].split("+")) if len(args) > 2 else ("width", "depth")
        return stack(K, distinct, axes), 0.0
    if kind == "kimi":         # full K3 with N delta-rule layers per block (K3: 3)
        from experiments.frontier_check import Replica
        from experiments.models.kimi import KimiK3
        from experiments.models import frontier
        n = int(args[0])
        frontier.REPLICAS["_kimi"] = Replica(lambda width, depth, experts, granularity: KimiK3(
            width, depth, experts, granularity=granularity, kda_layers=n), 64, frontier.MOE_AXES, frontier.MOE_DEFAULTS)
        return replica("_kimi", "full", **dict(r.split("=") for r in args[1:]))
    if kind == "replica":
        model, tier, *rest = args
        return replica(model, tier, **dict(r.split("=") for r in rest))
    raise ValueError(case)


def trace_only():
    graph, s = graph_of(sys.argv[2])
    print("RESULT " + json.dumps({"case": sys.argv[2], "trace_s": round(s, 1), "ops": len(graph.ops),
                                  "tensors": len(graph.tensors), "params": len(graph.params),
                                  "axes": sorted(graph.scaling_axes), "peak_mb": round(instrument.peak_mb())}))


def main():
    if sys.argv[1] == "trace":
        return trace_only()
    case, opt_name = sys.argv[1], sys.argv[2]
    from tests.derivation_grid import OPTIMIZERS
    opt = OPTIMIZERS[opt_name]
    base = instrument.peak_mb()
    graph, trace_s = graph_of(case)
    axes = sorted(graph.scaling_axes)
    after_trace = instrument.peak_mb()
    t0 = time.perf_counter()
    error = None
    try:
        d = derive_for(graph, opt)
    except Exception as e:      # measured, not hidden: reported
        d, error = None, f"{type(e).__name__}: {str(e)[:300]}"
    wall = time.perf_counter() - t0
    out = {"case": case, "opt": opt_name, "wall": round(wall, 2), "trace_s": round(trace_s, 2),
           "peak_mb": round(instrument.peak_mb()), "base_mb": round(base), "trace_mb": round(after_trace),
           "ops": len(graph.ops), "tensors": len(graph.tensors), "params": len(graph.params), "axes": axes,
           "error": error}
    if d is not None and os.environ.get("PROBE_DUMP"):
        with open(os.environ["PROBE_DUMP"], "w") as f:
            for n, r in d.params.items():
                f.write(f"param {n}: sigma={r.sigma} mu={r.mu} grad={r.grad}\n")
            for name in ("forward", "delta", "grad"):
                for t, v in getattr(d, name).items():
                    f.write(f"{name} {t}: {v}\n")
            f.write(f"factors={dict(d.factors)}\n")
            for v in d.coupled.values():
                f.write(f"coupled {v.text()}\n")
            for v in d.joint_optimality_unchecked:
                f.write(f"unchecked {v.text()}\n")
            f.write(f"issues={d.issues}\nstated={sorted(s.name for s in d.stated)}\n")
    if d is not None:
        out["coupled"] = collections_count(v.text() for v in d.coupled.values())
        out["unchecked"] = [v.text()[:300] for v in d.joint_optimality_unchecked]
        out["coupled_texts"] = [v.text()[:400] for v in d.coupled.values()]
    out.update(instrument.report())
    print("RESULT " + json.dumps(out, default=str), flush=True)


def collections_count(texts):
    import re
    from collections import Counter
    c = Counter()
    for t in texts:
        m = re.search(r"(certified fixed-support atlas|sampled[^;:)]*|certified for fixed-support|composed rule)", t)
        c[m.group(1)[:80] if m else t[:80]] += 1
    return dict(c)


if __name__ == "__main__":
    main()
