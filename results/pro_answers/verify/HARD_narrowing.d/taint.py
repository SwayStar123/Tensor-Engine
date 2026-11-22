"""Executed taint check for (NF): does anything the backward pass computes reach the solve block (sigma, mu, alpha)?
taint.py MODEL MODE ; MODE = observe | weak_all | grad:<axis>:<k>[:full|:attained]"""
import sys, os, json, time, inspect
from collections import Counter
from dataclasses import replace
sys.path.insert(0, os.environ.get("ENGINE", "/home/user/v43"))
import torch
torch.set_num_threads(2)
from tensor_engine import solve, ADAM, derive_for
from tensor_engine.exponents import Mono

model, mode = sys.argv[1], sys.argv[2]
LOG = Counter()
EV = []

def in_frame(*names):
    f = sys._getframe(2)
    seen = set()
    while f is not None:
        if f.f_code.co_filename.endswith("solve.py"):
            seen.add(f.f_code.co_name)
        f = f.f_back
    return {n for n in names if n in seen}

orig_abo = solve._attained_by_order
def abo(graph, grad, uses, acts, scales, ctx, symmetry, zero):
    structural = solve.unattained_gradients(graph, ctx.assumptions, zero)
    _, _, edges, cut = solve.unattained_paths(graph, ctx.assumptions, zero)
    out = orig_abo(graph, grad, uses, acts, scales, ctx, symmetry, zero)
    where = "settle" if in_frame("settle") else "other"
    LOG[f"abo.calls.{where}"] += 1
    LOG[f"abo.reads_grad.{where}"] += bool(edges or cut)
    refined = (set(out[0]), set(out[1])) != (set(structural[0]), set(structural[1]))
    LOG[f"abo.refined.{where}"] += refined
    differs_ctx = (set(out[0]), set(out[1])) != (set(ctx.weak_params), set(ctx.unattained))
    LOG[f"abo.resweep.{where}"] += differs_ctx
    if mode == "weak_none":
        out = (set(), set())
    if mode == "weak_all":
        out = (set(graph.params), set(graph.tensors.values()))
    return out
solve._attained_by_order = abo

orig_bw = solve._backward
def bw(graph, fwd, scales, ctx, seeds=None, symmetry=None, drop=frozenset()):
    grad, centered = orig_bw(graph, fwd, scales, ctx, seeds, symmetry, drop)
    where = "settle" if in_frame("settle") else "other"
    LOG[f"backward.calls.{where}"] += 1
    LOG["backward.seeded." + where] += seeds is not None
    if mode.startswith("seed:") and seeds is not None:
        _, axis, k = mode.split(":")
        shift = Mono.of(**{axis: int(k)})
        grad = {t: (None if v is None else v + shift) for t, v in grad.items()}
        LOG["backward.perturbed"] += 1
    if mode.startswith("grad:") and seeds is None:
        _, axis, k, *which = mode.split(":")
        which = which[0] if which else "full"
        if (which == "full" and not drop) or (which == "attained" and drop) or which == "both":
            shift = Mono.of(**{axis: int(k)})
            grad = {t: (None if v is None else v + shift) for t, v in grad.items()}
            LOG["backward.perturbed"] += 1
    return grad, centered
solve._backward = bw

orig_viol = solve._violates
def viol(d, *a, **k):
    out = orig_viol(d, *a, **k)
    LOG["violates.calls"] += 1
    LOG["violates.nonempty"] += bool(out)
    return out
solve._violates = viol

orig_axis = solve._solve_axis
def axis_w(rows, variables, order, axis, pinned, des=()):
    LOG["solve_axis.calls"] += 1
    EV.append((str(axis), len(rows), len(order), len(pinned), len(des)))
    return orig_axis(rows, variables, order, axis, pinned, des)
solve._solve_axis = axis_w

def build():
    if model == "mlp":
        from tensor_engine.model_zoo.models import mlp
        return lambda: derive_for(mlp(), ADAM)
    if model == "transformer":
        from tensor_engine.model_zoo.models import transformer
        return lambda: derive_for(transformer(), ADAM)
    if model.startswith("grid:"):
        from tests.derivation_grid import GRAPHS
        g = GRAPHS[model.split(":")[1]]
        return lambda: derive_for(g(), ADAM)
    if model.startswith("copysum"):
        from tensor_engine import SGD, Assumptions, Graph
        g = Graph()
        vocab, n = g.dim("vocab", base_size=8), g.dim("n", base_size=16)
        e = g.linear(g.input("tok", vocab), n, "E")
        x = g.expand(e, (g.dim("copies", width=1, base_size=2), n), "x_c", new=(0,))
        if model == "copysum_bound":        # tests/test_copy_sum.py:273
            g.loss(g.act(g.linear(x, g.dim("h", width=1, base_size=16), "W_c"), "tanh"))
            g.loss(g.linear(e, g.dim("out", base_size=8), "W_d"))
        else:                               # copysum_bound with a hidden layer after the readout path
            g.loss(g.act(g.linear(x, g.dim("h", width=1, base_size=16), "W_c"), "tanh"))
            h = g.act(g.linear(e, g.dim("m", width=1, base_size=16), "W_d"), "tanh")
            g.loss(g.linear(h, g.dim("out", base_size=8), "W_o"))
        opt = ADAM if os.environ.get("OPT") == "adam" else SGD
        return lambda: derive_for(g, opt, Assumptions(gradient_scale=os.environ.get("GS", "init")))
    if model in ("v41", "kimi_k3"):
        from tensor_engine import trace
        from experiments.models.frontier import REPLICAS
        rep = REPLICAS["deepseek_v41" if model == "v41" else model]
        torch.manual_seed(0)
        tr = trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"},
                   axes=rep.trace_axes)
        return lambda: derive_for(tr.graph, ADAM)
    if model.startswith("llama"):
        from experiments.demos.predictions import TRACE_SEQ, proxy_config
        from experiments.release import arms
        variant = model.split(":")[1] if ":" in model else "dense"
        cfg = proxy_config(variant, seq=TRACE_SEQ)
        if os.environ.get("VOCAB"):
            cfg = replace(cfg, vocab=int(os.environ["VOCAB"]))
        return lambda: arms.derived(cfg)[1]
    raise SystemExit(model)

t = time.time()
try:
    d = build()()
    out = dict(outcome="ok",
               sigma={n: str(p.sigma) for n, p in d.params.items()}, mu={n: str(p.mu) for n, p in d.params.items()},
               grad={n: str(p.grad) for n, p in d.params.items()},
               factors={n: str(v) for n, v in d.factors.items()},
               unattained=[sorted(d.unattained_grads[0]), sorted(d.unattained_grads[1])],
               attained_delta={k: str(v) for k, v in d.attained_delta.items()}, unmet=str(getattr(d, "unmet", None)))
except Exception as e:
    out = dict(outcome=f"{type(e).__name__}: {str(e)[:300]}")
out.update(model=model, mode=mode, seconds=round(time.time() - t, 1), log=dict(LOG), solves=len(EV),
           solve_sig=[list(e) for e in EV])
name = f"taint_{model.replace(':', '_')}_{mode.replace(':', '_')}.json"
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), "w"), indent=1)
print(model, mode, out["outcome"], out["seconds"], "s", dict(LOG))
