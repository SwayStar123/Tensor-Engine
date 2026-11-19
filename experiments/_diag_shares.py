"""Diagnose a contraction's built share on a built_share_members case: per trained parameter, the through-u part
(trained / init backward), the trained whole, the W0-only whole, and the whole with only the use's own grown part off.
    python diag.py <worktree> <case> <param> [--opt=sgd]"""
import sys
import time
from dataclasses import replace

wt = sys.argv[1]
sys.path.insert(0, wt)
from experiments import built_share_members as B  # noqa: E402
from tensor_engine import ADAM, SGD, derive_for, parameterize  # noqa: E402
from tensor_engine import provenance, rules, solve  # noqa: E402
from tensor_engine.validate import at_measurement  # noqa: E402

args = [x for x in sys.argv[2:] if not x.startswith("--")]
case, name = args[0], args[1]
opt = SGD if "--opt=sgd" in sys.argv else ADAM
build, base, _, _ = B.CASES[case]
g = at_measurement(build(), base, {}, batch=B.BATCH, seq=B.SEQ)
t = time.time()
d = derive_for(g, opt, init_independent_of=("depth",))
print(f"derived in {time.time() - t:.0f}s; issues {d.issues}")
for n, r in parameterize(d, opt).items():
    print(f"  {n:12s} init {r.init_std}  lr {r.lr}")
print("propagation:", d.assumptions.propagation)
print("under_read:", {k: (v.kind, v.reason[:300]) for k, v in d.under_read.items()})
print("capped:", d.capped_shares)
a, scales, factors, graph = d.assumptions, d.scales, d.evaluated_factors, d.graph
ctx, fwd, change, streams = solve._sweep(graph, scales, a, factors)
acts = solve._activations(a, fwd, change)
grad, _ = solve._backward(graph, acts, scales, ctx)
init = {n: replace(s, grown=None) for n, s in scales.items()}
at_init, _ = solve._backward(graph, acts, init, ctx)
(use,) = [o for o in graph.ops if o.param is not None and o.param.name == name]
own = {**scales, name: init[name]}
own_off, _ = solve._backward(graph, acts, own, ctx)
print("scales of", name, scales[name])
for label, g_at in (("trained", grad), ("init", at_init)):
    seeds = {}
    for v in graph.ops:
        if v.param is use.param and g_at[v.output] is not None:
            gx = rules.member_backward(v, [acts[t] for t in v.inputs], g_at[v.output], init[v.param.name],
                                       ctx.factor(v) if v.has_factor else None, a)
            if gx is not None:
                seeds.setdefault(v.inputs[0], []).append(gx)
    print(f"seed ({label} g at {use.output.name}: {g_at[use.output]}):", {t.name: [str(x) for x in s]
                                                                        for t, s in seeds.items()})
    through = solve._backward(graph, acts, scales, ctx, seeds)[0]
    through0 = solve._backward(graph, acts, init, ctx, seeds)[0]
    for o in graph.ops:
        if o.param is not None and scales[o.param.name].mu is not None:
            t_ = o.output
            print(f"  {o.param.name:12s} through {through[t_]} | through0 {through0[t_]} | grad {grad[t_]} | "
                  f"init {at_init[t_]} | own-off {own_off[t_]}")
for p in provenance.built_parts(d):
    print(p, "| settled", p.settled, "| capped", p.capped, "| nested", p.nested, "| bounded", p.bounded,
          "| truncated", p.truncated)
