"""Instrumented derive: measure.py <model> [--uniq]. Models: mlp, grid:<name>:<opt>, llama:<variant>, v41, kimi_k3."""
import sys, os, time, json, resource, threading
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, "/home/user/Tensor-Engine")
from collections import Counter
from types import SimpleNamespace
from fractions import Fraction
import torch
torch.set_num_threads(2)
from tensor_engine import solve, desiderata, ADAM, MultiplierFree, derive_for, parameterize, trace
from tensor_engine import lp as lpmod
from tensor_engine.verification import counts, Level

which = sys.argv[1]
OUT = os.path.dirname(os.path.abspath(__file__))
S = {"axis_calls": [], "lex": Counter(), "split_nodes": 0, "fn": Counter(), "t": Counter()}

def wrap(mod, name, key=None, timed=False):
    orig = getattr(mod, name)
    def w(*a, **k):
        S["fn"][key or name] += 1
        if not timed:
            return orig(*a, **k)
        t = time.perf_counter()
        try:
            return orig(*a, **k)
        finally:
            S["t"][key or name] += time.perf_counter() - t
    setattr(mod, name, w)
    return orig

orig_axis = solve._solve_axis_unlogged
def axis_w(rows, variables, order, axis, pinned, des=()):
    t = time.perf_counter(); lex0 = S["lex"]["calls"]; sp0 = S["split_nodes"]
    out = "ok"
    try:
        return orig_axis(rows, variables, order, axis, pinned, des)
    except Exception as e:
        out = type(e).__name__; raise
    finally:
        multi = [d for d in des if len(d.alternatives) > 1]
        S["axis_calls"].append(dict(axis=str(axis), rows=len(rows), vars=len(variables), order=len(order),
            stages=sum(1 for v in order if v not in pinned), pins=len(pinned), plain=len(des) - len(multi),
            groups=len(multi), alts=sum(len(d.alternatives) for d in multi), probing=bool(solve.probing.get()),
            certifying=solve._solve_certificates.get() is not None, lex=S["lex"]["calls"] - lex0,
            nodes=S["split_nodes"] - sp0, out=out, s=round(time.perf_counter() - t, 4)))
solve._solve_axis_unlogged = axis_w
orig_lex = solve._lexicographic_solve
def lex_w(rows, variables, order, axis, pinned, *a, **k):
    S["lex"]["calls"] += 1; S["lex"]["stages"] += sum(1 for v in order if v not in pinned)
    S["lex"]["maxrows"] = max(S["lex"]["maxrows"], len(rows)); S["lex"]["maxvars"] = max(S["lex"]["maxvars"], len(variables))
    t = time.perf_counter()
    try:
        return orig_lex(rows, variables, order, axis, pinned, *a, **k)
    finally:
        S["t"]["lex"] += time.perf_counter() - t
solve._lexicographic_solve = lex_w
orig_split = desiderata.split
def split_w(*a, **k):
    S["split_nodes"] += 1
    return orig_split(*a, **k)
desiderata.split = split_w
for n in ("_solve", "_solve_rows", "_derive_with", "_build_rows", "_derive", "_couplings", "_order_choices",
          "_check_previous_solve", "_evaluated", "derive_uncertified", "_float_held", "_cone_family", "eps_sized_for",
          "_at_other_scale", "_sampled_readers", "_pruned"):
    if hasattr(solve, n):
        wrap(solve, n)
wrap(solve, "_certify_branches", timed=True)
wrap(solve, "exact_dual", timed=True); wrap(solve, "rational_point", timed=True); wrap(solve, "verify_certificate", timed=True)

def peak():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)

def build():
    if which == "mlp":
        from tensor_engine.model_zoo import models as M
        return M.mlp(), None
    if which.startswith("grid:"):
        from tests.derivation_grid import GRAPHS
        return GRAPHS[which.split(":")[1]](), None
    if which.startswith("llama:"):
        from experiments.demos.predictions import TRACE_SEQ, proxy_config
        from experiments.release import arms
        cfg = proxy_config(which.split(":")[1], seq=TRACE_SEQ)
        key = arms._engine_key(cfg)
        builder, example = arms._builders(key)
        batch, tokens = key[8]
        tr = trace(builder, example, None, {"idx": "BT"}, axes=dict(key[7]), scale_bases={"batch": batch, "tokens": tokens})
        return tr.graph, "engine_training"
    from experiments.models.frontier import REPLICAS
    rep = REPLICAS["deepseek_v41" if which == "v41" else which]
    torch.manual_seed(0)
    tr = trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"},
               axes=rep.trace_axes)
    return tr.graph, "engine_training"

def optimizer():
    if which.startswith("grid:") and len(which.split(":")) > 2:
        sys.path.insert(0, "/home/user/Tensor-Engine/tools")
        from tools.behaviour_dump import _optimizers
        return _optimizers()[which.split(":")[2]]
    return ADAM

R = {"model": which}
t0 = time.perf_counter()
graph, training = build()
R["trace_s"] = round(time.perf_counter() - t0, 2); R["rss_after_trace_mb"] = peak()
R["graph"] = dict(ops=len(graph.ops), tensors=len(graph.tensors), params=len(graph.params),
                  kinds=dict(Counter(op.kind for op in graph.ops)))
opt = optimizer()
t0 = time.perf_counter()
err = None
with solve.solve_log() as slog, solve.row_log(lambda op, direction, *args: SimpleNamespace(ctx=args[-1])) as rlog:
    try:
        d = derive_for(graph, opt)
    except Exception as e:
        err = e
R["derive_s"] = round(time.perf_counter() - t0, 2); R["rss_after_derive_mb"] = peak()
R["fn_calls"] = dict(S["fn"]); R["fn_seconds"] = {k: round(v, 2) for k, v in S["t"].items()}
R["lex"] = dict(S["lex"]); R["split_nodes"] = S["split_nodes"]
ac = S["axis_calls"]
R["axis_calls_total"] = len(ac)
R["axis_calls_probing"] = sum(c["probing"] for c in ac)
R["axis_calls_by_out"] = dict(Counter(c["out"] for c in ac))
R["axis_calls_by_axis"] = dict(Counter(c["axis"] for c in ac))
R["axis_seconds"] = round(sum(c["s"] for c in ac), 2)
def agg(key):
    xs = [c[key] for c in ac]
    return dict(min=min(xs), max=max(xs), sum=sum(xs)) if xs else {}
R["axis_calls_agg"] = {k: agg(k) for k in ("rows", "vars", "order", "stages", "pins", "plain", "groups", "alts", "lex", "nodes")}
R["axis_calls"] = ac if len(ac) <= 400 else ac[:100] + ac[-100:]
if err is not None:
    R["error"] = f"{type(err).__name__}: {str(err)[:2000]}"
    json.dump(R, open(f"{OUT}/raw_{which.replace(':','_')}.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in R.items() if k != "axis_calls"}, indent=1, default=str)); sys.exit(0)

# final-solve log
fin = []
for c in slog.calls:
    multi = [x for x in c.desiderata if len(x.alternatives) > 1]
    b = rlog.builds.get(id(c.rows))
    row = dict(axis=str(c.axis), rows=len(c.rows), vars=len(c.variables), order=len(c.order),
               stages=sum(1 for v in c.order if v not in c.pinned), pins=len(c.pinned),
               pins_in_order=sum(1 for v in c.order if v in c.pinned),
               plain=len(c.desiderata) - len(multi), groups=len(multi), alts=sum(len(x.alternatives) for x in multi),
               var_kinds=dict(Counter(v.kind for v in c.variables)), order_kinds=dict(Counter(v.kind for v in c.order)),
               pin_kinds=dict(Counter(v.kind for v in c.pinned)),
               nnz=sum(len(e.coeffs) for e, _ in c.rows), rowlog=b is not None)
    if b is not None:
        _, sources, calls, pieces = b
        row["rows_by_phase"] = dict(Counter(ph for _, ph, _ in sources))
        row["rows_by_source"] = dict(Counter(("none" if s is None else s.kind) for _, _, s in sources))
        row["rows_by_opkind"] = dict(Counter(("none" if o is None else o.kind) for o, _, _ in sources))
        row["pieces"] = len(pieces)
    fin.append(row)
R["final_solve_calls"] = fin
R["final_log_fixed_point"] = slog.fixed_point is not None
R["rowlog_builds"] = len(rlog.builds)
# certificates
certs = d.certificates
R["certification"] = list(d.certification)
cs = []
for c in certs:
    if isinstance(c, lpmod.Certificate):
        cs.append(dict(kind="lp", label=c.label, rows=len(c.rows), n=len(c.names), steps=len(c.steps), pins=len(c.pins),
                       dual_support=[len(dual) for _, dual in c.steps][:400],
                       disj=len(c.disjunctions or []), base_row_count=getattr(c, "base_row_count", None)))
    else:
        leaves = []
        def walk(n):
            if n.leaf is not None:
                leaves.append(n.leaf)
            return 1 + sum(walk(k) for k in n.children)
        total = walk(c.tree)
        cs.append(dict(kind="search", label=c.label, rows=len(c.rows), n=len(c.names), objectives=len(c.objectives),
                       pins=len(c.pin_values), disj=len(c.disjunctions), alts=sum(len(x) for x in c.disjunctions),
                       nodes=total, leaves=len(leaves), accepted=c.result is not None,
                       leaf_rows=[len(l.rows) for l in leaves][:50], leaf_steps=[len(l.steps) for l in leaves][:50],
                       leaf_infeasible=sum(bool(l.infeasible) for l in leaves),
                       leaf_dual_support=[[len(dd) for _, dd in l.steps] for l in leaves][:8],
                       samples=len(c.samples)))
R["certificates"] = cs
# provenance today
R["stated_n"] = len(d.stated); R["stated_names"] = [s.name for s in d.stated]
R["stated_distinct_names"] = len({s.name for s in d.stated})
R["stated_by_checked"] = dict(Counter(str(getattr(s, "checked", None)) for s in d.stated))
ps = d.param_stated
R["param_stated"] = dict(params=len(ps), total=sum(len(v) for v in ps.values()),
                         distinct=len({s.name for v in ps.values() for s in v}),
                         per_param=dict(min=min(map(len, ps.values()), default=0), max=max(map(len, ps.values()), default=0)),
                         not_in_stated=sorted({s.name for v in ps.values() for s in v} - {s.name for s in d.stated}))
R["claims_read_n"] = len(d.claims_read); R["claims_read"] = sorted(d.claims_read)
R["unresolved"] = [str(x)[:300] for x in d.unresolved]
R["coupled"] = {k: str(v)[:200] for k, v in d.coupled.items()} if d.coupled else {}
for attr in ("enforced", "coupled_unmet", "desiderata_conflicts", "exchanges", "unsettled", "decided", "held", "pruning"):
    v = getattr(d, attr, "n/a")
    try:
        R[f"d_{attr}"] = (len(v) if hasattr(v, "__len__") else str(v)[:300]) if attr != "enforced" else str(v)[:500]
    except Exception as e:
        R[f"d_{attr}"] = repr(e)
if d.pruning is not None:
    R["pruning"] = dict(before=len(d.pruning.before), after=len(d.pruning.after), steps=len(d.pruning.steps),
                        before_alts=sum(len(x.alternatives) for x in d.pruning.before),
                        after_alts=sum(len(x.alternatives) for x in d.pruning.after))
R["envelope_params"] = sum(1 for r in d.params.values() for v in (r.sigma, r.mu) if v is not None and type(v).__name__ == "Envelope")
t0 = time.perf_counter()
ts = None
if training:
    from experiments.release import arms
    ts = arms.engine_training(d)
try:
    rules = parameterize(d, opt, MultiplierFree(), training=ts) if ts is not None else parameterize(d, opt, MultiplierFree())
    R["parameterize_s"] = round(time.perf_counter() - t0, 2)
    R["rules"] = len(rules)
    R["counts"] = counts(rules)
    coeffs = [(n, c, v) for n, r in rules.items() for c, v in r.verification.items()]
    R["coefficients"] = len(coeffs)
    R["coeff_by_field"] = dict(Counter(c for _, c, _ in coeffs))
    R["coeff_by_field_level"] = {f"{c}/{v.level.value}": k for (c, v), k in Counter((c, v) for _, c, v in coeffs).items()} if False else dict(Counter(f"{c}/{v.level.value}" for _, c, v in coeffs))
    R["stated_per_coeff"] = dict(Counter(len(v.stated) for _, _, v in coeffs))
    R["uncredited_per_coeff"] = dict(Counter(len(v.uncredited) for _, _, v in coeffs))
    R["issues_per_coeff"] = dict(Counter(len(v.issues) for _, _, v in coeffs))
    v0 = coeffs[0][2]
    R["charged_stated_names"] = list(v0.stated); R["charged_uncredited"] = list(v0.uncredited)
    R["rule_assumes"] = dict(total=sum(len(r.assumes) for r in rules.values()),
                             distinct=sorted({s.name for r in rules.values() for s in r.assumes}),
                             not_in_d_stated=sorted({s.name for r in rules.values() for s in r.assumes} - {s.name for s in d.stated} - {s.name for v in ps.values() for s in v}))
    R["name_reads"] = sum(len(v.stated) for _, _, v in coeffs)
    R["literal_one_multipliers"] = sum(1 for r in rules.values() if str(r.multiplier) in ("1", "ONE"))
    R["sample_rule"] = {n: {c: str(getattr(r, c)) for c in r.verification} for n, r in list(rules.items())[:3]}
except Exception as e:
    R["parameterize_error"] = f"{type(e).__name__}: {str(e)[:1500]}"
R["rss_final_mb"] = peak()
if "--uniq" in sys.argv:
    t0 = time.perf_counter()
    try:
        u = d.uniqueness()
        R["uniqueness_s"] = round(time.perf_counter() - t0, 2)
        R["uniqueness_type"] = type(u).__name__
        R["uniqueness_solves"] = [dict(type=type(x).__name__, fields=[f for f in getattr(x, "__dataclass_fields__", {})]) for x in u.solves][:3]
        cu = [getattr(x, "certificate", None) for x in u.solves]
        R["uniqueness_certs"] = [None if q is None else dict(fields=[f for f in q.__dataclass_fields__], lex=len(getattr(q, "lex", []) or []), bounds=len(getattr(q, "bounds", []) or []), gauge=len(getattr(q, "gauge", []) or []), lex_support=[len(getattr(b, "dual", {}) or {}) for b in (getattr(q, "lex", []) or [])][:200], lex_fields=[f for f in getattr((getattr(q, "lex", None) or [None])[0], "__dataclass_fields__", {})]) for q in cu]
    except Exception as e:
        R["uniqueness_error"] = f"{type(e).__name__}: {str(e)[:800]}"; R["uniqueness_s"] = round(time.perf_counter() - t0, 2)
    R["rss_after_uniq_mb"] = peak()
json.dump(R, open(f"{OUT}/raw_{which.replace(':','_')}.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in R.items() if k not in ("axis_calls", "stated_names", "claims_read", "charged_stated_names", "charged_uncredited", "certificates")}, indent=1, default=str))
