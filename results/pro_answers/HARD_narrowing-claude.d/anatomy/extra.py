"""Degeneracy / basis / support / per-rule premise numbers: extra.py <mlp|llama:dense|...>"""
import sys, os, time, json, resource
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, "/home/user/Tensor-Engine")
from collections import Counter
from fractions import Fraction
import numpy as np, torch, highspy
torch.set_num_threads(2)
from tensor_engine import solve, ADAM, MultiplierFree, derive_for, parameterize, trace, uniqueness
from tensor_engine import lp as lpmod
from tensor_engine.claims import solver_certificates as sc
which = sys.argv[1]
OUT = os.path.dirname(os.path.abspath(__file__))
CL = {r[0]: r[1] for r in json.load(open(OUT + "/stated_classes.json"))["rows"]}
def cls(name):
    if name in CL: return CL[name]
    for k, v in CL.items():
        if k.endswith("…") and name.startswith(k[:-1].rstrip()): return v
    return "?"
def build():
    if which == "mlp":
        from tensor_engine.model_zoo import models as M
        return M.mlp(), False
    if which.startswith("grid:"):
        from tests.derivation_grid import GRAPHS
        return GRAPHS[which.split(":")[1]](), False
    from experiments.demos.predictions import TRACE_SEQ, proxy_config
    from experiments.release import arms
    cfg = proxy_config(which.split(":")[1], seq=TRACE_SEQ); key = arms._engine_key(cfg)
    builder, example = arms._builders(key); batch, tokens = key[8]
    return trace(builder, example, None, {"idx": "BT"}, axes=dict(key[7]), scale_bases={"batch": batch, "tokens": tokens}).graph, True
graph, rel = build()
R = {"model": which}
from tensor_engine.claims import core as ccore
from tensor_engine.rulelang import semantics as sem
from tensor_engine.claims.core import growing
OCC = []
orig_ru = ccore.read_under
def ru(*regimes, over=None):
    log = solve._row_log.get()
    if log is not None and getattr(log, "building", False) and regimes:
        OCC.append((tuple(r.name for r in regimes), growing(over), over is not None,
                    None if log.op is None else log.op.output.name, None if log.op is None else log.op.kind, log.phase, len(log.rows)))
    return orig_ru(*regimes, over=over)
ccore.read_under = ru; sem.read_under = ru
t = time.perf_counter()
holder = {}
with solve.row_log(lambda op, direction, *args: __import__("types").SimpleNamespace(ctx=args[-1])) as RL:
    calls = sc.capture(lambda: holder.setdefault("d", derive_for(graph, ADAM)))
occ = Counter(); occ_sites = {}
for names, grows, has_over, opn, kind, phase, _ in OCC:
    for nm in names:
        occ_sites.setdefault(nm, set()).add((opn, phase, grows, has_over))
R["under_occurrences_in_builds"] = {nm: dict(sites=len(v), ops=len({x[0] for x in v}), phases=sorted({str(x[1]) for x in v}),
                                             growing=sum(1 for x in v if x[2]), with_over=sum(1 for x in v if x[3]),
                                             kinds=sorted({str(k) for n2, g, h, o, k, ph, _ in OCC if nm in n2}), in_rule_calls=sum(1 for x in v if x[0] is not None)) for nm, v in occ_sites.items()}
R["under_calls_total"] = len(OCC)
R["capture_s"] = round(time.perf_counter() - t, 2); d = holder["d"]
R["captured_calls"] = [dict(axis=str(c.axis), rows=len(c.rows), vars=len(c.variables), order=len(c.order), pins=len(c.pinned),
                            desiderata=len(c.desiderata), requested=len(c.requested), enforced=c.enforced,
                            multi=sum(len(x.alternatives) > 1 for x in c.desiderata), alts=sum(len(x.alternatives) for x in c.desiderata if len(x.alternatives) > 1),
                            fixed_point=c.fixed_point is not None) for c in calls]
t = time.perf_counter(); certs = [sc.certify(c, f"lp{k}") for k, c in enumerate(calls)]; R["certify_s"] = round(time.perf_counter() - t, 2)
t = time.perf_counter(); us = [uniqueness.analyse(c, cert) for c, cert in zip(calls, certs)]; R["analyse_s"] = round(time.perf_counter() - t, 2)
def proof_stats(p, acc):
    if p[0] == "leaf": acc["leaf"] += 1; acc["supp"].append(len(p[1]))
    elif p[0] == "empty": acc["empty"] += 1; acc["supp"].append(len(p[1]))
    else:
        acc["split"] += 1
        for ch in p[2]: proof_stats(ch, acc)
    return acc
R["solves"] = []
for c, cert, u in zip(calls, certs, us):
    n = len(cert.names); rows = cert.rows; x = cert.point
    tight = [r for r, (f, b) in enumerate(rows) if sum(cf * x[i] for i, cf in f.items()) == b]
    Mx = np.zeros((len(tight), n))
    for k, r in enumerate(tight):
        for i, cf in rows[r][0].items(): Mx[k, i] = float(cf)
    rank = int(np.linalg.matrix_rank(Mx)) if tight else 0
    sel_union = set().union(*[set(dd) for _, dd in cert.steps]) if cert.steps else set()
    uc = u.certificate
    lex = [proof_stats(b.proof, Counter(supp=[])) if False else proof_stats(b.proof, {"leaf": 0, "empty": 0, "split": 0, "supp": []}) for b in uc.lex]
    base = cert.base_row_count
    lex_rows = set()
    def rows_of(p, out):
        if p[0] in ("leaf", "empty"): out.update(p[1])
        else:
            for ch in p[2]: rows_of(ch, out)
        return out
    for b in uc.lex: rows_of(b.proof, lex_rows)
    # prefix closure sizes: cumulative union of union-valid supports along the order
    cum, seen = [], set()
    for b in uc.lex:
        seen |= rows_of(b.proof, set()); cum.append(len(seen))
    R["solves"].append(dict(label=cert.label, rows=len(rows), base_row_count=base, n=n, objectives=len(cert.objectives), pins=len(cert.pins),
        disjunctions=len(cert.disjunctions), alts=sum(len(a) for a in cert.disjunctions), frozen_rows=len(cert.frozen),
        tight_rows=len(tight), tight_rank=rank, free_dim_of_face=n - len(cert.pins) - rank,
        selected_dual_support=[len(dd) for _, dd in cert.steps], selected_union_rows=len(sel_union),
        selected_uses_carrier_rows=sum(1 for r in sel_union if base is not None and r >= base),
        lex_leaf=sum(s["leaf"] for s in lex), lex_empty=sum(s["empty"] for s in lex), lex_split=sum(s["split"] for s in lex),
        lex_bounds_with_split=sum(1 for s in lex if s["split"]), lex_support=[sum(s["supp"]) for s in lex],
        lex_union_rows=len(lex_rows), lex_cumulative_support=cum,
        determined=len(u.determined), pivots=len(u.pivots), gauge=len(uc.gauge), rigid=len(u.rigid), tradeoffs=len(uc.tradeoffs),
        whys_top=Counter(str(cert.whys[r]).split(" of ")[0][:40] for r in lex_rows).most_common(8)))
# does HiGHS expose a basis on this LP?
c = calls[0]; index = {v: i for i, v in enumerate(c.variables)}
ex = sc._exact_rows(c, index)
poly = lpmod.Polyhedron(ex, len(c.variables))
t = time.perf_counter(); res = poly.maximize({index[c.order[0]]: 1.0}, {index[v]: x for v, x in c.pinned.items() if v in index}); R["one_lp_s"] = round(time.perf_counter() - t, 4)
m = lpmod._one_shot(); b = m.getBasis()
R["highs_basis"] = dict(valid=bool(b.valid), col_basic=sum(1 for s in b.col_status if s == highspy.HighsBasisStatus.kBasic),
                        row_basic=sum(1 for s in b.row_status if s == highspy.HighsBasisStatus.kBasic), cols=len(b.col_status), rows=len(b.row_status),
                        row_nonbasic=sum(1 for s in b.row_status if s != highspy.HighsBasisStatus.kBasic))
# per-rule premises today
ts = None
if rel:
    from experiments.release import arms
    ts = arms.engine_training(d)
rules = parameterize(d, ADAM, MultiplierFree(), training=ts) if ts is not None else parameterize(d, ADAM, MultiplierFree())
dn = [s.name for s in d.stated]
pn = {n: [s.name for s in v] for n, v in d.param_stated.items()}
inparam = set().union(*map(set, pn.values())) if pn else set()
R["d_stated_by_class"] = dict(Counter(cls(n) for n in dn))
R["d_stated_only_global"] = sorted(set(dn) - inparam)
R["d_stated_only_global_by_class"] = dict(Counter(cls(n) for n in set(dn) - inparam))
allc = [s.name for s in next(iter(rules.values())).verification and []] 
charged = list(next(iter(rules.values())).verification["multiplier"].stated)
R["charged_n"] = len(charged); R["charged_by_class"] = dict(Counter(cls(n) for n in charged))
R["charged_class_of"] = {n: cls(n) for n in charged}
per_rule = {n: [s.name for s in r.assumes] for n, r in rules.items()}
R["rule_assumes_len"] = dict(Counter(len(v) for v in per_rule.values()))
ncoef = {n: len(r.verification) for n, r in rules.items()}
R["name_reads_today"] = sum(len(charged) * k for k in ncoef.values())
R["name_reads_if_rule_assumes_only"] = sum(len(per_rule[n]) * ncoef[n] for n in rules)
R["name_reads_if_rule_assumes_plus_global"] = sum(len(set(per_rule[n]) | (set(dn) - inparam)) * ncoef[n] for n in rules)
# field scoping guess: SDE/REN names only on lr/eps/wd/clocks; clocks only SDE names
def scoped(n, c):
    names = set(per_rule[n]) | (set(dn) - inparam)
    k = 0
    for nm in names:
        cl = cls(nm)
        if c in ("one_minus_beta1", "one_minus_beta2") and cl not in ("SDE", "GS", "IN"): continue
        if c in ("multiplier", "init_std") and cl in ("SDE", "REN"): continue
        k += 1
    return k
R["name_reads_if_also_field_scoped"] = sum(scoped(n, c) for n, r in rules.items() for c in r.verification)
R["rule_names_frequency"] = Counter(nm for v in per_rule.values() for nm in v).most_common()
R["rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
json.dump(R, open(f"{OUT}/extra_{which.replace(':','_')}.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in R.items() if k not in ("charged_class_of",)}, indent=1, default=str)[:9000])
