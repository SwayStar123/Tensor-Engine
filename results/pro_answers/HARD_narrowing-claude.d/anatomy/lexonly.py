"""Union-valid lexicographic stage duals (`Uniqueness.lex` only) on V4.1: capture + certify + Space.prove per objective."""
import sys, os, time, json, resource
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, "/home/user/Tensor-Engine")
import torch; torch.set_num_threads(2)
from tensor_engine import ADAM, derive_for, trace, uniqueness
from tensor_engine.claims import solver_certificates as sc
from experiments.models.frontier import REPLICAS
OUT = os.path.dirname(os.path.abspath(__file__))
rep = REPLICAS["deepseek_v41"]; torch.manual_seed(0)
tr = trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"}, axes=rep.trace_axes)
R = {}
def dump(): 
    R["rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    json.dump(R, open(OUT + "/lexonly_v41.json", "w"), indent=1, default=str)
t = time.perf_counter(); calls = sc.capture(lambda: derive_for(tr.graph, ADAM)); R["capture_s"] = round(time.perf_counter() - t, 1)
R["calls"] = [dict(axis=str(c.axis), rows=len(c.rows), vars=len(c.variables), order=len(c.order), pins=len(c.pinned), desiderata=len(c.desiderata),
                   multi=sum(len(x.alternatives) > 1 for x in c.desiderata)) for c in calls]; dump()
R["solves"] = []
for k, c in enumerate(calls):
    t = time.perf_counter()
    try:
        cert = sc.certify(c, f"lp{k}")
    except Exception as e:
        R["solves"].append(dict(axis=str(c.axis), certify_error=f"{type(e).__name__}: {str(e)[:300]}")); dump(); continue
    tc = time.perf_counter() - t
    x = cert.point
    tight = sum(1 for f, b in cert.rows if sum(cf * x[i] for i, cf in f.items()) == b)
    space = uniqueness.Space(cert); order = cert.order
    t = time.perf_counter(); supp, splits, rows_used, cum = [], 0, set(), []
    def walk(p, out):
        global splits
        if p[0] in ("leaf", "empty"): out.update(p[1])
        else:
            splits += 1
            for ch in p[2]: walk(ch, out)
        return out
    err = None
    for j, tvar in enumerate(order):
        try:
            p = space.prove({tvar: 1 if False else __import__("fractions").Fraction(1)}, tuple(order[:j]))
        except Exception as e:
            err = f"stage {j}: {type(e).__name__}: {str(e)[:200]}"; break
        s = walk(p, set()); supp.append(len(s)); rows_used |= s; cum.append(len(rows_used))
    R["solves"].append(dict(axis=str(c.axis), certify_s=round(tc, 2), lex_s=round(time.perf_counter() - t, 2), rows=len(cert.rows), base=cert.base_row_count, n=len(cert.names),
                            objectives=len(order), disj=len(cert.disjunctions), tight=tight, lps=space.lps, splits=splits, support_min=min(supp, default=None), support_max=max(supp, default=None),
                            support_sum=sum(supp), union_rows=len(rows_used), cum_quartiles=[cum[i] for i in (0, len(cum)//4, len(cum)//2, 3*len(cum)//4, len(cum)-1)] if cum else [], error=err))
    dump()
dump(); print(json.dumps(R, indent=1)[:4000])
