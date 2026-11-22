"""Union-valid stage duals for the engine's OWN final problems (rows + stability disjunctions), from
`Derivation.certificates` (no `solver_certificates.capture`): lexonly2.py <v41|llama:dense>"""
import sys, os, time, json, resource
from fractions import Fraction
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, "/home/user/Tensor-Engine")
import torch; torch.set_num_threads(2)
from tensor_engine import ADAM, derive_for, trace, uniqueness
from tensor_engine import lp as lpmod
which = sys.argv[1]
OUT = os.path.dirname(os.path.abspath(__file__))
if which == "v41":
    from experiments.models.frontier import REPLICAS
    rep = REPLICAS["deepseek_v41"]; torch.manual_seed(0)
    g = trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"}, axes=rep.trace_axes).graph
else:
    from experiments.demos.predictions import TRACE_SEQ, proxy_config
    from experiments.release import arms
    cfg = proxy_config(which.split(":")[1], seq=TRACE_SEQ); key = arms._engine_key(cfg)
    builder, example = arms._builders(key); batch, tokens = key[8]
    g = trace(builder, example, None, {"idx": "BT"}, axes=dict(key[7]), scale_bases={"batch": batch, "tokens": tokens}).graph
R = {"model": which, "solves": []}
def dump():
    R["rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    json.dump(R, open(f"{OUT}/lexonly2_{which.replace(':','_')}.json", "w"), indent=1, default=str)
t = time.perf_counter(); d = derive_for(g, ADAM); R["derive_s"] = round(time.perf_counter() - t, 1); dump()
for c in d.certificates:
    if not isinstance(c, lpmod.SearchCertificate): continue
    leaves = []
    def walk(n):
        if n.leaf is not None: leaves.append(n.leaf)
        for k in n.children: walk(k)
    walk(c.tree)
    win = next((l for l in leaves if not l.infeasible and c.result is not None and all(l.point[i] == c.result[i] for i in c.objectives)), None)
    if win is None:
        R["solves"].append(dict(label=c.label, error="no winning leaf")); dump(); continue
    cert = lpmod.Certificate(label=c.label, names=c.names, whys=c.whys, rows=list(c.rows), pins=sorted(c.pin_values), point=list(c.result),
                             steps=[], disjunctions=c.disjunctions, objectives=list(c.objectives), pin_values=dict(c.pin_values), base_row_count=len(c.rows))
    x = cert.point
    tight = sum(1 for f, b in cert.rows if sum(cf * x[i] for i, cf in f.items()) == b)
    space = uniqueness.Space(cert); order = list(c.objectives)
    t = time.perf_counter(); supp, used, cum, splits, err = [], set(), [], [0], None
    def rows_of(p, out):
        if p[0] in ("leaf", "empty"): out.update(p[1])
        else:
            splits[0] += 1
            for ch in p[2]: rows_of(ch, out)
        return out
    for j, tv in enumerate(order):
        try:
            p = space.prove({tv: Fraction(1)}, tuple(order[:j]))
        except Exception as e:
            err = f"stage {j}: {type(e).__name__}: {str(e)[:200]}"; break
        s = rows_of(p, set()); supp.append(len(s)); used |= s; cum.append(len(used))
    q = lambda xs, f: xs[int(f * (len(xs) - 1))] if xs else None
    R["solves"].append(dict(label=c.label, rows=len(cert.rows), n=len(cert.names), objectives=len(order), pins=len(cert.pins), disj=len(cert.disjunctions),
                            search_nodes=len(leaves), tight=tight, lex_s=round(time.perf_counter() - t, 2), lps=space.lps, proofs_with_split=splits[0],
                            support_min=min(supp, default=None), support_median=q(sorted(supp), .5), support_max=max(supp, default=None), support_sum=sum(supp),
                            union_rows=len(used), cumulative_at_quartiles=[q(cum, f) for f in (0, .25, .5, .75, 1)], error=err))
    dump()
dump(); print(json.dumps(R, indent=1))
