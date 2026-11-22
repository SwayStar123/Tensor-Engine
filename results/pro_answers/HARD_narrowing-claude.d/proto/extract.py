"""Capture solves from the engine (read-only import) and dump them as exact JSON. Usage: extract.py NAME..."""
import json, sys, time, os
from fractions import Fraction
REPO = "/home/user/Tensor-Engine"
sys.path.insert(0, REPO)
os.environ.setdefault("OMP_NUM_THREADS", "2")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)

def q(x): return str(Fraction(x))
def row(r): return [{str(i): q(c) for i, c in r[0].items()}, q(r[1])]

def dump(name):
    from tools import solver_certificates as sc
    t = time.time()
    desc, d, calls, certs = sc.certificates(name)
    t1 = time.time() - t
    us = sc.uniqueness(name)
    out = []
    for k, (call, cert, u) in enumerate(zip(calls, certs, us)):
        out.append(dict(
            name=name, solve=k, description=desc, axis=str(call.axis), enforced=call.enforced,
            requested=len(call.requested), names=cert.names, whys=cert.whys,
            rows=[row(r) for r in cert.rows], base_row_count=cert.base_row_count,
            n_engine_rows=len(call.rows), pins={str(i): q(v) for i, v in cert.pin_values.items()},
            order=cert.order, objectives=cert.objectives, point=[q(v) for v in cert.point],
            steps=[[t_, {str(i): q(c) for i, c in y.items()}] for t_, y in cert.steps],
            disjunctions=[[row(r) for r in alts] for alts in cert.disjunctions],
            disjunction_whys=cert.disjunction_whys, levels=[q(l) for l in cert.levels],
            frozen=cert.frozen, loss=cert.loss,
            lex=[dict(form={str(i): q(c) for i, c in b.form.items()}, extra=list(b.extra), proof=repr(b.proof))
                 for b in getattr(u, "lex", [])],
            pivots=list(getattr(u, "pivots", [])),
        ))
    json.dump(out, open(os.path.join(OUT, name + ".json"), "w"))
    print(name, "solves", len(out), "derive+certify s", round(t1, 1), "uniq s", round(time.time() - t - t1, 1),
          [(len(o["names"]), len(o["rows"]), len(o["disjunctions"]), len(o["order"]), len(o["pins"]), o["enforced"]) for o in out], flush=True)

for n in sys.argv[1:]:
    dump(n)
