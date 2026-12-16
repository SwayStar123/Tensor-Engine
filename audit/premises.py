"""Audit: gpt's strict certificate reports: per coefficient its solve axis, value, verdict, claims and premises."""
import pickle, sys
from collections import Counter
from tensor_engine import certificate
from tools.cert_whatif import emit

em = emit("gpt")
reports = certificate.check(em)
pickle.dump(em, open("/tmp/claude-0/s/828641313035/scratchpad/gpt_emitted.pkl", "wb"))
prem, claims, rows = Counter(), Counter(), []
for k, (e, r) in enumerate(zip(em, reports)):
    axis = next(l for l in e.text.splitlines() if l.startswith("axis "))
    for i, val in e.solution.items():
        v = e.variables[i]
        c, p = r.reads.get(v, ((), ()))
        rows.append((k, axis, str(v), val, r.verdicts[v], r.justified.get(v, ""), c, p))
        prem.update(set(p)); claims.update(set(c))
print("solves", len(em), "coefficients", len(rows))
for row in rows:
    print(f"solve{row[0]} {row[1]} {row[2]} = {row[3]} {row[4]} {row[5]} claims={len(row[6])} premises={len(row[7])}")
print("stated (solve0):", reports[0].stated)
print("PREMISES (coefficients using each):")
for p, n in prem.most_common(): print(f"  {n:3d}  {p}")
print("CLAIMS:")
for p, n in claims.most_common(): print(f"  {n:3d}  {p}")
