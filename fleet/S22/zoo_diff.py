"""Compare zoo_core.json with zoo_nocore.json: every no-core result must be a refusal naming the core, or the same /
a more conservative answer that states UNAVAILABLE."""
import json
import sys
from pathlib import Path

here = Path(__file__).parent
a, b = (json.loads((here / f).read_text()) for f in ("zoo_core.json", "zoo_nocore.json"))
assert a["core"] and not b["core"]
NAME = "verified core"
for key in sorted(k for k in a if "/" in k):
    c, n = a[key], b[key]
    if "params" not in c:
        print(key, "| with core:", str(c)[:160])
        continue
    if c["warned"] or c["unavailable_stated"]:
        print(key, "| FINDING: with-core run warned/stated unavailable")
    if "params" not in n:
        text = str(n.get("build") or n.get("derive") or n)
        print(key, "| refusal", "names core" if NAME in text else "FINDING: does NOT name the core", "|", text[:130])
        continue
    notes = []
    if not n["unavailable_stated"] or n["warned"] != 1:
        notes.append("FINDING: missing statement/warning")
    for name, p in c["params"].items():
        q = n["params"][name]
        diff = {k: (p[k], q[k]) for k in ("sigma", "mu", "grad", "structure") if p[k] != q[k]}
        if diff:
            notes.append(f"{name}: {diff}")
    if c["factors"] != n["factors"]:
        notes.append("factors differ")
    if c["forward"] != n["forward"]:
        notes.append("forward differ")
    cr, nr = c["rules"], n["rules"]
    if "refused" in nr:
        notes.append("rules refused: " + ("names core" if NAME in nr["refused"] else "FINDING no core named") )
    elif "refused" in cr:
        notes.append("FINDING: rules without core but refused with it: " + cr["refused"][:200])
    else:
        for name in cr:
            d = {k: (cr[name][k], nr[name][k]) for k in cr[name] if cr[name][k] != nr[name][k]}
            if d:
                notes.append(f"rule {name}: {d}")
    print(key, "| derived |", "; ".join(notes) or "identical coefficients")
