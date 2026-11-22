"""Step 1: the captured MLP-Adam solve 0 equals the checked-in fixture; our union lex max equals the engine's point."""
import time
from fractions import Fraction as F
import data, nlp

for name in ("MlpAdam", "MlpSgd", "MlpMuon"):
    cap, lean = data.load_json(name)[0], data.load_lean(name)
    same = dict(rows=cap["rows"] == lean["rows"], base=cap["n_engine_rows"] == lean["base_row_count"],
                order=cap["order"] == lean["order"], disj=cap["disjunctions"] == lean["disjunctions"],
                point=cap["point"] == lean["point"], names=cap["names"] == lean["names"],
                pins=sorted(cap["pins"]) == lean["pins"])
    print(name, "capture == fixture:", same, "rows", len(cap["rows"]), "base", cap["base_row_count"],
          "engine rows", cap["n_engine_rows"], "disj arms", [len(a) for a in cap["disjunctions"]])
    assert all(same.values())
    p = data.problem(cap)
    t = time.time()
    res = p.union(p.b0)
    nominal = [cap["point"][i] for i in p.order]
    print("  union lex max", [str(v) for v in res["vals"]], "chosen", res["chosen"], "== engine:", res["vals"] == nominal,
          f"{time.time()-t:.2f}s", dict(nlp.COUNT))
    assert res["vals"] == nominal
    stab = list(range(p.stab))
    st, vals, x, _ = nlp.cold(p.n, p.A, p.b0, stab, p.order)
    print("  stability-only lex max == engine:", vals == nominal, "(the engine's own call: enforced =", cap["enforced"], ")")
    print("  order", [cap["names"][i] for i in p.order])
