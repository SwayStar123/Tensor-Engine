import json, sys, glob
base = json.load(open(sys.argv[1]))
for f in sys.argv[2:]:
    o = json.load(open(f))
    if o["outcome"] != "ok":
        print(o["mode"], "->", o["outcome"][:200])
        continue
    diff = {k: sorted(n for n in base[k] if o[k].get(n) != base[k][n]) for k in ("sigma", "mu", "grad", "factors")}
    print(o["mode"], "| moved sigma", len(diff["sigma"]), "mu", len(diff["mu"]), "alpha", len(diff["factors"]), "grad", len(diff["grad"]),
          "| solves", base["solves"], "->", o["solves"], "same solve signature:", base["solve_sig"] == o["solve_sig"],
          "| resweeps in settle", o["log"].get("abo.resweep.settle", 0), "violated", o["log"].get("violates.nonempty", 0))
    for k in ("sigma", "mu", "factors"):
        for n in diff[k][:4]:
            print("    ", k, n, base[k][n], "->", o[k][n])
