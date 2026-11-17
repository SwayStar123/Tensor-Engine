import json, glob, sys
rs = [json.loads(l) for f in glob.glob("breakit297/out_*.jsonl") for l in open(f)]
rs.sort(key=lambda r: r.get("i", -1))
mode = sys.argv[1] if len(sys.argv) > 1 else "all"
for r in rs:
    if "error" in r: print(r["name"], r["error"]); continue
    hdr = f"{r['name']} reps={r['reps']} rate={r['rate']:.3f}"
    print(hdr)
    for q in r["rows"]:
        if q["mc"] is None: continue
        if mode == "fail" and not q["fail"]: continue
        print(f"   {q['q']:16s} eng={q['eng']:.5g} mc={q['mc']:.5g}±{q['se']:.2g} rel={q['rel']:+.3f} {'FAIL' if q['fail'] else 'ok'} {q.get('note','')}")
    for k, v in r["errors"].items():
        if k in ("muon", "polar", "p.5", "p-.5", "spectrum", "band") and (k == "spectrum" or mode != "fail" or True):
            if k=="spectrum" or True: print(f"   REFUSED {k}: {v}")
