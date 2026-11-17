import json, sys
a = json.load(open("regress_sweep_master.json")); b = json.load(open("regress_sweep_pr.json"))
keys = [k for k in a if k in b]
rel = lambda x, y: abs(x - y) / max(abs(x), abs(y), 1e-300)
newraise, changed, fixed, same_err, same = [], [], [], 0, 0
for k in keys:
    x, y = a[k], b[k]
    if x["ok"] and not y["ok"]: newraise.append((k, y["err"], y["msg"]))
    elif not x["ok"] and y["ok"]: fixed.append((k, x["err"], x["msg"]))
    elif not x["ok"]: same_err += 1; 
    else:
        diffs = []
        for p in sorted(set(x["params"]) | set(y["params"])):
            px, py = x["params"].get(p), y["params"].get(p)
            if px is None or py is None: diffs.append((p, "missing", px, py)); continue
            for f in ("gain", "fro", "shared", "action_ratio", "lr"):
                u, v = px[f], py[f]
                if u is None or v is None:
                    if u != v: diffs.append((p, f, u, v))
                elif rel(u, v) > 1e-6: diffs.append((p, f, u, v, rel(u, v)))
            if px["transform"] != py["transform"]: diffs.append((p, "transform", px["transform"], py["transform"]))
        sd = (set(x["stated"]), set(y["stated"]))
        if sd[0] != sd[1]: diffs.append(("stated", "-" + str(sorted(sd[0] - sd[1])), "+" + str(sorted(sd[1] - sd[0]))))
        if diffs: changed.append((k, diffs))
        else: same += 1
print(f"configs compared {len(keys)}; identical {same}; same error both {same_err}; derived->raise {len(newraise)}; changed {len(changed)}; raise->derive {len(fixed)}")
print("\n=== (a) derived on master, now raise ===")
for k, e, m in newraise: print(k, "|", e, "|", m[:200])
print("\n=== (b) changed numbers/stated ===")
for k, d in changed:
    print(k)
    for t in d[:12]: print("    ", t)
    if len(d) > 12: print("     ...", len(d) - 12, "more")
print("\n=== (c) raise on master, derive now ===")
for k, e, m in fixed: print(k, "|", e, "|", m[:200])
