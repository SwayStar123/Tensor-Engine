import json, sys, collections, glob
def load(prefix_files, tree):
    d = {}
    for f in prefix_files:
        try: d.update(json.load(open(f.replace("TREE", tree))))
        except Exception as e: print("missing", f.replace("TREE", tree), e, file=sys.stderr)
    return d
files = sys.argv[1:]
a, b = load(files, "master"), load(files, "pr")
rel = lambda x, y: abs(x - y) / max(abs(x), abs(y), 1e-300)
new, fixed, chg, same, both = collections.defaultdict(list), [], collections.defaultdict(list), 0, 0
for k in a:
    if k not in b: continue
    x, y = a[k], b[k]; m, o, bs, dn = k.split("|")
    if x["ok"] and not y["ok"]: new[(o, y["msg"][:95])].append(m + "/" + bs + "/" + dn)
    elif not x["ok"] and y["ok"]: fixed.append((k, x["msg"][:100]))
    elif not x["ok"]: both += 1
    else:
        worst = 0; wk = None
        for p in x["params"]:
            py = y["params"].get(p)
            if py is None: worst = 9; wk = (p, "missing"); continue
            for f in ("gain", "fro", "shared", "action_ratio"):
                u, v = x["params"][p][f], py[f]
                if u is None or v is None: continue
                if rel(u, v) > worst: worst, wk = rel(u, v), (p, f, u, v)
        if worst > 1e-6: chg[o].append((worst, k, wk))
        else: same += 1
print(f"compared {len(set(a) & set(b))}: identical {same}, both raise {both}, derived->raise {sum(map(len, new.values()))}, raise->derive {len(fixed)}, changed {sum(map(len, chg.values()))}")
print("\n(a) derived on master, now raise: optimizer | message | n | models")
for (o, msg), ms in sorted(new.items()): print(f"  {o} | {msg} | {len(ms)} | {sorted(set(m.split('/')[0] for m in ms))}")
print("\n(c) raised on master, now derive:", fixed)
print("\n(b) changed >1e-6 (per optimizer: n configs, median/max worst relative change, max example)")
for o, l in sorted(chg.items()):
    l.sort(); w = [x[0] for x in l]
    print(f"  {o}: n={len(l)} median={w[len(w)//2]:.3g} max={w[-1]:.3g} at {l[-1][1]} {l[-1][2]}")
