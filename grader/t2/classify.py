"""Memo / cache attributes and private attributes (except Mono._powers) (internal state the recorder walked, not results) are dropped before comparing.
Classify VALUES differences between two recordings: 'order-only' if equal after sorting every dict's items, else
'value'; for value diffs, print the first differing leaf. classify.py dirA dirB."""
import glob, json, sys
def load(d):
    out = {}
    for p in glob.glob(f"{d}/gw*.jsonl"):
        for line in open(p):
            r = json.loads(line)
            if r["when"] == "call": out[r["test"]] = r
    return out
def norm(x):
    if isinstance(x, dict):
        if set(x) == {"D"}: return {"D": sorted(([norm(k), norm(v)] for k, v in x["D"]), key=json.dumps)}
        return {k: norm(v) for k, v in x.items() if "cache" not in k and "memo" not in k
                and (not k.startswith("_") or k == "_powers")}
    if isinstance(x, list): return [norm(v) for v in x]
    return x
def first(a, b, path=""):
    if type(a) != type(b): return path, a, b
    if isinstance(a, dict):
        for k in sorted(a.keys() | b.keys()):
            if a.get(k) != b.get(k): return first(a.get(k), b.get(k), f"{path}.{k}")
    if isinstance(a, list):
        if len(a) != len(b): return path + f"[len {len(a)} vs {len(b)}]", a[:2], b[:2]
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y: return first(x, y, f"{path}[{i}]")
    return path, a, b
A, B = load(sys.argv[1]), load(sys.argv[2])
order, value = [], []
for t in sorted(A.keys() & B.keys()):
    if A[t]["outcome"] != B[t]["outcome"] or A[t]["calls"] == B[t]["calls"]: continue
    ca, cb = norm(A[t]["calls"]), norm(B[t]["calls"])
    (order if ca == cb else value).append(t)
print(f"order-only {len(order)}  value {len(value)}  (tests with equal outcome and differing records)")
for t in value:
    ca, cb = norm(A[t]["calls"]), norm(B[t]["calls"])
    i = next((i for i, (x, y) in enumerate(zip(ca, cb)) if x != y), None)
    if i is None: print("VALUE", t, f"call count {len(ca)} vs {len(cb)}"); continue
    p, x, y = first(ca[i], cb[i])
    print("VALUE", t, i, ca[i][0], p, "|", json.dumps(x)[:150], "->", json.dumps(y)[:150])
