"""Show the first differing leaf between two recordings for one test: diffcall.py dirA dirB testid [n]."""
import glob, json, sys
def load(d, test):
    for p in glob.glob(f"{d}/gw*.jsonl"):
        for line in open(p):
            if test in line[:400]:
                r = json.loads(line)
                if r["test"] == test and r["when"] == "call": return r
def first(a, b, path=""):
    if type(a) != type(b): return path, a, b
    if isinstance(a, dict):
        for k in a.keys() | b.keys():
            if a.get(k) != b.get(k): return first(a.get(k), b.get(k), f"{path}.{k}")
    if isinstance(a, list):
        if len(a) != len(b): return path + f"[len {len(a)} vs {len(b)}]", a[:3], b[:3]
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y: return first(x, y, f"{path}[{i}]")
    return path, a, b
A, B = load(sys.argv[1], sys.argv[3]), load(sys.argv[2], sys.argv[3])
diffs = [i for i, (x, y) in enumerate(zip(A["calls"], B["calls"])) if x != y]
print(len(diffs), "differing calls of", len(A["calls"]))
for i in diffs[: int(sys.argv[4]) if len(sys.argv) > 4 else 2]:
    p, x, y = first(A["calls"][i], B["calls"][i])
    print(i, A["calls"][i][0], p); print("  A:", json.dumps(x)[:300]); print("  B:", json.dumps(y)[:300])
