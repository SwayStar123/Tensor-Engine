"""Rows of a cached mutant certificate that bound named variables, with their why lines and the point's values."""
import pickle, re, sys
from fractions import Fraction
path, *names = sys.argv[1:]
e = pickle.load(open(path, "rb"))[0]
L = e.text.splitlines()
var = {int(l.split()[1]): " ".join(l.split()[2:]) for l in L if l.startswith("var ")}
pt = next(l for l in L if l.startswith("point")).split()[1:]
rows = [l for l in L if l.startswith("row ")]
whys = [l for l in L if l.startswith("why ")]
want = {i for i, v in var.items() if v.split()[-1] in names}
print("vars:", {f"{i}:{var[i]}": pt[i] for i in sorted(want)})
fmt = lambda f: " + ".join(f"{c}*{var[int(i)]}" for i, c in (t.split(":") for t in f.split(",")))
for r, w in zip(rows, whys):
    p = r.split()
    ids = {int(t.split(":")[0]) for t in p[2].split(",")} if len(p) > 2 else set()
    if ids & want:
        print(f"{p[1]:>4} <= ? | {fmt(p[2])} | {w}")
for l in L:
    if l.startswith(("stated", "decided")) and any(re.search(rf"\b{n}\b", l) for n in names):
        print(l[:250])
