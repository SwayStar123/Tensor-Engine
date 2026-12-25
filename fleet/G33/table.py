import json
J = json.load(open("census.json"))
def tags(ops, direction):
    t, r = set(), set()
    for k in ops:
        if k.startswith("add(data") or k.startswith("claim(data)") or k == "sub: data - size (shift)": t.add("+")
        if k.startswith("times(data)") or k.startswith("claim: non-unit coef on data") or k == "smul(data) k>=0": t.add("k")
        if k.startswith("sub: data subtrahend") or k.startswith("claim: negative coef on data") or k == "smul(data) k<0": t.add("-")
        if k == "maxOf(data)" or k.startswith("root: max"): t.add("M")
        if k == "prune(data)": t.add("P")
        if k.startswith("saturate"): t.add("m")
        if k.startswith("cond: le(") and "data" in k: t.add("L")
        if k.startswith("read: Under"): r.add("U")
        if k.startswith("read: OnTestedInput"): r.add("T")
        if k.startswith("read: Deviation") or k in ("cond: DeviatingAlong", "cond: OnCopies", "cond: FixedSums"): r.add("D")
        if k.startswith("effect: require"): r.add("Q")
        if k.startswith("effect: regime"): r.add("R")
        if k.startswith("effect: emit"): r.add("E")
        if k.startswith("effect: acting"): r.add("A")
        if k.startswith("cond: flag factor_unknown"): r.add("F")
        if k == "fail": r.add("X")
        if k in ("maxOf(size)", "prune(size)") or k.startswith(("sumGains", "updateGains", "propagationGain", "effectiveCount", "cond: le(size")): r.add("s")
    return "".join(c for c in "+k-MPmL" if c in t) or ".", "".join(c for c in "UTDQREAFXs" if c in r) or "."
names = sorted({k.split("|")[0] for k in J["ops"]})
rows = []
for n in names:
    cells, alg = [], set()
    for d in ("forward", "delta", "backward", "param_activation"):
        key = f"{n}|{d}"
        if key not in J["ops"]:
            cells.append("")
            continue
        a, r = tags(J["ops"][key], d)
        if d == "backward" and not any(k.startswith("root") for k in J["ops"][key]): a = "(none)"
        cells.append(f"`{a}` `{r}`")
        alg |= set(a) - {"."}
    lp = set()
    for d in ("forward", "delta"):
        lp |= set(tags(J["ops"][f"{n}|{d}"], d)[0])
    rows.append((n, cells, alg, lp))
def tier(alg, lp):
    if "m" in alg: return "T5 meet (saturate)"
    if "-" in alg and "M" in alg and False: return ""
    if "P" in lp: return "T4 order read on unknowns (prune)"
    if "-" in alg: return "T3 group (negation)"
    if "k" in alg: return "T2 Q>=0-semimodule"
    if "+" in alg: return "T1 additive"
    return "T0 list only"
print("| rule set | forward | delta | backward | param_activation | tier |")
print("|---|---|---|---|---|---|")
from collections import Counter
c = Counter()
for n, cells, alg, lp in rows:
    t = tier(alg, lp)
    c[t] += 1
    print(f"| {n} | " + " | ".join(cells) + f" | {t} |")
print(c)
print(len(names))
