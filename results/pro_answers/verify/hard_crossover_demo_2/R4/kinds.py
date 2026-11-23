"""Per kind (summed over blocks < 3, incl. cross-block terms): stream step at z3 per coordinate per unit base lr^2, by width;
and the amplitude along the joint step (projection of the kind's step on the joint direction)."""
import glob, json, math, sys
import numpy as np
variant = sys.argv[1]; comp = sys.argv[2]
def kind(nm):
    p = nm.split(".")
    if p[0] != "blocks": return {"tok": "embed", "norm": "gains", "out": "head"}[p[0]]
    leaf = p[-2] if p[-1] == "weight" else p[-1]
    return "gains" if "norm" in leaf else leaf
res = {}
for f in sorted(glob.glob(f"{variant}_w*_s*.npz")):
    d = np.load(f); meta = json.loads(str(d["meta"])); g = meta["groups"]; lr = np.array(meta["lr"]); M = meta["metrics"]
    mi = M.index(comp); n, P = meta["width"], meta["P"]
    A = d["FF"][mi] * np.outer(lr, lr) / (P * (n if comp[0] == "z" else 1))
    kinds = [kind(x) for x in g]; tot = A.sum()
    for k in sorted(set(kinds)):
        sel = np.array([x == k for x in kinds])
        res.setdefault(k, {}).setdefault(n, []).append((A[np.ix_(sel, sel)].sum(), A[sel].sum() / math.sqrt(tot)))
    res.setdefault("ALL", {}).setdefault(n, []).append((tot, math.sqrt(tot)))
widths = sorted(res["ALL"])
print(f"{variant} {comp}: kind | own energy by width {widths} | amplitude along the joint step (sums to the joint rms) by width")
for k, v in sorted(res.items(), key=lambda kv: -np.mean([a for a, _ in kv[1][widths[-1]]])):
    own = [np.mean([a for a, _ in v[w]]) for w in widths]; amp = [np.mean([b for _, b in v[w]]) for w in widths]
    se = [np.std([b for _, b in v[w]], ddof=1) / math.sqrt(len(v[w])) for w in widths]
    if own[-1] > 1e-4 * res["ALL"][widths[-1]][0][0]:
        print(f"  {k:8s} | " + " ".join(f"{o:10.4g}" for o in own) + " | " + " ".join(f"{a:7.2f}±{s:.2f}" for a, s in zip(amp, se)))
