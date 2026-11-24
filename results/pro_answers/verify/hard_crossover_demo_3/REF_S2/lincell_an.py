import json, numpy as np
from lincell import vertex
R = [json.loads(l) for l in open("lincell.jsonl")]
sg = np.array(R[0]["sg"]); offs = R[0]["offs"]; Ls = np.array([r["L"] for r in R])
def row(g, d): return 1 + g * len(offs) + offs.index(d)
def stats(Lm):
    s0 = vertex(sg, Lm[0]); i0 = int(np.argmin(np.abs(sg - s0))); out = [s0]
    for b in (0.25, 0.5):
        a = 0.5; ka = 2; kb = int(round(b / 0.25))
        c = (Lm[0, i0+ka+kb] - Lm[0, i0+ka-kb] - Lm[0, i0-ka+kb] + Lm[0, i0-ka-kb]) / (4*a*b)
        for g in range(2):
            mx = (Lm[row(g,b), i0+ka] - Lm[row(g,-b), i0+ka] - Lm[row(g,b), i0-ka] + Lm[row(g,-b), i0-ka]) / (4*a*b)
            out.append(mx / c)
        out.append(c)
    for g in range(2):
        out.append((vertex(sg, Lm[row(g,-0.25)]) - vertex(sg, Lm[row(g,0.25)])) / 0.5)   # w from symmetric shift
        out.append(vertex(sg, Lm[row(g, offs[0])]) - s0)                                  # planted shift
    return np.array(out)
names = ["s0", "wE b.25", "wW b.25", "c b.25", "wE b.5", "wW b.5", "c b.5", "wE shift+-.25", "planted shift E", "wW shift+-.25", "planted shift W"]
def jack(D):
    full = stats(D.mean(0)); loo = np.array([stats(np.delete(D, i, 0).mean(0)) for i in range(len(D))])
    return full, np.sqrt((len(D)-1)/len(D)*((loo-loo.mean(0))**2).sum(0))
for tag, D in (("set A (7000-7007)", Ls[:8]), ("set B (7008-7015)", Ls[8:]), ("all 16", Ls)):
    v, se = jack(D)
    print(tag); [print(f"   {k:18s} {x:+.4f} ({e:.4f})") for k, x, e in zip(names, v, se)]
print("planted delta", offs[0])
