import json, glob, math
import numpy as np
for V in (16, 4096):
    ws = (32, 64, 128, 256, 512, 1024)
    print(f"\n## V = {V} (Zipf(1) teacher marginal), measured log2 eta0* (seed-mean curve; per-seed sd) and drift in octaves per doubling")
    for T in (1, 10, 100):
        o, sd = [], []
        for n in ws:
            d = json.load(open(f"ms_V{V}_n{n}_zipf.json"))
            o.append(d[f"opt{T}"]); sd.append(np.std(d[f"opt{T}_seeds"], ddof=1))
        o = np.array(o)
        print(f"T={T:3d}: opt " + " ".join(f"{v:+.2f}" for v in o) + " | sd " + " ".join(f"{v:.2f}" for v in sd)
              + " | drift " + " ".join(f"{v:+.2f}" for v in np.diff(o)))
