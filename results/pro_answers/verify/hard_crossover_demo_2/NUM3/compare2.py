"""Frozen vs trained token embedding, paired by (width, seed, lr): losses, optima (release parabola on min±1; quadratic
through all points), drift 64 -> 256 per doubling."""
import json, sys, math, numpy as np
sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.release.analyze import parabola_fit
T = [json.loads(l) for l in open("NUM2/C/C.jsonl")]
F = [json.loads(l) for l in open("NUM3/F/F64.jsonl")] + [json.loads(l) for l in open("NUM3/F/F256.jsonl")]
print("frozen rows", len(F), "bit-identical embedding:", all(r["frozen_bit_identical"] for r in F))
def curve(rows, w, s, key):
    d = {r["log2_lr"]: r[key] for r in rows if r["width"] == w and r["seed"] == s}
    return sorted(d.items())
def opt(pts):
    xs, ys = map(list, zip(*pts))
    try: p = parabola_fit(xs, ys)[0]
    except ValueError: p = math.nan
    a, b, c = np.polyfit(xs, ys, 2)
    return p, (-b / (2 * a) if a > 0 else math.nan), min(ys)
for key in ("ema_val_loss", "raw_val_loss"):
    print("\n##", key)
    res = {}
    for w in (64, 256):
        for s in (1, 2):
            t, f = curve(T, w, s, key), curve(F, w, s, key)
            common = sorted(set(x for x, _ in t) & set(x for x, _ in f))
            dt, df = dict(t), dict(f)
            print(f"w{w} s{s} lr: " + " ".join(f"{x:g}" for x in common))
            print("   trained " + " ".join(f"{dt[x]:.4f}" for x in common))
            print("   frozen  " + " ".join(f"{df[x]:.4f}" for x in common))
            res[("T", w, s)] = opt([(x, dt[x]) for x in common])
            res[("F", w, s)] = opt([(x, df[x]) for x in common])
            print(f"   opt par/quad/min  trained {res[('T',w,s)]}  frozen {res[('F',w,s)]}")
    for i, name in ((0, "parabola"), (1, "quadratic")):
        for arm in "TF":
            d = [(res[(arm, 256, s)][i] - res[(arm, 64, s)][i]) / 2 for s in (1, 2)]
            print(f"{name} drift 64->256 per doubling, {arm}: seeds {d[0]:+.3f} {d[1]:+.3f} mean {np.mean(d):+.3f} se {np.std(d, ddof=1)/math.sqrt(2):.3f}")
        dd = [((res[("F", 256, s)][i] - res[("F", 64, s)][i]) - (res[("T", 256, s)][i] - res[("T", 64, s)][i])) / 2 for s in (1, 2)]
        print(f"{name} frozen - trained drift: seeds {dd[0]:+.3f} {dd[1]:+.3f} mean {np.mean(dd):+.3f} se {np.std(dd, ddof=1)/math.sqrt(2):.3f}")
    for w in (64, 256):
        print(f"min loss w{w}: trained {np.mean([res[('T',w,s)][2] for s in (1,2)]):.4f} frozen {np.mean([res[('F',w,s)][2] for s in (1,2)]):.4f}")
