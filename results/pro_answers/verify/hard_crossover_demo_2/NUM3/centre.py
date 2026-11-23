"""Pick the quarter-octave grid centre from a seed-1 coarse scan: release parabola_fit on min±1 of the EMA curve,
rounded to 0.25; prints the 7-point grid and copies coarse rows lying on it into F/F.jsonl (identical computations)."""
import json, sys
sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.release.analyze import parabola_fit
w = int(sys.argv[1])
rows = [json.loads(l) for l in open("F/coarse.jsonl") if json.loads(l)["width"] == w and json.loads(l)["seed"] == 1]
pts = sorted((r["log2_lr"], r["ema_val_loss"]) for r in rows)
xs, ys = map(list, zip(*pts))
try:
    v, _ = parabola_fit(xs, ys)
except ValueError:   # minimum at a scan edge: centre on the argmin
    v = xs[ys.index(min(ys))]
c = round(v * 4) / 4
grid = [c + 0.25 * k for k in range(-3, 4)]
done = {(r["width"], r["seed"], r["log2_lr"]) for r in map(json.loads, open("F/F.jsonl"))} if __import__("os").path.exists("F/F.jsonl") else set()
with open("F/F.jsonl", "a") as f:
    for r in rows:
        if r["log2_lr"] in grid and (w, 1, r["log2_lr"]) not in done:
            f.write(json.dumps(r) + "\n")
print(f"# width {w} coarse optimum {v:.3f} centre {c}", file=sys.stderr)
print(" ".join(f"{g:g}" for g in grid))
