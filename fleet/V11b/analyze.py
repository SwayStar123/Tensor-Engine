"""Score the frozen predictions of PREREG.md from main.json; prints the tables and writes summary.json."""
import json
import statistics as st
import sys
from collections import defaultdict

from run import B0, GRID, K0, W0

records = json.load(open(sys.argv[1]))
loss = defaultdict(dict)   # (batch, width, steps, role) -> warmup -> [loss per seed]
for r in records:
    loss[r["batch"], r["width"], r["steps"], r["role"]].setdefault(r["warmup"], {})[r["seed"]] = r["loss"]
loss = {key: {w: [by[s] for s in sorted(by)] for w, by in ws.items()} for key, ws in loss.items()}


def paired(a, b):
    """Mean and SE of a - b over seeds."""
    diffs = [x - y for x, y in zip(a, b)]
    return st.mean(diffs), st.stdev(diffs) / len(diffs) ** 0.5


def tuned(cell):
    curve = loss[cell]
    best = min(curve, key=lambda w: st.mean(curve[w]))
    admissible = [w for w in sorted(curve) if w == best or (lambda m, se: m <= 2 * se)(*paired(curve[w], curve[best]))]
    return best, admissible


def pooled(cell_means):
    if len(cell_means) < 2:
        return {"n": len(cell_means), "mean": cell_means[0] if cell_means else None, "se": None, "loses": None}
    mean, se = st.mean(cell_means), st.stdev(cell_means) / len(cell_means) ** 0.5
    return {"n": len(cell_means), "mean": mean, "se": se, "loses": mean > 2 * se}


summary = {"cells": {}, "clock": {}, "control": {}, "width": {}, "entrance": {}}
BATCHES, WIDTHS = [B0 * m for m in (1, 4, 16)], [W0 * m for m in (1, 2, 8)]
for role, right in [pair for pair in (("S", "steps"), ("P", "fraction")) if any(key[3] == pair[0] for key in loss)]:
    passes, forward, reverse, uninformative, rows = 0, [], [], 0, []
    for batch in BATCHES:
        for width in WIDTHS:
            short, long = (batch, width, K0, role), (batch, width, 4 * K0, role)
            w_short, adm_short = tuned(short)
            w_long, adm_long = tuned(long)
            clocks = {"steps": w_short, "fraction": 4 * w_short}
            wrong = "fraction" if right == "steps" else "steps"
            ok = clocks[right] in adm_long
            passes += ok
            row = {"batch": batch, "width": width, "W*_K0": w_short, "adm_K0": adm_short, "W*_4K0": w_long,
                   "adm_4K0": adm_long, "pred": clocks[right], "pass": ok,
                   "curve_K0": {w: round(st.mean(v), 4) for w, v in sorted(loss[short].items())},
                   "curve_4K0": {w: round(st.mean(v), 4) for w, v in sorted(loss[long].items())}}
            if w_short == 0:
                uninformative += 1
            else:
                row["fwd_wrong_minus_right"] = paired(loss[long][clocks[wrong]], loss[long][clocks[right]])
                forward.append(row["fwd_wrong_minus_right"][0])
            back = {"steps": w_long, "fraction": w_long // 4 if w_long % 20 == 0 else None}
            if w_long and back["fraction"] in GRID[K0] and back["steps"] in GRID[K0]:
                row["rev_wrong_minus_right"] = paired(loss[short][back[wrong]], loss[short][back[right]])
                reverse.append(row["rev_wrong_minus_right"][0])
            rows.append(row)
            summary["cells"][f"{role} b{batch} w{width}"] = row
    summary["clock"][role] = {"right_clock": right, "passes": passes, "of": 9, "uninformative_W*=0": uninformative}
    summary["control"][role] = {"forward": pooled(forward), "reverse": pooled(reverse)}
    ok_width, total = 0, 0
    for batch in BATCHES:
        for steps in (K0, 4 * K0):
            base = tuned((batch, W0, steps, role))[0]
            for width in WIDTHS[1:]:
                total += 1
                ok_width += base in tuned((batch, width, steps, role))[1]
    summary["width"][role] = {"passes": ok_width, "of": total}

ent_pass, ent_rows, in_band = 0, {}, 0
for batch in BATCHES:
    for width in WIDTHS:
        for steps in (K0, 4 * K0):
            best = tuned((batch, width, steps, "S"))[0]
            in_band += best in (20, 40)
            mean, se = paired(loss[batch, width, steps, "ent"][0], loss[batch, width, steps, "S"][best])
            ent_pass += mean <= 2 * se
            ent_rows[f"b{batch} w{width} K{steps}"] = {"S_W*": best, "ent_minus_tuned": mean, "se": se}
summary["entrance"] = {"a_W*_in_{20,40}": in_band, "b_passes": ent_pass, "of": 18, "rows": ent_rows}
json.dump(summary, open(sys.argv[2], "w"), indent=1)
for name, row in summary["cells"].items():
    print(name, {k: v for k, v in row.items()})
print(json.dumps({k: summary[k] for k in ("clock", "control", "width")}, indent=1))
print({k: v for k, v in summary["entrance"].items() if k != "rows"})
