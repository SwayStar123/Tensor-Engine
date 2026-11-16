"""P94 referee: aggregates slope_grid.jsonl (slope.py) and checks the decomposition against the break-it numbers.

Prints, per (momentum, ratio, K0) and step, the 3-seed mean slope; the nonlinear increment muon - linear; and a
one-number proxy: -d log2 L / d log2 B at the exact linear model's run-mean filtered SNR (linear_exact.out).
"""
import collections
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
EFF = json.loads((HERE / "efficiency.json").read_text())
BREAKIT = {(0.95, 0.1, 128): 0.723, (0.95, 0.1, 512): 0.590, (0.95, 0.1, 2048): 0.570}

runs = collections.defaultdict(list)
raw, pos, records = (HERE / "slope_grid.jsonl").read_text(), 0, []
while pos < len(raw.rstrip()):                        # parallel writers can join lines: decode object by object
    r, end = json.JSONDecoder().raw_decode(raw, pos)
    records.append(r)
    pos = end + len(raw[end:]) - len(raw[end:].lstrip())
assert len(records) == 153, len(records)
for r in records:
    assert not any(r["reasons"]), r                   # every optimum interior
    runs[(r["mom"], r["ratio"], r["k0"], r["step"])].append(r["slope"])
proxy = {}
text = (HERE / "linear_exact.out").read_text().splitlines()
for head, body in zip(text[::2], text[1::2]):
    m = re.match(r"mom=(\S+) ratio=(\S+) K0=\s*(\d+)", head)
    means = [row[-1] for row in json.loads(body.split(": ", 1)[1])]
    logl = np.log2(np.interp(8 * np.array(means), EFF["a"], EFF["L"]))
    proxy[(float(m[1]), float(m[2]), int(m[3]))] = -np.polyfit([0, 1, 2], logl, 1)[0]
exact = {(float(m[1]), float(m[2]), int(m[3])): float(m[4]) for m in
         (re.match(r"mom=(\S+) ratio=(\S+) K0=\s*(\d+)\s+exact linear slope = (\S+)", h) for h in text[::2])}
steps = ("muon", "linear", "meanfield", "meanvar", "linnoise")
print("mom   ratio  K0    exact-lin " + " ".join(f"{s:>16}" for s in steps) + "  muon-lin  proxy  break-it")
for key in sorted({k[:3] for k in runs}):
    cells = []
    for s in steps:
        v = runs.get(key + (s,))
        cells.append(f"{np.mean(v):.3f}+-{np.std(v, ddof=1) / np.sqrt(len(v)):.3f}" if v else "-")
    inc = np.mean(runs[key + ("muon",)]) - np.mean(runs[key + ("linear",)])
    print(f"{key[0]:<5} {key[1]:<6} {key[2]:<5} {exact[key]:9.3f} " + " ".join(f"{c:>16}" for c in cells)
          + f"  {inc:+.3f}   {proxy[key]:+.3f}  {BREAKIT.get(key, '')}")
for key, val in BREAKIT.items():                       # the harness re-implementation reproduces the break-it run
    got = np.mean(runs[key + ("muon",)])
    assert abs(got - val) < 0.03, (key, got, val)
