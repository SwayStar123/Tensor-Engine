"""F200-X05: finite-width slopes of the rows `diff_tp.py` flagged, on the shipped path (`tp.finite.finite_trace`:
GraphModel + EngineOptimizer under the engine's rules). Ratios 4..64 on base 16 = widths 64..1024, 3 seeds.

    python fleet/X05/sweep.py DIFF.jsonl OUT.jsonl
"""
import json
import math
import sys
from multiprocessing import Pool

import torch

from tensor_engine import derive_for, parameterize
from tensor_engine.tp.finite import finite_trace

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from diff_tp import GRAPHS, LR, OPTS, batch     # noqa: E402

RATIOS = (4, 8, 16, 32, 64)
SEEDS = 3
STEPS = 3


def mean_squares(fin) -> dict:
    """{(quantity, name, step): mean square over layers and entries}, in `tp.compare.tp_orders`' conventions."""
    out: dict = {}

    def add(key, x):
        out.setdefault(key, []).append(x.double().pow(2).mean().item())
    for (name, _), x in fin["values"][0].items():
        add(("forward", name, 0), x)
    for t in range(1, STEPS + 1):
        for key, x in fin["values"][t].items():
            add(("delta", key[0], t), x - fin["values"][t - 1][key])
        for key, p in fin["params"][t].items():
            add(("update", key.rsplit("__", 1)[0], t), fin["mult"][key] * (p - fin["params"][t - 1][key]))
    for t, grads in enumerate(fin["grads"]):
        for key, x in grads.items():
            add(("grad", key[0], t), x)
    return {k: sum(v) / len(v) for k, v in out.items()}


def slope(xs, ys):
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def run(job):
    name, opt_name, wanted = job
    torch.set_num_threads(1)
    build, base, base_depth = GRAPHS[name]
    g, opt = build(), OPTS[opt_name]
    base = {**{k: 1 if k == "one" else 16 for k in g.dims}, **base}
    d = derive_for(g, opt, init_independent_of=("depth",))
    rules = parameterize(d, opt)
    tokens, targets, inputs = batch(g, base)
    per = {}        # key -> ratio -> per-seed mean squares
    for r in RATIOS:
        for seed in range(SEEDS):
            fin = finite_trace(g, d, rules, opt, base, {"width": float(r)}, tokens, targets, STEPS,
                               base_depth=base_depth, base_lr=LR[opt_name], seed=seed, inputs=inputs)
            for key, v in mean_squares(fin).items():
                per.setdefault(key, {}).setdefault(r, []).append(v)
    rows = []
    for q, n, step in wanted:
        key = ("forward" if q == "forward*" else q, n, step)
        if key not in per:
            rows.append({"q": q, "name": n, "step": step, "missing": True})
            continue
        rms = {r: math.sqrt(sum(v) / len(v)) for r, v in per[key].items()}
        seeds = [slope(RATIOS, [math.sqrt(per[key][r][s]) for r in RATIOS]) if all(per[key][r][s] > 0 for r in RATIOS)
                 else None for s in range(SEEDS)]
        zero = any(x == 0 for x in rms.values())
        rows.append({"q": q, "name": n, "step": step, "rms": rms, "zero": zero,
                     "slope": None if zero else slope(RATIOS, list(rms.values())),
                     "slope_top": None if zero else slope(RATIOS[-3:], list(rms.values())[-3:]),
                     "seed_slopes": seeds})
    return {"graph": name, "opt": opt_name, "rows": rows}


if __name__ == "__main__":
    jobs = []
    for line in open(sys.argv[1]):
        rec = json.loads(line)
        flagged = {(r["q"], r["name"]) for r in rec.get("rows", []) if r["kind"] in ("real", "unresolved",
                                                                                     "nondegeneracy")}
        wanted = [(q, n, step) for q, n in sorted(flagged) if q in ("forward", "forward*", "delta", "grad", "update")
                  for step in ((0,) if q.startswith("forward") else (0, 1, 2) if q == "grad" else (1, 2, 3))]
        if wanted:
            jobs.append((rec["graph"], rec["opt"], wanted))
    with Pool(4, maxtasksperchild=1) as pool, open(sys.argv[2], "a") as f:
        for out in pool.imap_unordered(run, jobs):
            f.write(json.dumps(out) + "\n")
            f.flush()
            print(out["graph"], out["opt"], len(out["rows"]), flush=True)
