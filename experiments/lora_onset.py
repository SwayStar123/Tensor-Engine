"""Onset of zero-init adapters behind a fixed-rank bottleneck at finite width: a pre-registered check of `onset.orders`.

Graph: `tests.tp_models.lora_stack` (fresh frozen base, two blocks, rank 2, every A at the engine's n^-1), run through the
shipped path (`tp.finite.finite_trace`: GraphModel + EngineOptimizer), widths 64 .. 1024, seeds 0 1 2. Measured at each
step k: the RMS of every tensor's one-step change (all blocks) and of every adapter's effective update; its log-log
slope against width (least squares over the widths per seed; mean and standard error over seeds).

Pre-registered (this file was committed before its first run; ``--predict`` prints the exponents, from `onset.orders`):
  P1 Adam (damping below every gradient: base eps 1e-12): step 1: the adapters' outputs, the stream and the logits change
     by n^-1/2, A's outputs by n^-1 (no part of the stream's change was built through A^T: B = 0 passed no gradient to
     it), B updates n^0, A updates exactly 0; from step 2 every order is the derivation's.
  P2 Muon (same damping): as P1.
  P3 SGD (lr 0.5): the deficit carries itself: at every step B updates n^-1/2, A updates n^-3/2 (from step 2), A's
     outputs n^-1/2 (step 1: n^-3/2), the adapters' outputs, the stream and the logits n^-1; checked at steps 1 .. 4.
     The deficit closes only after ~ (1/2) ln n / ln(lambda) steps (lambda > 1, the near-saddle's growth per step, an
     O(1) constant the engine does not predict), so at later steps the slopes move towards the derivation's orders, at
     the small widths first; steps 5 .. 8 are reported, not judged.
Criterion: a row passes when |slope - predicted| <= max(3 SE, 0.1). Exactly zero (predicted None) means every RMS is 0.
Null (the estimator at the operating point): the same slopes of quantities whose exponent is exact: the init values of
A x (n^-1/2, Gaussian), of the frozen base's outputs (n^0) and of the logits (n^0); and the steady orders at the steps
where the prediction equals them. Power: the derivation's own (steady) order differs from P1 / P3's predictions by at
least 1/2 on the deficient rows, and is rejected there by the same criterion (reported per arm).

Outcome (findings 2026-10-12): step 1, every update and the SGD deficit held; the Adam / Muon changes at steps 2-4
failed (an n^-1/2 transient beside the step-2 onset), and the init logits' null value above is wrong (n^-1/2).

    python -m experiments.lora_onset --predict
    python -m experiments.lora_onset --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from experiments.tp_frozen_order import OUT
from tensor_engine import ADAM, MUON, SGD, derive_for, parameterize
from tensor_engine.onset import orders
from tensor_engine.tp.finite import finite_trace, rms
from tests.tp_models import lora_stack

BASE = {"vocab": 8, "d_model": 16, "rank": 2}
BASE_DEPTH = {"stream": 2}
ARMS = {"adam": (ADAM, 0.02, 1e-12, 4), "muon": (MUON, 0.02, 1e-12, 4), "sgd": (SGD, 0.5, None, 8)}
JUDGED = {"adam": 4, "muon": 4, "sgd": 4}
# as pre-registered; the init logits are n^-1/2 (a CLT readout), not n^0 (findings 2026-10-12)
INIT_NULL = {"W_up_A": -0.5, "W_down_A": -0.5, "W_up": 0.0, "W_down": 0.0, "unembed": 0.0}


def _width(m) -> float | None:
    return None if m is None else float(m.get("width"))


def predictions(opt, steps: int) -> tuple[dict, dict]:
    """({(quantity, name, step): predicted exponent or None}, the steady orders) for steps 1 .. ``steps``."""
    d = derive_for(lora_stack(), opt)
    o = orders(d, opt, damping=False)
    out = {}
    for k in range(1, steps + 1):
        out.update({("delta", t, k): _width(o.at("delta", t, k)) for t in o.steady["delta"]})
        out.update({("update", p, k): _width(o.at("update", p, k)) for p in o.steady["update"]})
    steady = {("delta", t): _width(m) for t, m in o.steady["delta"].items()}
    steady.update({("update", p): _width(m) for p, m in o.steady["update"].items()})
    return out, steady


def run(opt, lr: float, eps, steps: int, ratio: float, seed: int) -> dict:
    """{(quantity, name, step): RMS} at one width, plus ("init", name, 0) for the init values."""
    d = derive_for(lora_stack(), opt)
    gen = torch.Generator().manual_seed(1000 + seed)
    tokens = torch.arange(BASE["vocab"])[:, None]
    targets = torch.randint(0, BASE["vocab"], (BASE["vocab"], 1), generator=gen)
    tr = finite_trace(d.graph, d, parameterize(d, opt), opt, BASE, {"width": ratio}, tokens, targets, steps,
                      base_depth=BASE_DEPTH, base_lr=lr, base_eps=eps, seed=seed)
    out = {}
    names = {name for name, _ in tr["values"][0]}
    for name in names:
        out[("init", name, 0)] = rms(torch.cat([v.flatten() for (n, _), v in tr["values"][0].items() if n == name]))
        for k in range(1, steps + 1):
            diffs = [(tr["values"][k][key] - tr["values"][k - 1][key]).flatten()
                     for key in tr["values"][k] if key[0] == name]
            out[("delta", name, k)] = rms(torch.cat(diffs))
    for k in range(1, steps + 1):
        by_param: dict[str, list] = {}
        for key, p in tr["params"][k].items():
            if key in tr["mult"] and d.graph.params[key.rsplit("__", 1)[0]].trainable:
                step = (p - tr["params"][k - 1][key]) * tr["mult"][key]
                by_param.setdefault(key.rsplit("__", 1)[0], []).append(step.flatten())
        out.update({("update", name, k): rms(torch.cat(v)) for name, v in by_param.items()})
    return out


def slopes(per_seed: list[dict], ratios: list[float]) -> dict:
    """{key: (mean slope, standard error, zero)} over seeds; ``zero``: every RMS is exactly 0."""
    lw = np.log([BASE["d_model"] * r for r in ratios])
    out = {}
    for key in per_seed[0][ratios[0]]:
        values = np.array([[s[r][key] for r in ratios] for s in per_seed])
        if not values.any():
            out[key] = (None, 0.0, True)
            continue
        fitted = [np.polyfit(lw, np.log(np.maximum(v, 1e-300)), 1)[0] for v in values]
        out[key] = (float(np.mean(fitted)), float(np.std(fitted, ddof=1) / np.sqrt(len(fitted))), False)
    return out


def verdict(measured, predicted) -> bool:
    slope, se, zero = measured
    if predicted is None or zero:
        return predicted is None and zero
    return abs(slope - predicted) <= max(3 * se, 0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratios", nargs="+", type=float, default=[4, 8, 16, 32, 64])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--predict", action="store_true", help="print the pre-registered exponents and stop")
    ap.add_argument("--steps", type=int, help="steps per arm (post hoc runs; the pre-registered ones are ARMS')")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="lora_onset.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    record = {}
    for arm in args.arms:
        opt, lr, eps, steps = ARMS[arm]
        steps = args.steps or steps
        predicted, steady = predictions(opt, max(8, steps))
        if args.predict:
            print(f"=== {arm}")
            for (q, name, k), e in sorted(predicted.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
                if k <= steps:
                    print(f"  {q:6s} {name:12s} step {k}: {e}   (steady {steady[(q, name)]})")
            continue
        per_seed = [{r: run(opt, lr, eps, steps, r, s) for r in args.ratios} for s in args.seeds]
        measured = slopes(per_seed, args.ratios)
        rows, nulls = [], []
        for name, exact in INIT_NULL.items():
            m = measured[("init", name, 0)]
            nulls.append((name, exact, m, verdict(m, exact)))
        for (q, name, k), e in sorted(predicted.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
            if k > steps or (q, name, k) not in measured or name in ("tokens", "stream"):
                continue
            m, s = measured[(q, name, k)], steady[(q, name)]
            judged = k <= JUDGED[arm]
            rows.append({"quantity": q, "name": name, "step": k, "predicted": e, "steady": s, "slope": m[0], "se": m[1],
                         "zero": m[2], "judged": judged, "pass": verdict(m, e), "steady_pass": verdict(m, s)})
        record[arm] = {"rows": rows, "nulls": [(n, x, list(m), ok) for n, x, m, ok in nulls],
                       "rms": {"|".join(map(str, key)): [[s[r][key] for r in args.ratios] for s in per_seed]
                               for key in per_seed[0][args.ratios[0]]}, "ratios": args.ratios}
        print(f"\n=== {arm} (lr {lr}, eps {eps}); null: init slopes", flush=True)
        for n, x, m, ok in nulls:
            print(f"  init {n:10s} exact {x:+.2f}  slope {m[0]:+.3f} +- {m[1]:.3f}  {'ok' if ok else 'MISCALIBRATED'}")
        for r in rows:
            slope = "0 (exact)" if r["zero"] else f"{r['slope']:+.3f} +- {r['se']:.3f}"
            mark = ("PASS" if r["pass"] else "FAIL") if r["judged"] else "(reported)"
            fires = ("" if r["predicted"] == r["steady"] else
                     "  steady rejected" if not r["steady_pass"] else "  steady NOT rejected")
            print(f"  {r['quantity']:6s} {r['name']:12s} step {r['step']}  predicted {r['predicted']}  "
                  f"steady {r['steady']}  slope {slope}  {mark}{fires}", flush=True)
        judged = [r for r in rows if r["judged"]]
        print(f"  {sum(r['pass'] for r in judged)}/{len(judged)} judged rows pass; "
              f"{sum(not r['steady_pass'] for r in judged if r['predicted'] != r['steady'])}/"
              f"{sum(r['predicted'] != r['steady'] for r in judged)} deficient rows reject the steady order",
              flush=True)
    if not args.predict:
        (OUT / args.out).write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
