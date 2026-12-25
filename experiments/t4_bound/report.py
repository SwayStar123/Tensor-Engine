"""The kill test's tables and verdict from `freeze`'s and `measure`'s outputs.

    python -m experiments.t4_bound.report [--frozen-only]
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from .arms import COMMON, MODELS, SEEDS, WIDTHS
from .freeze import OUT

SLOPE_TOLERANCE = 0.1      # |fitted width exponent| above this is not 0
CONSTANT_LIMIT = 10.0      # the bound may exceed the measured maximum by at most this factor
ROUNDING = 1e-5            # float32 slack on a measured norm against its bound


def slope(widths, values) -> float:
    return float(np.polyfit(np.log(widths), np.log(values), 1)[0])


def mean(frozen, model, constraint, width, kind, seeds, label="horizon") -> float:
    return float(np.mean([frozen[f"{model}/{constraint}/{width}/{s}"][label][kind] for s in seeds]))


def dominant(frozen, model, width, kind) -> str:
    terms = frozen[f"{model}/stiefel/{width}/0"]["horizon"][f"{kind}_terms"]
    total = math.fsum(terms.values())
    top = sorted(terms.items(), key=lambda item: -item[1])[:3]
    return ", ".join(f"{name.split('|')[0]} {value / total:.0%}" for name, value in top)


def frozen_tables(frozen, widths) -> None:
    for model in MODELS:
        print(f"\n## {model}: frozen bound on one step's output change (max-slot RMS), horizon bound unless said")
        print("| width | unconditional | premised | premised, one step | ball unconditional | ball premised |")
        print("|---|---|---|---|---|---|")
        for w in widths:
            print(f"| {w} | {mean(frozen, model, 'stiefel', w, 'unconditional', SEEDS):.3g} | "
                  f"{mean(frozen, model, 'stiefel', w, 'premised', SEEDS):.3g} | "
                  f"{mean(frozen, model, 'stiefel', w, 'premised', SEEDS, 'one_step'):.3g} | "
                  f"{mean(frozen, model, 'ball', w, 'unconditional', (0,)):.3g} | "
                  f"{mean(frozen, model, 'ball', w, 'premised', (0,)):.3g} |")
        for constraint, seeds in (("stiefel", SEEDS), ("ball", (0,))):
            for kind in ("unconditional", "premised"):
                fitted = slope(widths, [mean(frozen, model, constraint, w, kind, seeds) for w in widths])
                print(f"- {constraint} {kind}: fitted width exponent {fitted:+.3f}")
        growth = frozen[f"{model}/stiefel/{widths[0]}/0"]["derived_width_growth"]
        worst = sorted({v[0] for v in growth.values()})
        print(f"- derived growth of the constants (`lipschitz_growth`, worst case / spreads Theta(1)): "
              f"{worst} / {sorted({v[1] for v in growth.values()})}")
        print(f"- largest terms at {widths[-1]}: unconditional: {dominant(frozen, model, widths[-1], 'unconditional')}; "
              f"premised: {dominant(frozen, model, widths[-1], 'premised')}")
        sphere = [w for w in widths if f"{model}/sphere/{w}/0" in frozen]
        norms = [max(v for k, v in frozen[f"{model}/sphere/{w}/0"]["norms"].items()) for w in sphere]
        print(f"- Frobenius sphere, largest certified weight norm at {sphere}: {[round(n, 1) for n in norms]} "
              f"(fitted exponent {slope(sphere, norms):+.2f})")


def measured_tables(frozen, widths) -> None:
    for model in MODELS:
        rows, faults = [], []
        for w in widths:
            runs = [json.loads(p.read_text()) for s in SEEDS if (p := OUT / "measured" / f"{model}_{w}_{s}.json").exists()]
            if len(runs) != len(SEEDS):
                continue
            worst = max(max(r["changes"]) for r in runs)
            common = max(max(r["changes"][:COMMON]) for r in runs)
            local = max(c["local_bound"] / c["change"] for r in runs for c in r["checks"])
            for r in runs:
                f = frozen[f"{model}/stiefel/{w}/{r['seed']}"]
                if max(r["changes"]) > f["horizon"]["unconditional"]:
                    faults.append(f"width {w} seed {r['seed']}: a change above the unconditional bound")
                for c in r["checks"]:
                    if c["change"] > c["local_bound"]:
                        faults.append(f"width {w} seed {r['seed']} step {c['step']}: change above the local bound")
                    faults += [f"width {w} seed {r['seed']} step {c['step']}: {k} moved {c['moved'][k] / f['deltas'][k]:.3f} "
                               "of its step bound" for k in c["moved"] if c["moved"][k] > f["deltas"][k] * (1 + ROUNDING)]
                    faults += [f"width {w} seed {r['seed']} step {c['step']}: {k} above its horizon norm"
                               for k in c["norms"] if c["norms"][k] > f["horizon"]["norms"][k] * (1 + ROUNDING)]
            broken = sorted({k for r in runs for c in r["checks"] for k in c["premises"]
                             if c["premises"][k] > frozen[f"{model}/stiefel/{w}/{r['seed']}"]["premises_stated"][k]})
            rows.append((w, runs[0]["steps"], worst, common, mean(frozen, model, "stiefel", w, "unconditional", SEEDS),
                         mean(frozen, model, "stiefel", w, "premised", SEEDS), local, broken))
        if not rows:
            continue
        print(f"\n## {model}: measured (max over {len(SEEDS)} seeds and steps) vs frozen bound")
        print(f"| width | steps | measured max | max, first {COMMON} | unconditional / measured | premised / measured "
              "| local bound / change, worst | stated premises broken |")
        print("|---|---|---|---|---|---|---|---|")
        for w, steps, worst, common, unconditional, premised, local, broken in rows:
            print(f"| {w} | {steps} | {worst:.3g} | {common:.3g} | {unconditional / worst:.3g} | {premised / worst:.3g} | "
                  f"{local:.3g} | {', '.join(broken) or 'none'} |")
        ws = [r[0] for r in rows]
        if len(ws) > 1:
            print(f"- measured width exponent (first {COMMON} steps): {slope(ws, [r[3] for r in rows]):+.3f}")
        exponent = slope(widths, [mean(frozen, model, "stiefel", w, "unconditional", SEEDS) for w in widths])
        ratio = max(r[4] / r[2] for r in rows)
        killed = [why for why, hit in ((f"width exponent {exponent:+.2f}", abs(exponent) > SLOPE_TOLERANCE),
                                       (f"constant {ratio:.3g}x the measured maximum", ratio > CONSTANT_LIMIT)) if hit]
        print(f"- verdict: {'KILLED (' + '; '.join(killed) + ')' if killed else 'survives'}")
        print(f"- soundness faults: {faults or 'none'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen-only", action="store_true")
    args = ap.parse_args()
    frozen = json.loads((OUT / "frozen.json").read_text())
    widths = [w for w in WIDTHS if all(f"{m}/stiefel/{w}/{s}" in frozen for m in MODELS for s in SEEDS)
              and all(f"{m}/ball/{w}/0" in frozen for m in MODELS)]
    frozen_tables(frozen, widths)
    if not args.frozen_only:
        measured_tables(frozen, widths)


if __name__ == "__main__":
    main()
