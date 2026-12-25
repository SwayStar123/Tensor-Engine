"""Freeze the kill test's predictions: the certified per-step output-change bound per arm, width and seed, before any
training is measured (one optimizer step is taken: it sets the constraints' radii, which the bound reads).

    python -m experiments.t4_bound.freeze            # writes results/t4_bound/frozen.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from tensor_engine import lipschitz as L, lipschitz_growth as G

from . import bound as B
from .arms import HORIZON, MODELS, SEEDS, WIDTHS, build, data, inputs, train_step

OUT = Path("results/t4_bound")
MARGIN = 2.0       # the premised bound states floors at half, spreads at twice, their values at the first step
ARMS = [(model, "stiefel", seed) for model in MODELS for seed in SEEDS] + [(model, "ball", 0) for model in MODELS]


def frozen(model: str, constraint: str, width: int, seed: int) -> dict:
    built = build(model, constraint, width, seed)
    x, y, probe = data(built, seed)
    probe_inputs = inputs(built, probe)
    magnitude = {built.dense: max(L.measure(v, "rms", 1) for v in (x, probe))} if built.dense else {}
    first = L.spread_operands(built.certificate, built.model, probe_inputs)
    train_step(built, x, y, 0)
    second = L.spread_operands(built.certificate, built.model, probe_inputs)
    measured = B.premises_at(built, first, second, probe_inputs)
    deltas = B.step_bounds(built)
    out = {"model": model, "constraint": constraint, "width": width, "seed": seed, "deltas": deltas,
           "inputs": magnitude, "premises_first_step": measured, "premises_stated": B.stated(measured, MARGIN)}
    for label, steps in (("horizon", HORIZON), ("one_step", 1)):
        norms = B.horizon_norms(built, deltas, steps)
        weights = {k: v for k, v in norms.items() if k in built.certificate.weights}
        unconditional, terms = B.output_bound(built, norms, deltas, magnitude)
        premised, premised_terms = B.output_bound(built, norms, deltas, magnitude, out["premises_stated"])
        out[label] = {"norms": weights, "unconditional": unconditional, "unconditional_terms": terms,
                      "premised": premised, "premised_terms": premised_terms}
    growth = G.exponents(built.certificate, G.weight_scales(built.certificate, built.derivation))
    typical = G.exponents(built.certificate, G.weight_scales(built.certificate, built.derivation), typical=True)
    ((_, worst),), ((_, usual),) = growth.outputs.items(), typical.outputs.items()
    out["derived_width_growth"] = {k: [str(worst[k]["width"]), str(usual[k]["width"])] for k in worst}
    return out


def sphere_norms(model: str, width: int) -> dict:
    """The Frobenius sphere's certified norms (no step bound is derived for its retraction)."""
    built = build(model, "sphere", width, 0)
    x, y, _ = data(built, 0)
    train_step(built, x, y, 0)
    norms = L.projected_norms(built.certificate, built.model, built.optimizer)
    return {k: v for k, v in norms.items() if k in built.certificate.weights}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "frozen.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    for width in map(int, args.widths.split(",")):
        for model, constraint, seed in ARMS:
            key = f"{model}/{constraint}/{width}/{seed}"
            if key not in done:
                done[key] = frozen(model, constraint, width, seed)
                path.write_text(json.dumps(done, indent=1))
                h = done[key]["horizon"]
                print(f"{key}: unconditional {h['unconditional']:.3g} premised {h['premised']:.3g}", flush=True)
        for model in MODELS:
            key = f"{model}/sphere/{width}/0"
            if key not in done and width <= 512:
                done[key] = {"norms": sphere_norms(model, width)}
                path.write_text(json.dumps(done, indent=1))
    assert all(math.isfinite(v["horizon"]["unconditional"]) for v in done.values() if "horizon" in v)


if __name__ == "__main__":
    main()
