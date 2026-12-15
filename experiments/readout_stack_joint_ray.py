"""`readout_into_stack` under SGD on the joint ray depth = outer (inner fixed): the two-axis rules against the ray's.

The graph is restricted to the ray (`Graph.along`). Arm two_axis replaces every rendered coefficient and op multiplier
by the two-axis rule's exponent on the ray (the shipped two-axis rules); arm ray executes the ray graph's own
derivation. Equal up to SGD's rescaling, the arms run one network (their mid.res change and gradient agree); the raw
ratio below depends on the gauge, so each arm is read against its own derivation's prediction.

Measured per ratio (outer = 32 r, L = 2 r, inner 32) and seed: |delta mid.down| / |forward mid|, the writes' step-1
change over the stream they are added to (0 is the maximal-update slope), and the slopes of its factors, over all
ratios and per successive pair (a crossover near the base drifts). The null quantities, whose exponents are exact at
init (forward mid: -1/2, forward gelu(mid.up): 0), calibrate the band.

    python -m experiments.readout_stack_joint_ray --seeds 96 --out results/readout_stack_joint_ray.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import SGD, Mono, derive_for, parameterize, validate  # noqa: E402
from tensor_engine.model_zoo.models import readout_into_stack  # noqa: E402

RATES = {"depth": Fraction(1), "outer": Fraction(1)}
FIELDS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
RATIOS = (1, 2, 4, 8, 16)
BASE = {"a": 32, "b": 32, "f": 32, "in": 32, "out": 32}
NULLS = {("forward", "mid"): -0.5, ("forward", "gelu(mid.up)"): 0.0}
FACTORS = (("grad", "mid.res"), ("grad", "mid.down"), ("delta", "mid.down"), ("delta", "mid.res"))


def _slopes(values: np.ndarray, ratios=RATIOS) -> tuple[float, float]:
    """Mean and standard error over seeds of the log-log slope of ``values`` (ratio x seed) over ``ratios``."""
    rows = [RATIOS.index(r) for r in ratios]
    s = [float(np.polyfit(np.log(ratios), np.log(values[rows, k]), 1)[0]) for k in range(values.shape[1])]
    return float(np.mean(s)), float(np.std(s, ddof=1) / np.sqrt(len(s)))


def _local(values: np.ndarray) -> dict:
    """The slope between each two successive ratios: a crossover near the base shows as a drift."""
    return {f"{a}-{b}": _slopes(values, (a, b)) for a, b in zip(RATIOS, RATIOS[1:])}


def run(seeds: int) -> dict:
    graph = readout_into_stack()
    two_axis = derive_for(graph, SGD)
    rules = parameterize(two_axis, SGD)
    ray = graph.along(RATES, axis="t")
    own = derive_for(ray, SGD, init_independent_of=("depth",))
    factors = {name: Mono.of(t=m.at(RATES)) for name, m in two_axis.factors.items()}

    def on_ray(rendered):
        for key in rendered:
            src = rules[str(key)]
            rendered[key] = replace(rendered[key], **{f: Mono.of(t=getattr(src, f).at(RATES)) for f in FIELDS
                                                      if getattr(src, f) is not None})
        return rendered

    def measured(**rules_of):
        _, _, data, _ = validate.measure(ray, SGD, "t", RATIOS, BASE, {"mid": 2}, batch=1, seq=1, seeds=seeds,
                                         **rules_of)
        series = {k: np.array([data[r][k] for r in RATIOS], dtype=float) for k in (*NULLS, *FACTORS)}
        return dict(nulls={f"{q} {n}": dict(exact=e, measured=_slopes(series[(q, n)])) for (q, n), e in NULLS.items()},
                    factors={f"{q} {n}": _slopes(series[(q, n)]) for q, n in FACTORS},
                    ratio=_slopes(ratio := series[("delta", "mid.down")] / series[("forward", "mid")]),
                    local={"ratio": _local(ratio), "grad mid.res": _local(series[("grad", "mid.res")])})

    ray_rules = parameterize(own, SGD)
    return dict(
        lr={n: f"two-axis {rules[n].lr} -> t^({rules[n].lr.at(RATES)}); ray {ray_rules[n].lr}"
            for n in ("mid.up", "mid.down")},
        multiplier={"two-axis": {k: str(v) for k, v in factors.items()},
                    "ray graph's own": {k: str(v) for k, v in own.factors.items()}},
        two_axis=measured(edit_rules=on_ray, derivation=replace(own, factors=factors)),
        ray=measured(derivation=own))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(run(args.seeds), indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result)
    print(result)


if __name__ == "__main__":
    main()
