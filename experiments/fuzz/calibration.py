"""Calibration of the optimizer fuzzer's detector against heavy-ball SGD's closed form, and its operating rates."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy.stats import norm

from experiments.fuzz.closed_form import exact_residuals
from experiments.fuzz.gate import clopper_pearson
from experiments.fuzz.optimum import (FUZZ_STEPS, LEVEL, SCALE_UP, SD_INFLATION, SEEDS, Band, compare)
from experiments.fuzz.quadratic import SKEWED_LAW, Condition, Quadratic
from tensor_engine import Mono
from tensor_engine.calculus import Chain

ONE_STEP_SEEDS = 4096   # one step's loss change is O(ratio^2): many cheap seeds
CALIBRATION = (*(Quadratic(ratio=r) for r in (0.05, 0.1, 0.2)), Quadratic(spectrum=2.0),
               Quadratic(law=SKEWED_LAW, ratio=0.2), Quadratic(vector=True), Quadratic(n=4, spectrum=0.5))
ONE_STEP_CALIBRATION = tuple(Quadratic(scaling="fixed", ratio=r) for r in (0.02, 0.05, 0.1))
HELD_OUT = (Quadratic(spectrum=1.0), Quadratic(law=SKEWED_LAW), Quadratic(vector=True, n=16),
            Quadratic(n=16, spectrum=0.5, ratio=0.05))
ONE_STEP_FACTORS = (1, 2, 4, 8)



def calibrated_band(chain: Chain, steps=(FUZZ_STEPS, SCALE_UP * FUZZ_STEPS)) -> Band:
    """Selected on `CALIBRATION` with the heavy-ball ``chain``: per base steps the largest |estimate - engine| over
    both paths (finite size plus grid bias). At one step (p11's setting, no engine-correct reference) only the grid
    bias: the largest |estimate - exact| on `ONE_STEP_CALIBRATION` along fixed_steps."""
    multi = [(k, max(abs(e.estimate) for q in CALIBRATION for kind in ("fixed_tokens", "fixed_batch")
                     for e in [exact_residuals(chain, q, kind, Condition(1, k))]))
             for k in steps]
    one = max(abs(e.estimate - e.exact) for q in ONE_STEP_CALIBRATION
              for e in [exact_residuals(chain, q, "fixed_steps", Condition(1, 1), ONE_STEP_FACTORS)])
    return Band((*multi, (1, one)))


def _runs(chain: Chain, quads, band: Band, repeats: int, steps: int, seeds: int, first_seed: int) -> list[tuple]:
    """``repeats`` comparisons per quadratic and path, each with the estimator's infinite-seed residual per steps."""
    runs = []
    for q in quads:
        for kind in ("fixed_tokens", "fixed_batch"):
            limits = {k: exact_residuals(chain, q, kind, Condition(1, k)).estimate for k in (steps, SCALE_UP * steps)}
            runs += [(q, kind, seed, compare(chain, q, kind, steps, band, seeds=seeds, seed=first_seed + seed), limits)
                     for seed in range(repeats)]
    return runs


def _errors(runs) -> list[float]:
    """|residual - infinite-seed residual| / bootstrap sd of every resolved interior slope."""
    return [abs(s.residual - limits[s.steps]) / s.sd for *_, c, limits in runs for s in (c.small, c.large)
            if s.boundary is None and not s.unresolved]


def select_inflation(chain: Chain, band: Band, repeats: int, steps: int = FUZZ_STEPS, seeds: int = SEEDS) -> float:
    """Selected on `CALIBRATION`: the smallest factor on the bootstrap sd (at least 1, rounded up to 0.05) at which
    `Slope.ci` covers the infinite-seed residual at 1 - `LEVEL` on every calibration quadratic."""
    worst = max(float(np.quantile(_errors(_runs(chain, (q,), band, repeats, steps, seeds, 3000)), 1 - LEVEL))
                for q in CALIBRATION)
    return max(1.0, math.ceil(worst / float(norm.ppf(1 - LEVEL / 2)) * 20) / 20)


def held_out_rates(chain: Chain, band: Band, repeats: int, steps: int = FUZZ_STEPS, seeds: int = SEEDS) -> dict:
    """On `HELD_OUT` with the heavy-ball ``chain`` (its exponents right up to the band): the false-positive rate of
    `Comparison.verdict` and the coverage of `Slope.ci` for the infinite-seed residual, with Clopper-Pearson
    intervals; unjudged comparisons counted by verdict."""
    runs = _runs(chain, HELD_OUT, band, repeats, steps, seeds, 1000)
    rows = [{"quad": repr(q), "path": kind, "seed": seed, "verdict": c.verdict, "p": c.p_value,
             "residual": c.large.residual, "ci": c.large.ci(), "limit": limits[c.large.steps]}
            for q, kind, seed, c, limits in runs]
    errors = _errors(runs)
    covered = sum(e <= float(norm.ppf(1 - LEVEL / 2)) * SD_INFLATION for e in errors)
    judged = [r for r in rows if r["verdict"] in ("mismatch", "consistent")]
    false = sum(r["verdict"] == "mismatch" for r in judged)
    return {"steps": steps, "seeds": seeds, "level": LEVEL, "inflation": SD_INFLATION, "band": band(steps * SCALE_UP),
            "rows": rows, "not_judged": dict(Counter(r["verdict"] for r in rows if r not in judged)),
            "false_positives": false, "judged": len(judged), "fpr_cp": clopper_pearson(false, len(judged)),
            "covered": covered, "slopes": len(errors), "coverage_cp": clopper_pearson(covered, len(errors))}


def power_curve(chain: Chain, band: Band, offsets=("1/20", "1/10", "1/5", "1/2"), repeats: int = 8,
                quad: Quadratic = Quadratic(), kind: str = "fixed_tokens", steps: int = FUZZ_STEPS) -> list[dict]:
    """The mismatch rate of a planted extra lr exponent along the path per offset, with Clopper-Pearson intervals."""
    rows = []
    for offset in offsets:
        mutant = {"lr": Mono.of(**{"tokens" if kind == "fixed_batch" else "batch": offset})}
        verdicts = [compare(chain, quad, kind, steps, band, mutant=mutant, seed=2000 + s).verdict
                    for s in range(repeats)]
        fired = verdicts.count("mismatch")
        rows.append({"offset": offset, "fired": fired, "n": repeats, "cp": clopper_pearson(fired, repeats),
                     "verdicts": dict(Counter(verdicts))})
    return rows
