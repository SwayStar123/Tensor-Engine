"""Fixed-memory Muon's weak-force batch / duration schedule, executed by the shipped `EngineOptimizer`.

`sde.schedule(Orthogonal(), TrainingScale.weak_force())` derives lr ~ (B/D)^1/2 over D/B steps. On the fuzzer's frozen
isotropic matrix quadratic (`experiments.fuzz.quadratic`: g = c_D (W - W*) + sigma xi, xi iid Gaussian, a step the
mean of B samples, c_D ~ D^-1/2 at a fixed |W0 - W*|) the derived rule predicts the law of the final normalised loss
|W_T - W*|^2 / |W0 - W*|^2 to be the same at every (B, D). Statistic per scale: z of the mean and of the log spread of
the log final loss against the base point, its null the base point rerun on independent seed streams. Controls: lr
~ B/D, constant lr, and the derived lr on a fixed curvature (off the iso-horizon family the engine refuses).

Run: python -m experiments.muon_batch_duration [--seed-sets N]
"""
from __future__ import annotations

import argparse
import functools
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.fuzz.quadratic import Condition, Quadratic, losses, render
from tensor_engine import Mono
from tensor_engine.calculus import Chain, Orthogonal
from tensor_engine.sde import TrainingScale, schedule

CHAIN = Chain(Orthogonal(momentum=0.5))     # fixed memory; a 2-step momentum keeps K >> memory at every scale
FORCE = Quadratic()                         # 8 x 8, isotropic curvature ~ D^-1/2 and Gaussian noise
FIXED = Quadratic(scaling="fixed")          # the same quadratic off the iso-horizon family
BASE = Condition(4, 64)                     # K0 = 64: past the finite-K transient (log loss moves < 0.005 beyond it)
LR0_LOG2 = -3                               # base lr 2^-3, set before the family was run
SEEDS = 32                                  # stacked seeds per run
SCALES = ((1, 4), (1, 16), (4, 16), (16, 16))  # (B, D) over the base: D at fixed B, then B at fixed D; D/B 1..16
THRESHOLD = 4.0                             # |z| above which a scale breaks invariance (chosen before any run)
NULL_PAIRS = 8                              # independent base-vs-base pairs calibrating the statistic
SCHEDULE = schedule(CHAIN.transform, TrainingScale.weak_force())
CONTROLS = {"lr ~ B/D": Mono.of(batch=1, tokens=-1), "constant lr": Mono()}


def conditions() -> tuple[Condition, ...]:
    """The scaled family; each run's steps are the schedule's `steps` rendered at its (B, D)."""
    result = []
    for b, d in SCALES:
        steps = BASE.steps * SCHEDULE.steps.value({"batch": b, "tokens": d})
        if steps != round(steps):
            raise ValueError(f"scale {(b, d)} renders {steps} steps")
        result.append(Condition(BASE.batch * b, round(steps)))
    return tuple(result)


TRAINING = FORCE.training((BASE, *conditions()), BASE)


@functools.cache
def log_losses(arm: str, condition: Condition, seed: int) -> np.ndarray:
    """Log final normalised losses of ``SEEDS`` shipped runs; ``arm``: "rule", a `CONTROLS` key or "fixed curvature"."""
    lr = render(CHAIN, FORCE, BASE, BASE, TRAINING).rule.lr
    mutant = {"lr": CONTROLS[arm] - lr} if arm in CONTROLS else None
    quad = FIXED if arm == "fixed curvature" else FORCE
    rendered = render(CHAIN, FORCE, condition, BASE, TRAINING, mutant=mutant)
    return np.log(losses(rendered, quad, condition, BASE, "lr", [LR0_LOG2], SEEDS, seed)[0])


def _log_sd_variance(x: np.ndarray) -> float:
    """Var of the log sample sd, (kurtosis - 1) / (4 n)."""
    centred = x - x.mean()
    return float((centred ** 4).mean() / (centred ** 2).mean() ** 2 - 1) / (4 * len(x))


def z_scores(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(mean, log spread) z of sample ``x`` against ``y``."""
    mean = (x.mean() - y.mean()) / math.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    spread = (math.log(x.std(ddof=1)) - math.log(y.std(ddof=1))) / math.sqrt(_log_sd_variance(x) + _log_sd_variance(y))
    return float(mean), float(spread)


def null_z(seed_set: int = 0) -> list[tuple[float, float]]:
    """The statistic on ``NULL_PAIRS`` disjoint pairs of base runs from independent seed streams."""
    first = 1000 * (seed_set + 1)
    return [z_scores(log_losses("rule", BASE, first + 2 * i), log_losses("rule", BASE, first + 2 * i + 1))
            for i in range(NULL_PAIRS)]


def family_z(arm: str, seed_set: int = 0) -> list[tuple[float, float]]:
    """The statistic at each scale of the family against the base point (one seed stream per seed set)."""
    base = log_losses(arm, BASE, seed_set)
    return [z_scores(log_losses(arm, condition, seed_set), base) for condition in conditions()]


def breaks(z: list[tuple[float, float]]) -> bool:
    return max(abs(value) for pair in z for value in pair) > THRESHOLD


def drift_slope(arm: str, seed_set: int = 0) -> float:
    """d (mean log final loss) / d log(D/B) over the base and the family (least squares)."""
    points = (BASE, *conditions())
    x = [math.log(c.steps) for c in points]
    y = [log_losses(arm, c, seed_set).mean() for c in points]
    return float(np.polyfit(x, y, 1)[0])


ARMS = ("rule", *CONTROLS, "fixed curvature")


def main(argv=None) -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--seed-sets", type=int, default=1)
    seed_sets = args.parse_args(argv).seed_sets
    print(f"schedule: lr {SCHEDULE.lr}, steps {SCHEDULE.steps}, decoupled decay {SCHEDULE.weight_decay_decoupled}")
    for s in range(seed_sets):
        null = null_z(s)
        print(f"seed set {s}: null max |z| {max(abs(v) for p in null for v in p):.2f}, "
              f"mean z^2 {np.mean([p[0] ** 2 for p in null]):.2f} (mean), "
              f"{np.mean([p[1] ** 2 for p in null]):.2f} (spread)")
        print("arm               " + "  ".join(f"B{c.batch}K{c.steps}".rjust(14) for c in conditions())
              + "   slope  verdict")
        for arm in ARMS:
            z = family_z(arm, s)
            cells = "  ".join(f"{m:+6.1f}/{v:+6.1f}" for m, v in z)
            verdict = "breaks" if breaks(z) else "invariant"
            print(f"{arm:17} {cells}  {drift_slope(arm, s):+.3f}  {verdict}")
            means = "  ".join(f"{log_losses(arm, c, s).mean():14.3f}" for c in conditions())
            print(f"  mean log loss   {means}  (base {log_losses(arm, BASE, s).mean():.3f})")


if __name__ == "__main__":
    main()
