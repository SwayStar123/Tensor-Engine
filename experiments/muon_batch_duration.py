"""Fixed-memory Muon's weak-force batch / duration schedule, executed by the shipped `EngineOptimizer`.

`sde.schedule(Orthogonal(), training)` derives lr ~ (B/D)^1/2 over D/B steps. On the fuzzer's frozen isotropic matrix
quadratic (`experiments.fuzz.quadratic`: g = c_D (W - W*) + sigma xi, xi iid Gaussian, a step the mean of B samples,
c_D ~ D^-1/2 at a fixed |W0 - W*|) the derived rule predicts the law of the final normalised loss
|W_T - W*|^2 / |W0 - W*|^2 to be the same at every (B, D). Statistic per scale: z of the mean and of the log spread of
the log final loss against the base point, its null the base point rerun on independent seed streams. Controls: lr
~ B/D, constant lr, the derived lr on a fixed curvature (off the iso-horizon family the engine refuses), and the
derived lr times (B/D)^(+-0.1) (`MUTANTS`): the statistic must resolve the exponent to `RESOLUTION`. The base lr is
derived `OCTAVES_BELOW` octaves under the linear surrogate's optimum (`Setup.lr0_log2`).

Two setups (`SETUPS`, by momentum): 0.5, and the MUON preset's 0.95 at K0 = 2048 base steps, inside the rule's
linear-response conditions at its offset's direction (`response_correction.response_conditions`).

Run: python -m experiments.muon_batch_duration [--seed-sets N] [--momentum MU]
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.fuzz.quadratic import Condition, Quadratic, losses, render
from tensor_engine import Mono
from tensor_engine.calculus import Chain, Orthogonal
from tensor_engine.cubic_response import cubic_response
from tensor_engine.linear_lag import optimum
from tensor_engine.newton_schulz import newton_schulz_polynomial
from tensor_engine.sde import ScheduleExponents, TrainingScale, schedule

SEEDS = 64                                  # stacked seeds per run (32 left the +0.1 mutant at |z| 4.2)
OCTAVES_BELOW = 2                           # the base lr under the linear surrogate's optimum (`Setup.lr0_log2`)
THRESHOLD = 4.0                             # |z| above which a scale breaks invariance (chosen before any run)
NULL_PAIRS = 16                             # independent base-vs-base pairs calibrating the statistic
CONTROLS = {"lr ~ B/D": Mono.of(batch=1, tokens=-1), "constant lr": Mono()}
RESOLUTION = Fraction(1, 10)                # the exponent error on B/D the statistic must resolve (`MUTANTS` break)
MUTANTS = {f"rule (B/D)^{sign * RESOLUTION:+}": Mono.of(batch=sign * RESOLUTION, tokens=-sign * RESOLUTION)
           for sign in (1, -1)}             # the rule's lr times (B/D)^(+-RESOLUTION): negative controls
ARMS = ("rule", *CONTROLS, *MUTANTS, "fixed curvature")


@dataclass(frozen=True)
class Setup:
    """A fixed-memory Muon run family: ``quad`` (curvature ~ D^-1/2, the iso-horizon family), its ``base`` point and
    the ``scales`` (B, D) over the base."""
    momentum: float
    quad: Quadratic
    base: Condition
    scales: tuple[tuple[Fraction, Fraction], ...]

    @property
    def chain(self) -> Chain:
        return Chain(Orthogonal(momentum=self.momentum))

    @property
    def fixed(self) -> Quadratic:
        """The same quadratic off the iso-horizon family."""
        return dataclasses.replace(self.quad, scaling="fixed")

    def conditions(self) -> tuple[Condition, ...]:
        """The scaled family; each run's steps are D/B."""
        result = []
        for b, d in self.scales:
            batch, tokens = self.base.batch * b, self.base.tokens * d
            if batch != round(batch) or tokens % batch:
                raise ValueError(f"scale {(b, d)} renders batch {batch}, steps {tokens / batch}")
            result.append(Condition(round(batch), round(tokens / batch)))
        return tuple(result)

    @functools.cached_property
    def training(self) -> TrainingScale:
        return self.quad.training((self.base, *self.conditions()), self.base)

    @functools.cached_property
    def schedule(self) -> ScheduleExponents:
        """The engine's derivation at this family's own TrainingScale."""
        return schedule(self.chain.transform, self.training)

    @functools.cached_property
    def lr0_log2(self) -> float:
        """The base lr's multiplier, `OCTAVES_BELOW` octaves under the exact linear surrogate's optimum at the base
        point (`linear_lag.optimum`), where the final loss reads the lr to first order (at the optimum it is flat in
        it): the surrogate's per-step gain eta is lr j h sqrt(B), j the quintic's linear gain (`cubic_response`), h
        the curvature, per-step noise B^-1/2."""
        base = self.base
        filter_ = self.chain.transform.momentum_filter(None)
        eta = optimum(filter_, self.quad.ratio * math.sqrt(base.batch), base.steps)
        j = cubic_response(newton_schulz_polynomial, self.quad.n, self.quad.n).j
        h = float(self.quad.curvature(1.0).flatten()[0])
        rendered = render(self.chain, self.quad, base, base, self.training).group["lr"]
        return eta - OCTAVES_BELOW - math.log2(j * h * math.sqrt(base.batch) * rendered)

    def filtered_ratio(self) -> float:
        """The largest filtered A/sigma the engine reads (`TrainingScale._dominant`): the stated ratio along A over the
        step noise B^-1/2 at each corner of the family's (B, D) box, times the executed filter's
        `Filter.amplification`."""
        training = self.training
        ranges = [(low, high) for _, low, high in training.axis_ranges]
        corners = ({"batch": batch, "tokens": tokens} for batch in ranges[0] for tokens in ranges[1])
        largest = max(training.mean_gradient.value(c) * math.sqrt(c["batch"]) for c in corners)
        amplification = self.chain.transform.momentum_filter((self.momentum, 0.0)).amplification
        return amplification * training.mean_noise_ratio * largest


def _filtered_at(setup: Setup, target: float) -> Setup:
    """``setup`` with its quadratic's ratio scaled so its largest filtered A/sigma (`Setup.filtered_ratio`) is
    ``target``."""
    quad = dataclasses.replace(setup.quad, ratio=setup.quad.ratio * target / setup.filtered_ratio())
    return dataclasses.replace(setup, quad=quad)


SETUPS = {
    # 8 x 8, isotropic curvature ~ D^-1/2, Gaussian noise; the base at the box's largest B and smallest D, so every
    # corner runs >= 64 steps, inside the rule's response conditions (`response_correction`); D at fixed B, then B at
    # fixed D, D/B x16; filtered A/sigma 0.2 at the box's largest corner
    0.5: _filtered_at(Setup(0.5, Quadratic(), Condition(16, 64), ((1, 4), (1, 16), (Fraction(1, 4), 1),
                                                                  (Fraction(1, 16), 1))), 0.2),
    # mean-to-noise per sample 0.025: noise-dominated after the filter at every point (`filtered_ratio`); D at fixed
    # B, then B at fixed D, D/B x4
    0.95: Setup(0.95, Quadratic(ratio=0.025), Condition(4, 2048), ((1, 4), (Fraction(1, 4), 1))),
}


@functools.cache
def log_losses(setup: Setup, arm: str, condition: Condition, seed: int) -> np.ndarray:
    """Log final normalised losses of ``SEEDS`` shipped runs; ``arm``: "rule", a `CONTROLS` or `MUTANTS` key or "fixed
    curvature"."""
    lr = render(setup.chain, setup.quad, setup.base, setup.base, setup.training).rule.lr
    mutant = {"lr": CONTROLS[arm] - lr} if arm in CONTROLS else {"lr": MUTANTS[arm]} if arm in MUTANTS else None
    quad = setup.fixed if arm == "fixed curvature" else setup.quad
    rendered = render(setup.chain, setup.quad, condition, setup.base, setup.training, mutant=mutant)
    return np.log(losses(rendered, quad, condition, setup.base, "lr", [setup.lr0_log2], SEEDS, seed)[0])


def _log_sd_variance(x: np.ndarray) -> float:
    """Var of the log sample sd, (kurtosis - 1) / (4 n)."""
    centred = x - x.mean()
    return float((centred ** 4).mean() / (centred ** 2).mean() ** 2 - 1) / (4 * len(x))


def z_scores(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(mean, log spread) z of sample ``x`` against ``y``."""
    mean = (x.mean() - y.mean()) / math.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    spread = (math.log(x.std(ddof=1)) - math.log(y.std(ddof=1))) / math.sqrt(_log_sd_variance(x) + _log_sd_variance(y))
    return float(mean), float(spread)


def null_z(setup: Setup, seed_set: int = 0) -> list[tuple[float, float]]:
    """The statistic on ``NULL_PAIRS`` disjoint pairs of base runs from independent seed streams."""
    first = 1000 * (seed_set + 1)
    return [z_scores(log_losses(setup, "rule", setup.base, first + 2 * i),
                     log_losses(setup, "rule", setup.base, first + 2 * i + 1)) for i in range(NULL_PAIRS)]


def family_z(setup: Setup, arm: str, seed_set: int = 0) -> list[tuple[float, float]]:
    """The statistic at each scale of the family against the base point (one seed stream per seed set)."""
    base = log_losses(setup, arm, setup.base, seed_set)
    return [z_scores(log_losses(setup, arm, condition, seed_set), base) for condition in setup.conditions()]


def breaks(z: list[tuple[float, float]]) -> bool:
    return max(abs(value) for pair in z for value in pair) > THRESHOLD


def drift_slope(setup: Setup, arm: str, seed_set: int = 0) -> float:
    """d (mean log final loss) / d log(D/B) over the base and the family (least squares)."""
    points = (setup.base, *setup.conditions())
    x = [math.log(c.steps) for c in points]
    y = [log_losses(setup, arm, c, seed_set).mean() for c in points]
    return float(np.polyfit(x, y, 1)[0])


def main(argv=None) -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--seed-sets", type=int, default=1)
    args.add_argument("--momentum", type=float, choices=sorted(SETUPS), default=0.5)
    parsed = args.parse_args(argv)
    setup = SETUPS[parsed.momentum]
    print(f"schedule: lr {setup.schedule.lr}, steps {setup.schedule.steps}, decoupled decay "
          f"{setup.schedule.weight_decay_decoupled}; largest filtered A/sigma {setup.filtered_ratio():.3f}")
    for s in range(parsed.seed_sets):
        null = null_z(setup, s)
        print(f"seed set {s}: null max |z| {max(abs(v) for p in null for v in p):.2f}, "
              f"mean z^2 {np.mean([p[0] ** 2 for p in null]):.2f} (mean), "
              f"{np.mean([p[1] ** 2 for p in null]):.2f} (spread)")
        print("arm               " + "  ".join(f"B{c.batch}K{c.steps}".rjust(14) for c in setup.conditions())
              + "   slope  verdict")
        for arm in ARMS:
            z = family_z(setup, arm, s)
            cells = "  ".join(f"{m:+6.1f}/{v:+6.1f}" for m, v in z)
            verdict = "breaks" if breaks(z) else "invariant"
            print(f"{arm:17} {cells}  {drift_slope(setup, arm, s):+.3f}  {verdict}")
            means = "  ".join(f"{log_losses(setup, arm, c, s).mean():14.3f}" for c in setup.conditions())
            print(f"  mean log loss   {means}  (base {log_losses(setup, arm, setup.base, s).mean():.3f})")


if __name__ == "__main__":
    main()
