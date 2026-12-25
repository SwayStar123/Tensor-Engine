"""A conformance run's design chosen from its derivation and a pilot, in place of a case's hand-set ratios and seeds.

Ratios: among the candidate ladders, the fewest rows measured across a crossover of the derivation
(`validate.first_step_crossings`, `damped_crossings`), then the least predicted cost. Seeds: the closed form of the
slope estimator's variance. A seed's slope is w . log q / 2 over the ratios' log mean squares q, w the least-squares
weights, and the ratios' draws are independent, so its variance is sum_i w_i^2 sigma_i^2 / 4 with sigma_i^2 the seeds'
variance of log q at ratio i: read once from a pilot on the union of the ladders, it prices every sub-ladder without
running it. With no pilot, sigma^2 <= pi^2 / 2 (a Gaussian tensor's mean square has at least one degree of freedom) bounds it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tensor_engine import validate
from tensor_engine.validate import DEFAULT_RATIOS, POWER_MARGIN, t_ppf

from experiments.generic_conformance.harness import OPTIMIZERS, Design, Run, conformance_cases, derivation, run

PILOT_SEEDS = 4
ROUNDS = 3              # the pilot's variance is from few seeds: a run left underpowered is topped up, at most twice
GAUSSIAN_LOG_VAR = math.pi ** 2 / 2     # var(log chi^2_1) = psi'(1/2): one degree of freedom


def ladders(own: tuple) -> list[tuple]:
    """The candidate ladders from a case's smallest ratio up (no smaller sizes than its allowance was stated at)."""
    low = own[0]
    found = [own, (low, 4 * low, 16 * low), (low, 2 * low, 4 * low), (low, 2 * low, 4 * low, 8 * low)]
    return list(dict.fromkeys(found))


def crossed(kind: str, axis: str, opt: str, ratios: tuple) -> set:
    """The first-step and damped rows the derivation gives no one exponent over ``ratios``."""
    d, optimizer = derivation(kind, opt), OPTIMIZERS[opt]
    first = {(q, n) for n, r in d.params.items() if r.mu is not None
             and validate.first_step_crossings(d, n, optimizer, axis, ratios) for q in ("update", "own")}
    return first | {("damped", n) for n in validate.eps_params(d, optimizer)
                    if validate.damped_crossings(d, n, optimizer, axis, ratios)}


def weights(ratios: tuple) -> np.ndarray:
    x = np.log(np.asarray(ratios, dtype=float))
    return (x - x.mean()) / ((x - x.mean()) ** 2).sum()


def slope_variance(log_var: dict, ratios: tuple) -> float:
    """A seed's slope variance on ``ratios`` from the per-ratio log-variances ({ratio: sigma^2})."""
    return float((weights(ratios) ** 2 * np.array([log_var[r] for r in ratios])).sum() / 4)


def seeds_for(variance: float, allowance: float, level: float, sided: int = 2) -> int:
    """The fewest seeds whose Student-t margin at ``level`` is within ``allowance`` at a per-seed slope ``variance``."""
    n = 2
    while t_ppf(1 - level / sided, n - 1) * math.sqrt(variance / n) > allowance:
        n += 1
    return n


def worst_case_seeds(ratios: tuple, allowance: float, level: float) -> int:
    """`seeds_for` with no pilot: every ratio's log-variance at one Gaussian degree of freedom's."""
    return seeds_for(slope_variance(dict.fromkeys(ratios, GAUSSIAN_LOG_VAR), ratios), allowance, level)


@dataclass(frozen=True)
class Planned:
    pilot: Run          # PILOT_SEEDS on the union of the candidate ladders
    crossed: dict       # ladder -> its crossed rows
    predicted: dict     # ladder -> (seeds, seconds) the closed form predicts
    runs: tuple         # the chosen ladder's runs, the last one the verdict

    @property
    def final(self) -> Run:
        return self.runs[-1]

    @property
    def seconds(self) -> float:
        """Every second spent: the pilot, and each round rerun from seed 0 (the prototype does not merge rounds)."""
        return self.pilot.total + sum(r.total for r in self.runs)

    @property
    def merged_seconds(self) -> float:
        """What a harness keeping a round's seeds would spend: the pilot's ratios off the chosen ladder and the last
        run (equal seconds per ratio assumed within the pilot)."""
        union, chosen = self.pilot.design.ratios, self.final.design.ratios
        return self.pilot.seconds["measure"] * (1 - len(chosen) / len(union)) + self.final.total


def plan(kind: str, axis: str, opt: str) -> Planned:
    case = conformance_cases()[kind]
    own = tuple(dict(case.kwargs).get("ratios", DEFAULT_RATIOS))
    crossings = {ladder: crossed(kind, axis, opt, ladder) for ladder in ladders(own)}
    fewest = min(len(rows) for rows in crossings.values())
    candidates = [ladder for ladder, rows in crossings.items() if len(rows) == fewest]
    union = tuple(sorted({ratio for ladder in candidates for ratio in ladder}))
    pilot = run(kind, axis, opt, Design(union, PILOT_SEEDS))
    level = pilot.level     # the union's rows: the chosen ladder's gate recomputes its own
    per_ratio = pilot.seconds["measure"] / PILOT_SEEDS / len(union)
    predicted = {}
    for ladder in candidates:
        keys = pilot.log_var.keys() - crossings[ladder]
        worst = max((slope_variance(dict(zip(union, pilot.log_var[key])), ladder) for key in keys), default=0.0)
        seeds = max(PILOT_SEEDS, math.ceil(POWER_MARGIN * seeds_for(worst, case.allowance, level)))
        predicted[ladder] = (seeds, seeds * per_ratio * len(ladder))
    ladder = min(candidates, key=lambda found: predicted[found][1])
    seeds, runs = predicted[ladder][0], []
    for _ in range(ROUNDS):
        runs.append(run(kind, axis, opt, Design(ladder, seeds)))
        needs = [row.needed for row in runs[-1].rows if row.status == "underpowered"]
        if not needs:
            break
        seeds = math.ceil(POWER_MARGIN * max(needs))
    return Planned(pilot, crossings, predicted, tuple(runs))
