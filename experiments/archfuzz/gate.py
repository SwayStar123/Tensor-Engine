"""The referee of a synthesized module: which measured slopes miss the engine's exponents.

Null: the engine's exponent is the asymptotic slope, so an error is seed noise plus finite-size bias. Three
measurements of `validate.module_conformance`, each on its own seeds:
  * pilot (`PILOT` seeds): a check whose point estimate leaves the band on a closed side is a suspect; a run without
    suspects passes. Only this look reads every check, and it decides nothing but what is tested.
  * confirmation (`CONFIRM` held-out seeds): each suspect is tested at ``ALPHA / suspects`` (`Check.failure`: beyond the
    band plus its Student-t margin). Selection and test use disjoint seeds, so the split is over the suspects only.
  * scale-up (`CONFIRM` further seeds, every size times `SCALE_UP`): a suspect failing the confirmation is a miss only
    if it fails again, on the same side, at the doubled sizes, without its error shrinking: an error significantly
    smaller there (one-sided, the same level) is drifting, a bias still decaying or a crossover, not a power law off.
A suspect that neither fails nor is powered (k se above the band) is underpowered: reported, never a miss.
The band is calibrated on modules whose conformance the repository's tests assert (`null`), never chosen by hand.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from tensor_engine import ADAFACTOR, ADAM, LION, MUON, SGD, SHAMPOO, SOAP
from tensor_engine.validate import Check, module_conformance, t_isf

ALPHA = 0.05        # family-wise false-positive level of one run (a module under one optimizer, every axis)
PILOT = 4
CONFIRM = 12
SCALE_UP = 2
BAND_STEP = 0.01    # a calibrated band is an excess rounded up to this step
# Gradients are measured at init, where their sums are incoherent (CLT): compared with the engine's init-scale ones.
GRADIENT_SCALE = "init"
# `null.calibrate` on the calibration half of `null.CASES` (see `python -m experiments.archfuzz.null`)
BAND = 0.25
# torch's AdamW is ADAM's descriptor: decoupled decay is a rule field, and no weight decay runs in the measured step
OPTIMIZERS = {"adam": ADAM, "muon": MUON, "soap": SOAP, "shampoo": SHAMPOO, "lion": LION, "adafactor": ADAFACTOR,
              "sgd": SGD}

Key = tuple[str, str, str]      # axis, quantity, name


@dataclass(frozen=True)
class Finding:
    """One suspect's verdict: its errors (measured - engine) at the confirmation and, if measured, the scale-up."""
    key: Key
    verdict: str                # miss / drifting / finite_size / underpowered / pass
    engine: float
    error: float
    se: float
    scaled_error: float | None = None
    scaled_se: float | None = None

    def __str__(self) -> str:
        axis, quantity, name = self.key
        scaled = "" if self.scaled_error is None else f"; x{SCALE_UP} sizes {self.scaled_error:+.2f} se {self.scaled_se:.3f}"
        return (f"{self.verdict}: {axis} {quantity} {name}: engine {self.engine:+.2f}, error {self.error:+.2f} "
                f"se {self.se:.3f}{scaled}")


@dataclass(frozen=True)
class Verdict:
    checks: int                         # gated checks of the pilot
    ungated: int                        # undetermined or uncalibrated checks: measured, never judged
    findings: tuple[Finding, ...]       # one per suspect

    def of(self, verdict: str) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.verdict == verdict)

    @property
    def kind(self) -> str:
        """The run's verdict: its worst finding's."""
        return next((v for v in ("miss", "drifting", "underpowered", "finite_size") if self.of(v)), "pass")


def gated(checks: Mapping[Key, Check]) -> dict[Key, Check]:
    return {k: c for k, c in checks.items() if c.undetermined is None and c.uncalibrated is None}


def measure(case, traced, derivation, rules, optimizer, *, seeds: int, first_seed: int,
            scale: int = 1) -> dict[Key, Check]:
    """Every check of one `module_conformance` run at ``case.ratios`` times ``scale``."""
    ratios = {axis: tuple(scale * r for r in rs) for axis, rs in case.ratios.items()}
    result = module_conformance(case.build, case.example, traced, derivation, rules, optimizer, ratios=ratios,
                                seeds=seeds, first_seed=first_seed, allow_unobservable=True,
                                gradient_scale=GRADIENT_SCALE)
    return {(axis, c.quantity, c.name): c for axis, checks in result.items() for c in checks}


def excess(check: Check, margin: float) -> float:
    """How far the error sits beyond its closed sides less ``margin`` (the least band it does not leave); a NaN
    slope, or one below its attained floor by more, is infinitely far."""
    if math.isnan(check.error):
        return math.inf
    low, high = check.band(0.0)
    beyond = max(low - check.error, check.error - high, 0.0)
    if check.floor is not None:
        beyond = max(beyond, check.floor - check.measured)
    return beyond - margin


def suspects(pilot: Mapping[Key, Check], band: float) -> list[Key]:
    return [k for k, c in gated(pilot).items() if excess(c, 0.0) > band]


def _side(check: Check) -> int:
    return 1 if check.error > 0 else -1


def judge(pilot: Mapping[Key, Check], confirm: Callable[[], Mapping[Key, Check]],
          scaled: Callable[[], Mapping[Key, Check]], band: float = BAND) -> Verdict:
    """The sequential procedure on its measurements; ``confirm`` and ``scaled`` are measured only when read."""
    live = gated(pilot)
    keys = suspects(pilot, band)
    if not keys:
        return Verdict(len(live), len(pilot) - len(live), ())
    level = ALPHA / len(keys)
    confirmed = confirm()
    failing = [k for k in keys if confirmed[k].failure(band, level) is not None]
    grown = scaled() if failing else {}
    findings = []
    for k in keys:
        c, s = confirmed[k], grown.get(k)
        if k not in failing:
            verdict = "pass" if c.seeds_needed(band, level) is None else "underpowered"
        elif s.failure(band, level) is not None and _side(s) == _side(c):
            shrink = (abs(c.error) - abs(s.error)) / math.hypot(c.se, s.se)
            verdict = "drifting" if shrink > t_isf(level, min(c.seeds, s.seeds) - 1) else "miss"
        else:
            verdict = "finite_size" if s.seeds_needed(band, level) is None else "underpowered"
        findings.append(Finding(k, verdict, c.engine, c.error, c.se, s and s.error, s and s.se))
    return Verdict(len(live), len(pilot) - len(live), tuple(findings))


@dataclass
class Looks:
    """One referee's measurements; the confirmation and scale-up stay None until read."""
    pilot: dict[Key, Check]
    confirm: dict[Key, Check] | None = None
    scaled: dict[Key, Check] | None = None


def _donor(pilot: Mapping[Key, Check], keys: list[Key], earlier: list[Looks]) -> Looks | None:
    """The earlier looks that already hold this run's later looks: its suspects are all measured at init (before any
    step) and their pilot checks equal the earlier run's exactly, so the same seeds repeat the same measurement."""
    return next((looks for looks in earlier
                 if all(k[1] != "delta" and looks.pilot.get(k) == pilot[k] for k in keys)), None)


def referee(case, traced, derivation, rules, optimizer, *, band: float = BAND, first_seed: int = 0,
            earlier: list[Looks] | None = None) -> Verdict:
    """`judge` a traced case under ``optimizer``'s ``rules``, each look measured on its own seeds. ``earlier``: the
    looks of the same module's other optimizers (`_donor`); this run's are appended."""
    def run(seeds: int, offset: int, scale: int = 1):
        return measure(case, traced, derivation, rules, optimizer, seeds=seeds, first_seed=first_seed + offset,
                       scale=scale)

    looks = Looks(run(PILOT, 0))
    donor = _donor(looks.pilot, suspects(looks.pilot, band), earlier or [])

    def confirm():
        looks.confirm = donor.confirm if donor and donor.confirm else run(CONFIRM, PILOT)
        return looks.confirm

    def scaled():
        looks.scaled = donor.scaled if donor and donor.scaled else run(CONFIRM, PILOT + CONFIRM, SCALE_UP)
        return looks.scaled

    verdict = judge(looks.pilot, confirm, scaled, band)
    if earlier is not None:
        earlier.append(looks)
    return verdict


def run_excess(pilot: Mapping[Key, Check], confirmed: Mapping[Key, Check], grown: Mapping[Key, Check]) -> float:
    """The least band (a multiple of `BAND_STEP`) at which `judge` finds no miss in these measurements."""
    steps = 1
    while judge(pilot, lambda: confirmed, lambda: grown, steps * BAND_STEP).kind == "miss":
        steps += 1
    return steps * BAND_STEP
