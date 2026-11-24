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
from tensor_engine.validate import Check, module_conformance, n_tests, t_isf

ALPHA = 0.05        # family-wise false-positive level of one run (a module under one optimizer, every axis)
PILOT = 4
CONFIRM = 12
SCALE_UP = 2
BAND_STEP = 0.01    # a calibrated band is an excess rounded up to this step
MAX_BAND = 4.0      # `run_excess` looks no further: no exponent of a supported op is this far off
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


def excess(check: Check) -> float:
    """How far the error sits beyond its closed sides (the least band it does not leave); a NaN slope is infinitely
    far, and a slope below its attained floor as far as it is below."""
    if math.isnan(check.error):
        return math.inf
    low, high = check.band(0.0)
    beyond = max(low - check.error, check.error - high, 0.0)
    return beyond if check.floor is None else max(beyond, check.floor - check.measured)


def suspects(pilot: Mapping[Key, Check], band: float) -> list[Key]:
    return [k for k, c in gated(pilot).items() if excess(c) > band]


def _powered(check: Check, band: float, level: float) -> bool:
    return math.isfinite(check.se) and check.seeds_needed(band, level) is None


def _verdict(c: Check | None, s: Check | None, band: float, level: float) -> str:
    """One suspect's verdict from its confirmation and scale-up checks (None: that look does not gate it, so it is
    not judged). A NaN slope fails (`Check.failure`); one at either size has no side and no shrinkage to read."""
    if c is None:
        return "underpowered"
    if c.failure(band, level) is None:
        return "pass" if _powered(c, band, level) else "underpowered"
    if s is None:
        return "underpowered"
    if s.failure(band, level) is None:
        return "finite_size" if _powered(s, band, level) else "underpowered"
    if any(math.isnan(x) for x in (c.error, s.error, c.se, s.se)):
        return "miss"
    if (c.error > 0) != (s.error > 0):
        return "finite_size"
    shrink = (abs(c.error) - abs(s.error)) / math.hypot(c.se, s.se)
    return "drifting" if shrink > t_isf(level, min(c.seeds, s.seeds) - 1) else "miss"


def judge(pilot: Mapping[Key, Check], confirm: Callable[[], Mapping[Key, Check]],
          scaled: Callable[[], Mapping[Key, Check]], band: float = BAND) -> Verdict:
    """The sequential procedure on its measurements; ``confirm`` and ``scaled`` are measured only when read. The level
    splits over the suspects' tests (`n_tests`: a floored check is two)."""
    live = gated(pilot)
    keys = suspects(pilot, band)
    if not keys:
        return Verdict(len(live), len(pilot) - len(live), ())
    level = ALPHA / n_tests([pilot[k] for k in keys])
    confirmed = gated(confirm())
    failing = any(k in confirmed and confirmed[k].failure(band, level) is not None for k in keys)
    grown = gated(scaled()) if failing else {}
    findings = []
    for k in keys:
        c, s = confirmed.get(k), grown.get(k)
        shown = c or pilot[k]
        findings.append(Finding(k, _verdict(c, s, band, level), shown.engine, shown.error, shown.se,
                                s and s.error, s and s.se))
    return Verdict(len(live), len(pilot) - len(live), tuple(findings))


@dataclass
class Looks:
    """One referee's measurements; the confirmation and scale-up stay None until read."""
    pilot: dict[Key, Check]
    confirm: dict[Key, Check] | None = None
    scaled: dict[Key, Check] | None = None


def _donor(pilot: Mapping[Key, Check], keys: list[Key], earlier: list[Looks]) -> Looks | None:
    """The earlier looks taken to hold this run's later looks: its suspects are all measured at init (before any
    step) and their pilot checks equal the earlier run's exactly. Inferred, not verified: equal slopes and standard
    errors on the same seeds are read as the same init and the same measurement."""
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
    """The least band (a multiple of `BAND_STEP`) at which `judge` finds no miss in these measurements; infinite if
    none up to `MAX_BAND` does (a NaN slope misses at every band)."""
    for steps in range(1, round(MAX_BAND / BAND_STEP) + 1):
        if judge(pilot, lambda: confirmed, lambda: grown, steps * BAND_STEP).kind != "miss":
            return steps * BAND_STEP
    return math.inf
