"""The referee of a synthesized module: which measured slopes miss the engine's exponents, and which rows fail
outright.

Null: the engine's exponent is the asymptotic slope, so an error is seed noise plus finite-size bias. Three looks of
`validate.module_conformance`, each on its own seeds:
  * pilot (`PILOT` seeds): a check whose point estimate leaves the band on a closed side is a suspect; a row exactly
    zero at every ratio where the derivation predicts no structural zero (`validate.Finding.unexpected_zero`) is a
    zero suspect; none: pass.
  * confirmation (`CONFIRM` held-out seeds): each suspect is tested at ``ALPHA`` over the suspects' tests
    (`Check.failure`: beyond the band plus its Student-t margin).
  * scale-up (`CONFIRM` further seeds, every size times `SCALE_UP`): a miss fails again, on the same side, without
    its error shrinking; a significantly smaller error there is drifting (a decaying bias or a crossover).
A suspect neither failing nor powered is underpowered; a zero suspect is a miss if it is zero again at the
confirmation seeds (no seed noise makes a nonzero row exactly zero at every size), else it passes. Any other failed
`validate.Finding` (a signal at rounding residue, a zero at some ratios only) has no calibrated null: reported as a
finding, never a miss. Only slope checks along axes the null covers, and
runs under optimizers it covers, are judged (`CALIBRATED_AXES`, `CALIBRATED_OPTIMIZERS`); `BAND` is `null`'s frozen
selection.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from tensor_engine import ADAFACTOR, ADAM, LION, MUON, SGD, SHAMPOO, SOAP
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.validate import CLASS_QUANTITIES, Check, Finding as Deterministic, module_conformance, n_tests, t_isf

ALPHA = 0.05        # the level of one run's test (a module under one optimizer, every axis)
PILOT = 4
CONFIRM = 12
SCALE_UP = 2
# Gradients are measured at init, where their sums are incoherent (CLT): compared with the engine's init-scale ones.
GRADIENT_SCALE = "init"
# torch's AdamW is ADAM's descriptor: decoupled decay is a rule field, and no weight decay runs in the measured step
OPTIMIZERS = {"adam": ADAM, "muon": MUON, "soap": SOAP, "shampoo": SHAMPOO, "lion": LION, "adafactor": ADAFACTOR,
              "sgd": SGD}
# `null.select`'s frozen selection on master 36fae2e and what its units cover (findings 2026-11-25); a check along
# another axis is not judged, a run under another optimizer is reported uncalibrated
BAND = 0.25
CALIBRATED_AXES = ("width", "depth")
CALIBRATED_OPTIMIZERS = ("adam", "muon", "lion", "adafactor", "sgd")

Key = tuple[str, str, str]      # axis, quantity, name
STEPPED = ("delta", "own", *CLASS_QUANTITIES)       # the quantities read after the first step
_ZERO = re.compile(r"(\w+) (\S+): a seed's RMS is zero.* along (\w+)$", re.DOTALL)


class ZeroRow(Exception):
    """One seed's measured row is exactly zero where the others are not: no slope exists (`validate._checks` raises
    it as a plain error; a zero seed mean is a failed `validate.Finding`, which `judge` reads)."""

    def __init__(self, quantity: str, name: str, axis: str):
        super().__init__(f"{quantity} {name}: a seed exactly zero along {axis}")
        self.quantity, self.name, self.axis = quantity, name, axis


class Look(dict):
    """One measurement's checks by `Key`, and the (axis, quantity, name) it could not observe."""
    unobservable: tuple = ()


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
        scaled = ("" if self.scaled_error is None
                  else f"; x{SCALE_UP} sizes {self.scaled_error:+.2f} se {self.scaled_se:.3f}")
        return (f"{self.verdict}: {axis} {quantity} {name}: engine {self.engine:+.2f}, error {self.error:+.2f} "
                f"se {self.se:.3f}{scaled}")


@dataclass(frozen=True)
class Failed:
    """A failed `validate.Finding`'s verdict: a zero suspect's by its held-out row (`judge`), any other's finding."""
    key: Key
    verdict: str
    reason: str             # the pilot's `validate.Finding.failed`
    zero: bool              # its `validate.Finding.unexpected_zero`

    def __str__(self) -> str:
        axis, quantity, name = self.key
        return f"{self.verdict}: {axis} {quantity} {name}: {self.reason}"


@dataclass(frozen=True)
class Verdict:
    checks: int                         # the pilot's judged slope checks
    ungated: int                        # its other checks: deterministic, undetermined, uncalibrated, or along an
                                        # uncalibrated axis
    unobservable: int                   # the quantities the measurement could not observe
    findings: tuple[Finding | Failed, ...]      # one per suspect

    def of(self, verdict: str) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.verdict == verdict)

    @property
    def kind(self) -> str:
        """The run's verdict: its worst finding's."""
        return next((v for v in ("miss", "drifting", "underpowered", "finite_size", "finding") if self.of(v)), "pass")


def failed(checks: Mapping[Key, Check], zero: bool) -> list[Key]:
    """The failed `validate.Finding`s, along any axis, that are (``zero``) or are not unexpected zero rows."""
    return [k for k, c in checks.items()
            if isinstance(c, Deterministic) and c.failed is not None and c.unexpected_zero == zero]


def gated(checks: Mapping[Key, Check]) -> dict[Key, Check]:
    """The slope checks the gate judges; a deterministic `validate.Finding` (no slope) counts as ungated."""
    return {k: c for k, c in checks.items() if not isinstance(c, Deterministic)
            and c.undetermined is None and c.uncalibrated is None and k[0] in CALIBRATED_AXES}


def measure(case, traced, derivation, rules, optimizer, *, seeds: int, first_seed: int, scale: int = 1) -> Look:
    """One `module_conformance` run at ``case.ratios`` times ``scale``; a seed's exactly zero row raises `ZeroRow`."""
    ratios = {axis: tuple(scale * r for r in rs) for axis, rs in case.ratios.items()}
    try:
        result = module_conformance(case.build, case.example, traced, derivation, rules, optimizer, ratios=ratios,
                                    seeds=seeds, first_seed=first_seed, allow_unobservable=True,
                                    gradient_scale=GRADIENT_SCALE)
    except (ValueError, UnsupportedMeasurementError) as error:
        if (zero := _ZERO.match(str(error))) is None:
            raise
        raise ZeroRow(*zero.groups()) from error
    look = Look({(axis, c.quantity, c.name): c for axis, checks in result.items() for c in checks})
    look.unobservable = tuple((u.axis, u.quantity, u.name) for u in result.unobservable)
    return look


def excess(check: Check) -> float:
    """How far the error sits beyond its closed sides; a NaN slope infinitely far, one below its attained floor as far
    as it is below."""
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
    not judged). A NaN slope fails (`Check.failure`) and has no side or shrinkage to read."""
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
    shrunk = abs(c.error) - abs(s.error) > t_isf(level, min(c.seeds, s.seeds) - 1) * math.hypot(c.se, s.se)
    return "drifting" if shrunk else "miss"


def judge(pilot: Look, confirm: Callable[[], Mapping[Key, Check]], scaled: Callable[[], Mapping[Key, Check]],
          band: float) -> Verdict:
    """The sequential procedure on its looks; ``confirm`` and ``scaled`` are measured only when read. The level splits
    over the suspects' tests (`n_tests`: a floored check is two). A zero suspect is judged by its held-out row: zero
    again a miss, another failed finding a finding, a slope as any suspect (its test then counted), none unjudged."""
    live = gated(pilot)
    keys, zeros = suspects(pilot, band), failed(pilot, zero=True)
    counts = len(live), len(pilot) - len(live), len(pilot.unobservable)
    deterministic = tuple(Failed(k, "finding", pilot[k].failed, False) for k in failed(pilot, zero=False))
    if not keys and not zeros:
        return Verdict(*counts, deterministic)
    seen = confirm()
    confirmed, held = gated(seen), []
    for k in zeros:
        c = seen.get(k)
        if isinstance(c, Deterministic):
            verdict = "pass" if c.failed is None else "miss" if c.unexpected_zero else "finding"
            deterministic += (Failed(k, verdict, c.failed or pilot[k].failed, True),)
        elif k in confirmed:
            held.append(k)
        else:
            deterministic += (Failed(k, "underpowered", pilot[k].failed, True),)
    keys += held
    if not keys:
        return Verdict(*counts, deterministic)
    level = ALPHA / n_tests([seen[k] if k in held else pilot[k] for k in keys])
    failing = any(k in confirmed and confirmed[k].failure(band, level) is not None for k in keys)
    grown = gated(scaled()) if failing else {}
    findings = []
    for k in keys:
        c, s = confirmed.get(k), grown.get(k)
        shown = c or pilot[k]
        findings.append(Finding(k, _verdict(c, s, band, level), shown.engine, shown.error, shown.se,
                                s and s.error, s and s.se))
    return Verdict(*counts, deterministic + tuple(findings))


@dataclass
class Looks:
    """One referee's measurements; the confirmation and scale-up stay None until read."""
    pilot: Look
    confirm: Look | None = None
    scaled: Look | None = None


def _donor(pilot: Mapping[Key, Check], keys: list[Key], earlier: list[Looks]) -> Looks | None:
    """The earlier looks taken to hold this run's later looks: its suspects are all measured at init (before any
    step) and their pilot checks equal the earlier run's exactly. Inferred, not verified: equal slopes and standard
    errors on the same seeds are read as the same init and the same measurement. Never with a zero row: equal zeros
    establish no equal init or gradients."""
    if failed(pilot, zero=True):
        return None
    return next((looks for looks in earlier
                 if all(k[1] not in STEPPED and looks.pilot.get(k) == pilot[k] for k in keys)), None)


def referee(case, traced, derivation, rules, optimizer, *, band: float = BAND, first_seed: int = 0,
            earlier: list[Looks] | None = None, look: Callable = measure) -> Verdict:
    """`judge` a traced case under ``optimizer``'s ``rules``, each look measured (by ``look``) on its own seeds.
    ``earlier``: the looks of the same module's other optimizers (`_donor`); this run's are appended."""
    def run(seeds: int, offset: int, scale: int = 1):
        return look(case, traced, derivation, rules, optimizer, seeds=seeds, first_seed=first_seed + offset,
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
