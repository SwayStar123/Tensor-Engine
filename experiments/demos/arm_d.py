"""Arm (d) across a pair (PROTOCOL.md, "Arm (d)") as functions of the frozen export (``INPUTS``, written by
`python -m experiments.demos.architecture_part --write`) and of run losses: the conversion, the unconverted set U, the
zero-shot values, the detectability precondition, the per-group vertex fit, and the pass / fail / void verdict with its
secondary rule. Nothing here reads the live engine.

A pair's export: ``A``, ``B``; ``replicas`` (the first steps' R); ``engine_arm`` {variant: refusal or None};
``stepped`` {variant: stepped groups in graph order}; ``groups`` {B group: {"kappa", "why" (None, or why κ is
undetermined), "matches": [{"name", "kappa", "why", "exposure" (e_h/e_g), "ratio" (κ_g/κ_h paired over the shared
replicas, `tp.kappa.ratio`), "ratio_se", "ratio_bounds", "ratio_why" (None, or why the ratio is undetermined)}],
"share", "gates", "unmatched", ...}}. Per-side κ is context only: the conversion applies the paired ratio, the point its
interval is about. Log2 lrs are absolute: a group's base lr times its multiplier.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from experiments import verdicts
from tensor_engine.tp.kappa import TAIL

INPUTS = Path(__file__).with_name("arm_d_inputs.json")
# r = σ/(κh²) at which `power` is read: the least noise the release's power table considers (release PROTOCOL "Seed
# counts and budget"), so a pair this rejects is vacuous at any noise the release plans for
FAVOURABLE_R = 0.05
SES = 2    # the release rule's band: 2 standard errors
RATIO_TERMS = 4    # the Student-t terms of `tp.kappa.ratio`'s bound (its se, the particle bias's two, the step's)
STATED = ("residual share ρ_h = 1: Theorem S's factor ρ_h^(1/(α+1)) is a data statistic the conversion does not read "
          "(the export's `shares` are reported only)",)
TOLERANCE_STATED = (
    "budget Δ = κh²/8 (`verdicts.tolerance`, the release's registered margin) against Σ_C k_h ≤ κ, the same κ in both "
    "(with Δ at κ_lcb and the sum at κ_ucb the radius shrinks by √(κ_lcb/κ_ucb), which the demo does not estimate)",
    "additive risk on the converted groups: a diagonal Hessian in log constants (else Σ_C k_h becomes max_s sᵀHs over "
    "s ∈ {±1}^C) and no cross-term with U at its zero-shot value (else a term linear in the ratio error)",
    "exact centres: A's fitted optima and Theorem S land on B's optima (a centre displaced by d adds k|d|τ, linear in "
    "the budget)",
    "each k_h an upper curvature within `verdicts.STEP` octaves of the optimum (the span κ is read on)",
    "the ratio's interval is `tp.kappa.ratio`'s: stated, not a finite-sample guarantee (`KAPPA_SAMPLING_NORMAL`, "
    "`KAPPA_PARTICLE_BIAS`, `KAPPA_STEP_EXPANSION`), for the width limit only (no finite-width term)",
)


def radius(budget, curvature):
    """τ in octaves (log₂ lr, the sweep's unit; ln 2 τ in nats of log c): the largest common log error of the converted
    groups' constants whose regret Σ_C k_h y_h²/2 stays within ``budget`` (nats) given Σ_C k_h ≤ ``curvature`` (nats
    per octave²), at most `verdicts.STEP`, the span the curvature is read on."""
    if not (budget > 0 and curvature > 0):
        raise ValueError(f"no radius: budget {budget} and curvature {curvature} must be positive")
    return min(verdicts.STEP, math.sqrt(2 * budget / curvature))


def tolerance(budget, curvature):
    """δ_max = 1 − 2^(−τ) (`radius`): the largest relative ratio error ±δ whose underestimate side, the longer log
    excursion, stays within τ (e^(ln 2 τ) − 1 would admit log errors beyond τ)."""
    return 1 - 2.0 ** -radius(budget, curvature)


RADIUS = radius(verdicts.tolerance(1.0), 1.0)    # Δ = κh²/8 against Σ_C k_h ≤ κ: κ cancels, τ = h/2
DELTA_MAX = tolerance(verdicts.tolerance(1.0), 1.0)


def inputs():
    """{pair: its export} of the frozen export."""
    return json.loads(INPUTS.read_text(encoding="utf-8"))["pairs"]


def unconverted(pair):
    """U: {B's stepped group: (why the conversion leaves it at its zero-shot value, detail)}: "unmatched", "gated",
    or "κ ratio undetermined" for a match."""
    out = {}
    for h in pair["stepped"][pair["B"]]:
        group = pair["groups"][h]
        undetermined = [m["ratio_why"] for m in group["matches"] if m["ratio"] is None]
        if group["unmatched"] is not None:
            out[h] = ("unmatched", group["unmatched"])
        elif group["gates"]:
            out[h] = ("gated", ", ".join(group["gates"]))
        elif undetermined:
            out[h] = ("κ ratio undetermined", undetermined[0])
    return out


def _exposure_power(exposure, alpha):
    """(e_h/e_g)^(1/(α̂+1)); without α̂ only a ratio of 1."""
    if exposure == 1:
        return 1.0
    if alpha is None:
        raise ValueError(f"e_h/e_g = {exposure} needs α̂, which the plan does not measure (one horizon)")
    return exposure ** (1 / (alpha + 1))


def conversion(pair, optima, alpha=None):
    """{converted B group h: log2 c_B,h}, c_B,h = s_h Σ_g c*_A,g (κ_g/κ_h)(e_h/e_g)^(1/(α̂+1)) over h's matches g,
    κ_g/κ_h the paired ratio (``optima``: A's {group: log2 c*_A,g}); ρ_h = 1 (`STATED`); U is left out."""
    out = {}
    for h in _converted(pair):
        group = pair["groups"][h]
        total =sum(2.0 ** optima[m["name"]] * m["ratio"] * _exposure_power(m["exposure"], alpha)
                    for m in group["matches"])
        out[h] = math.log2(float(Fraction(group["share"])) * total)
    return out


def zero_shot(pair, optima, centre):
    """{B's stepped group: log2 lr of run b}: a matched group at its match's optimum, an unmatched one at A's global
    optimum ``centre``; a group with several matches has none (refused)."""
    out = {}
    for h in pair["stepped"][pair["B"]]:
        matches = pair["groups"][h]["matches"]
        if len(matches) > 1:
            raise ValueError(f"{h} has {len(matches)} matches: no zero-shot value")
        out[h] = optima[matches[0]["name"]] if matches else centre
    return out


def moves(pair, alpha=None):
    """{converted group: log2(c_B,h / b_h)}, the octaves the conversion moves it from run b (A's optima cancel)."""
    optima = dict.fromkeys(pair["stepped"][pair["A"]], 0.0)
    b = zero_shot(pair, optima, 0.0)
    return {h: value - b[h] for h, value in conversion(pair, optima, alpha).items()}


def power(pair, seeds, alpha=None, r=FAVOURABLE_R):
    """The power of a one-sided paired t test (`verdicts.LEVEL`, ``seeds`` − 1 df) to see d0 below b when the
    conversion is right, at noise ratio r = σ/(κh²) (h = `verdicts.STEP`): quadratic loss in log2 lr with every converted
    group's curvature the global κ (stated: read as an upper bound on each), so the gain is κ Σ m_h²/2 over the
    `moves` m_h, against a paired sd √2σ (seed pairing cancels the common shift)."""
    gain = sum(m * m for m in moves(pair, alpha).values()) / (2 * math.sqrt(2) * r * verdicts.STEP**2)
    df = seeds - 1
    return float(stats.nct.sf(stats.t.isf(verdicts.LEVEL, df), df, gain * math.sqrt(seeds)))


def _quantile(replicas):
    """`tp.kappa`'s Student-t quantile at ``replicas``."""
    return float(stats.t.ppf(1 - TAIL, replicas - 1))


def _half_width(match):
    """The ratio interval's log₂ half-width about the applied point: the larger of log₂(value/lo), log₂(hi/value)."""
    lo, hi = match["ratio_bounds"]
    return max(math.log2(match["ratio"] / lo), math.log2(hi / match["ratio"]))


def _replicas(match, replicas):
    """The replicas at which the ratio's interval fits `RADIUS`, its Monte Carlo term z_R se shrinking as √(R₀/R) and
    the rest of its half-width held (heuristic: plug-in se, an overestimate as the other t-terms shrink too); None where
    the rest alone does not fit (more replicas cannot help)."""
    allowed = match["ratio"] * DELTA_MAX    # the lower end binds: value − E ≥ value 2^(−τ)
    lo, hi = match["ratio_bounds"]
    rest = (hi - lo) / 2 - _quantile(replicas) * match["ratio_se"]
    if rest >= allowed:
        return None

    def fits(n):
        return _quantile(n) * match["ratio_se"] * math.sqrt(replicas / n) + rest <= allowed
    high = replicas
    while not fits(high):
        high *= 2
    low = max(replicas, high // 2)
    while low < high:
        mid = (low + high) // 2
        low, high = (low, mid) if fits(mid) else (mid + 1, high)
    return high


def certificate(pair):
    """Per converted group: its worst match's interval half-width (`_half_width`, octaves) and relative (1 − 2^(−t)),
    within tolerance iff t ≤ `RADIUS` (with only Σ_C k_h bounded, the joint test Σ_C k_h t_h²/2 ≤ Δ is this one: the
    worst case puts the whole sum on the widest), and where not, `_replicas`. A group's several matches add positive
    terms, so its log error is at most their largest. ``coverage``: the pair's ratios' joint stated level (union bound
    over each interval's `RATIO_TERMS` two-sided t-terms at `TAIL`)."""
    groups = {}
    for h in _converted(pair):
        matches = pair["groups"][h]["matches"]
        width = max(map(_half_width, matches))
        found = {"half_width": width, "relative": 1 - 2.0 ** -width, "within": width <= RADIUS}
        if not found["within"]:
            needed = [_replicas(m, pair["replicas"]) for m in matches if _half_width(m) > RADIUS]
            found["replicas"] = None if None in needed else max(needed)
        groups[h] = found
    return {"radius": RADIUS, "delta_max": DELTA_MAX, "groups": groups, "coverage": coverage([pair]),
            "stated": (*TOLERANCE_STATED, *STATED)}


def _converted(pair):
    skipped = unconverted(pair)
    return [h for h in pair["stepped"][pair["B"]] if h not in skipped]


def coverage(pairs):
    """The stated joint level of every converted ratio's interval over ``pairs`` (Bonferroni: shared replicas need no
    independence), given `TOLERANCE_STATED`'s last item."""
    count = sum(len(pair["groups"][h]["matches"]) for pair in pairs for h in _converted(pair))
    return 1 - count * RATIO_TERMS * 2 * TAIL


def detectable(pair, seeds, r=FAVOURABLE_R):
    """The octaves of one converted group's error below which the verdict's band cannot see it: under `power`'s model
    (σ = rκh², seed pairing cancels a common shift) Var(D − S) = σ²(|U|² − |U| + 2) per seed, and the error moves D − S
    by at most κy²/2 (κ an upper bound on the group's curvature), so y = h √(2 SES r √((|U|² − |U| + 2)/seeds))."""
    u = len(unconverted(pair))
    return verdicts.STEP * math.sqrt(2 * SES * r * math.sqrt((u * u - u + 2) / seeds))


def blockers(pair, seeds, alpha=None):
    """Why the pair cannot fire (empty: it can): an engine arm refuses, no group is converted, the conversion needs α̂,
    a converted ratio's interval exceeds the tolerance (`certificate`), or it is vacuous (`power` below
    `verdicts.POWER` at ``seeds`` seeds)."""
    found = [f"{variant}'s engine arm refuses: {why}" for variant, why in pair["engine_arm"].items() if why]
    skipped = unconverted(pair).values()
    if len(skipped) == len(pair["stepped"][pair["B"]]):
        counts = sorted(Counter(kind for kind, _ in skipped).items())
        reasons = sorted({detail for kind, detail in skipped if kind == "κ ratio undetermined"})
        found.append(f"no group is converted ({', '.join(f'{kind} {count}' for kind, count in counts) or 'none stepped'}"
                     + "".join(f"; {reason}" for reason in reasons) + ")")
    if found:
        return found
    try:
        return [*_uncertified(pair), *_vacuous(pair, seeds, alpha)]
    except ValueError as needs:
        return [str(needs)]


def _uncertified(pair):
    wide = {h: found for h, found in certificate(pair)["groups"].items() if not found["within"]}
    if not wide:
        return []
    return [f"κ ratio not certified at the loss budget: δ_max = {DELTA_MAX:.3g} (τ = {RADIUS:g} octave at Δ = κh²/8, "
            "`arm_d.TOLERANCE_STATED`); " + "; ".join(
                f"{h} ±{found['relative']:.3g}, " + ("no replica count fits it (its non-Monte-Carlo part alone exceeds "
                                                    "δ_max)" if found["replicas"] is None else
                                                    f"~{found['replicas']} replicas would fit it (heuristic)")
                for h, found in wide.items())]


def _vacuous(pair, seeds, alpha):
    p = power(pair, seeds, alpha)
    if p >= verdicts.POWER:
        return []
    largest = max(map(abs, moves(pair, alpha).values()))
    return [f"vacuous: the conversion moves a group by at most {largest:.3g} octaves; power {p:.3g} < "
            f"{verdicts.POWER} at {seeds} seeds even at r = {FAVOURABLE_R}"]


def vertex(points, values):
    """The fitted optimum of a unit-step scan: the parabola's vertex over the best point ± 1, unrounded; the best point
    itself where a neighbour diverged or the three are flat. `ValueError` when every point diverged or the best is an
    edge."""
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        raise ValueError("every scan point diverged")
    i = values.index(min(finite))
    if i in (0, len(values) - 1):
        raise ValueError(f"the best point {points[i]} is an edge")
    low, mid, high = values[i - 1:i + 2]
    curvature = low - 2 * mid + high
    if not (math.isfinite(low) and math.isfinite(high)) or curvature == 0:
        return float(points[i])
    return points[i] + (low - high) / (2 * curvature)


def _mean_se(samples):
    x = np.asarray(samples, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))


def verdict(runs, unconverted_groups):
    """The rule on ``runs`` {seed: {"a", "b", "d0", "d1": loss, "replaced": {group: loss}}} (R the proxy val loss):
    per seed I_b = (b − a) − Σ_h reg_h(b), S = Σ_{h∈U} reg_h(b), D = d0 − a, H = (b − a)/2, reg_h(b) = replaced_h − a;
    each as (mean, SE over the seeds). Void if |I_b| > 2 SE(I_b), else pass if |D − S| ≤ 2 SE(D − S), else fail.
    Secondary on D − H: substantial below −2 SE, insufficient above 2 SE, else inconclusive. D1 = d1 − a reported.
    Undetermined where a loss is not finite."""
    losses = [loss for run in runs.values() for loss in (run["a"], run["b"], run["d0"], run["d1"], *run["replaced"].values())]
    if not all(map(math.isfinite, losses)):
        return {"verdict": "undetermined", "why": "a diverged run"}
    per_seed = {"I_b": [], "S": [], "D": [], "D - S": [], "D - H": [], "D1": []}
    for run in runs.values():
        regret = {h: loss - run["a"] for h, loss in run["replaced"].items()}
        gap, s, d = run["b"] - run["a"], sum(regret[h] for h in unconverted_groups), run["d0"] - run["a"]
        for key, value in (("I_b", gap - sum(regret.values())), ("S", s), ("D", d), ("D - S", d - s),
                           ("D - H", d - gap / 2), ("D1", run["d1"] - run["a"])):
            per_seed[key].append(value)
    out = {key: _mean_se(values) for key, values in per_seed.items()}

    def outside(key):
        mean, se = out[key]
        return abs(mean) > SES * se

    out["verdict"] = "void" if outside("I_b") else "fail" if outside("D - S") else "pass"
    mean, se = out["D - H"]
    out["secondary"] = "substantial" if mean < -SES * se else "insufficient" if mean > SES * se else "inconclusive"
    return out
