"""Arm (d) across a pair (PROTOCOL.md, "Arm (d)") as functions of the frozen export (``INPUTS``, written by
`python -m experiments.demos.architecture_part --write`) and of run losses: the conversion, the unconverted set U, the
zero-shot values, the detectability precondition, the per-group vertex fit, and the pass / fail / void verdict with its
secondary rule. Nothing here reads the live engine.

A pair's export: ``A``, ``B``; ``replicas`` (the estimates' production R); ``engine_arm`` {variant: refusal or None};
``stepped`` {variant: stepped groups in graph order}; ``groups`` {B group: {"matches": [{"name", "exposure" (e_h/e_g),
"ratio", "ratio_se", "ratio_rounding" (κ_g/κ_h as a finite-2V estimate, its Monte Carlo standard error and its
estimated rounding component, `tp.kappa.estimate`: not certified), "ratio_why" (None, or why it is undetermined)}],
"share", "gates", "unmatched", ...}}. Log2 lrs are absolute: a group's base lr times its multiplier.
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

INPUTS = Path(__file__).with_name("arm_d_inputs.json")
# r = σ/(κh²) at which `power` is read: the least noise the release's power table considers (release PROTOCOL "Seed
# counts and budget"), so a pair this rejects is vacuous at any noise the release plans for
FAVOURABLE_R = 0.05
SES = 2    # the release rule's band: 2 standard errors
TOLERANCE_STATED = (
    "κ estimated, not certified: each ratio is a finite-2V estimate and its band is the value ± (SES Monte Carlo "
    "standard errors (approximate, normal) + its estimated rounding), both estimated components, not bounds; the "
    "width limit's particle bias, the step term and the delta method's second-order bias are neither bounded nor "
    "included, and each side's κ is screened only by its Monte Carlo and rounding terms, so the band can miss the "
    "width-limit ratio by more than its width",
    "budget Δ = κ_lcb h²/8 (`verdicts.tolerance`) and Σ_C k_h ≤ κ_ucb, B's global-lr curvature bounds "
    "(`plan.curvature_interval`, each one-sided at `verdicts.LEVEL`, jointly at 1 − 2 LEVEL under its seed model: "
    "per-seed second differences i.i.d. normal): τ = (h/2)√(κ_lcb/κ_ucb); "
    "from the export alone τ = h/2, an upper limit",
    "Σ_C k_h ≤ the global-lr curvature: no cross-term between groups in log constants and every group convex",
    "exact centres: A's fitted optima and Theorem S land on B's optima",
)


def radius(budget, curvature):
    """τ in octaves: the largest common log₂ error of the converted groups' constants whose regret Σ_C k_h y_h²/2 stays
    within ``budget`` (nats) given Σ_C k_h ≤ ``curvature`` (nats per octave²); (h/2)√(κ_lcb/κ_ucb) for the budget
    `verdicts.tolerance`(κ_lcb) and curvature κ_ucb (P306)."""
    if not (budget > 0 and curvature > 0):
        raise ValueError(f"no radius: budget {budget} and curvature {curvature} must be positive")
    return math.sqrt(2 * budget / curvature)


RADIUS = radius(verdicts.tolerance(1.0), 1.0)    # κ_lcb = κ_ucb, the upper limit: κ cancels, τ = h/2


def inputs():
    """{pair: its export} of the frozen export."""
    return json.loads(INPUTS.read_text(encoding="utf-8"))["pairs"]


def unconverted(pair):
    """U: {B's stepped group: (why the conversion leaves it at its zero-shot value, detail)}: "unmatched", "gated",
    or "κ ratio undetermined" for a match."""
    out = {}
    for h in pair["stepped"][pair["B"]]:
        group = pair["groups"][h]
        undetermined = [m["ratio_why"] for m in group["matches"] if m["ratio_why"] is not None]
        if group["unmatched"] is not None:
            out[h] = ("unmatched", group["unmatched"])
        elif group["gates"]:
            out[h] = ("gated", ", ".join(group["gates"]))
        elif undetermined:
            out[h] = ("κ ratio undetermined", undetermined[0])
    return out


def _converted(pair):
    skipped = unconverted(pair)
    return [h for h in pair["stepped"][pair["B"]] if h not in skipped]


def _exposure_power(exposure, alpha):
    """(e_h/e_g)^(1/(α̂+1)); without α̂ only a ratio of 1."""
    if exposure == 1:
        return 1.0
    if alpha is None:
        raise ValueError(f"e_h/e_g = {exposure} needs α̂, which the plan does not measure (one horizon)")
    return exposure ** (1 / (alpha + 1))


def conversion(pair, optima, alpha=None):
    """{converted B group h: log2 c_B,h}, c_B,h = s_h Σ_g c*_A,g (κ_g/κ_h)(e_h/e_g)^(1/(α̂+1)) over h's matches g,
    κ_g/κ_h the paired ratio's estimate (``optima``: A's {group: log2 c*_A,g}); U is left out."""
    out = {}
    for h in _converted(pair):
        group = pair["groups"][h]
        total = sum(2.0 ** optima[m["name"]] * m["ratio"] * _exposure_power(m["exposure"], alpha)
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
    conversion is right, at noise ratio r = σ/(κh²) (h = `verdicts.STEP`): quadratic loss in log2 lr with Σ_C k_h ≤ κ
    (`TOLERANCE_STATED`), whose largest gain over the `moves` m_h is κ max_h m_h²/2 (the whole sum on the farthest
    moved), against a paired sd √2σ (seed pairing cancels the common shift). A best-case power: under that premise a
    pair this rejects is vacuous whatever the split, but one it passes can have much lower power when the curvature
    lies on less moved groups."""
    gain = max(m * m for m in moves(pair, alpha).values()) / (2 * math.sqrt(2) * r * verdicts.STEP**2)
    df = seeds - 1
    return float(stats.nct.sf(stats.t.isf(verdicts.LEVEL, df), df, gain * math.sqrt(seeds)))


def log_error(match):
    """The estimated band's farthest endpoint from the applied ratio r in octaves, −log₂(1 − (SES se + rounding) / r)
    (the lower one; inf where the band reaches 0): both components estimated, not a bound."""
    reach = (SES * match["ratio_se"] + match["ratio_rounding"]) / match["ratio"]
    return -math.log2(1 - reach) if reach < 1 else math.inf


def replicas(match, runs, tau):
    """The replica count at which `log_error` fits τ, the se scaled as 1/√R from its ``runs`` replicas (the estimated
    rounding held): R ≥ runs (SES se / (r (1 − 2^−τ) − rounding))², inf where the rounding alone reaches it. A plug-in
    design from the export, not a guarantee."""
    room = match["ratio"] * (1 - 2.0 ** -tau) - match["ratio_rounding"]
    return math.ceil(runs * (SES * match["ratio_se"] / room) ** 2) if room > 0 else math.inf


def tolerance(pair, tau=RADIUS):
    """Per converted group: its widest match's `log_error` (octaves), within iff ≤ ``tau`` (with only Σ_C k_h bounded,
    the worst case puts the whole regret on the widest), and where not, the most `replicas` any of its matches needs to
    fit it (inf where one's rounding alone exceeds τ). ``tau``:
    `RADIUS` from the export alone (an upper limit), `plan.arm_d_blockers` from the runs. On estimated κ
    (`TOLERANCE_STATED`)."""
    groups = {}
    for h in _converted(pair):
        widest = max(pair["groups"][h]["matches"], key=log_error)
        width = log_error(widest)
        groups[h] = {"log_error": width, "within": width <= tau}
        if width > tau:
            groups[h]["replicas"] = max(replicas(m, pair["replicas"], tau) for m in pair["groups"][h]["matches"])
    return groups


def _wide(pair, tau):
    limit = " (the export's upper limit)" if tau is None else ""
    tau = RADIUS if tau is None else tau
    wide = {h: found for h, found in tolerance(pair, tau).items() if not found["within"]}
    if not wide:
        return []
    return [f"κ ratio estimate wider than the loss budget: τ = {tau:.3g} octave{limit} at {pair['replicas']} replicas "
            "(estimated, not certified: `arm_d.TOLERANCE_STATED`); " + "; ".join(
                f"{h} off by up to {found['log_error']:.3g} octave, " + (
                    f"~{found['replicas']} replicas would fit it (plug-in)" if math.isfinite(found['replicas'])
                    else "no replica count fits it (its estimated rounding alone exceeds τ)")
                for h, found in wide.items())]


def blockers(pair, seeds, alpha=None, tau=None):
    """Why the pair cannot fire (empty: it can): an engine arm refuses, no group is converted, a converted ratio's
    estimated band exceeds ``tau`` (`tolerance`; None: the export's upper limit `RADIUS`), the conversion needs α̂, or
    it is vacuous (`power` below `verdicts.POWER` at ``seeds`` seeds)."""
    found = [f"{variant}'s engine arm refuses: {why}" for variant, why in pair["engine_arm"].items() if why]
    skipped = unconverted(pair).values()
    if len(skipped) == len(pair["stepped"][pair["B"]]):
        counts = sorted(Counter(kind for kind, _ in skipped).items())
        reasons = sorted({detail for kind, detail in skipped if kind == "κ ratio undetermined"})
        found.append(f"no group is converted ({', '.join(f'{kind} {count}' for kind, count in counts) or 'none stepped'}"
                     + "".join(f"; {reason}" for reason in reasons) + ")")
    if found:
        return found
    found = _wide(pair, tau)
    try:
        return found + _vacuous(pair, seeds, alpha)
    except ValueError as needs:
        return [*found, str(needs)]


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
