"""Arm (d) across a pair (PROTOCOL.md, "Arm (d)") as functions of the frozen export (``INPUTS``, written by
`python -m experiments.demos.architecture_part --write`) and of run losses: the conversion, the unconverted set U, the
zero-shot values, the detectability precondition, the per-group vertex fit, and the pass / fail / void verdict with its
secondary rule. Nothing here reads the live engine.

A pair's export: ``A``, ``B``; ``engine_arm`` {variant: refusal or None}; ``stepped`` {variant: stepped groups in graph
order}; ``groups`` {B group: {"kappa", "why" (None, or why κ is undetermined), "matches": [{"name", "kappa", "why",
"exposure" (e_h/e_g)}], "share", "gates", "unmatched", "changed" (the groups, "A:name" / "B:name", whose structural
role the other side lacks and that write an operand the B group writes), "unchanged_paths" (how many of its paths none
of them writes), ...}}. Log2 lrs are absolute: a group's base lr
times its multiplier.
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
# {(A, B): why}: pairs whose changed-operand groups use the architecture part's match: needs a proved training
# embedding and the match's rates for it (a frozen factor takes the whole rate, P130 eq. (18), not the flat split).
# Empty: P130 embeds GDN's decay gate only in a restricted KDA (`f_up` frozen, one shared bias coordinate, heads ≤
# head_dim), not in the demo's, which trains both factors and every channel's bias.
EMBEDDED = {}


def inputs():
    """{pair: its export} of the frozen export."""
    return json.loads(INPUTS.read_text(encoding="utf-8"))["pairs"]


def unconverted(pair):
    """U: {B's stepped group: (kind, detail with its obstruction)}: "unmatched" (no source; novelty untested),
    "changed operand" (it writes an operand a one-sided role also writes, unless the pair is `EMBEDDED`: optimizer
    mismatch), "gated" (interaction), or "κ undetermined" on either side; the first three with an unverified
    finite-horizon Q."""
    out = {}
    for h in pair["stepped"][pair["B"]]:
        group = pair["groups"][h]
        undetermined = [entry["why"] for entry in (group, *group["matches"]) if entry["why"] is not None]
        if group["unmatched"] is not None:
            out[h] = ("unmatched", f"no source, novelty untested, unverified finite-horizon Q: {group['unmatched']}")
        elif group["changed"] and (pair["A"], pair["B"]) not in EMBEDDED:
            out[h] = ("changed operand",
                      "optimizer mismatch, unverified finite-horizon Q: " + ", ".join(group["changed"]))
        elif group["gates"]:
            out[h] = ("gated", "interaction, unverified finite-horizon Q: " + ", ".join(group["gates"]))
        elif undetermined:
            out[h] = ("κ undetermined", undetermined[0])
    return out


def residual(pair):
    """The residual groups, graph order: the unmatched and the changed-operand groups with no unchanged path (an upstream
    norm stays in U, untuned). The residual tune's one scalar sets them."""
    return [h for h, (kind, _) in unconverted(pair).items()
            if kind == "unmatched" or kind == "changed operand" and not pair["groups"][h]["unchanged_paths"]]


def _exposure_power(exposure, alpha):
    """(e_h/e_g)^(1/(α̂+1)); without α̂ only a ratio of 1."""
    if exposure == 1:
        return 1.0
    if alpha is None:
        raise ValueError(f"e_h/e_g = {exposure} needs α̂, which the plan does not measure (one horizon)")
    return exposure ** (1 / (alpha + 1))


def conversion(pair, optima, alpha=None):
    """{converted B group h: log2 c_B,h}, c_B,h = s_h Σ_g c*_A,g (κ_g/κ_h)(e_h/e_g)^(1/(α̂+1)) over h's matches g
    (``optima``: A's {group: log2 c*_A,g}); U is left out."""
    skipped = unconverted(pair)
    out = {}
    for h in pair["stepped"][pair["B"]]:
        if h in skipped:
            continue
        group = pair["groups"][h]
        total = sum(2.0 ** optima[m["name"]] * m["kappa"] / group["kappa"] * _exposure_power(m["exposure"], alpha)
                    for m in group["matches"])
        out[h] = math.log2(float(Fraction(group["share"])) * total)
    return out


def zero_shot(pair, optima, centre):
    """{B's stepped group: log2 lr of run b}: a matched group at its match's optimum; an unmatched or changed-operand
    one (`unconverted`: its match is not used) at A's global optimum ``centre``; a group with several matches has none
    (refused)."""
    unused = {h for h, (kind, _) in unconverted(pair).items() if kind == "changed operand"}
    out = {}
    for h in pair["stepped"][pair["B"]]:
        matches = [] if h in unused else pair["groups"][h]["matches"]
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


def blockers(pair, seeds, alpha=None):
    """Why the pair cannot fire (empty: it can): an engine arm refuses, no group is converted, the conversion needs α̂,
    or it is vacuous (`power` below `verdicts.POWER` at ``seeds`` seeds)."""
    found = [f"{variant}'s engine arm refuses: {why}" for variant, why in pair["engine_arm"].items() if why]
    skipped = unconverted(pair).values()
    if len(skipped) == len(pair["stepped"][pair["B"]]):
        counts = sorted(Counter(kind for kind, _ in skipped).items())
        reasons = sorted({detail for kind, detail in skipped if kind == "κ undetermined"})
        found.append(f"no group is converted ({', '.join(f'{kind} {count}' for kind, count in counts) or 'none stepped'}"
                     + "".join(f"; {reason}" for reason in reasons) + ")")
    if found:
        return found
    try:
        return _vacuous(pair, seeds, alpha)
    except ValueError as needs:
        return [str(needs)]


def _vacuous(pair, seeds, alpha):
    p = power(pair, seeds, alpha)
    if p >= verdicts.POWER:
        return []
    largest = max(map(abs, moves(pair, alpha).values()))
    return [f"vacuous: the conversion moves a group by at most {largest:.3g} octaves; power {p:.3g} < "
            f"{verdicts.POWER} at {seeds} seeds even at r = {FAVOURABLE_R}"]


def vertex(points, values):
    """The fitted optimum of an evenly spaced scan: the parabola's vertex over the best point ± 1, unrounded; the best
    point itself where a neighbour diverged or the three are flat. `ValueError` when every point diverged or the best is an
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
    return points[i] + (points[i] - points[i - 1]) * (low - high) / (2 * curvature)


def mean_se(samples):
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
    out = {key: mean_se(values) for key, values in per_seed.items()}

    def outside(key):
        mean, se = out[key]
        return abs(mean) > SES * se

    out["verdict"] = "void" if outside("I_b") else "fail" if outside("D - S") else "pass"
    mean, se = out["D - H"]
    out["secondary"] = "substantial" if mean < -SES * se else "insufficient" if mean > SES * se else "inconclusive"
    return out
