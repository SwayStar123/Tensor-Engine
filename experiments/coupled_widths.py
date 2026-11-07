"""Gate 1a.1's measurement under three seed designs: per-seed RMS at every width with independent, registered and
coupled (nested init, common data) randomness across widths."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments import coupling_stats as cs
from experiments.release import arms, coord
from experiments.release import seeds as release_seeds
from experiments.release.arms import predicted
from experiments.release.coord import (ARCHS, ARMS, STEPS, WIDTHS, _config, _publish, append_sample, criteria,
                                       gated_positions, load_checkpoint, run_sample)
from experiments.release.train import git_commit, git_edits
from tensor_engine.frontend import original_parameter_name

CALIBRATION_LEVEL = 0.05    # the calibration's rejection-rate level: at `coord.test_level`'s tiny level Monte Carlo is too coarse
REPS = 4000
CONDITIONAL = "conditional on the measured covariance (Gaussian simulation; not held out)"
CONTROL_PILOT = 12    # the first seeds fit the controls' coefficients B; the rest are evaluated (`cs.control_adjust`)
LOG2_LR = {"engine": -8, "sp": -10, "mup": -10}
CONTROLS = ("none", "init+data")
TESTS = ("shipped", "covariance")    # the low-side t with the shipped decay F (simulated), or with the Hotelling one

# design: (seed of the k-th width from the nominal seed, nested init)
DESIGNS = {
    "independent": (lambda seed, k: seed + 1000 * k, False),
    "registered": (lambda seed, k: seed, False),
    "coupled": (lambda seed, k: seed, True),
}


def sample_config(args, design, arm, widths, k, seed):
    """The config of the ``seed``-th sample of ``design`` at width index ``k`` (``args.log2_lr`` set by the caller)."""
    seed_at, nested = DESIGNS[design]
    return replace(_config(args, args.arch, arm, widths[k], seed_at(seed, k), widths), nested_init=nested)


def init_draws(cfg):
    """[{"role", "name", "numel", "std", "sumsq"}] of every randomly drawn tensor of the model ``cfg`` builds, as
    `train.main` builds it: ``std`` is what the arm's init drew it with (the engine's `Traced.init_plan`, SP / μP's
    `arms.ordinary_init_std`), ``role`` is `arms.engine_roles` of the engine's trace (graph structure, the same for
    every arm). A tensor with no random draw (zero, constant, rescaled to an exact RMS or orthogonal: a fixed norm) is
    left out; one whose std cannot be read raises."""
    traced, _, rules = arms._engine(cfg)
    roles = arms.engine_roles(traced, rules)
    model = arms.construct(cfg, sparse_moe=False, indexer_loss=cfg.arch == "deepseek")
    info = arms.initialize(cfg, model)
    if cfg.arm == "engine":
        plan = {name: (kind, value) for name, kind, value in traced.init_plan(model, rules, arms.target_scale(cfg))}
    draws = []
    for stored, parameter in model.named_parameters():
        name = original_parameter_name(stored)
        if cfg.arm == "engine":
            kind, std = plan[name]
            if kind in ("zero", "const", "rescaled", "orthogonal"):
                continue
            if kind not in ("normal", "uniform"):
                raise ValueError(f"{name}: init kind {kind!r} has no known entry variance")
        else:
            std = arms.ordinary_init_std(cfg, info["mup_shapes"], name, parameter)
            if std is None:
                if parameter.detach().unique().numel() != 1:
                    raise ValueError(f"{name}: left as constructed but not constant: its init std cannot be read")
                continue
        draws.append({"role": roles[traced.engine_name(name)], "name": name, "numel": parameter.numel(),
                      "std": float(std), "sumsq": float(parameter.detach().double().pow(2).sum())})
    return draws


def init_features(draws):
    """{role: c}: c = Σ ||W||² / Σ numel std² − 1 over the role's random tensors. Exactly mean 0: E w² = std² for an
    entry of N(0, std²) and of the uniform law of RMS std alike."""
    roles = {}
    for draw in draws:
        sumsq, expected = roles.get(draw["role"], (0.0, 0.0))
        roles[draw["role"]] = (sumsq + draw["sumsq"], expected + draw["numel"] * draw["std"] ** 2)
    return {role: sumsq / expected - 1 for role, (sumsq, expected) in sorted(roles.items())}


def token_feature(cfg, device):
    """Pearson χ² of the token counts of ``cfg``'s batch (`coord.draw_tokens`) over the vocabulary, centred and scaled by
    its exact multinomial mean V − 1 and sd sqrt(2 (V − 1) (1 − 1 / N)) (N tokens drawn uniformly): mean 0, variance 1."""
    tokens = coord.draw_tokens(cfg, device)
    n, v = tokens.numel(), cfg.vocab
    counts = torch.bincount(tokens.flatten(), minlength=v).double().cpu()
    chi2 = float(((counts - n / v) ** 2).sum() * v / n)
    return (chi2 - (v - 1)) / math.sqrt(2 * (v - 1) * (1 - 1 / n))


def control_features(record):
    """The controls file of a ``record``: per design, arm, width (as a string) and seed (in the record's order),
    {"init": init_features, "data": token_feature} of the sample as `measure_designs` built it. Builds models only."""
    widths, seeds = record["widths"], record["seeds"]
    args = SimpleNamespace(arch=record["arch"], steps=record["steps"], log2_lr=0.0)
    out = {design: {} for design in record["designs"]}
    for arm in ARMS:
        args.log2_lr = LOG2_LR[arm]
        for design in record["designs"]:
            out[design][arm] = {}
            for k, width in enumerate(widths):
                cfgs = [sample_config(args, design, arm, widths, k, seed) for seed in seeds]
                out[design][arm][str(width)] = [
                    {"init": init_features(init_draws(cfg)), "data": token_feature(cfg, record["device"])}
                    for cfg in cfgs]
    return {**{key: record[key] for key in ("arch", "widths", "steps", "seeds", "device")}, "designs": out}


def measure_designs(args, widths, seeds, designs, checkpoint, done):
    """{design: criteria rows}: every (design, arm, width, seed) sample measured as coord.main does, checkpointed."""
    if "independent" in designs and max(seeds) >= 1000:
        raise ValueError(f"the independent design's seed s + 1000 k collides with another width's at seeds >= 1000: {max(seeds)}")
    rows = {design: [] for design in designs}
    for arm in ARMS:
        args.log2_lr = LOG2_LR[arm]
        traced, derivation = predicted(_config(args, args.arch, arm, widths[0], 1, widths))
        positions = gated_positions(_config(args, args.arch, arm, widths[0], 1, widths), traced)
        for design in designs:
            rms = {}
            for k, width in enumerate(widths):
                samples = []
                for seed in seeds:
                    key = (f"{design}/{arm}", width, seed)
                    if key not in done:
                        cfg = sample_config(args, design, arm, widths, k, seed)
                        done[key] = run_sample(args, cfg, traced, positions)
                        append_sample(checkpoint, key, done[key])
                    samples.append(done[key])
                rms[width] = {name: [sample[name] for sample in samples] for name in samples[0]}
            rows[design] += criteria(arm, derivation, widths, rms, args.steps)
    return rows


def log_rms(row, widths):
    """The row's log RMS, seeds x widths, or None where an RMS is not positive."""
    rms = np.array([row["rms"][str(width)] for width in widths], dtype=float).T
    return np.log(rms) if (rms > 0).all() else None


def mean_correlation(corr):
    """The mean off-diagonal entry of a correlation matrix."""
    width = len(corr)
    return float((corr.sum() - width) / (width * (width - 1)))


def reductions(values):
    """{"independent/coupled", "registered/coupled"}: each design's ``values`` (per design: a number or an array of
    variances) over the coupled design's, for those present."""
    if "coupled" not in values:
        return {}
    return {f"{design}/coupled": np.asarray(values[design]) / np.asarray(values["coupled"])
            for design in ("independent", "registered") if design in values}


COUNTS = ("t_count", "decay_shipped", "decay_hotelling")    # `fit_statistics`' seed counts
INFOS = ("decay_shipped_info", "decay_hotelling_info")    # and its `valued` informations


def table(header, rows):
    """A markdown table of ``rows`` (lists of cells)."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def log_statistics(logs, widths):
    """Seed covariance of a seeds x widths matrix of log RMS: per-width variance, correlation (mean off-diagonal),
    and the variance of each successive difference and of the OLS log-slope over the width ratios."""
    sigma, corr = cs.covariance(logs)
    differences, slope = contrast_variances(sigma, widths)
    return {"variance": np.diag(sigma), "correlation": corr, "mean_correlation": mean_correlation(corr),
            "differences": differences, "slope": slope}


def contrast_variances(sigma, widths):
    """(the variance of each successive difference, of the OLS log-slope) of a log-RMS covariance ``sigma``."""
    contrasts = np.hstack([cs.difference_contrasts(len(widths)), cs.slope_contrast([w / widths[0] for w in widths])])
    var = cs.variances(sigma, contrasts)
    return var[:-1], float(var[-1])


def valued(fn, reason, *args):
    """{"value", "reason"}: ``fn(*args)``, with why there is none (``reason``, or the error's) where it gives None or
    raises ValueError / LinAlgError."""
    try:
        value = fn(*args)
    except (ValueError, np.linalg.LinAlgError) as error:
        return {"value": None, "reason": str(error)}
    return {"value": value, "reason": None if value is not None else reason}


def counted(count, reason, *args):
    """{"n", "band", "monotone", "reason"}: `valued` of a seed count, exact (an int: band and monotone None) or a
    simulated `cs.estimate`."""
    found = valued(count, reason, *args)
    value = found["value"]
    exact = {"n": value, "band": None, "monotone": None}
    return {**(value if isinstance(value, dict) else exact), "reason": found["reason"]}


ESTIMATE = ("≈n [lo, hi]: a simulated count (`cs.estimate`) and its Monte Carlo band, the estimated crossings of "
            "POWER -+ 2 se (>cap: not by the search cap); 'non-monotone near n': the simulated power does not fail below "
            "n and pass from n on n-2..n+2; a count without ≈ is exact; the larger of counts (`count_max`) takes the "
            "larger point and the larger of each band end")


def count_text(entry):
    """A count as shown (`ESTIMATE`): "-" without one."""
    if entry is None or entry["n"] is None:
        return "-"
    if entry["band"] is None:
        return str(entry["n"])
    low, high = (">cap" if x is None else x for x in entry["band"])
    return f"≈{entry['n']} [{low}, {high}]" + ("" if entry["monotone"] else f" non-monotone near {entry['n']}")


def fit_statistics(fit, rms, level, reps=cs.POWER_REPS):
    """One design's view of a low-side ``fit`` of its per-seed ``rms`` (seeds x widths): the relative covariance
    (y / mean, y = RMS^power), the lack-of-fit numerator trace tr(QᵀΣQ), the implied seed counts at ``level`` and the
    per-seed information behind them (effect² / v, N ∝ 1 / information): the t's a² / spread² (``spread_variance`` the
    per-seed variance of a; its count is the noncentral t, exact given the seed-mean weights), the decay's: the shipped
    F's count simulated at the measured covariance (`cs.shipped_decay_count`, ``reps`` draws per count) beside its
    nominal noncentrality |e|² / noise (`seeds.decay_shift`, exact at independent widths only), Hotelling's eᵀΣ_z⁻¹e."""
    y = np.asarray(rms, dtype=float) ** fit["power"]
    mean = y.mean(axis=0)
    sigma, _ = cs.covariance(y / mean)
    q = cs.lack_of_fit_basis(fit["exponents"], fit["ratios"], mean)
    spread = fit["se"] * math.sqrt(len(y))    # > 0: `coord.low_side` gives no fit otherwise
    return {"sigma": sigma, "basis": q, "trace": float(np.trace(q.T @ sigma @ q)), "spread_variance": spread**2,
            "remainder": fit["remainder"], "t_info": fit["a"] ** 2 / spread**2,
            "decay_shipped_info": valued(release_seeds.decay_shift, "the law's curve is not positive and finite", fit),
            "decay_hotelling_info": valued(lambda: cs.decay_noncentrality(fit, sigma)[0], ""),
            "t_count": counted(cs.t_count, "", fit["a"], spread, level),
            "decay_shipped": {**counted(cs.shipped_decay_count, f"the simulated shipped F does not reach {coord.POWER} "
                                        f"by {cs.SHIPPED_CAP} seeds", fit, sigma, level, reps),
                              "unpowered": unpowered(release_seeds.decay_shift(fit), fit["remainder"] / fit["noise"])},
            "decay_hotelling": {**counted(cs.decay_count, "the decay's noncentrality is within the null's bound",
                                          fit, sigma, level, reps),
                                "unpowered": unpowered(*valued(cs.decay_noncentrality, "", fit, sigma)["value"]
                                                       or (None, None))}}


def unpowered(shift, null):
    """Whether a decay is seen (shift > 0) but within its null's bound, so no count powers it and the fit keeps its
    tests (`seeds.seed_count`'s ``decay_unpowered``); a decay lost in the law's span (shift 0) or not computable is not."""
    return shift is not None and null is not None and 0 < shift <= null


def law_arguments(fit):
    """(e, drops) `coord.low_side` was called with to give ``fit``."""
    e = fit["exponents"][0] / fit["power"]
    return e, [e - x / fit["power"] for x in fit["exponents"][1:]]


def calibrate(fit, sigma, n, reps, rng):
    """({reading: {"naive", "hotelling"}: (rate, se)}, None) or (None, why not): `cs.lack_of_fit_rates` of ``fit``'s
    law at the relative covariance ``sigma`` and ``n`` seeds, at CALIBRATION_LEVEL. Readings: "law", on the law with no
    remainder allowance (the covariance's effect alone); "bound", at the stated allowance B with the true residual
    √B v off the law, v Σ_z's smallest eigenvector for Hotelling (its largest null λ) and for the naive F the
    eigenvector where it rejects most (its numerator's mean shifts by n B in every direction; each is simulated);
    "decay", the law times n^-DECAY at B (power)."""
    e, drops = law_arguments(fit)
    df = len(fit["ratios"]) - len(fit["exponents"])
    if n <= df:
        return None, f"Hotelling T\u00b2 needs more seeds than lack-of-fit df: {n} seeds, {df} df"
    curve, r, remainder = np.asarray(fit["curve"]), np.asarray(fit["ratios"]), fit["remainder"]

    def rates(mean, allowance):
        return cs.lack_of_fit_rates(sigma, mean, e, fit["power"], drops, fit["ratios"], n, CALIBRATION_LEVEL, reps,
                                    rng, allowance)

    q = cs.lack_of_fit_basis(fit["exponents"], r, curve)
    directions = np.linalg.eigh(q.T @ sigma @ q)[1].T    # ascending eigenvalues
    bound = [rates(curve * (1 + math.sqrt(remainder) * q @ v), remainder) for v in directions]
    return {"law": rates(curve, 0.0),
            "bound": {"naive": max((b["naive"] for b in bound), key=lambda rate: rate[0]),
                      "hotelling": bound[0]["hotelling"]},
            "decay": rates(curve * r ** (-coord.DECAY * fit["power"]), remainder)}, None


def rows_by_key(designs):
    """{design: {(arm, quantity, tensor): row}}; the designs must hold the same rows, with the same number of fits."""
    keyed = {design: {(row["arm"], row["quantity"], row["tensor"]): row for row in data["criteria"]}
             for design, data in designs.items()}
    first, *rest = keyed.values()
    for design, rows in zip(list(keyed)[1:], rest):
        if rows.keys() != first.keys():
            raise ValueError(f"{design} and {next(iter(keyed))} measured different rows: {sorted(rows.keys() ^ first.keys())}")
    for key in first:
        if len({len(rows[key]["low_side"]) for rows in keyed.values()}) != 1:
            raise ValueError(f"{key}: the designs fit a different number of low-side laws")
    return keyed


def merge_records(records):
    """One record from several (a design measured in each), after checking that they share arch, widths, steps and seeds."""
    first = records[0]
    merged = {key: first[key] for key in ("arch", "widths", "steps", "seeds", "device")}
    merged["designs"] = {}
    for record in records:
        for key in ("arch", "widths", "steps", "seeds"):
            if record[key] != first[key]:
                raise ValueError(f"records disagree on {key}: {first[key]} vs {record[key]}")
        repeated = merged["designs"].keys() & record["designs"].keys()
        if repeated:
            raise ValueError(f"designs measured in more than one record: {sorted(repeated)}")
        merged["designs"].update(record["designs"])
    return merged


def feature_matrix(columns):
    """seeds x columns x features of ``columns`` (per column, per seed: {"init": {role: c}, optionally "data": x}),
    the features in sorted role order then data; every sample must carry the same features."""
    first = columns[0][0]
    roles = sorted(first["init"])

    def vector(sample):
        if sorted(sample["init"]) != roles or ("data" in sample) != ("data" in first):
            raise ValueError(f"control features differ between samples: {sorted(sample['init'])} vs {roles}")
        return [*(sample["init"][role] for role in roles), *([sample["data"]] if "data" in sample else [])]

    return np.array([[vector(sample) for sample in column] for column in columns]).transpose(1, 0, 2)


def count_max(entries):
    """The larger of seed counts (`counted`, each with a count): the largest point; the band [largest low, largest
    high], an exact count's [n, n], >cap (None) above all; an estimate where any is, non-monotone where any whose band
    overlaps the result's is."""
    n = max(x["n"] for x in entries)
    if all(x["band"] is None for x in entries):
        return {"n": n, "band": None, "monotone": None}
    bands = [[x["n"]] * 2 if x["band"] is None else [math.inf if b is None else b for b in x["band"]] for x in entries]
    low, high = max(b[0] for b in bands), max(b[1] for b in bands)
    monotone = not any(x["monotone"] is False and b[0] <= high and low <= b[1] for x, b in zip(entries, bands))
    return {"n": n, "band": [low, None if high == math.inf else high], "monotone": monotone}


def binding(stats, decay):
    """The seed count of a fit's low-side t and its ``decay`` count (`seeds.seed_count`): the t's where the decay is
    unpowered (the fit keeps its tests), None where either has no count otherwise, else their `count_max`."""
    t, d = stats["t_count"], stats[decay]
    if t["n"] is None or (d["n"] is None and not d["unpowered"]):
        return None
    return count_max([t] if d["n"] is None else [t, d])


def binding_info(stats, decay):
    """The information behind `binding`: the smaller of the t's and (where it has a count) the ``decay``'s; None where
    the t has no count or the decay's information has none."""
    if binding(stats, decay) is None:
        return None
    decay_info = stats[f"{decay}_info"]["value"] if stats[decay]["n"] is not None else math.inf
    return None if decay_info is None else min(stats["t_info"], decay_info)


def remainder_bound(stats, decay):
    """Whether `binding`'s count is the ``decay``'s under a stated remainder: its null bound moves with n, so the count
    is not ∝ 1 / information."""
    t, n = stats["t_count"]["n"], stats[decay]["n"]
    return t is not None and n is not None and n > t and stats["remainder"] > 0


def combination_entry(stats):
    """{"shipped", "covariance", "info", "remainder_bound": {...}, "reason"}: the binding counts (`binding`), their
    information and `remainder_bound` of a fit's ``stats`` (`fit_statistics`)."""
    tests = {"shipped": "decay_shipped", "covariance": "decay_hotelling"}
    return {**{test: binding(stats, decay) for test, decay in tests.items()},
            "info": {test: binding_info(stats, decay) for test, decay in tests.items()},
            "remainder_bound": {test: remainder_bound(stats, decay) for test, decay in tests.items()}, "reason": None}


def combination_counts(fit, rms, level, features, pilot, reps=cs.POWER_REPS):
    """{"shipped", "covariance", "info"}: the binding seed counts (`binding`: t and the shipped decay count, t and the
    Hotelling decay count) and their information (`binding_info`) of the law of ``fit`` refitted on the evaluation seeds
    of ``rms`` (seeds x widths, those after the first ``pilot``), plain or (``features`` seeds x widths x r) adjusted by
    `cs.control_adjust` on RMS^power, whose mean it keeps. The reason (`coord.low_side`'s) replaces a count where the
    refit is unidentifiable."""
    y = np.asarray(rms, dtype=float) ** fit["power"]
    if features is not None:
        y = cs.control_adjust(y, features, pilot)[0]
    else:
        y = y[pilot:]
    rms = np.where(y > 0, y, np.nan) ** (1 / fit["power"])
    e, drops = law_arguments(fit)
    refit = coord.low_side(e, fit["power"], drops, fit["ratios"], rms, fit["remainder"])
    if "unidentifiable" in refit:
        return {"shipped": None, "covariance": None, "info": {"shipped": None, "covariance": None},
                "remainder_bound": {"shipped": False, "covariance": False}, "reason": refit["unidentifiable"]}
    return combination_entry(fit_statistics(refit, rms, level, reps))


def check_controls(record, controls):
    """Raise unless ``controls`` (`control_features`) were made for ``record``'s arch, widths, steps and seeds."""
    for key in ("arch", "widths", "steps", "seeds"):
        if controls[key] != record[key]:
            raise ValueError(f"the controls were made for another {key}: {controls[key]} vs {record[key]}")


def gate_counts(counts, info, bound=None):
    """{combination: {"n", "band", "monotone", "missing", "info", "remainder_bound"}}: the gate's binding count of each
    combination of the per-fit ``counts`` ({combination: [`counted` or None per fit]}): their `count_max`, over the fits
    that have one, and how many have none; its information, the smallest of the fits' ``info``; whether the fit giving the
    count is remainder-bound (``bound``, `remainder_bound` per fit; none without it). Same layout, None where a fit has
    none."""
    out = {}
    for combo, entries in counts.items():
        ns = [None if x is None else x["n"] for x in entries]
        present = [x for x in entries if x is not None and x["n"] is not None]
        best = count_max(present) if present else {"n": None, "band": None, "monotone": None}
        flags = (bound or {}).get(combo, [False] * len(ns))
        out[combo] = {**{key: best[key] for key in ("n", "band", "monotone")}, "missing": ns.count(None),
                      "info": min((x for x in info[combo] if x is not None), default=None),
                      "remainder_bound": best["n"] is not None and any(f for x, f in zip(ns, flags) if x == best["n"])}
    return out


def gate_table(gate, baseline):
    """The markdown table of `gate_counts`: per combination (design, control, test) its count, the fits with none, ``v``
    (the per-seed variance, where the entries carry it), information, the cut (information / the ``baseline``'s: P28
    eq. 43's count ratio where the count is ∝ 1 / information; "noise-only" where it is remainder-bound) and the count
    ratio N_baseline / N. The largest cut is marked."""
    base = gate.get(baseline, {"info": None, "n": None})
    cuts = {combo: g["info"] / base["info"] for combo, g in gate.items() if g["info"] and base["info"]}
    best = max(cuts, key=cuts.get, default=None)
    show_v = any("v" in g for g in gate.values())
    number = lambda x: "-" if x is None else f"{x:.3g}"

    def cut(combo, g):
        if combo not in cuts:
            return "-"
        return (f"{cuts[combo]:.2f}" + (" noise-only" if g.get("remainder_bound") else "")
                + (" <- largest cut" if combo == best else ""))

    return table(["design", "control", "test", "implied seeds", "no count", *(["v"] if show_v else []), "information",
                  "cut", "count ratio"], [
        [*combo, count_text(g), g["missing"], *([number(g.get("v"))] if show_v else []),
         number(g["info"]), cut(combo, g), f"{base['n'] / g['n']:.2f}" if g["n"] and base["n"] else "-"]
        for combo, g in gate.items()])


def nested_row(stats, widths):
    """The nested model's (`cs.nested_prediction`, from the independent design's per-width log-RMS variances) variance of
    each successive difference and of the OLS log-slope, to set beside the coupled design's measured ones."""
    differences, slope = contrast_variances(cs.nested_prediction(stats["independent"]["variance"], widths), widths)
    return {"differences": differences, "slope": slope}


def nested_trace(by_fit, widths):
    """The nested model's lack-of-fit trace tr(QᵀΣQ) of one fit (Σ from the independent design's relative variances, Q the
    coupled design's basis), or None without both designs."""
    if not {"independent", "coupled"} <= by_fit.keys():
        return None
    q = by_fit["coupled"]["basis"]
    return float(np.trace(q.T @ cs.nested_prediction(np.diag(by_fit["independent"]["sigma"]), widths) @ q))


def analyse(record, reps=REPS, seed=0, controls=None, conformance_tests=0, count_reps=cs.POWER_REPS):
    """{"levels", "rows": {(arm, quantity, tensor): ...}, "skipped": {key: reason}, "gate"} of a record: per gated row and
    design the log-RMS statistics, reduction factors and the nested model's prediction; per low-side fit the
    lack-of-fit trace, the seed counts (simulated ones over ``count_reps`` draws) at the design's `coord.test_level` of
    its low-side fits plus ``conformance_tests`` (the run's family), `calibrate` on the registered and coupled designs'
    own fit and covariance, and the binding count of each design x control x test (`combination_counts`; ``gate``:
    `gate_counts`). Without ``controls`` (`control_features`) only the control "none" on all seeds; with them both
    controls on the seeds after the first CONTROL_PILOT (the pilot fits B)."""
    widths, designs = record["widths"], record["designs"]
    if controls is not None:
        check_controls(record, controls)
    rng = np.random.default_rng(seed)
    levels = {design: coord.test_level(coord.n_fits(data["criteria"]) + conformance_tests)
              for design, data in designs.items()}
    out, skipped, counts, infos, bounds = {}, {}, {}, {}, {}
    keyed = rows_by_key(designs)
    for key in next(iter(keyed.values())):
        by_design = {design: rows[key] for design, rows in keyed.items()}
        undetermined = {d: row["undetermined"] for d, row in by_design.items() if row["undetermined"]}
        logs = {design: log_rms(row, widths) for design, row in by_design.items()}
        if undetermined:
            skipped[key] = "undetermined in " + "; ".join(f"{d}: {why}" for d, why in undetermined.items())
            continue
        if any(value is None for value in logs.values()):
            skipped[key] = "non-positive RMS in " + ", ".join(d for d, value in logs.items() if value is None)
            continue
        stats = {design: log_statistics(value, widths) for design, value in logs.items()}
        rms = {design: np.array([row["rms"][str(w)] for w in widths]).T for design, row in by_design.items()}
        features = {} if controls is None else {
            design: feature_matrix([controls["designs"][design][key[0]][str(w)] for w in widths]) for design in by_design}
        entry = out[key] = {
            "designs": stats,
            "slope_reduction": reductions({d: s["slope"] for d, s in stats.items()}),
            "difference_reduction": reductions({d: s["differences"] for d, s in stats.items()}),
            "nested": nested_row(stats, widths) if "independent" in stats else None,
            "fits": []}
        for index in range(len(next(iter(by_design.values()))["low_side"])):
            by_fit = {design: fit_statistics(row["low_side"][index], rms[design], levels[design], count_reps)
                      for design, row in by_design.items()}
            combos = {}
            for design, row in by_design.items():
                if controls is None:
                    combos[design, "none"] = combination_entry(by_fit[design])
                    continue
                for control in CONTROLS:
                    combos[design, control] = combination_counts(
                        row["low_side"][index], rms[design], levels[design],
                        features[design] if control != "none" else None, CONTROL_PILOT, count_reps)
            for (design, control), found in combos.items():
                for test in TESTS:
                    counts.setdefault((design, control, test), []).append(found[test])
                    infos.setdefault((design, control, test), []).append(found["info"][test])
                    bounds.setdefault((design, control, test), []).append(found["remainder_bound"][test])
            entry["fits"].append({
                "designs": by_fit, "trace_reduction": reductions({d: f["trace"] for d, f in by_fit.items()}),
                "nested_trace": nested_trace(by_fit, widths), "combinations": combos,
                "calibration": {d: calibrate(by_design[d]["low_side"][index], by_fit[d]["sigma"],
                                             len(by_design[d]["rms"][str(widths[0])]), reps, rng)
                                for d in ("coupled", "registered") if d in by_fit}})
    return {"levels": levels, "conformance_tests": conformance_tests, "count_reps": count_reps,
            "calibration_level": CALIBRATION_LEVEL, "reps": reps, "rows": out, "skipped": skipped,
            "pilot": None if controls is None else CONTROL_PILOT, "gate": gate_counts(counts, infos, bounds)}


def _cell(values):
    return "/".join("-" if value is None else f"{value:.3g}" for value in values)


def render(result):
    """The markdown tables of `analyse`'s data (one line per gated row and fit: coupled correlation, variance
    reduction factors independent/coupled and registered/coupled, seed counts per independent/registered/coupled
    design; the calibration, `render_calibration`) and the reasons counts are missing."""
    header = ["arm", "quantity", "tensor", "corr (coupled)", "slope x ind/reg", "diff x ind/reg", "LoF x ind/reg",
              "t n i/r/c", "decay n shipped i/r/c", "decay n Hotelling i/r/c"]
    lines, notes = [], []
    for (arm, quantity, tensor), row in result["rows"].items():
        coupled = row["designs"].get("coupled")
        factors = [_cell(r.values()) for r in (row["slope_reduction"], {k: v.mean() for k, v in
                                                                      row["difference_reduction"].items()})]
        for fit in row["fits"] or [None]:
            counts = ["-"] * 4
            if fit:
                designs = fit["designs"]
                counts = [_cell(fit["trace_reduction"].values())] + [
                    "/".join(count_text(designs.get(d, {}).get(name)) for d in DESIGNS) for name in COUNTS]
                notes += [f"{arm} {quantity} {tensor} {design} calibration: {why}"
                          for design, (_, why) in fit["calibration"].items() if why]
                for d, f in designs.items():
                    notes += [f"{arm} {quantity} {tensor} {d} {name}: {f[name]['reason']}"
                              for name in (*COUNTS, *INFOS) if f[name]["reason"]]
            lines.append([arm, quantity, tensor, "-" if coupled is None else f"{coupled['mean_correlation']:.2f}",
                          factors[0], factors[1], *counts])
    return "\n".join([
        f"Seed counts at {level_text(result)}, {CONDITIONAL}: t by the noncentral t (exact given the seed-mean weights), "
        f"the decay's by simulating the shipped F (`cs.shipped_decay_count`) and Hotelling, {result['count_reps']} draws "
        f"per count ({ESTIMATE}). Factors are variance ratios independent/coupled then registered/coupled (diff x: mean "
        "over successive differences).",
        "", table(header, lines), "", *[f"- {note}" for note in notes],
        *[f"- skipped {' '.join(map(str, key))}: {why}" for key, why in result["skipped"].items()],
        "", render_calibration(result), "", render_combinations(result), "", render_nested(result)])


def level_text(result):
    """Each design's level and the alpha family it divides."""
    levels = ", ".join(f"{d} {level:.2g}" for d, level in result["levels"].items())
    family = (f"its low-side fits + {result['conformance_tests']} conformance tests" if result["conformance_tests"]
              else "its low-side fits only, conformance tests not counted")
    return f"each design's `coord.test_level` ({levels}; family: {family})"


def render_calibration(result):
    """`calibrate`'s rejection rates per gated fit and design, naive F / Hotelling per reading."""
    def cell(rates):
        return " / ".join(f"{rates[k][0]:.3f}\u00b1{rates[k][1]:.3f}" for k in ("naive", "hotelling"))

    rows = [[*key, index, design, *(cell(found[reading]) for reading in ("law", "bound", "decay"))]
            for key, row in result["rows"].items() for index, fit in enumerate(row["fits"])
            for design, (found, _) in fit["calibration"].items() if found]
    return "\n".join([
        f"Calibration of the lack-of-fit tests (naive F / Hotelling), rejection rate at level {result['calibration_level']}, "
        f"{result['reps']} reps, each design's measured covariance and seed count, {CONDITIONAL}. law: on the law, no remainder "
        "allowance (level; the covariance's effect alone); bound: at the stated allowance B, the true residual at the "
        f"bound in each test's worst direction (level); decay: the law times n^-{coord.DECAY:g} at B (power).", "",
        table(["arm", "quantity", "tensor", "fit", "design", "law", "bound", "decay"], rows)])


def render_combinations(result):
    """The gate's binding seed count per design x control x test (`gate_table`, baseline independent / none / shipped)
    and each gated fit's."""
    pilot = result["pilot"]
    seeds = "all seeds" if pilot is None else f"the seeds after the first {pilot} (the pilot fitting B)"
    combos = list(result["gate"])
    lines = [f"Gate 1a.1 seed count by design x control x test, on {seeds}: the larger of the low-side t's count and the "
             f"decay's (shipped: the shipped F, simulated; covariance: Hotelling), the gate's the largest over its fits, at "
             f"{level_text(result)}, {CONDITIONAL}. Controls: init "
             "(role norms) + data (token \u03c7\u00b2), exact means. information: the smallest over fits of effect\u00b2 / v "
             "per seed (t: a\u00b2 / spread\u00b2; decay: noncentrality per seed, the shipped F's nominal |e|\u00b2 / noise, "
             "exact at independent widths only); cut: information / the baseline's (the "
             "count ratio where N \u221d 1 / information; noise-only where the binding fit's count is set by the "
             f"remainder's null bound); count ratio: N_baseline / N. {ESTIMATE}.", "",
             gate_table(result["gate"], ("independent", "none", "shipped")), "",
             "Per row and fit (- : no count):", ""]
    rows, parts, notes = [], [], []
    for (arm, quantity, tensor), row in result["rows"].items():
        for index, fit in enumerate(row["fits"]):
            parts += [[arm, quantity, tensor, index, d, *(f"{x:.3g}" if x is not None else "-" for x in (
                s["spread_variance"], s["t_info"], *(s[name]["value"] for name in INFOS)))]
                      for d, s in fit["designs"].items()]
            rows.append([arm, quantity, tensor, index, *(count_text(fit["combinations"][d, c][t]) for d, c, t in combos)])
            notes += [f"- {arm} {quantity} {tensor} fit {index} {d}/{c}: {f['reason']}"
                      for (d, c), f in fit["combinations"].items() if f["reason"]]
    return "\n".join([*lines, table(["arm", "quantity", "tensor", "fit", *("/".join(c) for c in combos)], rows), "",
                       "Per fit and design, control none, all seeds: the per-seed spread\u00b2 of a, the t's information "
                       "a\u00b2 / spread\u00b2 and the decay's noncentrality per seed (shipped nominal, Hotelling):", "",
                       table(["arm", "quantity", "tensor", "fit", "design", "spread\u00b2 of a", "t info", "decay shipped",
                              "decay Hotelling"], parts), "", *notes])


def render_nested(result):
    """The coupled design's measured contrast variances beside the nested model's prediction from the independent design."""
    rows = []
    for (arm, quantity, tensor), row in result["rows"].items():
        coupled, nested = row["designs"].get("coupled"), row["nested"]
        if coupled is None or nested is None:
            continue
        for index, fit in enumerate(row["fits"]):
            trace = fit["designs"]["coupled"]["trace"]
            rows.append([arm, quantity, tensor, index,
                         f"{coupled['slope']:.3g} / {nested['slope']:.3g}",
                         f"{coupled['differences'].mean():.3g} / {nested['differences'].mean():.3g}",
                         f"{trace:.3g} / {fit['nested_trace']:.3g}"])
    return "\n".join(["Nested model (`cs.nested_prediction` from the independent design) vs the coupled design, measured / "
                       "predicted variance: log-RMS slope, mean successive difference, lack-of-fit trace.", "",
                       table(["arm", "quantity", "tensor", "fit", "slope", "differences", "LoF trace"], rows)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyse", nargs="+", help="print the tables of these output JSONs (merged: a design per file "
                        "at most); nothing is measured")
    parser.add_argument("--controls", nargs="+", help="write the control features of these output JSONs (merged) to --out; "
                        "builds models only, no training")
    parser.add_argument("--with-controls", help="with --analyse: the controls JSON (--controls's output) of the records")
    parser.add_argument("--reps", type=int, default=REPS, help="calibration draws")
    parser.add_argument("--count-reps", type=int, default=cs.POWER_REPS, help="draws per simulated seed count")
    parser.add_argument("--conformance-tests", type=int, default=0, help="with --analyse: the run's conformance tests, "
                        "counted in each level's alpha family with its low-side fits (`coord.judge`)")
    parser.add_argument("--arch", choices=ARCHS)
    parser.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    parser.add_argument("--seeds", type=int, help="seeds 1..N")
    parser.add_argument("--designs", default=",".join(DESIGNS))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--out")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.analyse:
        records = [json.loads(Path(path).read_text()) for path in args.analyse]
        controls = json.loads(Path(args.with_controls).read_text()) if args.with_controls else None
        print(render(analyse(merge_records(records), args.reps, controls=controls,
                             conformance_tests=args.conformance_tests, count_reps=args.count_reps)))
        return 0
    if args.controls:
        if not args.out:
            parser.error("--out is required with --controls")
        record = merge_records([json.loads(Path(path).read_text()) for path in args.controls])
        _publish(Path(args.out), json.dumps(control_features(record), indent=1) + "\n")
        return 0
    if not (args.arch and args.seeds and args.out):
        parser.error("--arch, --seeds and --out are required to measure")
    output = Path(args.out)
    if output.exists():     # published atomically: an existing output is complete
        return 0
    widths = [int(value) for value in args.widths.split(",")]
    designs = args.designs.split(",")
    unknown = sorted(set(designs) - set(DESIGNS))
    if unknown:
        parser.error(f"unknown designs {unknown}")
    seeds = range(1, args.seeds + 1)
    checkpoint = output.with_name(output.name + ".partial.jsonl")
    identity = {"arch": args.arch, "widths": widths, "steps": args.steps, "seeds": list(seeds), "designs": designs,
                "device": args.device, "commit": git_commit(), "edits": git_edits()}
    done = load_checkpoint(checkpoint, identity, parser)
    rows = measure_designs(args, widths, seeds, designs, checkpoint, done)
    record = {key: identity[key] for key in ("arch", "widths", "steps", "seeds", "device")}
    record["designs"] = {design: {"criteria": rows[design]} for design in designs}
    print(render(analyse(record, args.reps, count_reps=args.count_reps)))
    _publish(output, json.dumps(record, indent=2) + "\n")
    checkpoint.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
