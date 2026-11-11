"""Gate 1a.1's measurement under three seed designs: per-seed RMS at every width with independent, registered and
coupled (nested init, common data) randomness across widths."""

import argparse
from dataclasses import replace
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments import coupling_stats as cs
from experiments.release import arms, coord, seed_options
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
CHUNK = 128    # draws `rejections` simulates at once (memory: CHUNK x seeds x widths)
# `operating_point`'s mutants RMS^power ~ law times n^-d: the registered slowest vanishing, a faster one (n^-1 in an
# RMS² law in n^-1: a law term, which only the low-side t sees) and a slower one
MUTANTS = (coord.DECAY, 0.5, 0.15)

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
    roles = arms.engine_roles(traced)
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
    simulated `seeds.estimate`."""
    found = valued(count, reason, *args)
    value = found["value"]
    exact = {"n": value, "band": None, "monotone": None}
    return {**(value if isinstance(value, dict) else exact), "reason": found["reason"]}


ESTIMATE = ("≈n [lo, hi]: a simulated count (`seeds.estimate`) and its Monte Carlo band, the estimated crossings of "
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


def fit_statistics(row, fit, rms, level):
    """One design's view of the low-side ``fit`` of ``row`` (`coord.low_side`'s, of ``rms``, seeds x widths): its
    covariance ``sigma`` (of RMS^power over the law's leading power), the lack-of-fit trace tr(QᵀΣQ) (Q at the seed
    means of RMS^power), and at ``level`` the seed counts and the per-seed information behind them (effect² / v, N ∝ 1
    / information): the t's a² / spread² and count (`cs.t_count`, the noncentral t), and ``count``, the power rule on
    this fit alone (`seeds.seed_count`, its estimates plugged in: the t and the shipped lack-of-fit test against the
    decay, closed form), with ``decay_info`` the decayed row's information per seed (its ``decay_distance``; None where
    unpowered)."""
    sigma = np.asarray(fit["sigma"], dtype=float)
    mean = (np.asarray(rms, dtype=float) ** fit["power"]).mean(axis=0)
    q = coord.lack_of_fit_basis(fit["exponents"], fit["ratios"], mean)
    spread = fit["se"] * math.sqrt(fit["df"] + 1)
    (judged,) = coord.judge_at([{**row, "low_side": [{**fit}]}], level)
    count, effects = release_seeds.seed_count([{**judged, "slope": None}], level, None)    # the fit alone
    return {"sigma": sigma, "basis": q, "trace": float(np.trace(q.T @ sigma @ q)), "spread_variance": spread**2,
            "t_info": fit["a"] ** 2 / spread**2, "t_count": counted(cs.t_count, "", fit["a"], spread, level),
            "count": {"n": count and count["n"], "band": None, "monotone": None,
                      "reason": None if count else "; ".join(effects)},
            "decay_info": None if not count or effects[0]["decay_unpowered"] else effects[0]["decay_distance"]}


def rejections(fit, means, n, level, reps, seed=0, recorded=None):
    """{name: (rate, Monte Carlo se)}: how often the shipped lack-of-fit test (`coord.low_side` of ``fit``'s law and null
    family with a count's ``recorded`` fit where given, `seeds.record`; `coord.lack_of_fit` at ``level``) rejects over
    ``reps`` draws of ``n`` seeds of RMS^power = d ⊙ (mean + ε), ε ~ N(0, Σ_y) (Σ_y the record's seeds' covariance of
    RMS^power, `seeds.decayed`'s), per named (mean, d) of ``means`` (the decay model, `seeds.decay_factor`; d = 1 on
    the null set). The noise is common across the means and nested across ``n`` (common random numbers)."""
    e, drops = coord.law_arguments(fit)
    lead = np.asarray(fit["ratios"], dtype=float) ** float(Fraction(fit["exponents"][0]))
    sigma = np.asarray(fit["sigma"], dtype=float) * np.outer(lead, lead)
    u, s, _ = np.linalg.svd(sigma)
    root = (u * np.sqrt(s)).T
    hits = dict.fromkeys(means, 0)
    for start in range(0, reps, CHUNK):
        chunk = min(CHUNK, reps - start)
        noise = np.random.default_rng([seed, start]).standard_normal((n, chunk, len(sigma))) @ root
        for name, (mean, factor) in means.items():
            ys = np.asarray(factor, dtype=float) * (np.asarray(mean, dtype=float) + noise)
            if (ys <= 0).any():
                raise ValueError("a draw of RMS^power is not positive: Gaussian noise does not fit this sigma")
            for draw in ys.transpose(1, 0, 2):
                found = coord.low_side(e, fit["power"], drops, fit["ratios"], draw ** (1 / fit["power"]),
                                       fit.get("mix"), recorded)
                if "unidentifiable" in found:
                    raise ValueError(found["unidentifiable"])
                hits[name] += coord.lack_of_fit_fails(coord.lack_of_fit(found, level))
    return {name: (h / reps, math.sqrt(h / reps * (1 - h / reps) / reps)) for name, h in hits.items()}


def null_means(fit):
    """{name: RMS^power mean} on the null set: "law" (the fitted curve), and for a mix the atoms on its numerical
    cone's two edges (`coord.family_atoms`; p = 1: a wedge, where the level binds), scaled to the curve at the last
    width."""
    curve = np.asarray(fit["curve"], dtype=float)
    if "mix" not in fit:
        return {"law": curve}
    atoms = coord.family_atoms(fit)
    q = coord.lack_of_fit_basis(fit["exponents"], fit["ratios"], curve)
    slopes = (q.T @ (atoms / curve[:, None]))[0] / (atoms[-1] / curve[-1])
    return {"law": curve, **{f"edge {name}": atoms[:, k] * curve[-1] / atoms[-1, k]
                             for name, k in (("low", slopes.argmin()), ("high", slopes.argmax()))}}


def calibrate(fit, n, level, reps, seed=0):
    """`rejections` at ``n`` seeds of the null set's means (`null_means`: the level, ≤ ``level`` by `coord.low_side`'s
    argument) and of the law under the decay model at DECAY ("decay": power)."""
    return rejections(fit, {**{name: (mean, 1.0) for name, mean in null_means(fit).items()},
                            "decay": (fit["curve"], release_seeds.decay_factor(fit))}, n, level, reps, seed)


def visible_decay(fit, steps=256):
    """The slowest decay d the lack-of-fit test can see at some count: the smallest d on a grid of ``steps`` in (0, 1]
    whose decayed mean lies outside the null set (`seeds.in_null`); None if none does. Not monotone in d: a decay the
    law's terms carry (d = 0.5 or 1 for an RMS² law in n^-1) is invisible again."""
    for d in np.arange(1, steps + 1) / steps:
        if not release_seeds.in_null(release_seeds.decayed(fit, d)):
            return float(d)
    return None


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


def refit(row):
    """``row`` re-measured on its recorded RMS by this checkout (`seed_options.resampled`: each low-side fit normalised
    by the row's own seeds, a gated row's slope); an undetermined row as recorded, without a slope."""
    if row["undetermined"] is not None:
        return {**row, "slope": None}
    (found,) = seed_options.resampled([row], np.log(np.array(list(row["rms"].values())).T)[:, None])
    return {**found, "low_side": [{**fit, "order": old["order"]} for fit, old in zip(found["low_side"],
                                                                                   row["low_side"], strict=True)]}


def refitted(record):
    """``record`` with every design's rows `refit`."""
    return {**record, "designs": {design: {**data, "criteria": [refit(row) for row in data["criteria"]]}
                                  for design, data in record["designs"].items()}}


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


def combination_entry(stats):
    """{"count", "info", "reason"}: a fit's power-rule count (`fit_statistics`' ``count``) and its information, the
    smaller of the t's and (where powered) the decay's; None without a count."""
    count = stats["count"]
    info = None if count["n"] is None else min(stats["t_info"], stats["decay_info"] or math.inf)
    return {"count": count, "info": info, "reason": count["reason"]}


def combination_counts(row, fit, rms, level, features, pilot):
    """`combination_entry` of the law of ``row``'s low-side ``fit`` refitted on the evaluation seeds of ``rms`` (seeds x
    widths, those after the first ``pilot``), plain or (``features`` seeds x widths x r) adjusted by `cs.control_adjust`
    on RMS^power, whose mean it keeps. The reason (`coord.low_side`'s) replaces the count where the refit is
    unidentifiable."""
    y = np.asarray(rms, dtype=float) ** fit["power"]
    if features is not None:
        y = cs.control_adjust(y, features, pilot)[0]
    else:
        y = y[pilot:]
    rms = np.where(y > 0, y, np.nan) ** (1 / fit["power"])
    e, drops = coord.law_arguments(fit)
    refit = coord.low_side(e, fit["power"], drops, fit["ratios"], rms, fit.get("mix"))
    if "unidentifiable" in refit:
        return {"count": {"n": None, "band": None, "monotone": None}, "info": None, "reason": refit["unidentifiable"]}
    return combination_entry(fit_statistics(row, refit, rms, level))


def check_controls(record, controls):
    """Raise unless ``controls`` (`control_features`) were made for ``record``'s arch, widths, steps and seeds."""
    for key in ("arch", "widths", "steps", "seeds"):
        if controls[key] != record[key]:
            raise ValueError(f"the controls were made for another {key}: {controls[key]} vs {record[key]}")


def gate_counts(counts, info):
    """{combination: {"n", "band", "monotone", "missing", "info"}}: the gate's binding count of each combination of the
    per-fit ``counts`` ({combination: [`counted` or None per fit]}): their `count_max`, over the fits that have one, and
    how many have none; its information, the smallest of the fits' ``info`` (same layout, None where a fit has none)."""
    out = {}
    for combo, entries in counts.items():
        ns = [None if x is None else x["n"] for x in entries]
        present = [x for x in entries if x is not None and x["n"] is not None]
        best = count_max(present) if present else {"n": None, "band": None, "monotone": None}
        out[combo] = {**{key: best[key] for key in ("n", "band", "monotone")}, "missing": ns.count(None),
                      "info": min((x for x in info[combo] if x is not None), default=None)}
    return out


def gate_table(gate, baseline):
    """The markdown table of `gate_counts`: per combination (design, control[, test], as long as ``baseline``) its count,
    the fits with none, ``v`` (the per-seed variance, where the entries carry it), information, the cut (information /
    the ``baseline``'s: P28 eq. 43's count ratio where the count is ∝ 1 / information) and the count ratio
    N_baseline / N. The largest cut is marked."""
    base = gate.get(baseline, {"info": None, "n": None})
    cuts = {combo: g["info"] / base["info"] for combo, g in gate.items() if g["info"] and base["info"]}
    best = max(cuts, key=cuts.get, default=None)
    show_v = any("v" in g for g in gate.values())
    number = lambda x: "-" if x is None else f"{x:.3g}"

    def cut(combo):
        return "-" if combo not in cuts else f"{cuts[combo]:.2f}" + (" <- largest cut" if combo == best else "")

    return table([*("design", "control", "test")[:len(baseline)], "implied seeds", "no count",
                  *(["v"] if show_v else []), "information", "cut", "count ratio"], [
        [*combo, count_text(g), g["missing"], *([number(g.get("v"))] if show_v else []),
         number(g["info"]), cut(combo), f"{base['n'] / g['n']:.2f}" if g["n"] and base["n"] else "-"]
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


def analyse(record, reps=REPS, seed=0, controls=None, conformance_tests=0):
    """{"levels", "rows": {(arm, quantity, tensor): ...}, "skipped": {key: reason}, "gate"} of a record: per gated row and
    design the log-RMS statistics, reduction factors and the nested model's prediction; per low-side fit the
    lack-of-fit trace, the seed counts (`fit_statistics`) at the design's
    `coord.test_level` of its row tests (`coord.n_row_tests`) plus ``conformance_tests`` (the run's family),
    `calibrate` on the registered and coupled designs' own fit, covariance and seed count, and the power-rule count of each design x control
    (`combination_counts`; ``gate``: `gate_counts`). Without ``controls`` (`control_features`) only the control "none"
    on all seeds; with them both controls on the seeds after the first CONTROL_PILOT (the pilot fits B)."""
    widths, designs = record["widths"], record["designs"]
    if controls is not None:
        check_controls(record, controls)
    levels = {design: coord.test_level(coord.n_row_tests(data["criteria"]) + conformance_tests)
              for design, data in designs.items()}
    out, skipped, counts, infos = {}, {}, {}, {}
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
            by_fit = {design: fit_statistics(row, row["low_side"][index], rms[design], levels[design])
                      for design, row in by_design.items()}
            combos = {}
            for design, row in by_design.items():
                if controls is None:
                    combos[design, "none"] = combination_entry(by_fit[design])
                    continue
                for control in CONTROLS:
                    combos[design, control] = combination_counts(
                        row, row["low_side"][index], rms[design], levels[design],
                        features[design] if control != "none" else None, CONTROL_PILOT)
            for combo, found in combos.items():
                counts.setdefault(combo, []).append(found["count"])
                infos.setdefault(combo, []).append(found["info"])
            entry["fits"].append({
                "designs": by_fit, "trace_reduction": reductions({d: f["trace"] for d, f in by_fit.items()}),
                "nested_trace": nested_trace(by_fit, widths), "combinations": combos,
                "calibration": {d: valued(calibrate, "", by_design[d]["low_side"][index],
                                          len(by_design[d]["rms"][str(widths[0])]), CALIBRATION_LEVEL, reps, seed)
                                for d in ("coupled", "registered") if d in by_fit}})
    return {"levels": levels, "conformance_tests": conformance_tests,
            "calibration_level": CALIBRATION_LEVEL, "reps": reps, "rows": out, "skipped": skipped,
            "pilot": None if controls is None else CONTROL_PILOT, "gate": gate_counts(counts, infos)}


def _cell(values):
    return "/".join("-" if value is None else f"{value:.3g}" for value in values)


def render(result):
    """The markdown tables of `analyse`'s data (one line per gated row and fit: coupled correlation, variance
    reduction factors independent/coupled and registered/coupled, seed counts per independent/registered/coupled
    design; the calibration, `render_calibration`) and the reasons counts are missing."""
    header = ["arm", "quantity", "tensor", "corr (coupled)", "slope x ind/reg", "diff x ind/reg", "LoF x ind/reg",
              "t n i/r/c", "power rule n i/r/c"]
    lines, notes = [], []
    for (arm, quantity, tensor), row in result["rows"].items():
        coupled = row["designs"].get("coupled")
        factors = [_cell(r.values()) for r in (row["slope_reduction"], {k: v.mean() for k, v in
                                                                      row["difference_reduction"].items()})]
        for fit in row["fits"] or [None]:
            counts = ["-"] * 3
            if fit:
                designs = fit["designs"]
                counts = [_cell(fit["trace_reduction"].values())] + [
                    "/".join(count_text(designs.get(d, {}).get(name)) for d in DESIGNS) for name in ("t_count", "count")]
                notes += [f"{arm} {quantity} {tensor} {design} calibration: {found['reason']}"
                          for design, found in fit["calibration"].items() if found["reason"]]
                for d, f in designs.items():
                    notes += [f"{arm} {quantity} {tensor} {d} {name}: {f[name]['reason']}"
                              for name in ("t_count", "count") if f[name]["reason"]]
            lines.append([arm, quantity, tensor, "-" if coupled is None else f"{coupled['mean_correlation']:.2f}",
                          factors[0], factors[1], *counts])
    return "\n".join([
        f"Seed counts at {level_text(result)}, {CONDITIONAL}: t by the noncentral t (exact given the seed-mean weights); "
        f"the power rule (`seeds.seed_count` on the fit alone: the t and the lack-of-fit test against the decay, "
        f"closed form; every count exact). Factors are variance ratios independent/coupled then "
        "registered/coupled (diff x: mean over successive differences).",
        "", table(header, lines), "", *[f"- {note}" for note in notes],
        *[f"- skipped {' '.join(map(str, key))}: {why}" for key, why in result["skipped"].items()],
        "", render_calibration(result), "", render_combinations(result), "", render_nested(result)])


def level_text(result):
    """Each design's level and the alpha family it divides."""
    levels = ", ".join(f"{d} {level:.2g}" for d, level in result["levels"].items())
    family = (f"its slope checks and low-side fits + {result['conformance_tests']} conformance tests"
              if result["conformance_tests"] else "its slope checks and low-side fits only, conformance tests not counted")
    return f"each design's `coord.test_level` ({levels}; family: {family})"


def rate_text(rate):
    return f"{rate[0]:.3f}±{rate[1]:.3f}"


def render_calibration(result):
    """`calibrate`'s rejection rates per gated fit and design."""
    rows = [[*key, index, design, rate_text(rates["law"]),
             " / ".join(rate_text(r) for name, r in rates.items() if name.startswith("edge")) or "-",
             rate_text(rates["decay"])]
            for key, row in result["rows"].items() for index, fit in enumerate(row["fits"])
            for design, found in fit["calibration"].items() if (rates := found["value"])]
    return "\n".join([
        f"Calibration of the lack-of-fit test, rejection rate at level {result['calibration_level']}, {result['reps']} "
        f"reps, each design's measured covariance and seed count, {CONDITIONAL}. law: on the law (level); edges: on "
        f"a mix's null cone's edges (level); decay: the law times n^-{coord.DECAY:g} (power).", "",
        table(["arm", "quantity", "tensor", "fit", "design", "law", "edges", "decay"], rows)])


def render_combinations(result):
    """The gate's power-rule seed count per design x control (`gate_table`, baseline independent / none) and each
    gated fit's."""
    pilot = result["pilot"]
    seeds = "all seeds" if pilot is None else f"the seeds after the first {pilot} (the pilot fitting B)"
    combos = list(result["gate"])
    lines = [f"Gate 1a.1 seed count by design x control, on {seeds}: the power rule per fit, the gate's the largest over "
             f"its fits, at {level_text(result)}, {CONDITIONAL}. Controls: init (role norms) + data (token χ²), "
             "exact means. information: the smallest over fits of effect² / v per seed (t: a² / spread²; "
             "decay: the decayed row's λ̂, or a mix's smaller chosen gap², per seed); cut: information / the "
             "baseline's (the count ratio where N ∝ 1 / information); count ratio: N_baseline / N. Every count exact.",
             "",
             gate_table(result["gate"], ("independent", "none")), "", "Per row and fit (- : no count):", ""]
    rows, parts, notes = [], [], []
    for (arm, quantity, tensor), row in result["rows"].items():
        for index, fit in enumerate(row["fits"]):
            parts += [[arm, quantity, tensor, index, d, *(f"{x:.3g}" if x is not None else "-" for x in (
                s["spread_variance"], s["t_info"], s["decay_info"]))] for d, s in fit["designs"].items()]
            rows.append([arm, quantity, tensor, index, *(count_text(fit["combinations"][c]["count"]) for c in combos)])
            notes += [f"- {arm} {quantity} {tensor} fit {index} {d}/{c}: {f['reason']}"
                      for (d, c), f in fit["combinations"].items() if f["reason"]]
    return "\n".join([*lines, table(["arm", "quantity", "tensor", "fit", *("/".join(c) for c in combos)], rows), "",
                       "Per fit and design, control none, all seeds: the per-seed spread² of a, the t's information "
                       "a² / spread² and the decay's (- : unpowered):", "",
                       table(["arm", "quantity", "tensor", "fit", "design", "spread² of a", "t info", "decay info"],
                             parts), "", *notes])


def mutant_power(fit, decay, n, level, recorded=None):
    """The decay model's power (`seeds.decay_factor` at ``decay``) of the shipped lack-of-fit test at ``n`` seeds and
    ``level`` on ``fit``'s law curve as the truth, Σ_y its seeds' (`seeds.decayed`): an exact law's `seeds.decay_power`;
    a mix's `seeds.directional_power` (a lower bound) at the true gaps of the ``recorded`` functionals, by default
    those the truth chooses (`seeds.chosen` of `seeds.candidates`). With those functionals' record (None for an exact
    law)."""
    found = release_seeds.decayed(fit, decay)
    if "mix" not in fit:
        return release_seeds.decay_power(found, n, level), None
    d = release_seeds.decay_factor(fit, decay)
    lead = d * np.asarray(fit["ratios"], dtype=float) ** float(Fraction(fit["exponents"][0]))
    cov = np.asarray(fit["sigma"], dtype=float) * np.outer(lead, lead)      # diag(d) Σ_y diag(d)
    mean = d * np.asarray(fit["curve"], dtype=float)
    if recorded is None:
        sides, deltas = release_seeds.candidate_gaps(fit, mean, cov)
        recorded = release_seeds.record(fit, release_seeds.chosen(sides[:2], deltas[:2])[1])
    c = release_seeds.vectors(recorded, [[Fraction(x) for x in w] for w in recorded["functionals"]])
    gaps = c @ mean / np.sqrt(np.einsum("ij,jk,ik->i", c, cov, c))
    return release_seeds.directional_power(gaps, n, level), recorded


def operating_point(record, design, counts, curve_counts, conformance_tests, reps=REPS):
    """Gate 1a.1's lack-of-fit test at a measured covariance, per low-side fit of ``design``'s rows (the law, null set
    and covariance from the record's seeds): ``level``, its rejection rate (`rejections`) at CALIBRATION_LEVEL at each
    of ``counts`` seeds on the null set (`null_means`: ≤ CALIBRATION_LEVEL); ``mutants``, at the gate's level
    (`coord.test_level` of the record's row tests plus ``conformance_tests``) for each decay of MUTANTS, the shipped
    test's rejection rate at ``curve_counts`` (common random numbers across counts and mutants), every gate with the
    record the truth's functionals give at DECAY (`mutant_power`), beside `mutant_power` with that record (``exact``;
    a mix's a lower bound) and its crossing of POWER (``count``: each power rises with the count); ``visible``,
    `visible_decay`."""
    level = coord.test_level(coord.n_row_tests(record["designs"][design]["criteria"]) + conformance_tests)
    out = []
    for row in record["designs"][design]["criteria"]:
        for fit in row["low_side"]:
            recorded = mutant_power(fit, coord.DECAY, len(fit["centre"]) + 1, level)[1]
            means = {d: (fit["curve"], release_seeds.decay_factor(fit, d)) for d in MUTANTS}
            curves = [rejections(fit, means, n, level, reps, recorded=recorded) for n in curve_counts]
            out.append({
                "arm": row["arm"], "quantity": row["quantity"], "tensor": row["tensor"], "p": fit["p"],
                "visible": visible_decay(fit),
                "level": {n: rejections(fit, {name: (mean, 1.0) for name, mean in null_means(fit).items()}, n,
                                        CALIBRATION_LEVEL, reps, recorded=recorded) for n in counts},
                "mutants": {d: {"rate": {n: c[d] for n, c in zip(curve_counts, curves)},
                                "exact": {n: mutant_power(fit, d, n, level, recorded)[0] for n in curve_counts},
                                "count": {"n": release_seeds.smallest(
                                    lambda n, d=d: mutant_power(fit, d, n, level, recorded)[0] >= coord.POWER,
                                    len(fit["centre"]) + 1, release_seeds.CAP), "band": None, "monotone": None}}
                            for d in MUTANTS}})
    return {"design": design, "level": level, "calibration_level": CALIBRATION_LEVEL, "reps": reps, "fits": out}


def render_operating_point(result):
    """The tables of `operating_point`."""
    calibration, curves = [], []
    for f in result["fits"]:
        name = [f["arm"], f["quantity"], f["tensor"]]
        calibration += [[*name, n, *(f"{key} {rate_text(r)}" for key, r in rates.items())]
                        for n, rates in f["level"].items()]
        for d, m in f["mutants"].items():
            curves.append([*name, f"{d:g}", count_text(m["count"]),
                           ", ".join(f"{n}: {rate_text(r)} ({m['exact'][n]:.3f})" for n, r in m["rate"].items())])
    visible = [[f["arm"], f["quantity"], f["tensor"], f["p"], "-" if f["visible"] is None else f"{f['visible']:.4f}"]
               for f in result["fits"]]
    return "\n".join([
        f"{result['design']} design, the shipped lack-of-fit test at the measured covariance ({CONDITIONAL}).",
        "", f"Level: rejection rate at {result['calibration_level']}, {result['reps']} draws, on the law and on a mix's "
        "null cone's edges.", "",
        table(["arm", "quantity", "tensor", "seeds", "rates"], calibration), "",
        f"Mutants RMS^power ~ law x n^-d at the gate's level {result['level']:.3g}: the crossing of {coord.POWER} by "
        "`mutant_power` (exact; a mix's directional power a lower bound) and the shipped test's rate per seed count "
        "(that power in brackets), common random numbers across counts.", "",
        table(["arm", "quantity", "tensor", "d", "count", "rate by seeds"], curves), "",
        "The slowest decay visible at any count (`visible_decay`):", "",
        table(["arm", "quantity", "tensor", "p", "slowest d"], visible)])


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
    parser.add_argument("--conformance-tests", type=int, default=0, help="with --analyse or --operating-point: the run's "
                        "conformance tests, counted in each level's alpha family with its slope checks and low-side "
                        "fits (`coord.judge`)")
    parser.add_argument("--operating-point", nargs="+", help="print `operating_point` of --design in these output JSONs "
                        "(merged), at --counts and --curve-counts; --out: its JSON")
    parser.add_argument("--design", default="registered")
    parser.add_argument("--counts", help="with --operating-point: seed counts of the level's calibration")
    parser.add_argument("--curve-counts", help="with --operating-point: seed counts of the mutants' power curves")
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
        print(render(analyse(refitted(merge_records(records)), args.reps, controls=controls,
                             conformance_tests=args.conformance_tests)))
        return 0
    if args.operating_point:
        if not (args.counts and args.curve_counts):
            parser.error("--counts and --curve-counts are required with --operating-point")
        result = operating_point(refitted(merge_records([json.loads(Path(path).read_text())
                                                          for path in args.operating_point])),
                                 args.design, [int(n) for n in args.counts.split(",")],
                                 [int(n) for n in args.curve_counts.split(",")], args.conformance_tests, args.reps)
        print(render_operating_point(result))
        if args.out:
            _publish(Path(args.out), json.dumps(result, indent=1) + "\n")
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
    print(render(analyse(record, args.reps)))
    _publish(output, json.dumps(record, indent=2) + "\n")
    checkpoint.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
