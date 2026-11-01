"""Per-role lr multipliers on the engine arm: is the ViT d512 gap a wrong width exponent or an O(1) base constant?

    python -m experiments.hf_pergroup run --model vit --data <cifar-10-batches-py> --base results/hf_transfer_matched
    python -m experiments.hf_pergroup analyze --base results/hf_transfer_matched
    python -m experiments.hf_pergroup run --followup --model vit --data <cifar-10-batches-py>
    python -m experiments.hf_pergroup analyze --followup results/hf_pergroup_followup

Pre-registered in hf_pergroup_preregistration.md. `--base` is phase A's results (`experiments.hf_transfer`'s matched
follow-up), `--out` phase B's: each graph-derived role's lr x 2^j, then every role at its own optimum. Everything the
schedule decides is a pure function of the run files, so a run resumes and `analyze` recomputes every selection.
`run` saves the role membership it used (`roles_<model>.json`), which `analyze` reads instead of tracing the model.
`--followup` is the extended search for the roles phase B left undetermined: it reads phase B (`--phase-b`) and writes
only its own `--out`.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
from pathlib import Path
from typing import NamedTuple

import experiments.hf_transfer as h
from experiments.release.arms import ROLES, engine_roles

ALL, COMBINED, CARRIED = "all", "combined", "carried"   # runs beside the roles: C_T (each width's own optima), C_P
FROZEN = "frozen"                              # the follow-up's run with a role's multiplier exactly 0 (octave None)
NULL_ROLE = "other"                            # ViT: a 10-entry logit bias, whose multiplier should barely matter
OCTAVE = 1.0                                   # grid spacing in log2 of the multiplier
GRID = {"radius": 2, "extend_by": 1, "max_extensions": 2, "max_shifts": 2}    # hf_transfer's schedule, in octaves
THRESHOLD = 2 * h.SLOPE_MAX                    # octaves: the slope gate's 0.25 per doubling over the two doublings
DEFAULT_OUT, DEFAULT_FOLLOWUP_OUT = "results/hf_pergroup", "results/hf_pergroup_followup"
BASE = h.MATCHED_OUT
WIDTH_OFF, BASE_OFF, CONSISTENT = "width exponent off", "base constant off", "consistent with the engine"
INCONCLUSIVE, UNDETERMINED = "inconclusive", "undetermined"
FLAGGED = (WIDTH_OFF, BASE_OFF)                # the verdicts that the null role's firing marks
NOISE, NULL_FIRED = "noise-limited", "null fired"
# PR #53's matched follow-up at d512 (test loss: 3-seed mean, range) and its proxy optimum (log2 lr)
PR53 = {"vit": {"engine_transfer": (1.720, 0.064), "tuned_sp": (1.632, 0.035), "proxy_log2_lr": -10.0}}


class RolePoint(NamedTuple):
    """`h.Point`'s fields, so `h._drive` takes it: `arm` is a role, ALL, COMBINED, CARRIED or FROZEN; `k` is the
    exponent j."""
    arm: str
    width: int
    depth: int
    k: int                                     # octaves of the multiplier; 0 for ALL, COMBINED, CARRIED, FROZEN
    seed: int
    octaves: tuple = ()                        # COMBINED, CARRIED, FROZEN: ((role, octave), ...); FROZEN's is None


def role_protocol(p: h.Protocol) -> h.Protocol:
    """`p` with the per-role grid: j in -2..2 octaves, up to two outward extensions and shifts of one octave."""
    return dataclasses.replace(p, **GRID)


def octaves(point: RolePoint) -> dict[str, float | None]:
    """Octave of the lr multiplier each role of the point carries (roles not named run at 1); None is exactly 0."""
    if point.arm in (COMBINED, CARRIED, FROZEN):
        return dict(point.octaves)
    return {} if point.arm == ALL else {point.arm: point.k}


def multipliers(point: RolePoint) -> dict[str, float]:
    """The lr multiplier of each role the point names: 2^octave, or exactly 0 for an octave of None."""
    return {role: 0.0 if octave is None else 2.0 ** octave for role, octave in octaves(point).items()}


def run_path(out: Path, model: str, point: RolePoint) -> Path:
    j = "" if point.arm in (COMBINED, CARRIED, FROZEN) else f"_j{point.k}"
    return out / "runs" / f"{model}_w{point.width}_{point.arm}{j}_s{point.seed}.json"


# ---------------------------------------------------------------- schedule and fits (pure)

def role_losses(runs: h.Runs, role: str, cond: tuple, field: str = "val") -> dict[tuple, float]:
    """A role's (j, seed) losses at one width; the j = 0 runs are the ALL runs, shared by every role."""
    return h.losses(runs, ALL, cond, field) | h.losses(runs, role, cond, field)


def role_fit(runs: h.Runs, role: str, cond: tuple, p: h.Protocol) -> h.Fit:
    """The optimum of one role's multiplier in octaves (`fit_condition` with a one-octave grid step)."""
    return h.fit_condition(role_losses(runs, role, cond), 0, role_protocol(p), h.SEEDS, OCTAVE)


def role_points(runs: h.Runs, roles: list[str], cond: tuple, p: h.Protocol) -> list[RolePoint]:
    """Runs the role schedules still need at one width: the j = 0 point at every seed (shared by all roles), then
    each role's missing points."""
    rp = role_protocol(p)
    points = [RolePoint(ALL, *cond, 0, seed) for seed in h.SEEDS]
    for role in roles:
        missing, _ = h.plan(role_losses(runs, role, cond), 0, rp, h.SEEDS)
        points += [RolePoint(ALL if j == 0 else role, *cond, j, seed) for j, seed in missing]
    return [pt for pt in dict.fromkeys(points) if (pt.k, pt.seed) not in runs.get((pt.arm, *cond), {})]


def chosen_octaves(fits: dict[str, h.Fit]) -> dict[str, float] | None:
    """Each role at its fitted optimum; undetermined: its seed-averaged best grid j; no finite loss: 0. None while a
    fit is incomplete."""
    if any(f.why == "incomplete" for f in fits.values()):
        return None
    return {role: float(0 if f.best is None else f.best if f.optimum is None else f.optimum)
            for role, f in fits.items()}


def combined_octaves(runs: h.Runs, roles: list[str], p: h.Protocol) -> dict[tuple, dict | None]:
    """(run name, width) -> the octaves of every role there: C_T at each width from its own fits, C_P at each other
    width from the proxy width's; None while those fits are incomplete."""
    conds = h.conditions(p, "W")
    fits = {cond: chosen_octaves({role: role_fit(runs, role, cond, p) for role in roles}) for cond in conds}
    return {**{(COMBINED, cond): fits[cond] for cond in conds},
            **{(CARRIED, cond): fits[conds[0]] for cond in conds[1:]}}


def check_combined(runs: h.Runs, name: str, cond: tuple, chosen: dict[str, float]) -> None:
    """Refuse combined runs taken at other octaves than the role runs now select."""
    for (_, seed), record in runs.get((name, *cond), {}).items():
        if record["octaves"] != chosen:
            raise ValueError(f"{name} run d{cond[0]} seed {seed} used octaves {record['octaves']}, "
                             f"the role runs select {chosen}")


def combined_points(runs: h.Runs, roles: list[str], p: h.Protocol) -> list[RolePoint]:
    """Combined-point seeds that have not run, once the role schedules they use are complete."""
    points = []
    for (name, cond), chosen in combined_octaves(runs, roles, p).items():
        if chosen is not None:
            check_combined(runs, name, cond, chosen)
            points += [RolePoint(name, *cond, 0, seed, tuple(chosen.items())) for seed in h.SEEDS
                       if (0, seed) not in runs.get((name, *cond), {})]
    return points


def missing_points(runs: h.Runs, roles: list[str], p: h.Protocol) -> list[RolePoint]:
    """Every point phase B still needs."""
    return [pt for cond in h.conditions(p, "W") for pt in role_points(runs, roles, cond, p)] + combined_points(
        runs, roles, p)


# ---------------------------------------------------------------- phase A, roles, execution

def check_protocol(directory, p: h.Protocol) -> None:
    """Refuse a results directory of another protocol than the matched follow-up."""
    saved = h.read_protocol(Path(directory))
    if saved != p:
        raise ValueError(f"{directory} holds a different protocol than the matched follow-up: {saved} != {p}")


def base_index(base, model: str, p: h.Protocol) -> int:
    """Phase A's proxy-optimal engine grid index; refuses a phase A of another protocol and an undetermined optimum."""
    base = Path(base)
    check_protocol(base, p)
    fits = h.sweep_fits(h.load_runs(base, model), p, "W")
    k = h.transfer_indices(fits)["engine"]
    if k is None:
        raise ValueError(f"{base}: the engine's proxy optimum is undetermined ({fits['engine'][0].why}): "
                         f"finish phase A first")
    return k


def check_same_data(reference, model: str, provenance: dict, name: str = "phase A") -> None:
    """Refuse a run whose provenance (data, constants, library versions) differs from `name`'s, kept in `reference`."""
    path = Path(reference) / "provenance.json"
    saved = json.loads(path.read_text()).get(model) if path.exists() else None
    if saved is None:
        raise ValueError(f"{path}: {name} has no {model} provenance; run {name} first")
    if saved != provenance:
        raise ValueError(f"{reference} ({name}) and this run ran on different {model} provenance (data paths "
                         f"compare as strings): {saved} != {provenance}")


def role_members(model: str, p: h.Protocol) -> dict[str, list[str]]:
    """Role -> engine parameter names, from the traced graph; only the roles the model has, in ROLES order."""
    traced, _, rules = h.engine(model, p)
    found = engine_roles(traced, rules)
    return {role: [name for name, r in found.items() if r == role] for role in ROLES if role in found.values()}


def roles_path(out, model: str) -> Path:
    return Path(out) / f"roles_{model}.json"


def saved_members(out, model: str) -> dict[str, list[str]]:
    """The role membership `run` saved in `out`."""
    path = roles_path(out, model)
    if not path.exists():
        raise ValueError(f"{path} is missing: `run` on {out} saves the role membership its runs used")
    return json.loads(path.read_text())


def check_members(out, model: str, now: dict[str, list[str]]) -> None:
    """Refuse a model whose roles now derive differently than the runs in `out` used."""
    saved = saved_members(out, model)
    if saved != now:
        raise ValueError(f"{roles_path(out, model)} holds other role members than the model derives now: "
                         f"{saved} != {now}")


def save_members(out, model: str, now: dict[str, list[str]]) -> None:
    """Write the membership the runs use, or check it against the file already there."""
    if roles_path(out, model).exists():
        check_members(out, model, now)
    else:
        h._write_atomic(roles_path(out, model), json.dumps(now, indent=1))


def load_runs(out: Path, model: str, base_k: int) -> h.Runs:
    """Run files by (name, width, depth) -> {(j, seed): record}; refuses a run at another base lr."""
    runs: h.Runs = {}
    for path in sorted((out / "runs").glob(f"{model}_*.json")):
        r = json.loads(path.read_text())
        if r["log2_lr"] != base_k * h.LOG2_STEP:
            raise ValueError(f"{path} ran at log2 lr {r['log2_lr']}, not phase A's {base_k * h.LOG2_STEP}")
        runs.setdefault((r["name"], r["width"], r["depth"]), {})[(r["j"], r["seed"])] = r
    return runs


def _execute(base_k: int, job) -> tuple:
    p, model, source, out, point = job
    base = h.Point("engine", point.width, point.depth, base_k, point.seed)
    record = {**h.train(p, model, base, source, multipliers(point)), "name": point.arm, "j": point.k,
              "octaves": octaves(point)}
    h._write_atomic(run_path(Path(out), model, point), json.dumps(record))
    return point, record


def execute_pergroup(pool, p: h.Protocol, model: str, base, out, source=None) -> None:
    """Run phase B on `pool` at phase A's (`base`) proxy-optimal lr: each width's role schedules (proxy width first),
    then the combined points; run files already in `out` are reused."""
    out = Path(out)
    base_k = base_index(base, model, p)
    check_same_data(base, model, h.provenance(model, source))
    h._check_out(out, p, model, source)
    h.write_engine_report(out, model, p)
    members = role_members(model, p)
    save_members(out, model, members)
    roles = list(members)
    runs = load_runs(out, model, base_k)
    job, execute = h._job(p, model, source, out), functools.partial(_execute, base_k)
    for cond in h.conditions(p, "W"):
        h._drive(pool, runs, lambda cond=cond: role_points(runs, roles, cond, p), job, f"{model} d{cond[0]}", execute)
        for role in roles:
            if role_fit(runs, role, cond, p).best is None:
                print(f"d{cond[0]} {role}: no finite val loss: the combined points put it at j 0", flush=True)
    h._drive(pool, runs, lambda: combined_points(runs, roles, p), job, f"{model} combined", execute)


def run_pergroup(model: str, base, out, workers: int = 4, source=None) -> None:
    """Phase B on a spawn pool of single-threaded workers, at the matched follow-up's protocol."""
    with h._spawn_pool(workers) as pool:
        execute_pergroup(pool, h.Protocol(**h.FOLLOWUP), model, base, out, source)


# ---------------------------------------------------------------- read-out (pure rules)

def same_sign(values) -> bool:
    """All strictly positive or all strictly negative (an exact 0 is neither)."""
    return all(v > 0 for v in values) or all(v < 0 for v in values)


def role_verdict(near: h.Fit, far: h.Fit) -> tuple[str, bool]:
    """The pre-registered verdict rule that applies (1-5, first wins) from a role's fits at the proxy and target
    width (octaves), and its noise-limited flag: a per-seed value on the other side of a threshold the rule used."""
    if near.optimum is None or far.optimum is None:
        return UNDETERMINED, False
    shifts = h.seed_shifts([near, far])["values"]
    assert None not in shifts                  # a determined optimum needs three finite points in every seed
    seeds = [*near.seed_optima, *far.seed_optima]
    shift = far.optimum - near.optimum
    if abs(shift) >= THRESHOLD and same_sign(shifts):
        return WIDTH_OFF, any(abs(x) < THRESHOLD for x in shifts)
    if (abs(near.optimum) >= THRESHOLD and abs(far.optimum) >= THRESHOLD and abs(shift) < THRESHOLD
            and same_sign([near.optimum, far.optimum, *seeds])):
        return BASE_OFF, any(abs(o) < THRESHOLD for o in seeds)
    if abs(near.optimum) < THRESHOLD and abs(far.optimum) < THRESHOLD and abs(shift) < THRESHOLD and (
            min(shifts) <= 0 <= max(shifts)):
        return CONSISTENT, any(abs(o) >= THRESHOLD for o in seeds) or any(abs(x) >= THRESHOLD for x in shifts)
    return INCONCLUSIVE, False


def verdict_label(rule: str, noisy: bool, fired: bool) -> str:
    """The rule with its suffixes; the null role's verdict 2 or 3 (`fired`) marks every exponent or constant verdict."""
    marked = fired and rule in FLAGGED
    return rule + (f" ({NOISE})" if noisy else "") + (f" ({NULL_FIRED})" if marked else "")


def gain(val: dict, fit: h.Fit) -> dict | None:
    """g = V(0) - V(best) over the seeds' mean and per seed (may be negative); None with no finite best."""
    if fit.best is None:
        return None
    def at(j):
        return [val[(j, s)] for s in h.SEEDS]
    return {"mean": h.mean(at(0)) - h.mean(at(fit.best)), "per_seed": [a - b for a, b in zip(at(0), at(fit.best))]}


def above_null(g: dict | None, null: dict | None) -> bool | None:
    """Whether a gain exceeds the null role's at that width and is positive in every seed."""
    if g is None or null is None or not math.isfinite(g["mean"]) or not math.isfinite(null["mean"]):
        return None
    return g["mean"] > null["mean"] and all(x > 0 for x in g["per_seed"])


def direction(fit: h.Fit, val: dict) -> str | None:
    """Side toward which an undetermined optimum lies: the edge, or the diverged neighbour (None if both diverged)."""
    if fit.why == "edge":
        return "up" if fit.best == fit.points[-1] else "down"
    if fit.why == "diverged neighbour":
        sides = [name for name, j in (("down", fit.best - 1), ("up", fit.best + 1))
                 if any(math.isinf(val[(j, s)]) for s in h.SEEDS if (j, s) in val)]
        return sides[0] if len(sides) == 1 else None
    return None


def closes(x: dict | None, sp: dict | None) -> bool | None:
    """#53's claim rule, one-sided: the mean test loss is no more than the larger seed range above tuned SP's. A mean
    with a diverged seed (inf) never closes; None where tuned SP is missing or has no finite mean."""
    if x is None or sp is None or not math.isfinite(sp["mean"]):
        return None
    return math.isfinite(x["mean"]) and x["mean"] - sp["mean"] <= max(x["range"], sp["range"])


def fractions(e: dict | None, x: dict | None, sp: dict | None, present: bool | None) -> dict | None:
    """(E - X) / (E - tuned SP): of the means only when the gap is present, per seed where the denominator is > 0;
    None unless all three rows ran the same seeds with finite means (so every per-seed loss is finite)."""
    if None in (e, x, sp) or not e["seed_ids"] == x["seed_ids"] == sp["seed_ids"]:
        return None
    if not _finite(e, x, sp):
        return None
    def fraction(a, b, c):
        return (a - b) / (a - c) if a > c else None
    return {"mean": fraction(e["mean"], x["mean"], sp["mean"]) if present else None,
            "per_seed": [fraction(*t) for t in zip(e["test"], x["test"], sp["test"])]}


def reading(present: bool | None, closes_t: bool | None, closes_p: bool | None) -> str | None:
    """The registered reading of the gap at the target width."""
    if None in (present, closes_t, closes_p):
        return None
    if not present:
        return "gap not reproduced"
    if closes_t:
        return "per-role base constants, and they transfer" if closes_p else "per-role lr, width-dependent"
    return "not per-role lr: init or interactions" if not closes_p else "inconclusive"


# ---------------------------------------------------------------- analysis

# paired-difference pairs of gap rows, first minus second
PAIRS = (("E", "tuned SP"), ("C_T", "tuned SP"), ("C_P", "tuned SP"), ("C_T", "E"), ("C_P", "E"),
         ("tuned engine", "tuned SP"))


def shift_verdict(fits: list[h.Fit]) -> dict:
    """A role's shift between the two widths, per seed, and the registered verdict rule that applies."""
    rule, noisy = role_verdict(*fits)
    return {"shift": h._shift(fits), "seed_shifts": h.seed_shifts(fits), "rule": rule, "noisy": noisy}


def role_summary(runs: h.Runs, role: str, conds: list[tuple], p: h.Protocol) -> dict:
    fits = [role_fit(runs, role, cond, p) for cond in conds]
    vals = [role_losses(runs, role, cond) for cond in conds]
    return {"fits": [{**dataclasses.asdict(f), "direction": direction(f, v)} for f, v in zip(fits, vals)],
            **shift_verdict(fits), "gains": [gain(v, f) for v, f in zip(vals, fits)]}


def agrees(row: dict | None, reference: tuple) -> bool | None:
    """#53's agreement rule: the mean within the larger seed range of the reference mean; a mean with a diverged seed
    never agrees; None for a row that has not run."""
    if row is None:
        return None
    return math.isfinite(row["mean"]) and abs(row["mean"] - reference[0]) <= max(row["range"], reference[1])


def phase_a_summary(runs_a: h.Runs, p: h.Protocol, base_k: int, model: str) -> dict:
    """Base lr and its residual, the engine's global shift, and the check against #53's numbers (ViT)."""
    conds, fits = h.conditions(p, "W"), h.sweep_fits(runs_a, p, "W")
    engine = fits["engine"]
    lr = base_k * h.LOG2_STEP
    out = {"k": base_k, "log2_lr": lr, "optimum": engine[0].optimum, "residual": engine[0].optimum - lr,
           "global_shift": h._shift(engine), "seed_shifts": h.seed_shifts(engine)}
    if model in PR53:
        ref = PR53[model]
        rows = {"engine_transfer": h._test_at(runs_a, "engine", conds[-1], base_k, h.SEEDS),
                "tuned_sp": h._tuned_row(runs_a, "sp", conds[-1], fits["sp"][-1], h.SEEDS)}
        out["reproduction"] = {name: {"mean": row and row["mean"], "range": row and row["range"], "ref": ref[name],
                                      "agrees": agrees(row, ref[name])} for name, row in rows.items()}
        out["reproduction"]["proxy_optimum"] = {"grid": lr, "ref": ref["proxy_log2_lr"],
                                                "agrees": lr == ref["proxy_log2_lr"]}
    return out


def _finite(*rows: dict | None) -> bool:
    return all(r is not None and math.isfinite(r["mean"]) for r in rows)


def gap_report(runs: h.Runs, runs_a: h.Runs, p: h.Protocol) -> list[dict]:
    """Per width: test-loss rows E, C_T, C_P (non-proxy widths), tuned engine and tuned SP; closes(X), the gap,
    fractions closed, paired differences, and at the target the reading."""
    conds, fits = h.conditions(p, "W"), h.sweep_fits(runs_a, p, "W")
    reports = []
    for i, cond in enumerate(conds):
        rows = {"E": h._test_at(runs, ALL, cond, 0, h.SEEDS), "C_T": h._test_at(runs, COMBINED, cond, 0, h.SEEDS)}
        if i:
            rows["C_P"] = h._test_at(runs, CARRIED, cond, 0, h.SEEDS)
        rows |= {"tuned engine": h._tuned_row(runs_a, "engine", cond, fits["engine"][i], h.SEEDS),
                 "tuned SP": h._tuned_row(runs_a, "sp", cond, fits["sp"][i], h.SEEDS)}
        closed = {name: closes(rows[name], rows["tuned SP"]) for name in ("E", "C_T", "C_P") if name in rows}
        present = None if closed["E"] is None else not closed["E"]
        reports.append({
            "rows": rows, "closes": closed, "present": present,
            "fractions": {name: fractions(rows["E"], rows[name], rows["tuned SP"], present)
                          for name in ("C_T", "C_P") if name in rows},
            "paired": {f"{a} - {b}": h.paired_differences(rows[a], rows[b]) if _finite(rows.get(a), rows.get(b))
                       else None for a, b in PAIRS if a in rows},
            "reading": reading(present, closed["C_T"], closed["C_P"]) if i else None})
    return reports


# ---------------------------------------------------------------- post hoc (not registered)

POST_HOC = "Post hoc (not registered; added after the results were seen)"


def val_landscape(val: dict[tuple, float]) -> list[dict]:
    """V(j) of one role at one width, per grid j: the mean val loss where every seed ran, and seed 1's."""
    rows = []
    for j in sorted({j for j, _ in val}):
        ran = [val[(j, s)] for s in h.SEEDS if (j, s) in val]
        rows.append({"j": j, "seeds": len(ran), "mean": h.mean(ran) if len(ran) == len(h.SEEDS) else None,
                     "seed1": val.get((j, 1))})
    return rows


def combined_minus_carried(rows: dict) -> dict | None:
    """Paired test-loss differences C_T - C_P with their mean; None unless both rows have a finite mean."""
    if not _finite(rows["C_T"], rows["C_P"]):
        return None
    paired = h.paired_differences(rows["C_T"], rows["C_P"])
    return paired and {**paired, "mean": h.mean(paired["diffs"])}


def noise_floor(runs: h.Runs, runs_a: h.Runs, cond: tuple, base_k: int) -> dict:
    """|phase A's engine run at the base grid index - phase B's j = 0 run| per seed, for val and test loss, with the
    maxima; n/a (None) for a missing or non-finite run. Both runs are one configuration in different processes."""
    out = {}
    for field in ("val", "test"):
        a, b = h.losses(runs_a, "engine", cond, field), h.losses(runs, ALL, cond, field)
        diffs = [abs(a[(base_k, s)] - b[(0, s)]) if (base_k, s) in a and (0, s) in b else math.inf for s in h.SEEDS]
        per_seed = [d if math.isfinite(d) else None for d in diffs]
        out[field] = {"per_seed": per_seed, "max": None if None in per_seed else max(per_seed)}
    return out


def post_hoc(runs: h.Runs, runs_a: h.Runs, conds: list[tuple], roles: list[str], base_k: int, gap: list[dict]) -> dict:
    """The unregistered read-outs: V(j) per role and width, C_T - C_P where C_P exists, the noise floor."""
    return {"val_landscape": {role: {f"d{c[0]}": val_landscape(role_losses(runs, role, c)) for c in conds}
                              for role in roles},
            "combined_minus_carried": {f"d{c[0]}": combined_minus_carried(g["rows"])
                                       for c, g in zip(conds, gap) if "C_P" in g["rows"]},
            "noise_floor": {f"d{c[0]}": noise_floor(runs, runs_a, c, base_k) for c in conds}}


def analyze_model(runs: h.Runs, runs_a: h.Runs, p: h.Protocol, members: dict[str, list[str]], base_k: int,
                  model: str) -> dict:
    """Everything the report quotes for one model; a model with any phase B point missing gets no verdicts."""
    conds = h.conditions(p, "W")
    if len(conds) != 2:
        raise ValueError(f"the read-out compares two widths, the protocol has {conds}")
    missing = missing_points(runs, list(members), p)
    if missing:
        return {"complete": False, "missing": len(missing)}
    roles = {role: role_summary(runs, role, conds, p) for role in members}
    fired = NULL_ROLE in roles and roles[NULL_ROLE]["rule"] in FLAGGED
    null_gains = roles[NULL_ROLE]["gains"] if NULL_ROLE in roles else [None] * len(conds)
    for role, r in roles.items():
        r["verdict"] = verdict_label(r["rule"], r["noisy"], fired)
        for g, null in zip(r["gains"], null_gains):
            if g is not None:       # None: the null role itself, or a model without one
                g["above_null"] = None if role == NULL_ROLE else above_null(g, null)
    gap = gap_report(runs, runs_a, p)
    return {"complete": True, "phase_a": phase_a_summary(runs_a, p, base_k, model),
            "widths": [c[0] for c in conds], "members": members, "roles": roles,
            "combined": {f"{name} d{cond[0]}": chosen
                         for (name, cond), chosen in combined_octaves(runs, list(members), p).items()},
            "gap": gap, "post_hoc": post_hoc(runs, runs_a, conds, list(members), base_k, gap)}


def analyze(out, base=BASE) -> dict:
    """Write summary.json for every model with phase B runs in `out` and return it."""
    out, base = Path(out), Path(base)
    p = h.read_protocol(out)
    summary = {}
    for model in (m for m in h.MODELS if list((out / "runs").glob(f"{m}_*.json"))):
        check_same_data(base, model, json.loads((out / "provenance.json").read_text())[model])
        base_k = base_index(base, model, p)
        summary[model] = analyze_model(load_runs(out, model, base_k), h.load_runs(base, model), p,
                                       saved_members(out, model), base_k, model)
    safe = h._json_safe(summary)
    (out / "summary.json").write_text(json.dumps(safe, indent=1))
    return safe


# ---------------------------------------------------------------- report

def _optimum_cell(fit: dict) -> str:
    if fit["optimum"] is not None:
        return h._fmt(fit["optimum"])
    where = f", toward {fit['direction']}" if fit["direction"] else ""
    return f"({fit['why']}{where}; best {h._fmt(fit['best'], 0)})"


def _na(x) -> str:
    return "n/a" if x is None else str(x)


def _gain_cell(g: dict | None) -> str:
    if g is None:
        return "n/a"
    label = {None: "", True: " above null", False: " not above null"}[g.get("above_null")]
    return f"{h._fmt(g['mean'], 4)} ({', '.join(h._fmt(x, 4) for x in g['per_seed'])}){label}"


def _seeds_span(fit: dict) -> str:
    return h._span([o for o in fit["seed_optima"] if o is not None])


def _role_lines(s: dict) -> list[str]:
    lines = ["| role | params | o(128) | per seed | o(512) | per seed | shift | per-seed shifts | verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    gains = ["| role | g(128): mean (per seed) | g(512): mean (per seed) |", "|---|---|---|"]
    for role, r in s["roles"].items():
        near, far = r["fits"]
        shifts = ", ".join(h._fmt(v) for v in r["seed_shifts"]["values"])
        lines.append(f"| {role} | {len(s['members'][role])} | {_optimum_cell(near)} | {_seeds_span(near)}"
                     f" | {_optimum_cell(far)} | {_seeds_span(far)} | {h._fmt(r['shift'])} | {shifts}"
                     f" | {r['verdict']} |")
        gains.append(f"| {role} | {_gain_cell(r['gains'][0])} | {_gain_cell(r['gains'][1])} |")
    return [*lines, "", "Gain V(0) - V(best), val loss:", "", *gains]


def _phase_a_lines(a: dict) -> list[str]:
    lines = [f"Base log2 lr {a['log2_lr']} (grid point); phase A's fitted proxy optimum {h._fmt(a['optimum'])}, "
             + f"residual {h._fmt(a['residual'], 3)} octave",
             "Engine's global shift (phase A fit, d512 - d128, octaves): " + h._fmt(a["global_shift"]) + ", per seed "
             + ", ".join(h._fmt(v) for v in a["seed_shifts"]["values"])]
    for name, c in a.get("reproduction", {}).items():
        if name == "proxy_optimum":
            lines.append(f"#53 check, proxy optimum: grid {c['grid']} vs {c['ref']}: "
                         f"{'agrees' if c['agrees'] else 'differs'}")
        else:
            verdict = "n/a" if c["agrees"] is None else "agrees" if c["agrees"] else "differs"
            lines.append(f"#53 check, {name}: {h._fmt(c['mean'], 3)} ± {h._fmt(c['range'], 3)} vs "
                         f"{c['ref'][0]:.3f} ± {c['ref'][1]:.3f}: {verdict}")
    return lines


PHASE_B_LR = {"E": "base", "C_T": "base × role optima", "C_P": "base × d128 role optima"}


def _paired_text(c: dict) -> str:
    diffs = ", ".join(f"seed {s} {d:+.4f}" for s, d in zip(c["seeds"], c["diffs"]))
    return f"{diffs} ({c['positive']} of {len(c['diffs'])} > 0)"


def _gap_lines(width: int, gap: dict, target: bool) -> list[str]:
    lines = [f"\nGap accounting at d{width} (test loss; E = all at 1, C_T = each role at its d{width} optimum"
             + (", C_P = each role at its d128 optimum):" if target else "):"), "",
             "| point | log2 lr | seeds | mean | range |", "|---|---|---|---|---|"]
    for name, r in gap["rows"].items():
        cells = ["n/a"] * 4
        if r:
            lr = PHASE_B_LR.get(name) or h._fmt(r["log2_lr"], 1) + (f" ({r['why']})" if r.get("why") else "")
            cells = [lr, str(r["seeds"]), h._fmt(r["mean"], 4), h._fmt(r["range"], 4)]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("closes(X) (mean above tuned SP within the larger range): "
                 + ", ".join(f"{name} {_na(c)}" for name, c in gap["closes"].items()) + f"; gap present: {_na(gap['present'])}")
    for name, f in gap["fractions"].items():
        lines.append(f"Fraction of the E - tuned SP gap closed by {name}: "
                     + ("not available" if f is None else f"mean {h._fmt(f['mean'], 3)}, per seed "
                        + ", ".join(h._fmt(x, 3) for x in f["per_seed"])))
    for name, c in gap["paired"].items():
        if c:
            lines.append(f"Paired, {name}: {_paired_text(c)}")
    return [*lines, *([f"Reading: {gap['reading'] or 'not available'}"] if target else [])]


def _floor_cells(c: dict) -> str:
    return ", ".join(h._fmt(d, 4) for d in c["per_seed"]) + f"; max {h._fmt(c['max'], 4)}"


def _post_hoc_lines(s: dict) -> list[str]:
    ph = s["post_hoc"]
    lines = [f"\n#### {POST_HOC}", "", "V(j): val loss at role multiplier 2^j (mean over the seeds where all 3 ran, "
             "else n/a; seed 1 at every j):", "", "| role | width | j | seeds | mean val | seed 1 val |",
             "|---|---|---|---|---|---|"]
    for role, by_width in ph["val_landscape"].items():
        lines += [f"| {role} | {width} | {r['j']} | {r['seeds']} | {h._fmt(r['mean'], 4)} | {h._fmt(r['seed1'], 4)} |"
                  for width, rows in by_width.items() for r in rows]
    for width, c in ph["combined_minus_carried"].items():
        lines.append(f"\nPaired, C_T - C_P at {width} (test loss): "
                     + ("n/a" if c is None else f"{_paired_text(c)}, mean {c['mean']:+.4f}"))
    lines += ["", "Cross-process noise floor (phase A's engine run at the base grid index against phase B's j = 0 run, "
              "the same configuration in different processes; they differ only by the engine's trace-dependent "
              "init std, docs/todo.md item 10.7):"]
    for width, f in ph["noise_floor"].items():
        lines.append(f"{width}: |val diff| per seed {_floor_cells(f['val'])}; |test diff| per seed "
                     f"{_floor_cells(f['test'])}")
    return lines


def format_analysis(summary: dict) -> str:
    lines = []
    for model, s in summary.items():
        if not s["complete"]:
            lines.append(f"\n### {model}: not run (at least {s['missing']} phase B points missing); no verdicts")
            continue
        lines += [f"\n### {model}: per-role lr multiplier optimum (octaves)", "", *_phase_a_lines(s["phase_a"]), "",
                  *_role_lines(s), "", "Combined octaves: "
                  + "; ".join(f"{name}: " + ", ".join(f"{role} {h._fmt(o)}" for role, o in c.items())
                              for name, c in s["combined"].items())]
        for i, (width, gap) in enumerate(zip(s["widths"], s["gap"])):
            lines += _gap_lines(width, gap, bool(i))
        lines += _post_hoc_lines(s)
    return "\n".join(lines)


# ---------------------------------------------------------------- follow-up: extended search (post hoc to phase B)

FOLLOWUP_TITLE = "Follow-up (post hoc to phase B)"
BOUND = 13                                     # |j| of the extended search: 6 octaves past phase B's +-7
FROZEN_WRITE, VECTOR_UP, VECTOR_HIGH = "frozen write", "vector up", "vector high"   # which registered reading applies


class Target(NamedTuple):
    """One search of the pre-registration, "Follow-up: extended search for the undetermined roles"."""
    model: str
    role: str
    width: int
    floor: float                               # F: phase B's post-hoc max |val diff| there
    reading: str
    first: tuple = ()                          # j that run first, at every seed


TARGETS = (Target("vit", "write", 128, 0.0047, FROZEN_WRITE),
           Target("vit", "write", 512, 0.0084, FROZEN_WRITE),
           Target("llama", "vector", 512, 0.0047, VECTOR_UP),
           Target("llama", "vector", 128, 0.0070, VECTOR_HIGH, first=(3, 4, 5, 6, 7)))


def target_cond(t: Target, p: h.Protocol) -> tuple[int, int]:
    return t.width, p.proxy[1]


def target_val(runs_b: h.Runs, runs_f: h.Runs, t: Target, p: h.Protocol) -> dict[tuple, float]:
    """The target's (j, seed) val losses: phase B's, which include j = 0, and the follow-up's."""
    cond = target_cond(t, p)
    return role_losses(runs_b, t.role, cond) | h.losses(runs_f, t.role, cond)


def searched(val: dict) -> dict[int, float]:
    """V(j) over J: the j where every seed ran or any seed diverged; a mean with a diverged seed is infinite."""
    out = {}
    for j in sorted({j for j, _ in val}):
        ran = [val[(j, s)] for s in h.SEEDS if (j, s) in val]
        if len(ran) == len(h.SEEDS) or math.inf in ran:
            out[j] = h.mean(ran)
    return out


def search_points(val: dict, t: Target) -> list[tuple[int, int]]:
    """(j, seed) the target's search still needs: its first j, then the missing seeds at each neighbour of the best
    j that is outside J and within the bound."""
    first = [(j, s) for j in t.first for s in h.SEEDS if (j, s) not in val]
    if first:
        return first
    v = searched(val)
    best = h._best(v)
    if best is None:
        return []
    return [(j, s) for j in (best - 1, best + 1) if j not in v and abs(j) <= BOUND for s in h.SEEDS
            if (j, s) not in val]


def extended_fit(val: dict) -> h.Fit:
    """The optimum of a finished search in octaves: the parabola through V at b - 1, b, b + 1 (b is the best j).
    A neighbour outside J (past the bound) makes b an edge; `seed_optima` is None where a seed did not run a point."""
    v = searched(val)
    best = h._best(v)
    nones = [None] * len(h.SEEDS)
    if best is None:
        return h.Fit(list(v), None, None, "no finite loss", nones)
    trio = [j for j in (best - 1, best, best + 1) if j in v]
    if len(trio) < 3:
        return h.Fit(trio, best, None, "edge", nones)
    xs, ys = [float(j) for j in trio], [v[j] for j in trio]
    optimum = h.vertex(xs, ys)
    why = None if optimum is not None else "diverged neighbour" if math.inf in ys else "not convex"
    seeds = [h.seed_optimum(xs, [val[(j, s)] for j in trio]) if all((j, s) in val for j in trio) else None
             for s in h.SEEDS]
    return h.Fit(trio, best, optimum, why, seeds)


def is_flat(val: dict, fit: h.Fit, floor: float) -> bool:
    """A determined optimum is noise if both neighbours of the best j are within the floor of it."""
    v = searched(val)
    return fit.optimum is not None and all(v[fit.best + d] - v[fit.best] <= floor for d in (-1, 1))


def frozen_delta(val: dict, frozen: dict) -> dict:
    """V(frozen) - V(min J), mean and per seed; infinite wherever a diverged seed is involved."""
    v = searched(val)
    low = min(v)
    at_zero = h.mean(frozen[(0, s)] for s in h.SEEDS)
    if not (math.isfinite(v[low]) and math.isfinite(at_zero)):
        return {"min_j": low, "frozen": at_zero, "mean": math.inf, "per_seed": [math.inf] * len(h.SEEDS)}
    return {"min_j": low, "frozen": at_zero, "mean": at_zero - v[low],
            "per_seed": [frozen[(0, s)] - val[(low, s)] for s in h.SEEDS]}


def target_reading(t: Target, fit: h.Fit, val: dict, g: dict | None, delta: dict | None) -> str | None:
    """The target's pre-registered reading; None where none applies."""
    if t.reading == FROZEN_WRITE:
        if fit.why != "edge" or direction(fit, val) != "down" or not math.isfinite(delta["mean"]):
            return None
        if delta["mean"] > t.floor and all(d > 0 for d in delta["per_seed"]):
            return f"optimum below 2^{delta['min_j']}, above 0"
        if delta["mean"] < -t.floor and all(d < 0 for d in delta["per_seed"]):
            return "frozen best at this horizon"
        return "not distinguishable from frozen at this horizon"
    if t.reading == VECTOR_HIGH:
        improves = fit.best is not None and fit.best >= 3 and g["mean"] > t.floor and all(x > 0 for x in g["per_seed"])
        return "improves at high multipliers" if improves else "no improvement at high multipliers"
    if fit.why == "edge" and fit.best == BOUND:
        return f"no optimum up to 2^{BOUND}"
    if fit.why == "diverged neighbour" and direction(fit, val) == "up":
        return f"best at 2^{fit.best}, the next octave diverges"
    return None


def frozen_targets(model: str) -> list[Target]:
    return [t for t in TARGETS if t.model == model and t.reading == FROZEN_WRITE]


def followup_points(runs_b: h.Runs, runs_f: h.Runs, p: h.Protocol, model: str) -> list[RolePoint]:
    """Points the follow-up still needs: each target's search, then the frozen runs."""
    points = []
    for t in TARGETS:
        if t.model == model:
            points += [RolePoint(t.role, *target_cond(t, p), j, s)
                       for j, s in search_points(target_val(runs_b, runs_f, t, p), t)]
    for t in frozen_targets(model):
        cond = target_cond(t, p)
        done = runs_f.get((FROZEN, *cond), {})
        points += [RolePoint(FROZEN, *cond, 0, s, ((t.role, None),)) for s in h.SEEDS if (0, s) not in done]
    return points


def finished_phase_b(phase_b, model: str, base_k: int, p: h.Protocol) -> tuple[h.Runs, dict[str, list[str]]]:
    """Phase B's runs (at phase A's base lr) and role membership; refuses an unfinished phase B."""
    members = saved_members(phase_b, model)
    runs = load_runs(Path(phase_b), model, base_k)
    missing = missing_points(runs, list(members), p)
    if missing:
        raise ValueError(f"{phase_b}: phase B is unfinished ({len(missing)} points missing)")
    return runs, members


def execute_followup(pool, p: h.Protocol, model: str, base, phase_b, out, source=None) -> None:
    """Run the follow-up's searches and frozen runs on `pool` into `out`, at phase A's base lr; phase B is only read."""
    out = Path(out)
    if out.resolve() == Path(phase_b).resolve():
        raise ValueError(f"the follow-up's --out is phase B's directory {phase_b}")
    base_k = base_index(base, model, p)
    now = h.provenance(model, source)
    for name, directory in (("phase A", base), ("phase B", phase_b)):
        check_same_data(directory, model, now, name)
    check_protocol(phase_b, p)
    runs_b, _ = finished_phase_b(phase_b, model, base_k, p)
    check_members(phase_b, model, role_members(model, p))
    h._check_out(out, p, model, source)
    runs_f = load_runs(out, model, base_k)
    h._drive(pool, runs_f, lambda: followup_points(runs_b, runs_f, p, model), h._job(p, model, source, out),
             f"{model} follow-up", functools.partial(_execute, base_k))


def run_followup(model: str, base, phase_b, out, workers: int = 4, source=None) -> None:
    """The follow-up on a spawn pool of single-threaded workers, at the matched follow-up's protocol."""
    with h._spawn_pool(workers) as pool:
        execute_followup(pool, h.Protocol(**h.FOLLOWUP), model, base, phase_b, out, source)


def target_summary(t: Target, val: dict, fit: h.Fit, frozen: dict | None) -> dict:
    g = gain(val, fit)
    delta = None if frozen is None else frozen_delta(val, frozen)
    return {"role": t.role, "width": t.width, "floor": t.floor, "best": fit.best, "flat": is_flat(val, fit, t.floor),
            "searched": [{"j": j, "mean": v} for j, v in searched(val).items()], "gain": g, "frozen": delta,
            "fit": {**dataclasses.asdict(fit), "direction": direction(fit, val)},
            "reading": target_reading(t, fit, val, g, delta)}


def followup_model(runs_b: h.Runs, runs_f: h.Runs, p: h.Protocol, members: dict[str, list[str]], model: str) -> dict:
    """Everything the follow-up quotes for one model, from phase B's and the follow-up's runs: per target the search,
    optimum, gain and reading, per role the shift and verdict 1-5; a model with a point missing gets no verdicts."""
    missing = followup_points(runs_b, runs_f, p, model)
    if missing:
        return {"complete": False, "missing": len(missing)}
    conds = h.conditions(p, "W")
    null_fits = [role_fit(runs_b, NULL_ROLE, c, p) for c in conds] if NULL_ROLE in members else None
    fired = null_fits is not None and role_verdict(*null_fits)[0] in FLAGGED
    roles = {}
    for role in dict.fromkeys(t.role for t in TARGETS if t.model == model):
        targets = [next(t for t in TARGETS if t.model == model and t.role == role and t.width == c[0]) for c in conds]
        vals = [target_val(runs_b, runs_f, t, p) for t in targets]
        fits = [extended_fit(v) for v in vals]
        frozen = [h.losses(runs_f, FROZEN, target_cond(t, p)) if t.reading == FROZEN_WRITE else None
                  for t in targets]
        parts = [target_summary(t, v, f, z) for t, v, f, z in zip(targets, vals, fits, frozen)]
        roles[role] = {"fits": [x["fit"] for x in parts], **shift_verdict(fits), "gains": [x["gain"] for x in parts],
                       "targets": parts}
        roles[role]["verdict"] = verdict_label(roles[role]["rule"], roles[role]["noisy"], fired)
    return {"complete": True, "widths": [c[0] for c in conds], "null_fired": fired, "roles": roles,
            "members": {role: members[role] for role in roles}}


def analyze_followup(out, phase_b=DEFAULT_OUT, base=BASE) -> dict:
    """Write summary.json in the follow-up directory `out` for every model with runs there and return it."""
    out, phase_b, base = Path(out), Path(phase_b), Path(base)
    p = h.read_protocol(out)
    check_protocol(phase_b, p)
    summary = {}
    for model in (m for m in h.MODELS if list((out / "runs").glob(f"{m}_*.json"))):
        saved = json.loads((out / "provenance.json").read_text())[model]
        for name, directory in (("phase A", base), ("phase B", phase_b)):
            check_same_data(directory, model, saved, name)
        base_k = base_index(base, model, p)
        runs_b, members = finished_phase_b(phase_b, model, base_k, p)
        summary[model] = followup_model(runs_b, load_runs(out, model, base_k), p, members, model)
    safe = h._json_safe(summary)
    (out / "summary.json").write_text(json.dumps(safe, indent=1))
    return safe


def _followup_lines(model: str, s: dict) -> list[str]:
    floors = ", ".join(f"{t['role']} d{t['width']} {t['floor']}" for r in s["roles"].values() for t in r["targets"])
    lines = [f"\n### {model}: {FOLLOWUP_TITLE}", "",
             f"Extended search of the roles phase B left undetermined; null role fired in phase B: {s['null_fired']}. "
             f"Floor F (phase B's max |val diff|): {floors}", "", *_role_lines(s), "",
             "| role | width | best j | flat | reading |", "|---|---|---|---|---|"]
    targets = [t for r in s["roles"].values() for t in r["targets"]]
    lines += [f"| {t['role']} | {t['width']} | {t['best']} | {'flat' if t['flat'] else ''} | {t['reading'] or 'n/a'} |"
              for t in targets]
    lines += ["", "V(j), val loss over J (mean over seeds; n/a: a seed diverged):", "", "| role | width | j | V(j) |",
              "|---|---|---|---|"]
    lines += [f"| {t['role']} | {t['width']} | {v['j']} | {h._fmt(v['mean'], 4)} |" for t in targets
              for v in t["searched"]]
    frozen = [t for t in targets if t["frozen"]]
    if frozen:
        lines += ["", "Frozen (multiplier 0): V(frozen) and Δ = V(frozen) - V(min J), mean (per seed):", "",
                  "| role | width | V(frozen) | min J | Δ |", "|---|---|---|---|---|"]
        lines += [f"| {t['role']} | {t['width']} | {h._fmt(t['frozen']['frozen'], 4)} | {t['frozen']['min_j']}"
                  f" | {_gain_cell(t['frozen'])} |" for t in frozen]
    return lines


def format_followup(summary: dict) -> str:
    lines = []
    for model, s in summary.items():
        if s["complete"]:
            lines += _followup_lines(model, s)
        else:
            lines.append(f"\n### {model}: {FOLLOWUP_TITLE}: not run (at least {s['missing']} points missing); "
                         "no verdicts")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    commands = {name: sub.add_parser(name) for name in ("run", "analyze")}
    for command in commands.values():
        command.add_argument("--out", default=None, help=f"phase B results directory (default {DEFAULT_OUT}; with "
                             f"`run --followup` the follow-up's, default {DEFAULT_FOLLOWUP_OUT})")
        command.add_argument("--base", default=BASE, help="phase A results: the matched follow-up")
    run = commands["run"]
    run.add_argument("--model", choices=h.MODELS, required=True)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--data", default=None, help="TinyStories shard (llama) or CIFAR-10 batches folder (vit)")
    run.add_argument("--followup", action="store_true", help="the extended search for the undetermined roles")
    run.add_argument("--phase-b", default=DEFAULT_OUT, help="with --followup: phase B's results, read only")
    commands["analyze"].add_argument("--followup", default=None,
                                     help="print the read-out of this follow-up directory instead")
    args = ap.parse_args(argv)
    if args.command == "run":
        if args.model == "vit" and args.data is None:
            ap.error("--data (the CIFAR-10 python batches folder) is required for vit")
        if args.followup:
            run_followup(args.model, args.base, args.phase_b, args.out or DEFAULT_FOLLOWUP_OUT, args.workers, args.data)
        else:
            run_pergroup(args.model, args.base, args.out or DEFAULT_OUT, args.workers, args.data)
    elif args.followup:
        print(format_followup(analyze_followup(args.followup, args.out or DEFAULT_OUT, args.base)))
    else:
        print(format_analysis(analyze(args.out or DEFAULT_OUT, args.base)))


if __name__ == "__main__":
    main()
