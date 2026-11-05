"""The beta-clock check (docs/cloud_leads/73.md item 4): the loss-optimal memory 1 - beta of an EMA-then-sign step
along steps K and batch B on the frozen quadratics, against the engine's slow clock (1 - beta ~ B / D) and the momentum
rule of arXiv 2603.21191 (references/papers/scg_batch/main_arxiv.tex).

The step is Lion at beta1 = beta2 = 1 - alpha: SCG's step (Alg. 1, main:162-174) with the sign LMO, m <- (1 - alpha) m +
alpha g, x <- x - lr sign(m), minus the Frank-Wolfe decay, and with m0 = 0 where the paper has m0 = g(x0; xi0)
(main:265). The paper's alpha = min{1, (eps mu)^2 / (rho sigma)^2} (Thm, main:264-285), sigma^2 = sigma*^2 / (B S) (A4,
main:238-245), eps the dominant term of Cor. eq. best_eps (main:304-316) at S = 1: the minimiser of a worst-case bound,
not an optimum. `FORMS` evaluates it twice: the O-form (constants dropped, as there) and the full statement's constants
(main:1454-1472, 1598-1621) at the theorem's free c = `C`; a path whose exponent differs between the two has no paper
prediction (constant-sensitive). "force" (H ~ D^-1/2) encodes the engine's iso-horizon assumption, so agreement
there is a consistency check; "fixed" (fixed L, mu, growing T) is the paper's setting.

Null: heavy-ball SGD, whose optimal 1 - beta1 is exact in closed form (`closed_form`). The band is the estimator's bias
(|infinite-seed estimate - exact|) on `CALIBRATION`; the false-positive rate and CI coverage at every base of `BASES`,
and the power at planted offsets at `POWER_BASES`, are measured on `FAMILIES`. A base issues verdicts only where its own
null passes (`gate`); a row only where heavy ball has an interior optimum on its path and Lion's repeat spread is within
the sd inflation (`row_gate`); "consistent" only where the base's power is shown (`power_gate`). Lion has no closed
form: its rows use heavy ball's band and sd inflation, and its bias is not quantified. The null holds lr at the
estimator's infinite-seed base optimum (`exact_residuals`), its finite runs at the estimated one (lr noise is not
resampled in the bootstrap); the null runs of the two families at one condition share noise streams (same seeds), so
the Clopper-Pearson intervals over all runs overstate their independence.

Run: python -m experiments.fuzz.clocks {calibrate,measure,transfer} [--out results/fuzz/clocks] (measure reads
calibrate's output).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm, t as student

from experiments.fuzz.closed_form import exact_residuals
from experiments.fuzz.gate import clopper_pearson
from experiments.fuzz.optimum import LEVEL, SD_INFLATION, Slope, base_optimum, slope
from experiments.fuzz.quadratic import (Condition, Quadratic, engine_exponent, losses, path, path_exponent, render,
                                        rule_value)
from tensor_engine import SGD, Mono
from tensor_engine.calculus import Chain, Elementwise

CHAIN = Chain(Elementwise(damped=False, memory_class="slow"))
QUANTITY = "one_minus_betas"            # SCG's one alpha: both of Lion's betas
NULL_QUANTITY = "one_minus_beta1"       # heavy ball's one beta
FAMILIES = {"force": Quadratic(), "fixed": Quadratic(scaling="fixed")}
CALIBRATION = tuple(Quadratic(scaling=s, **v) for s in FAMILIES
                    for v in ({"ratio": 0.05}, {"ratio": 0.2}, {"spectrum": 2.0}))
KINDS = ("fixed_batch", "fixed_steps", "fixed_tokens")
POWER_KINDS = ("fixed_batch", "fixed_steps")
BASES = (Condition(1, 1024), Condition(64, 1024), Condition(1, 4096))   # the paper's small-batch and middle regimes
POWER_BASES = BASES[:2]                 # the power runs (K = 4096's would cost ~10 min more)
SEEDS = 128
REPEATS = 10
POWER_REPEATS = 5
OFFSETS = ("-1/3", "-1/4", "1/4", "1/3")    # 1/3: the two clocks' difference along K
FP_CEILING = 0.10                       # largest Clopper-Pearson upper bound on a base's null false-positive rate
POWER_FLOOR = 0.5                       # least Clopper-Pearson lower bound on the power at every planted offset
TRANSFER = 16                           # the far condition's factor on the path's variable
EVAL_SEEDS = 512
SELECT_SEED = 8                         # the far grid's best multiplier is chosen here, its loss read at EVAL_SEED
EVAL_SEED = 7                           # the transfer's evaluation seed (the base optimum is tuned on seed 0)
C = 1.0                                 # the full theorem's free c > 0 (main:1455)
LION = "heavy-ball-calibrated machinery; Lion bias unquantified"
PAPER_ARM = "the engine's lr with the paper's momentum clock (Frank-Wolfe decay dropped, m0 = 0): not SCG"


@dataclass(frozen=True)
class Constants:
    """A1-A4 (main:200-245) for the quadratic in the sign LMO's norm (l_inf; dual l_1). mu holds only on the ball
    ||x - x*||_inf <= ||x0 - x*||_inf (iterates assumed in it), while A3 is global."""
    L: float            # sum h: ||H d||_1 <= (sum h) ||d||_inf
    mu: float           # 2 / ||x0 - x*||_inf: ||Hx||_1 >= 2 f / ||x||_inf
    rho: float          # sqrt(N): ||x||_1 <= sqrt(N) ||x||_2 (N entries)
    sigma_star: float   # sqrt(N): unit noise per entry and sample


def constants(quad: Quadratic, tokens_ratio: float) -> Constants:
    h = quad.curvature(tokens_ratio).expand(quad.shape)
    root = math.sqrt(h.numel())
    return Constants(float(h.sum()), 2 / float(quad.offset(tokens_ratio).abs().max()), root, root)


@dataclass(frozen=True)
class Form:
    """eq. best_eps's numerical factors per term and alpha's (c = `C`; the log factor dropped in both)."""
    starved: float
    middle: float
    small: float
    alpha: float


FORMS = {"O": Form(1.0, 1.0, 1.0, 1.0),
         "full": Form(128 * math.exp(3 * C), (128 * math.exp(6 * C) * 32 ** 2) ** (1 / 3), 32 * math.exp(1.5 * C),
                      1 / (32 ** 2 * math.exp(3 * C)))}


def corollary(quad: Quadratic, condition: Condition, base: Condition, form: str = "O") -> dict[str, float]:
    """eq. best_eps's three error terms at S = 1, T = tokens."""
    c, f = constants(quad, condition.tokens / base.tokens), FORMS[form]
    b, t = condition.batch, condition.tokens
    return {"iteration-starved": f.starved * c.L * b / (c.mu ** 2 * t),
            "middle": f.middle * (c.L * c.rho ** 2 * c.sigma_star ** 2 / (c.mu ** 4 * t)) ** (1 / 3),
            "small-batch": f.small * c.rho * c.sigma_star / (c.mu * (t ** 2 * b) ** (1 / 6))}


def paper_alpha(quad: Quadratic, condition: Condition, base: Condition, form: str = "O") -> float:
    c = constants(quad, condition.tokens / base.tokens)
    eps = max(corollary(quad, condition, base, form).values())
    return min(1.0, FORMS[form].alpha * (eps * c.mu) ** 2 * condition.batch / (c.rho * c.sigma_star) ** 2)


def regime(quad: Quadratic, condition: Condition, base: Condition, form: str = "O") -> str:
    terms = corollary(quad, condition, base, form)
    return max(terms, key=terms.get)


def paper_clock(quad: Quadratic, regime_name: str) -> Mono:
    """alpha's monomial in (batch, tokens) in one regime (rho, sigma* fixed; L and mu = 2 / ||x0||_inf as scaled)."""
    lipschitz, mu, tokens, batch = quad.curvature_scaling, -quad.offset_scaling, Mono.of(tokens=1), Mono.of(batch=1)
    eps = {"iteration-starved": lipschitz + batch - tokens - mu * 2,
           "middle": (lipschitz - mu * 4 - tokens) / 3,
           "small-batch": -mu - tokens / 3 - batch / 6}[regime_name]
    return (eps + mu) * 2 + batch


def paper_prediction(quad: Quadratic, kind: str, base: Condition, factors=(1, 2, 4), form: str = "O") -> dict:
    """Under one `FORMS` entry: the paper's alpha monomial along the path (constant where alpha is capped at 1), with
    the regime at each condition; None where the regime or the cap changes along the path."""
    conditions = path(kind, base, factors)
    regimes = [regime(quad, c, base, form) for c in conditions]
    capped = [paper_alpha(quad, c, base, form) == 1.0 for c in conditions]
    mono = None if len(set(regimes)) > 1 or len(set(capped)) > 1 else (Mono() if capped[0] else
                                                                      paper_clock(quad, regimes[0]))
    return {"mono": mono, "regimes": regimes, "capped": capped,
            "eps": [max(corollary(quad, c, base, form).values()) for c in conditions],
            "alpha": [paper_alpha(quad, c, base, form) for c in conditions]}


def paper_rule(quad: Quadratic, kind: str, base: Condition, factors=(1, 2, 4)) -> tuple[Mono | None, str | None]:
    """The paper's alpha monomial where every `FORMS` entry gives one exponent along the path (monomials with equal
    path exponents render identically on it, whatever the regimes), else why it is undetermined."""
    monos = {f: paper_prediction(quad, kind, base, factors, f)["mono"] for f in FORMS}
    if None in monos.values():
        return None, f"regime or cap changes along the path ({[f for f, m in monos.items() if m is None]})"
    exponents = {f: path_exponent(m, kind) for f, m in monos.items()}
    if len(set(exponents.values())) > 1:
        return None, f"constant-sensitive: {', '.join(f'{f}: {e}' for f, e in exponents.items())}"
    return monos["O"], None


def rendered_clock(chain: Chain, quad: Quadratic, kind: str, base: Condition, quantity: str,
                   factors=(1, 2, 4)) -> Mono:
    """The 1 - beta rule the group is rendered from (where the engine's is undetermined, `render`'s fallback)."""
    conditions = path(kind, base, factors)
    return rule_value(render(chain, quad, base, base, quad.training(conditions, base)).rule, quantity)


def absolute(found: Slope, chain: Chain, quad: Quadratic, kind: str, base: Condition, quantity: str,
             mutant: dict[str, Mono] | None = None) -> Slope:
    """``found`` with ``predicted`` the rendered exponent (mutant included), so ``measured`` is the exponent of the
    optimal absolute value whether or not the engine's rule is determined."""
    rendered = rendered_clock(chain, quad, kind, base, quantity) + (mutant or {}).get(quantity, Mono())
    return dataclasses.replace(found, predicted=path_exponent(rendered, kind))


def paper_mutant(quad: Quadratic, kind: str, base: Condition, factors=(1, 2, 4)) -> dict[str, Mono]:
    """The planted exponent that renders the paper's clock in place of the engine's."""
    mono, why = paper_rule(quad, kind, base, factors)
    if mono is None:
        raise ValueError(f"no paper clock along {kind} from {base}: {why}")
    return {QUANTITY: mono - rendered_clock(CHAIN, quad, kind, base, QUANTITY, factors)}


def offset_mutant(kind: str, offset: str, quantity: str) -> dict[str, Mono]:
    return {quantity: Mono.of(**{"tokens" if kind == "fixed_batch" else "batch": offset})}


def _absolute_ci(found: Slope) -> tuple[float, float]:
    lo, hi = found.ci()
    return lo + float(found.predicted), hi + float(found.predicted)


def _verdict(found: Slope, exponent, why: str | None, band: float, gated: str | None, weak: str | None) -> dict:
    """A prediction's residual and verdict: its undetermined reason, the row's gate, or the band's call ("consistent"
    only where the base's power is shown, else ``weak``)."""
    if exponent is None:
        return {"exponent": None, "verdict": f"undetermined ({why})"}
    against = found.against(float(exponent))
    row = {"exponent": str(exponent), "residual": against.residual}
    if gated is not None:
        return {**row, "verdict": gated}
    verdict = ("unresolved" if found.boundary or found.unresolved else
               "mismatch" if against.flagged(band) else "consistent" if weak is None else f"not rejected ({weak})")
    return {**row, "p": against.p_value(band), "verdict": verdict}


def _pool(function: Callable, jobs: list) -> list:
    with ProcessPoolExecutor(initializer=torch.set_num_threads, initargs=(1,)) as pool:
        return list(pool.map(function, jobs))


def _key(base: Condition) -> str:
    return f"B={base.batch},K={base.steps}"


CONDITIONS = {_key(b): b for b in BASES}


def _exact(job) -> dict:
    """Heavy ball's exact and estimated exponents of the optimal absolute 1 - beta1 for one (name, quadratic)."""
    name, quad, kind, base = job
    row = {"family": name, "path": kind, "base": _key(base)}
    try:
        found = exact_residuals(SGD, quad, kind, base, quantity=NULL_QUANTITY)
    except ValueError as error:         # no interior optimum: recorded, and excluded from the band and the null
        return {**row, "error": str(error)}
    rendered = float(path_exponent(rendered_clock(SGD, quad, kind, base, NULL_QUANTITY), kind))
    return {**row, "engine": None if found.predicted is None else float(found.predicted),
            "exact": rendered + found.exact, "estimate": rendered + found.estimate}


def widest(rows: list[dict], keys) -> dict[str, float]:
    """Per base key: the largest |estimate - exact| over the rows with an interior optimum."""
    return {k: max(abs(r["estimate"] - r["exact"]) for r in rows if r["base"] == k and "error" not in r)
            for k in keys}


COVER = float(norm.ppf(1 - LEVEL / 2)) * SD_INFLATION     # `Slope.ci`'s half-width over the bootstrap sd


def _null(job) -> dict:
    """One heavy-ball repeat, judged against the exact exponent plus a planted offset."""
    family, kind, key, offset, repeat, truth, limit, tolerance = job
    base = CONDITIONS[key]
    mutant = None if offset == "0" else offset_mutant(kind, offset, NULL_QUANTITY)
    quad = FAMILIES[family]
    found = absolute(slope(SGD, quad, kind, base, NULL_QUANTITY, seeds=SEEDS, seed=1000 + repeat, mutant=mutant),
                     SGD, quad, kind, base, NULL_QUANTITY, mutant)
    judged = found.boundary is None and not found.unresolved
    claimed = truth + float(Fraction(offset))
    return {"family": family, "path": kind, "base": key, "offset": offset, "repeat": repeat,
            "measured": found.measured, "claimed": claimed, "judged": judged,
            "fired": judged and bool(found.against(claimed).flagged(tolerance)),
            "covered": judged and bool(abs(found.measured - limit) <= COVER * found.sd),
            "sd": found.sd}


def _null_jobs(cases: list[dict], tolerance: dict[str, float]) -> list[tuple]:
    """Offset 0 at every case with an interior optimum; the planted offsets on `POWER_KINDS` at `POWER_BASES`."""
    usable = [e for e in cases if "error" not in e]
    power = {_key(b) for b in POWER_BASES}
    jobs = [(e["family"], e["path"], e["base"], "0", r, e["exact"], e["estimate"], tolerance[e["base"]])
            for e in usable for r in range(REPEATS)]
    return jobs + [(e["family"], e["path"], e["base"], o, r, e["exact"], math.nan, tolerance[e["base"]])
                   for e in usable if e["path"] in POWER_KINDS and e["base"] in power
                   for o in OFFSETS for r in range(POWER_REPEATS)]


def _lion(job) -> dict:
    family, kind, key, repeat = job
    quad, base = FAMILIES[family], CONDITIONS[key]
    found = absolute(slope(CHAIN, quad, kind, base, QUANTITY, seeds=SEEDS, seed=1000 + repeat), CHAIN, quad, kind,
                     base, QUANTITY)
    return {"family": family, "path": kind, "base": key, "measured": found.measured, "sd": found.sd}


def _rate(runs: list[dict], key: str) -> dict:
    k, n = int(sum(r[key] for r in runs)), int(sum(r["judged"] for r in runs))
    return {"k": k, "n": n, "cp": clopper_pearson(k, n) if n else None}


def gate(false_positives: dict, coverage: dict) -> str | None:
    """Why a base's null does not license verdicts: its false-positive rate's Clopper-Pearson upper bound above
    `FP_CEILING`, or a coverage interval excluding 1 - `LEVEL`; None where it passes."""
    if not false_positives["n"]:
        return "no judged null runs"
    if false_positives["cp"][1] > FP_CEILING:
        return f"null false positives {false_positives['k']}/{false_positives['n']} (CP upper > {FP_CEILING})"
    lo, hi = coverage["cp"]
    if not lo <= 1 - LEVEL <= hi:
        return f"null coverage {coverage['k']}/{coverage['n']} (CP excludes {1 - LEVEL})"
    return None


def _spread(lion: list[dict]) -> dict:
    measured = [r["measured"] for r in lion]
    repeat, bootstrap = float(np.std(measured, ddof=1)), float(np.median([r["sd"] for r in lion]))
    return {"mean": float(np.mean(measured)), "repeat_sd": repeat, "bootstrap_sd": bootstrap,
            "ratio": repeat / bootstrap}


def _summary(key: str, band: float, cases: list[dict], runs: list[dict], lion: list[dict]) -> dict:
    mine = [r for r in runs if r["base"] == key]
    null = [r for r in mine if r["offset"] == "0"]
    false_positives, coverage = _rate(null, "fired"), _rate(null, "covered")
    return {"band": band, "gate": gate(false_positives, coverage),
            "null_cases": [f"{e['family']}/{e['path']}" for e in cases if e["base"] == key and "error" not in e],
            "false_positives": false_positives, "coverage": coverage,
            "power": [{"offset": o, **_rate([r for r in mine if r["offset"] == o], "fired")}
                      for o in OFFSETS if any(r["offset"] == o for r in mine)],
            "lion_spread": {f"{f}/{kind}": _spread([r for r in lion if (r["family"], r["path"], r["base"]) ==
                                                    (f, kind, key)]) for f in FAMILIES for kind in KINDS}}


def calibrate() -> dict:
    """Per base: the band, the null's false-positive rate and CI coverage (offset 0), the power at `OFFSETS`, Lion's
    repeat sd against its bootstrap sd, and the base's gate."""
    keys = list(CONDITIONS)
    band_rows = _pool(_exact, [(repr(q), q, kind, CONDITIONS[k]) for q in CALIBRATION for kind in KINDS for k in keys])
    band = widest(band_rows, keys)
    cases = _pool(_exact, [(f, q, kind, CONDITIONS[k]) for f, q in FAMILIES.items() for kind in KINDS for k in keys])
    runs = _pool(_null, _null_jobs(cases, band))
    lion = _pool(_lion, [(f, kind, k, r) for f in FAMILIES for kind in KINDS for k in keys for r in range(REPEATS)])
    return {"seeds": SEEDS, "level": LEVEL, "inflation": SD_INFLATION, "fp_ceiling": FP_CEILING,
            "bases": {k: _summary(k, band[k], cases, runs, lion) for k in keys},
            "band_rows": band_rows, "exact": cases, "runs": runs, "lion": lion}


def power_gate(entry: dict) -> str | None:
    """Why a base's "consistent" verdicts are not licensed: no planted offset run there, or one whose power's
    Clopper-Pearson lower bound is below `POWER_FLOOR`."""
    if not entry["power"]:
        return "power not measured at this base"
    weak = [p["offset"] for p in entry["power"] if not p["n"] or p["cp"][0] < POWER_FLOOR]
    return f"power below {POWER_FLOOR} at offsets {weak}" if weak else None


def row_gate(calibration: dict, family: str, kind: str, key: str) -> str | None:
    """Why a Lion row gets no verdict: its base's null failed, heavy ball has no interior optimum on its path, or
    Lion's repeat sd exceeds its bootstrap sd by more than the inflation the CI applies."""
    entry = calibration["bases"][key]
    if entry["gate"]:
        return f"not calibrated: {entry['gate']}"
    if f"{family}/{kind}" not in entry["null_cases"]:
        return "not calibrated: the null has no interior optimum on this path"
    ratio = entry["lion_spread"][f"{family}/{kind}"]["ratio"]
    if ratio > calibration["inflation"]:
        return f"withheld: Lion repeat sd / bootstrap sd {ratio:.2f} > {calibration['inflation']}"
    return None


def _measure_row(job) -> dict:
    family, kind, key, clock, band, gated, weak = job
    quad, base = FAMILIES[family], CONDITIONS[key]
    mutant = None if clock == "engine" else paper_mutant(quad, kind, base)
    found = absolute(slope(CHAIN, quad, kind, base, QUANTITY, seeds=SEEDS, mutant=mutant), CHAIN, quad, kind, base,
                     QUANTITY, mutant)
    engine, engine_why = engine_exponent(CHAIN, quad, kind, base, QUANTITY)
    paper, paper_why = paper_rule(quad, kind, base)
    forms = {}
    for f in FORMS:
        prediction = paper_prediction(quad, kind, base, form=f)
        mono = prediction.pop("mono")
        forms[f] = {**prediction, "exponent": None if mono is None else str(path_exponent(mono, kind))}
    return {"family": family, "path": kind, "base": key, "rendered": clock, "machinery": LION, "band": band,
            "gate": gated or "calibrated", "power": weak or "shown", "rendered_exponent": str(found.predicted),
            "measured": found.measured, "ci": _absolute_ci(found), "sd": found.sd, "boundary": found.boundary,
            "degenerate": found.degenerate, "optima": found.optima,
            "engine": _verdict(found, engine, engine_why, band, gated, weak),
            "paper": _verdict(found, None if paper is None else path_exponent(paper, kind), paper_why, band, gated,
                              weak),
            "paper_forms": forms}


def measure(calibration: dict) -> dict:
    """Lion's optimal 1 - beta exponent per family, path and base, rendered under each clock (the measured exponent
    is the optimal absolute 1 - beta's, so the two renderings must agree), judged against both where gated in."""
    bases = calibration["bases"]
    jobs = [(f, kind, k, clock, bases[k]["band"], row_gate(calibration, f, kind, k), power_gate(bases[k]))
            for f in FAMILIES for kind in KINDS for k in CONDITIONS
            for clock in ("engine", "paper") if clock == "engine" or paper_rule(FAMILIES[f], kind, CONDITIONS[k])[0]]
    return {"seeds": SEEDS, "machinery": LION, "rows": _pool(_measure_row, jobs)}


def _mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    half = float(student.ppf(1 - LEVEL / 2, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values)))
    return float(values.mean()), float(values.mean()) - half, float(values.mean()) + half


def _transfer_row(job) -> dict:
    """Tune lr and 1 - beta at the base (seed 0), render each clock at the far condition, compare the losses there on
    paired seeds (`EVAL_SEED`), next to the far condition's best multiplier on a grid (chosen on `SELECT_SEED`). The
    "paper" arm is `PAPER_ARM`."""
    family, kind, base = job
    quad = FAMILIES[family]
    far = path(kind, base, (TRANSFER,))[0]
    training = quad.training((base, far), base)
    at_base = render(CHAIN, quad, base, base, training)
    lr = base_optimum(at_base, quad, base, "lr", SEEDS, 0)
    tuned = base_optimum(at_base, quad, base, QUANTITY, SEEDS, 0)
    mutant = paper_mutant(quad, kind, base, (1, TRANSFER))
    engine, paper = (render(CHAIN, quad, far, base, training, m) for m in (None, mutant))

    def final(rendered, grid, seed=EVAL_SEED):
        return losses(rendered, quad, far, base, QUANTITY, grid, EVAL_SEEDS, seed, {"lr": 2.0 ** lr})

    grid = tuned + np.arange(-6.0, 6.01, 0.5)
    best = float(grid[int(np.argmin(final(engine, grid, SELECT_SEED).mean(1)))])
    at = {"engine": final(engine, [tuned])[0], "paper": final(paper, [tuned])[0], "best": final(engine, [best])[0]}
    gap = math.log2(mutant[QUANTITY].value({"batch": far.batch / base.batch, "tokens": far.tokens / base.tokens}))
    return {"family": family, "path": kind, "base": _key(base), "far": _key(far), "lr_log2": lr,
            "tuned_log2": tuned, "paper_over_engine_log2": gap, "best_over_engine_log2": best - tuned,
            "loss": {k: _mean_ci(v) for k, v in at.items()},
            "log_ratio_paper_over_engine": _mean_ci(np.log(at["paper"]) - np.log(at["engine"])),
            "log_ratio_engine_over_best": _mean_ci(np.log(at["engine"]) - np.log(at["best"])),
            "log_ratio_paper_over_best": _mean_ci(np.log(at["paper"]) - np.log(at["best"]))}


def _differs(family: str, kind: str, base: Condition) -> bool:
    """Whether the paper's clock is determined from base to far and moves 1 - beta differently from the engine's."""
    quad, factors = FAMILIES[family], (1, TRANSFER)
    mono = paper_rule(quad, kind, base, factors)[0]
    return mono is not None and (path_exponent(mono, kind) !=
                                 path_exponent(rendered_clock(CHAIN, quad, kind, base, QUANTITY, factors), kind))


def transfer() -> dict:
    return {"factor": TRANSFER, "eval_seeds": EVAL_SEEDS, "paper_arm": PAPER_ARM,
            "rows": _pool(_transfer_row, [(f, kind, b) for f in FAMILIES for kind in POWER_KINDS for b in POWER_BASES
                                          if _differs(f, kind, b)])}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("calibrate", "measure", "transfer"))
    parser.add_argument("--out", type=Path, default=Path("results/fuzz/clocks"))
    args = parser.parse_args(argv)
    if args.command == "measure":
        result = measure(json.loads((args.out / "calibrate.json").read_text()))
    else:
        result = {"calibrate": calibrate, "transfer": transfer}[args.command]()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.command}.json").write_text(json.dumps(result, indent=1, default=str))


if __name__ == "__main__":
    main()
