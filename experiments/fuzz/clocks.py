"""The beta-clock check (docs/cloud_leads/73.md item 4): the loss-optimal memory 1 - beta of an EMA-then-sign step
along steps K and batch B on the frozen quadratics, against the engine's slow clock (1 - beta ~ B / D) and the momentum
rule of arXiv 2603.21191 (references/papers/scg_batch/main_arxiv.tex).

The step is Lion at beta1 = beta2 = 1 - alpha: SCG (Alg. 1, main:162-174) with the sign LMO, m <- (1 - alpha) m +
alpha g, x <- x - lr sign(m), without the Frank-Wolfe decay. The paper's alpha = min{1, (eps mu)^2 / (rho sigma)^2}
(Thm, main:264-285), sigma^2 = sigma*^2 / (B S) (A4, main:238-245), eps the dominant term of Cor. eq. best_eps
(main:304-316) at S = 1: the minimiser of a worst-case bound, not an optimum. "force" (H ~ D^-1/2) encodes the
engine's iso-horizon assumption, so agreement there is a consistency check; "fixed" (fixed L, mu, growing T) is the
paper's setting.

Null: heavy-ball SGD, whose optimal 1 - beta1 is exact in closed form (`closed_form`). The band is the estimator's bias
(|infinite-seed estimate - exact|) on `CALIBRATION`; the false-positive rate, CI coverage and power at planted offsets
are measured at the operating quadratics.

Run: python -m experiments.fuzz.clocks {calibrate,measure,transfer} [--out results/fuzz/clocks]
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
from experiments.fuzz.optimum import LEVEL, SD_INFLATION, Slope, base_lr, slope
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
OPERATING = (Condition(1, 1024), Condition(64, 1024))   # calibrated bases: the paper's small-batch and middle regimes
BASES = (*OPERATING, Condition(1, 4096))                  # measured bases (the band is selected at each)
SEEDS = 128
REPEATS = 10
POWER_REPEATS = 5
OFFSETS = ("-1/3", "-1/4", "1/4", "1/3")    # 1/3: the two clocks' difference along K
TRANSFER = 16                           # the far condition's factor on the path's variable
EVAL_SEEDS = 512
EVAL_SEED = 7                           # the transfer's evaluation seed (the base optimum is tuned on seed 0)
CURVATURE = {"force": Mono.of(tokens="-1/2"), "fixed": Mono()}     # L's scaling (`Quadratic.curvature`)


@dataclass(frozen=True)
class Constants:
    """A1-A4 (main:200-245) for the quadratic in the sign LMO's norm (l_inf; dual l_1)."""
    L: float            # sum h: ||H d||_1 <= (sum h) ||d||_inf
    mu: float           # 2 / ||x0 - x*||_inf: ||Hx||_1 >= 2 f / ||x||_inf on the start's ball (iterates assumed in it)
    rho: float          # sqrt(n): ||x||_1 <= sqrt(n) ||x||_2
    sigma_star: float   # sqrt(n): unit noise per entry and sample


def constants(quad: Quadratic, tokens_ratio: float) -> Constants:
    h = quad.curvature(tokens_ratio).expand(quad.shape)
    root = math.sqrt(h.numel())
    return Constants(float(h.sum()), 2 / float(quad.offset(tokens_ratio).abs().max()), root, root)


def corollary(quad: Quadratic, condition: Condition, base: Condition) -> dict[str, float]:
    """eq. best_eps's three error terms at S = 1, T = tokens (numerical and log factors dropped, as there)."""
    c = constants(quad, condition.tokens / base.tokens)
    b, t = condition.batch, condition.tokens
    return {"iteration-starved": c.L * b / (c.mu ** 2 * t),
            "middle": (c.L * c.rho ** 2 * c.sigma_star ** 2 / (c.mu ** 4 * t)) ** (1 / 3),
            "small-batch": c.rho * c.sigma_star / (c.mu * (t ** 2 * b) ** (1 / 6))}


def paper_alpha(quad: Quadratic, condition: Condition, base: Condition) -> float:
    c = constants(quad, condition.tokens / base.tokens)
    eps = max(corollary(quad, condition, base).values())
    return min(1.0, (eps * c.mu) ** 2 * condition.batch / (c.rho * c.sigma_star) ** 2)


def regime(quad: Quadratic, condition: Condition, base: Condition) -> str:
    terms = corollary(quad, condition, base)
    return max(terms, key=terms.get)


def paper_clock(quad: Quadratic, regime_name: str) -> Mono:
    """alpha's monomial in (batch, tokens) in one regime (mu, rho, sigma* fixed; L as `CURVATURE`)."""
    lipschitz = CURVATURE[quad.scaling]
    eps = {"iteration-starved": lipschitz + Mono.of(batch=1, tokens=-1),
           "middle": (lipschitz - Mono.of(tokens=1)) / 3,
           "small-batch": Mono.of(tokens="-1/3", batch="-1/6")}[regime_name]
    return eps * 2 + Mono.of(batch=1)


def paper_prediction(quad: Quadratic, kind: str, base: Condition, factors=(1, 2, 4)) -> dict:
    """The paper's alpha monomial along the path (constant where alpha is capped at 1), with the regime at each
    condition; None where the regime changes along the path."""
    conditions = path(kind, base, factors)
    regimes = [regime(quad, c, base) for c in conditions]
    capped = [paper_alpha(quad, c, base) == 1.0 for c in conditions]
    mono = None if len(set(regimes)) > 1 or len(set(capped)) > 1 else (Mono() if capped[0] else
                                                                      paper_clock(quad, regimes[0]))
    return {"mono": mono, "regimes": regimes, "capped": capped,
            "eps": [max(corollary(quad, c, base).values()) for c in conditions],
            "alpha": [paper_alpha(quad, c, base) for c in conditions],
            "initial_loss": float((quad.curvature(1.0) * quad.offset(1.0) ** 2).sum()) / 2}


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
    paper = paper_prediction(quad, kind, base, factors)
    if paper["mono"] is None:
        raise ValueError(f"the paper's regime changes along {kind} from {base}: {paper['regimes']}")
    return {QUANTITY: paper["mono"] - rendered_clock(CHAIN, quad, kind, base, QUANTITY, factors)}


def offset_mutant(kind: str, offset: str, quantity: str) -> dict[str, Mono]:
    return {quantity: Mono.of(**{"tokens" if kind == "fixed_batch" else "batch": offset})}


def _absolute_ci(found: Slope) -> tuple[float, float]:
    lo, hi = found.ci()
    return lo + float(found.predicted), hi + float(found.predicted)


def _verdict(found: Slope, exponent, band: float) -> dict | None:
    if exponent is None:
        return None
    against = found.against(float(exponent))
    verdict = ("unresolved" if found.boundary or found.unresolved else
               "mismatch" if against.flagged(band) else "consistent")
    return {"exponent": str(exponent), "residual": against.residual, "p": against.p_value(band), "verdict": verdict}


def _pool(function: Callable, jobs: list) -> list:
    with ProcessPoolExecutor(initializer=torch.set_num_threads, initargs=(1,)) as pool:
        return list(pool.map(function, jobs))


def _key(base: Condition) -> str:
    return f"B={base.batch},K={base.steps}"


def _exact(job) -> dict:
    """Heavy ball's exact and estimated exponents of the optimal absolute 1 - beta1."""
    quad, kind, base = job
    try:
        found = exact_residuals(SGD, quad, kind, base, quantity=NULL_QUANTITY)
    except ValueError as error:         # no interior optimum: recorded, and excluded from the band and the null
        return {"quad": repr(quad), "path": kind, "base": _key(base), "error": str(error)}
    rendered = float(path_exponent(rendered_clock(SGD, quad, kind, base, NULL_QUANTITY), kind))
    return {"quad": repr(quad), "path": kind, "base": _key(base),
            "engine": None if found.predicted is None else float(found.predicted),
            "exact": rendered + found.exact, "estimate": rendered + found.estimate}


def band(bases=BASES) -> tuple[dict[str, float], list[dict]]:
    """Per base: the largest |estimate - exact| of heavy ball's optimal 1 - beta1 over `CALIBRATION`."""
    rows = _pool(_exact, [(q, kind, b) for q in CALIBRATION for kind in KINDS for b in bases])
    return {_key(b): max(abs(r["estimate"] - r["exact"]) for r in rows if r["base"] == _key(b) and "error" not in r)
            for b in bases}, rows


COVER = float(norm.ppf(1 - LEVEL / 2)) * SD_INFLATION     # `Slope.ci`'s half-width over the bootstrap sd


def _null(job) -> dict:
    """One heavy-ball repeat, judged against the exact exponent plus a planted offset."""
    family, kind, base, offset, repeat, truth, limit, tolerance = job
    mutant = None if offset == "0" else offset_mutant(kind, offset, NULL_QUANTITY)
    quad = FAMILIES[family]
    found = absolute(slope(SGD, quad, kind, base, NULL_QUANTITY, seeds=SEEDS, seed=1000 + repeat, mutant=mutant),
                     SGD, quad, kind, base, NULL_QUANTITY, mutant)
    judged = found.boundary is None and not found.unresolved
    claimed = truth + float(Fraction(offset))
    return {"family": family, "path": kind, "base": _key(base), "offset": offset, "repeat": repeat,
            "measured": found.measured, "claimed": claimed, "judged": judged,
            "fired": judged and found.against(claimed).flagged(tolerance),
            "covered": judged and bool(abs(found.measured - limit) <= COVER * found.sd),
            "sd": found.sd}


def _lion(job) -> dict:
    family, kind, base, repeat = job
    quad = FAMILIES[family]
    found = absolute(slope(CHAIN, quad, kind, base, QUANTITY, seeds=SEEDS, seed=1000 + repeat), CHAIN, quad, kind,
                     base, QUANTITY)
    return {"family": family, "path": kind, "base": _key(base), "measured": found.measured, "sd": found.sd}


def _rate(runs: list[dict], key: str) -> dict:
    k, n = sum(r[key] for r in runs), sum(r["judged"] for r in runs)
    return {"k": k, "n": n, "cp": clopper_pearson(k, n)}


def calibrate() -> dict:
    """The band; at each operating base the null false-positive rate and CI coverage (offset 0), the power at
    `OFFSETS`, and Lion's repeat sd against its bootstrap sd (Lion has no closed form: its bias is not calibrated)."""
    tolerance, rows = band(OPERATING)
    exact = _pool(_exact, [(q, kind, b) for q in FAMILIES.values() for kind in KINDS for b in OPERATING])
    for row, (f, kind, b) in zip(exact, [(f, kind, b) for f in FAMILIES for kind in KINDS for b in OPERATING]):
        row.update(family=f, condition=b)
    usable = [e for e in exact if "error" not in e]
    jobs = [(e["family"], e["path"], e["condition"], "0", r, e["exact"], e["estimate"],
             tolerance[e["base"]]) for e in usable for r in range(REPEATS)]
    jobs += [(e["family"], e["path"], e["condition"], o, r, e["exact"], math.nan, tolerance[e["base"]])
             for e in usable if e["path"] in POWER_KINDS for o in OFFSETS for r in range(POWER_REPEATS)]
    runs = _pool(_null, jobs)
    lion = _pool(_lion, [(f, kind, b, r) for f in FAMILIES for kind in KINDS for b in OPERATING
                         for r in range(REPEATS)])
    per_base = {}
    for b in map(_key, OPERATING):
        mine = [r for r in runs if r["base"] == b]
        null = [r for r in mine if r["offset"] == "0"]
        spread = []
        for f in FAMILIES:
            for kind in KINDS:
                values = [r for r in lion if (r["family"], r["path"], r["base"]) == (f, kind, b)]
                measured = [r["measured"] for r in values]
                spread.append({"family": f, "path": kind, "mean": float(np.mean(measured)),
                               "repeat_sd": float(np.std(measured, ddof=1)),
                               "bootstrap_sd": float(np.median([r["sd"] for r in values]))})
        per_base[b] = {"band": tolerance[b], "false_positives": _rate(null, "fired"),
                       "coverage": _rate(null, "covered"),
                       "power": [{"offset": o, **_rate([r for r in mine if r["offset"] == o], "fired")}
                                 for o in OFFSETS],
                       "lion_spread": spread}
    for e in exact:
        del e["condition"]
    return {"seeds": SEEDS, "level": LEVEL, "inflation": SD_INFLATION, "bases": per_base, "band_rows": rows,
            "exact": exact, "runs": runs}


def _measure_row(job) -> dict:
    family, kind, base, clock, tolerance = job
    quad = FAMILIES[family]
    paper = paper_prediction(quad, kind, base)
    mutant = None if clock == "engine" else paper_mutant(quad, kind, base)
    found = absolute(slope(CHAIN, quad, kind, base, QUANTITY, seeds=SEEDS, mutant=mutant), CHAIN, quad, kind, base,
                     QUANTITY, mutant)
    engine, reason = engine_exponent(CHAIN, quad, kind, base, QUANTITY)
    claimed = None if paper["mono"] is None else path_exponent(paper["mono"], kind)
    return {"family": family, "path": kind, "base": _key(base), "rendered": clock, "band": tolerance,
            "rendered_exponent": None if found.predicted is None else str(found.predicted),
            "measured": found.measured, "ci": _absolute_ci(found), "sd": found.sd, "boundary": found.boundary,
            "degenerate": found.degenerate, "optima": found.optima,
            "engine": _verdict(found, engine, tolerance), "engine_reason": reason,
            "paper": _verdict(found, claimed, tolerance),
            "paper_regimes": paper["regimes"], "paper_eps": paper["eps"], "paper_alpha": paper["alpha"],
            "paper_capped": paper["capped"], "initial_loss": paper["initial_loss"]}


def measure() -> dict:
    """Lion's optimal 1 - beta exponent per family, path and base, rendered under each clock (the measured exponent
    is the optimal absolute 1 - beta's, so the two renderings must agree), judged against both."""
    tolerance, _ = band()
    jobs = [(f, kind, b, clock, tolerance[_key(b)]) for f in FAMILIES for kind in KINDS for b in BASES
            for clock in ("engine", "paper") if clock == "engine" or paper_prediction(FAMILIES[f], kind, b)["mono"]]
    return {"band": tolerance, "seeds": SEEDS, "rows": _pool(_measure_row, jobs)}


def _mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    half = float(student.ppf(1 - LEVEL / 2, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values)))
    return float(values.mean()), float(values.mean()) - half, float(values.mean()) + half


def _transfer_row(job) -> dict:
    """Tune lr and 1 - beta at the base (seed 0), render each clock at the far condition, compare the losses there on
    paired seeds (`EVAL_SEED`), next to the far condition's best multiplier on a grid."""
    family, kind, base = job
    quad = FAMILIES[family]
    far = path(kind, base, (TRANSFER,))[0]
    training = quad.training((base, far), base)
    lr = base_lr(render(CHAIN, quad, base, base, training), quad, base, SEEDS, 0)
    tuned = slope(CHAIN, quad, kind, base, QUANTITY, seeds=SEEDS).optima[0]
    mutant = paper_mutant(quad, kind, base, (1, TRANSFER))
    engine, paper = (render(CHAIN, quad, far, base, training, m) for m in (None, mutant))

    def final(rendered, grid):
        return losses(rendered, quad, far, base, QUANTITY, grid, EVAL_SEEDS, EVAL_SEED, {"lr": 2.0 ** lr})

    at = {"engine": final(engine, [tuned])[0], "paper": final(paper, [tuned])[0]}
    grid = tuned + np.arange(-6.0, 6.01, 0.5)
    scan = final(engine, grid).mean(1)
    gap = math.log2(mutant[QUANTITY].value({"batch": far.batch / base.batch, "tokens": far.tokens / base.tokens}))
    return {"family": family, "path": kind, "base": _key(base), "far": _key(far), "lr_log2": lr,
            "tuned_log2": tuned, "paper_over_engine_log2": gap,
            "best_log2_on_grid": float(grid[int(np.argmin(scan))]) - tuned, "best_loss_on_grid": float(scan.min()),
            "loss": {k: _mean_ci(v) for k, v in at.items()},
            "log_ratio_paper_over_engine": _mean_ci(np.log(at["paper"]) - np.log(at["engine"]))}


def transfer() -> dict:
    return {"factor": TRANSFER, "eval_seeds": EVAL_SEEDS,
            "rows": _pool(_transfer_row, [(f, kind, b) for f in FAMILIES for kind in POWER_KINDS for b in OPERATING
                                          if paper_prediction(FAMILIES[f], kind, b, (1, TRANSFER))["mono"]])}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("calibrate", "measure", "transfer"))
    parser.add_argument("--out", type=Path, default=Path("results/fuzz/clocks"))
    args = parser.parse_args(argv)
    result = {"calibrate": calibrate, "measure": measure, "transfer": transfer}[args.command]()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.command}.json").write_text(json.dumps(result, indent=1, default=str))


if __name__ == "__main__":
    main()
