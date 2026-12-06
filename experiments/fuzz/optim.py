"""The optimizer fuzzer: random optimizer-calculus chains run by the shipped `EngineOptimizer` on frozen noisy
quadratics; the measured optimal lr / eps / 1 - beta scaling along batch B and steps K (tokens D = B K) is checked
against the exponents `sde.schedule` derives through `parameterize`.

Setting (`quadratic`): one parameter W (n x n, or an n-vector), L(W) = 1/2 tr((W - W*)^T H (W - W*)), H diagonal with
h_i = h0 i^-p, iid per-entry per-sample noise (Gaussian, or a centred Exp(1)) of sigma = 1, a step's gradient the mean
of B samples. `Quadratic.scaling`: "force" (H ~ D^-1/2 at an O(1) offset: `TrainingScale.noise_dominated`'s family),
"offset" (offset ~ D^-1/2 at a fixed H: the same mean gradient, `TrainingScale.displacement` D^-1/2) or "fixed".

Measurement (`optimum`): a multiplier c on one rendered hyperparameter is swept on a log grid and the seed-mean loss
after K steps fitted by a parabola in log c around its argmin, with a seed bootstrap. A right exponent leaves c* fixed
along the path, so the slope of log c* is the residual (`Slope.residual`), tested against a band selected on
heavy-ball SGD's closed form (`closed_form`, `calibration`).

Run: python -m experiments.fuzz.optim {fuzz,cases,grades,sign-sde,power,calibrate,held-out} (JSON to --out).
"""
from __future__ import annotations

import argparse
import functools
import json
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from experiments.fuzz.calibration import (CALIBRATION, ONE_STEP_FACTORS, ONE_STEP_SEEDS, calibrated_band,
                                          held_out_rates, power_curve, select_inflation)
from experiments.fuzz.chains import build, describe, refusal, shrink_chain, sweep
from experiments.fuzz.closed_form import exact_residuals
from experiments.fuzz.graphs import OPTIMIZERS
from experiments.fuzz.optimum import FAMILY, FUZZ_STEPS, SCALE_UP, SEEDS, Band, compare, holm, slope
from experiments.fuzz.quadratic import Condition, Quadratic, engine_exponent, path_exponent
from experiments.fuzz.sign_sde import predicted_slope
from tensor_engine import Mono
from tensor_engine.calculus import Chain, Elementwise, Identity, MemoryClass, MemoryClocks, Orthogonal
from tensor_engine.errors import REFUSALS
from tensor_engine.sde import H
from tests.references import P16_LR


@dataclass(frozen=True)
class Case:
    """A pro-answer claim or an engine rule as a runnable measurement: the chain, the setting and the claim."""
    name: str
    chain: Chain
    quad: Quadratic
    kind: str
    steps: int
    claim: str                      # the pro answer's prediction, as text
    claimed: float | None           # its exponent along the path's variable
    factors: tuple[int, ...] = (1, 2, 4)
    seeds: int = SEEDS
    betas: tuple[float, float] | None = None    # base betas (None: the memory class's, `class_betas`)
    planted: dict[str, Mono] | None = None      # betas' planted exponents along the path (the engine has no rule)
    rivals: tuple[float, ...] = ()              # other classes' exponents the measurement must reject


def named_cases() -> tuple[Case, ...]:
    """The pro answers' optimizer claims (the external derivations P9 and P11), the fixed and
    hybrid memory classes, and the TrainingScale input-reading gap (`Quadratic.training`)."""
    sgd, adam, lion, muon = (OPTIMIZERS[n] for n in ("sgd", "adam", "lion", "muon"))
    steps = SCALE_UP * FUZZ_STEPS
    one_step = Quadratic(scaling="fixed", ratio=0.05)
    return (
        Case("p9 sign after a slow EMA", Chain(Elementwise(damped=False, memory_class="slow")), Quadratic(),
             "fixed_batch", steps, "p9 Thm 14: lr ~ K^-1 at fixed B (K^-1/2 not tight)", -1.0),
        *(Case(f"p11 one step, {name} (d={d})", chain, one_step, "fixed_steps", 1,
               f"p11 Thm 5.1: one-step eta* ~ B^((d+1)/2) below the noise scale, d={d}", (d + 1) / 2,
               ONE_STEP_FACTORS, ONE_STEP_SEEDS)
          for name, chain, d in (("sgd", sgd, 1), ("adam", adam, 0), ("lion", lion, 0), ("muon", muon, 0))),
        *(Case(f"fixed-beta {name}", chain, Quadratic(), kind, steps, "no pro claim; the engine's rule", None)
          for name, chain in (("adam", Chain(Elementwise(memory_class="fixed"))), ("lion", lion),
                              ("muon (momentum 0.5)", Chain(Orthogonal(momentum=0.5))),
                              ("exact-polar muon (momentum 0.5)",
                               Chain(Orthogonal(momentum=0.5, orthogonaliser="exact_polar"))),
                              ("adam hybrid", Chain(Elementwise(memory_class="hybrid"))))
          for kind in ("fixed_tokens", "fixed_batch")),
        Case("input reading: fixed A, A / (sigma / sqrt D) from 4.5 to 9.1", sgd,
             Quadratic(scaling="fixed", ratio=0.4), "fixed_batch", steps,
             "no pro claim; the engine's two readings of mean_noise_ratio", None),
    )


EMA_GAP = Fraction(1, 2)       # a in 1 - beta ~ (B/D)^a: between fixed memory (0) and slow (1)
SLOW_MEMORY = 8                # a slow beta2's 1 / (1 - beta2) is the base run's steps over this


def _clocked(a: Fraction, steps: int) -> tuple[MemoryClocks, tuple[float, float]]:
    """Both betas on the clock (B/D)^a from 1 - beta = steps^-a: the chain's declared clocks and base betas."""
    beta = 1 - steps ** -float(a)
    return MemoryClocks(H * a, H * a), (beta, beta)


def _engine_lr(chain: Chain, kind: str, steps: int) -> float:
    """The engine's lr exponent along ``kind`` (`sde.schedule` through `parameterize`), which it must derive."""
    exponent, reason = engine_exponent(chain, Quadratic(), kind, Condition(1, steps))
    if exponent is None:
        raise ValueError(f"{chain.name}: the engine derives no lr ({reason})")
    return float(exponent)


def grade_cases(a: Fraction = EMA_GAP, steps: int = SCALE_UP * FUZZ_STEPS, seeds: int = SEEDS,
                quad: Quadratic = Quadratic()) -> tuple[Case, ...]:
    """An EMA of gap 1 - beta ~ (B/D)^a (alpha = a, docs/research/optimizer_calculus.md): sign after it, Adam's
    numerator over a concentrated sqrt(v) and heavy ball, the chain declaring the clock; the engine derives each
    (`sde._squared_weight_ratio` reads alpha off the executed filter) and each is judged against its rivals, the
    engine's rules at the fixed and slow clocks (the sign rule at this clock for Adam). Lion with beta1 = 1/2 fixed and
    beta2 slow, planted: its argument's alpha = min(2 a1, a2) = 0 (p15 (7.20)), the engine's fixed-memory rule. Sign's
    claim is pro answer p16's lr ~ (h B / D)^1/2 (`tests/references.py`, `P16_NORMALISED_EMA_LR`)."""
    clocks, betas = _clocked(a, steps)
    sign, adam, sgd = (Elementwise(damped=False, memory_class="slow"), Elementwise(memory_class="slow"),
                       Identity(memory_class="slow"))

    def classes(transform):
        return tuple(Chain(replace(transform, memory_class=memory)) for memory in ("fixed", "slow"))

    # (name, transform, claim along fixed batch / fixed tokens (sign's p16), rival chains)
    readouts = (("sign", sign, classes(sign)), ("adam", adam, (Chain(sign, "sign_ema", memory_clocks=clocks),)),
                ("heavy-ball sgd", sgd, classes(sgd)))
    kinds = ("fixed_batch", "fixed_tokens")
    clocked = tuple(
        Case(f"ema gap (B/D)^{a}, {name}", Chain(transform, f"{name}_ema", memory_clocks=clocks), quad, kind,
             steps, "p16 section 10: lr ~ ((1 - beta) B / D)^1/2" if transform is sign else "the engine's rule",
             float(path_exponent(P16_LR(a), kind)) if transform is sign else None, seeds=seeds, betas=betas,
             rivals=tuple(_engine_lr(rival, kind, steps) for rival in rivals))
        for name, transform, rivals in readouts for kind in kinds)
    lion = tuple(
        Case("lion, beta1 fixed, beta2 slow", OPTIMIZERS["lion"], quad, kind, steps,
             "the engine's fixed-memory rule: alpha = min(2 a1, a2) = 0 (p15 (7.20))", None, seeds=seeds,
             betas=(0.5, 1 - SLOW_MEMORY / steps), planted={"one_minus_beta2": H},
             rivals=(_engine_lr(Chain(Elementwise(damped=False, memory_class="slow")), kind, steps),))
        for kind in kinds)
    return clocked + lion


def grade_null(a: Fraction = EMA_GAP, steps: int = SCALE_UP * FUZZ_STEPS,
               warm: bool = False) -> tuple[Band, list[dict]]:
    """The detector's band at the declared clock (`calibrated_band`'s null moved there): the largest |estimator limit -
    engine| of heavy ball's closed form over `CALIBRATION` (warmed or not) and both paths (the residuals against the
    engine's exponent, `Exact`), with the exact optima's."""
    clocks, betas = _clocked(a, steps)
    chain = Chain(Identity(memory_class="slow"), "heavy_ball_ema", memory_clocks=clocks)
    rows = []
    for quad in (replace(q, warm=warm) for q in CALIBRATION):
        for kind in ("fixed_tokens", "fixed_batch"):
            exact = exact_residuals(chain, quad, kind, Condition(1, steps), base_betas=betas)
            rows.append({"quad": repr(quad), "path": kind, "predicted": float(exact.predicted), "exact": exact.exact,
                         "estimate": exact.estimate})
    return Band(((steps, max(abs(r["estimate"]) for r in rows)),)), rows


def sign_sde_slopes(a: Fraction = EMA_GAP, steps: int = SCALE_UP * FUZZ_STEPS,
                    quad: Quadratic = Quadratic()) -> list[dict]:
    """`grade_cases`' sign readout: per path, the engine's exponent and the slopes the SDE (`sign_sde`) predicts at
    this operating point, with the readout's covariance at mean 0 and saturated."""
    sign = next(c for c in grade_cases(a, steps, quad=quad) if c.name.endswith(", sign") and c.kind == "fixed_batch")
    base = Condition(1, steps)
    return [{"path": kind, "engine": float(_engine_lr(sign.chain, kind, steps)),
             **{key: predicted_slope(sign.chain, quad, kind, base, sign.betas, saturated)
                for key, saturated in (("drift_saturated", False), ("drift_and_covariance_saturated", True))}}
            for kind in ("fixed_batch", "fixed_tokens")]


def case_null(case: Case, default: Band) -> Band | None:
    """Heavy ball's closed-form band in the case's memory class (``default``: the slow class's, also one step's,
    where memory is unread); hybrid memory has no heavy-ball analogue, so no band."""
    memory = (case.chain.vectors if case.quad.vector else case.chain.transform).memory_class
    if case.steps == 1 or memory is MemoryClass.SLOW:
        return default
    return None if memory is MemoryClass.HYBRID else _class_band(memory)


@functools.cache
def _class_band(memory: MemoryClass) -> Band:
    return calibrated_band(Chain(Identity(memory_class=memory), f"heavy_ball_{memory.value}"))


def run_case(case: Case, band: Band | None) -> dict:
    """A case's measurement judged against the engine's exponent (under both input readings) and the claim; without
    a band (an uncalibrated null) nothing is judged."""
    base = Condition(1, case.steps)
    found = slope(case.chain, case.quad, case.kind, base, seeds=case.seeds, factors=case.factors, mutant=case.planted,
                  base_betas=case.betas)
    relative, relative_reason = engine_exponent(case.chain, case.quad, case.kind, base, factors=case.factors,
                                                base_relative=True, base_betas=case.betas)

    def judge(exponent):
        if band is None or exponent is None or found.boundary or found.unresolved:
            return None
        return "mismatch" if found.against(float(exponent)).flagged(band(case.steps)) else "consistent"

    lo, hi = found.ci()
    shift = found.measured - found.residual
    return {"case": case.name, "path": case.kind, "steps": case.steps, "seeds": case.seeds,
            "band": None if band is None else band(case.steps),
            "engine": None if found.predicted is None else str(found.predicted), "engine_reason": found.reason,
            "engine_base_relative": None if relative is None else str(relative),
            "engine_base_relative_reason": relative_reason, "boundary": found.boundary,
            "degenerate": found.degenerate, "claim": case.claim, "measured": found.measured,
            "ci": (lo + shift, hi + shift), "engine_verdict": judge(found.predicted),
            "engine_base_relative_verdict": judge(relative), "claim_verdict": judge(case.claimed),
            "rival_verdicts": [judge(r) for r in case.rivals]}


def fuzz(seed: int, attempts: int, band: Band, *, steps: int = FUZZ_STEPS, seeds: int = SEEDS,
         kinds=("fixed_tokens", "fixed_batch"), family: float = FAMILY) -> dict:
    """A seeded sweep: each executable chain compared along ``kinds``, Holm at ``family`` over the judged
    comparisons, each mismatch shrunk (at the Bonferroni level). Refusals are counted by reason, run-time failures kept
    with their chain."""
    found = sweep(seed, attempts)
    refused, rows, crashed = Counter(found.rejections), [], []
    quad = Quadratic()
    for chain in found.chains:
        spec = describe(chain)
        transform = chain.vectors if quad.vector else chain.transform
        if not transform.executable:
            refused[f"not executable: {transform.name}"] += 1
            continue
        for kind in kinds:
            try:
                result = compare(chain, quad, kind, steps, band, seeds=seeds)
            except (ValueError, *REFUSALS) as error:
                refused[refusal(error)] += 1
                break
            except RuntimeError as error:       # the shipped step failed: a finding, kept with its chain
                crashed.append({"spec": spec, "path": kind, "error": refusal(error)})
                break
            rows.append({"spec": spec, "name": transform.name, "path": kind, "verdict": result.verdict,
                         "p": result.p_value if result.verdict in ("mismatch", "consistent") else None,
                         "trend": result.trend,
                         "predicted": None if result.large.predicted is None else str(result.large.predicted),
                         "residual": result.large.residual, "ci": result.large.ci(),
                         "small_residual": result.small.residual, "degenerate": result.large.degenerate,
                         "reason": result.large.reason, "boundary": result.large.boundary})
    judged = [r for r in rows if r["verdict"] in ("mismatch", "consistent")]
    for row, rejected in zip(judged, holm([r["p"] for r in judged], family)):
        row["family_verdict"] = "mismatch" if rejected else "consistent"
        if rejected:
            def fails(s, kind=row["path"]):
                return compare(build(s), quad, kind, steps, band, seeds=seeds,
                               level=family / len(judged)).verdict == "mismatch"

            row["minimal"] = shrink_chain(row["spec"], fails)
    return {"attempts": attempts, "rows": rows, "refused": dict(refused), "crashed": crashed,
            "chains": len(found.chains), "family": family, "judged": len(judged)}


def _band() -> Band:
    return calibrated_band(OPTIMIZERS["sgd"])


def _write(out: Path, name: str, data) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(data, indent=1, default=str))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fuzz", "cases", "grades", "sign-sde", "power", "calibrate", "held-out"):
        command = sub.add_parser(name)
        command.add_argument("--out", type=Path, default=Path("results/fuzz/optim"))
        if name == "fuzz":
            command.add_argument("--seed", type=int, required=True)
            command.add_argument("--attempts", type=int, required=True)
        if name in ("grades", "sign-sde"):
            command.add_argument("--gap", type=Fraction, default=EMA_GAP)
            command.add_argument("--steps", type=int, default=SCALE_UP * FUZZ_STEPS)
            command.add_argument("--ratio", type=float, default=Quadratic().ratio)
        if name == "grades":
            command.add_argument("--seeds", type=int, default=SEEDS)
            command.add_argument("--warm", action="store_true")
        if name in ("cases", "grades"):
            command.add_argument("--case", default="", help="only the cases whose name contains this")
        if name == "cases":
            command.add_argument("--seeds", type=int, help="every selected case's seeds (default: its own)")
        if name in ("calibrate", "held-out"):
            command.add_argument("--repeats", type=int, default=12 if name == "calibrate" else 3)
    args = parser.parse_args(argv)
    sgd, band = OPTIMIZERS["sgd"], _band()
    if args.command == "fuzz":
        _write(args.out, f"fuzz_{args.seed}", fuzz(args.seed, args.attempts, band))
    elif args.command == "cases":
        cases = [replace(c, seeds=args.seeds or c.seeds) for c in named_cases() if args.case in c.name]
        name = f"cases{'_' + str(args.seeds) if args.seeds else ''}"
        _write(args.out, name, [run_case(c, case_null(c, band)) for c in cases])
    elif args.command == "grades":
        quad = Quadratic(ratio=args.ratio, warm=args.warm)
        null, exact = grade_null(args.gap, args.steps, args.warm)
        rows = [run_case(c, null) for c in grade_cases(args.gap, args.steps, args.seeds, quad) if args.case in c.name]
        name = (f"grades_{args.gap.numerator}-{args.gap.denominator}_{args.steps}_{args.seeds}_{args.ratio}"
                f"{'_warm' if args.warm else ''}")
        _write(args.out, name, {"band": null.by_steps, "heavy_ball_exact": exact, "rows": rows})
    elif args.command == "sign-sde":
        name = f"sign_sde_{args.gap.numerator}-{args.gap.denominator}_{args.steps}_{args.ratio}"
        _write(args.out, name, sign_sde_slopes(args.gap, args.steps, Quadratic(ratio=args.ratio)))
    elif args.command == "power":
        _write(args.out, "power", power_curve(sgd, band))
    elif args.command == "calibrate":
        _write(args.out, "calibrate", {"band": band.by_steps, "inflation": select_inflation(sgd, band, args.repeats)})
    else:
        _write(args.out, "held_out", held_out_rates(sgd, band, args.repeats))


if __name__ == "__main__":
    main()
