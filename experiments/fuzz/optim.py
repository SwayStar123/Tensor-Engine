"""The optimizer fuzzer: random optimizer-calculus chains run by the shipped `EngineOptimizer` on frozen noisy
quadratics; the measured optimal lr / eps / 1 - beta scaling along batch B and steps K (tokens D = B K) is checked
against the exponents `sde.schedule` derives through `parameterize`.

Setting (`quadratic`): one parameter W (n x n, or an n-vector), L(W) = 1/2 tr((W - W*)^T H (W - W*)), H diagonal with
h_i = h0 i^-p, iid per-entry per-sample noise (Gaussian, or a centred Exp(1)) of sigma = 1, a step's gradient the mean
of B samples. `Quadratic.scaling`: "force" (H ~ D^-1/2 at an O(1) offset: `TrainingScale.weak_force`'s convention),
"offset" (offset ~ D^-1/2 at a fixed H: the same TrainingScale without its O(1)-displacement premise) or "fixed".

Measurement (`optimum`): a multiplier c on one rendered hyperparameter is swept on a log grid and the seed-mean loss
after K steps fitted by a parabola in log c around its argmin, with a seed bootstrap. A right exponent leaves c* fixed
along the path, so the slope of log c* is the residual (`Slope.residual`), tested against a band selected on
heavy-ball SGD's closed form (`closed_form`, `calibration`).

Run: python -m experiments.fuzz.optim {fuzz,cases,grades,power,calibrate,held-out} (JSON to --out).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from experiments.fuzz.calibration import (ONE_STEP_FACTORS, ONE_STEP_SEEDS, calibrated_band, held_out_rates,
                                          power_curve, select_inflation)
from experiments.fuzz.chains import build, describe, refusal, shrink_chain, sweep
from experiments.fuzz.graphs import OPTIMIZERS
from experiments.fuzz.optimum import FAMILY, FUZZ_STEPS, SCALE_UP, SEEDS, Band, compare, holm, slope
from experiments.fuzz.quadratic import Condition, Quadratic, engine_exponent, path_exponent
from tensor_engine import Mono
from tensor_engine.calculus import Chain, Elementwise, Identity, MemoryClocks, Orthogonal
from tensor_engine.sde import H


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
    clock: Mono | None = None                   # 1 - beta's planted exponent along the path (the engine has no rule)


def named_cases() -> tuple[Case, ...]:
    """The pro answers' optimizer claims (`git show origin/pro-answers:pro_answers/p9.txt`, p11.txt), the fixed and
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
                              ("adam hybrid", Chain(Elementwise(memory_class="hybrid"))))
          for kind in ("fixed_tokens", "fixed_batch")),
        Case("input reading: fixed A, A / (sigma / sqrt D) from 4.5 to 9.1", sgd,
             Quadratic(scaling="fixed", ratio=0.4), "fixed_batch", steps,
             "no pro claim; the engine's two readings of mean_noise_ratio", None),
    )


EMA_GAP = Fraction(1, 2)       # a in 1 - beta ~ (B/D)^a: between fixed memory (0) and slow (1)


def lemma4_lr(alpha: Fraction, u: Fraction, grade: int) -> Mono:
    """p15 Lemma 4 (4.6), unverified: lr = s_B^-1 h^r with r = (1 + alpha)/2 - u, h = B/D, alpha the accumulated
    covariance exponent, u the update's fluctuation grade in h and s_B = B^(-grade/2) its batch-noise scale."""
    return Mono.of(batch=Fraction(grade, 2)) + H * ((1 + alpha) / 2 - u)


def grade_cases(a: Fraction = EMA_GAP) -> tuple[Case, ...]:
    """An EMA of gap 1 - beta ~ (B/D)^a (alpha = a, docs/research/calculus_grades.md): sign after it (u = 0), Adam's
    numerator over sqrt(v) (linear, u = a/2) and heavy ball (linear with gain (1 - beta)^-1: u = -a/2, grade 1). Both
    betas follow the clock from 1 - beta = K0^-a; the chain declares it, so the engine refuses (no declared response)."""
    steps = SCALE_UP * FUZZ_STEPS
    gap = steps ** -float(a)
    clocks = MemoryClocks(H * a, H * a)
    readouts = (("sign", Elementwise(damped=False, memory_class="slow"), Fraction(0), 0),
                ("adam", Elementwise(memory_class="slow"), a / 2, 0),
                ("heavy-ball sgd", Identity(memory_class="slow"), -a / 2, 1))
    return tuple(
        Case(f"ema gap (B/D)^{a}, {name}", Chain(transform, f"{name}_ema", memory_clocks=clocks), Quadratic(), kind,
             steps, f"p15 (4.6) with alpha = {a}, u = {u}: lr ~ {lemma4_lr(a, u, grade)}",
             float(path_exponent(lemma4_lr(a, u, grade), kind)), betas=(1 - gap, 1 - gap), clock=H * a)
        for name, transform, u, grade in readouts for kind in ("fixed_batch", "fixed_tokens"))


def run_case(case: Case, band: Band) -> dict:
    """A case's measurement judged against the engine's exponent (under both input readings) and the claim."""
    base = Condition(1, case.steps)
    planted = None if case.clock is None else {"one_minus_betas": case.clock}
    found = slope(case.chain, case.quad, case.kind, base, seeds=case.seeds, factors=case.factors, mutant=planted,
                  base_betas=case.betas)
    relative, relative_reason = engine_exponent(case.chain, case.quad, case.kind, base, factors=case.factors,
                                                base_relative=True)

    def judge(exponent):
        if exponent is None or found.boundary or found.unresolved:
            return None
        return "mismatch" if found.against(float(exponent)).flagged(band(case.steps)) else "consistent"

    lo, hi = found.ci()
    shift = found.measured - found.residual
    return {"case": case.name, "path": case.kind, "steps": case.steps, "seeds": case.seeds, "band": band(case.steps),
            "engine": None if found.predicted is None else str(found.predicted), "engine_reason": found.reason,
            "engine_base_relative": None if relative is None else str(relative),
            "engine_base_relative_reason": relative_reason, "boundary": found.boundary,
            "degenerate": found.degenerate, "claim": case.claim, "measured": found.measured,
            "ci": (lo + shift, hi + shift), "engine_verdict": judge(found.predicted),
            "engine_base_relative_verdict": judge(relative), "claim_verdict": judge(case.claimed)}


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
            except (ValueError, NotImplementedError) as error:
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
    for name in ("fuzz", "cases", "grades", "power", "calibrate", "held-out"):
        command = sub.add_parser(name)
        command.add_argument("--out", type=Path, default=Path("results/fuzz/optim"))
        if name == "fuzz":
            command.add_argument("--seed", type=int, required=True)
            command.add_argument("--attempts", type=int, required=True)
        if name in ("calibrate", "held-out"):
            command.add_argument("--repeats", type=int, default=12 if name == "calibrate" else 3)
    args = parser.parse_args(argv)
    sgd, band = OPTIMIZERS["sgd"], _band()
    if args.command == "fuzz":
        _write(args.out, f"fuzz_{args.seed}", fuzz(args.seed, args.attempts, band))
    elif args.command == "cases":
        _write(args.out, "cases", [run_case(c, band) for c in named_cases()])
    elif args.command == "grades":
        _write(args.out, "grades", [run_case(c, band) for c in grade_cases()])
    elif args.command == "power":
        _write(args.out, "power", power_curve(sgd, band))
    elif args.command == "calibrate":
        _write(args.out, "calibrate", {"band": band.by_steps, "inflation": select_inflation(sgd, band, args.repeats)})
    else:
        _write(args.out, "held_out", held_out_rates(sgd, band, args.repeats))


if __name__ == "__main__":
    main()
