# Fixed-width structural variants under the unit-scaling gauge

Validation only; no engine change.

**Registration.**
- `PREREG.md` (`a05002f`) was committed before any measurement. The grid comes from its pilot rule (amendment
  `c8172e6a`). No variant needed the edge rule.
- Anything marked *post hoc* was not registered. This version includes the review's fix round, with no new runs.

## Registered result: H1 and H2 both FAIL

- **H1** (every structural variant ABSORBED or UNINFORMATIVE): **FAIL**. res4 (+0.42, z +5.2) and ffn4 (−0.31,
  z −4.5) fail the registered SE test.
- **H2** (the variant-specific derived constants do the work): **FAIL**. Of the three variants whose constants
  change, only tied is absorbed. out8, whose constants do not change, is absorbed (borderline, below).
- **H3** (batch / duration under the asserted γ_D = −½): batch ×4 **FAIL**, duration ×4 pass.

**Secondary (registered as reported alongside, not as the verdict).** On the series' earlier ½-octave criterion
every variant passes:
- the largest residual is 0.42 octave (res4), against up to 2.09 under the μP gauge;
- using the baseline's tuned c on a variant costs 0.0002–0.0065 nats of val CE (parabola through the seed-mean
  curve; res4 largest, b64 0.0047). That is below the seed-to-seed sd of val CE at the optimum, 0.009.

## Setup (PREREG §2–§4)

- **Engine:** PR #329's head, γ_D = −½ asserted.
- **Unit arm:** each variant is traced, derived under Adam and rendered in `UnitInit`, then trained on the engine's
  `GraphModel(unit=True, seq_len=32)`: unit stored entries, 1/√fan-in use multipliers, and quadrature op constants
  for SiLU / attention. One base c serves every group.
- **What is and is not checked:**
  - `GraphModel` runs the traced graph: the **μP-gauge** `GraphModel` holding the torch module's weights reproduces
    its logits to ≤ 3·10⁻¹⁵ (float64, all eight variants, `logs/coefficients.txt`).
  - That checks the graph, not the unit gauge. Whether the unit constants actually put each tensor at unit scale at
    init was **not measured** here.
- **Library gap:** the traced-module path (`Traced.init_`, `parameter_multipliers`) renders every unit-gauge
  coefficient as 1 at the base shape. It cannot execute the unit gauge's base gains or op constants, so it would be
  the μP arm. Everything here holds only via `GraphModel`, not for a user's own module.
- **Harness:** the Llama-128 / 4-block / TinyShakespeare harness of `absolute_lr_adam` and `model_kappa_replication`,
  with one shared 8-point half-octave scan, log₂ c ∈ [−6.5, −3], 3 seeds.
- **Cost:** 251 runs (11 pilot + 240), no divergence or crash, 4.0 CPU-h; **wall-clock 62 min** on 4 workers
  (pilot 111 s + sweep 3597 s).

## Table (`logs/analyze.txt`, verbatim)

- **Shift** = variant optimum − baseline optimum, in octaves of each arm's own base lr. The predicted shift is 0 in
  both arms.
- **Verdict:** pass iff |Δ| ≤ 2.776·k·SE, with k = 1.18 from the null; (✓) means |Δ| ≤ ½ octave.
- **μP column:** the prior ER arm (`results/mup_reference.json`); it is not like for like (below).

| variant | unit predicted | unit measured ± SE | z | verdict (±½) | μP predicted | μP measured ± SE | unit vs μP-carryover z | class |
|---|---|---|---|---|---|---|---|---|
| out8 | 0 | +0.15 ± 0.07 | +1.82 | pass (✓) | 0 | +2.09 ± 0.22 | −7.00 | ABSORBED (borderline) |
| res4 | 0 | +0.42 ± 0.07 | +5.17 | FAIL (✓) | 0 | +1.09 ± 0.12 | −4.00 | PARTIAL |
| ffn4 | 0 | −0.31 ± 0.06 | −4.46 | FAIL (✓) | 0 | −0.60 ± 0.17 | +1.36 | NOT ABSORBED |
| noqk | 0 | −0.19 ± 0.11 | −1.41 | pass (✓) | 0 | −0.04 ± 0.17 | −0.60 | UNINFORMATIVE |
| tied | 0 | +0.07 ± 0.13 | +0.49 | pass (✓) | 0 | −0.57 ± 0.11 | +3.26 | ABSORBED |
| batch ×4 (b64) | 0 | +0.32 ± 0.07 | +3.70 | FAIL (✓) | 0 | +0.85 ± 0.10 | −3.64 | PARTIAL |
| duration ×4 (s1600) | 0 | +0.14 ± 0.08 | +1.48 | pass (✓) | 0 | +0.60 ± 0.07 | −3.57 | ABSORBED |

**out8 is borderline.** Against the 6-seed baseline (vertex −4.90 ± 0.04) its shift is +0.21 ± 0.06, z +2.93 at
k = 1.18. That would FAIL; the registered 3-seed reference gives +1.82.

## Calibration and controls

- **Null.**
  - The 10 three-vs-three baseline splits give z = +1.38, −0.17, −0.14, +1.25, −0.27, −0.23, +0.90, −3.03,
    −0.37, −0.33, so k = rms = 1.18.
  - The pre-planned replicate (seeds 4–6 vs 1–3) gives −0.10 ± 0.07.
- **The test is conservative.**
  - At k = 1.18, P(|t₄| > 2.776·k) = 3.1%, not the nominal 5%. The review estimates an honest k of about 1.3–1.4.
  - Recomputing at k = 1.0, 1.3 and 1.4 flips no verdict.
- **Planted control** (every lr ×2^1.25, truth −1.25):
  - measured −1.27 ± 0.07 (z −0.22), and the 0 prediction fails it at z −15.7;
  - this shows only that a 1.25-octave shift is detected and recovered without bias;
  - with SE 0.06–0.13 the smallest detectable shift is 2.776·1.18·SE ≈ 0.2–0.4 octave, so a "pass" says nothing about
    shifts below that. A ≈0.375-octave plant would be needed to show it.

## Batch and duration: a gauge-dependent residual, not an exponent estimate

- Read as γ_D = −½ + Δ/2, the unit arm gives −0.34 (b64) and −0.43 (s1600). The μP arm gives −0.08 and −0.20.
- The SDE factors are identical in the two arms, so these residuals depend on the gauge. They are not estimates of an
  exponent.
- They say only that, at this operating point, the asserted γ_D = −½ leaves a residual base-lr shift of
  +0.32 ± 0.07 (b64, which FAILs) and +0.14 ± 0.08 (s1600) under the unit gauge.
- The ± is SE before the k = 1.18 inflation. b64 also carries the derived batch power a = ½.

## What the comparison with μP supports

- **Not like for like.** The μP arm (ER) comes from earlier branches:
  - a 4-point 3-seed block inside a 1-seed screen;
  - per-seed vertices clipped at grid edges;
  - another engine commit;
  - no null of its own.
- **What survives** (the review re-estimated the ER optima): out8 ≥ +1.4 and res4 ≈ +1 under every estimator it tried.
- **rms residual over the seven variants:** 0.26 octave (unit) vs 1.02 (μP).
- **Cost of the baseline's c:** ≤ 0.0065 nats under the unit gauge. Under μP, roughly 0.01–0.04 for out8, res4, ffn4,
  b64 and s1600, by linear interpolation of the mixed-seed ER curves. That is rough, and noqk and tied are lower.

## Why it transfers: what was and was not tested

- **out8 is the only test of "derived constants are not why".**
  - None of out8's unit-gauge constants differ from the baseline's, yet its shift drops from +2.09 to +0.15.
  - Whatever absorbs it is not a variant-specific derivation.
- **For res4, ffn4 and tied this is untested.** Their constants do change (attention constants, w2's multiplier, the
  tied uses), and no arm froze them at the baseline's values. The data cannot say how much of their (partial)
  absorption the changed constants do.
- **Post hoc, untested hypothesis.**
  - At the base width the gauges differ by per-group O(1) ratios: the unit arm's matrices step by
    c/√fan-in ≈ 2^−8.3 at its optimum (μP arm: 2^−8.43), but its embedding and norm gains step by c ≈ 2^−4.8.
  - So the μP shifts may mostly be a mis-set vector / embedding lr that a structural change exposes. A follow-up
    registered experiment is planned.

## Fast-ablation workflow under the unit gauge

**By the registered SE test it fails (H1, H2).** The residual shifts of res4 (+0.42), ffn4 (−0.31) and batch ×4
(+0.32) are real at 3 seeds, and out8 is borderline. In practice the transfer is much better than under the μP gauge:
- every residual is ≤ 0.42 octave, against up to 2.09;
- the baseline's c costs at most 0.0065 nats on these flat curves.

**What makes it work is not established.** For out8, the variant-specific derived constants cannot be the reason,
because there are none; for the others it is untested.

**It holds only on the engine's `GraphModel`.** The traced-module path a library user would call cannot execute the
unit constants.

## Files

- `PREREG.md`: frozen, plus the mechanical grid amendment.
- `unit_arm.py`: trace, unit-gauge rules, `GraphModel`, graph-equals-module check, coefficients. It imports
  `_torch_sdpa` and `family` from `absolute_lr_adam/engine_arm.py`.
- `run.py`, `sweep.py`: runs. `analyze.py`: estimator, null, plant, verdicts.
- `results/U.jsonl`, `results/pilot.jsonl`: raw data.
- `results/mup_reference.json`: prior ER optima, with provenance:
  - `ER_ANALYZE` = `absolute_lr_adam/analyze.py`;
  - `ER_DIRS` = `absolute_lr_adam/results` and `model_kappa_replication/results`, at `979dbb3`
    (`cl-model-kappa-replication`).
- `logs/`: `coefficients.txt`, `sweep_*.log`, `analyze.txt`.
- **Reproduce:**
  - `PYTHONPATH=<cl-weak-force-premise>:<cl-model-kappa-replication>/research/absolute_lr_adam:<cl-verify-p131>/pro_answers/verify/p131_checks`
    and `P131_DATA=<tinyshakespeare>`.
  - `python sweep.py U 4 dense:-6.5,…,-3:1,2,3 …`, then `python analyze.py`.
