# Fixed-width structural variants under the unit-scaling gauge

Validation only; no engine change.

**Registration.**
- Design, predictions, estimator and verdict rules are in `PREREG.md` (`a05002f`), committed before any measurement.
- The grid comes from the registered pilot rule (amendment `c8172e6a`).
- No variant needed the edge rule. Anything marked *post hoc* was not registered.

**Setup** (PREREG §2–§4):
- **Engine.** PR #329's head, with γ_D = −½ asserted.
- **Unit arm.** Each variant is traced, derived under Adam and rendered in `UnitInit`, then executed by the engine's
  `GraphModel(unit=True)`: unit entries, 1/√fan-in multipliers, and quadrature op constants for SiLU / attention.
  - Its graph equals the torch module to ≤ 3·10⁻¹⁵.
  - It uses one base c for every group.
- **Harness.** The same Llama-128 / 4-block / TinyShakespeare harness as `absolute_lr_adam` and
  `model_kappa_replication`.
- **Scan.** One shared 8-point half-octave scan, log₂ c ∈ [−6.5, −3], 3 seeds.

**Cost.**
- 251 runs (11 pilot + 240), with no divergence and no crash.
- 4.0 CPU-h on 4 single-threaded workers.
- **Wall-clock 62 min** (pilot 111 s + sweep 3597 s).

## Table (`logs/analyze.txt`, verbatim)

**Shift** = variant optimum − baseline optimum, in octaves of each arm's own base lr. The predicted shift is 0 in both
arms. The μP column is the prior ER arm (`results/mup_reference.json`).
- **Verdict:** pass iff |Δ − 0| ≤ 2.776·k·SE, with k = 1.18 from the null; (✓) means |Δ| ≤ ½ octave.
- **Last-but-one column:** the test of "the unit arm repeats the μP shift".

| variant | unit predicted | unit measured ± SE | z | verdict (±½) | μP predicted | μP measured ± SE | unit vs μP-carryover z | class |
|---|---|---|---|---|---|---|---|---|
| out8 | 0 | +0.15 ± 0.07 | +1.82 | pass (✓) | 0 | +2.09 ± 0.22 | −7.00 | ABSORBED |
| res4 | 0 | +0.42 ± 0.07 | +5.17 | FAIL (✓) | 0 | +1.09 ± 0.12 | −4.00 | PARTIAL |
| ffn4 | 0 | −0.31 ± 0.06 | −4.46 | FAIL (✓) | 0 | −0.60 ± 0.17 | +1.36 | NOT ABSORBED |
| noqk | 0 | −0.19 ± 0.11 | −1.41 | pass (✓) | 0 | −0.04 ± 0.17 | −0.60 | UNINFORMATIVE |
| tied | 0 | +0.07 ± 0.13 | +0.49 | pass (✓) | 0 | −0.57 ± 0.11 | +3.26 | ABSORBED |
| batch ×4 (b64) | 0 | +0.32 ± 0.07 | +3.70 | FAIL (✓) | 0 | +0.85 ± 0.10 | −3.64 | PARTIAL |
| duration ×4 (s1600) | 0 | +0.14 ± 0.08 | +1.48 | pass (✓) | 0 | +0.60 ± 0.07 | −3.57 | ABSORBED |

**Calibration and controls.**
- **Baseline.** Vertex −4.84 ± 0.05 (seeds 1–3); all six seeds' vertices lie in −4.98 … −4.71.
- **Null.** The 10 three-vs-three baseline splits give z = +1.38, −0.17, −0.14, +1.25, −0.27, −0.23, +0.90, −3.03,
  −0.37, −0.33.
  - rms 1.18, so k = 1.18. One of the 10 exceeds 2.776.
  - The pre-planned replicate (seeds 4–6 vs 1–3) gives −0.10 ± 0.07.
- **Planted control.** Every lr ×2^1.25, so the truth is −1.25.
  - Measured −1.27 ± 0.07: recovered (z −0.22).
  - The 0 prediction fails it at z −15.7, so the test can fire and the estimator is unbiased at this size.

## Verdicts on the registered hypotheses

- **H1, the workflow transfers every structural variant under the unit gauge: FAIL.**
  - out8 and tied are ABSORBED, noqk is UNINFORMATIVE.
  - res4 is PARTIAL (+0.42) and ffn4 is NOT ABSORBED (−0.31). Both are significant in SE units.
  - On the series' earlier ½-octave criterion, all seven pass. The largest residual is 0.42 octave, against 2.09 under μP.
- **H2, the variant-specific derived constants do the work: FAIL.**
  - The constants change only for res4, ffn4 and tied. Of those, only tied is absorbed.
  - out8, whose constants do not change at all, is absorbed (+0.15 vs +2.09). PREREG §2's mechanistic expectation
    (out8 NOT ABSORBED) was wrong.
- **H3, batch and duration, read under the asserted γ_D = −½ (PR #329): b64 FAIL, s1600 pass.**
  - Implied exponents (−½ + Δ/2): b64 −0.34 ± 0.04, s1600 −0.43 ± 0.04.
  - b64 assumes the derived batch power a = ½, so its fixed-step transfer B^(1−a+γ_D) carries any batch-power error into
    γ_D.
  - These are contradictions of the asserted γ_D and noise dominance at this operating point, not of a derived rule.
  - Both residuals are less than half the μP arm's (+0.85, +0.60), although the SDE factors are identical in the two gauges.

## Does the fast-ablation workflow work under the unit gauge?

**Mostly yes, and better than predicted, but not for the reason the engine would give.**
- Tuning one base c on the baseline and transferring it lands every variant within 0.42 octave of its own optimum,
  against up to 2.09 under the μP gauge. The val-CE cost of using the baseline's c is ≤ 0.01 on these flat curves
  (`logs/analyze.txt` curves).
- It fails, in SE units, on:
  - res4 (+0.42);
  - ffn4 (−0.31): the one variant whose derived constant (w2's multiplier ½) changes most, with only half the μP shift
    removed;
  - batch ×4 (+0.32).
- out8 and the batch / duration factors are gauge-independent, so the engine's per-variant output (its prediction of 0)
  cannot explain why the unit arm absorbs them.

**Post hoc reading, not tested.**
- At the base width the two gauges differ by per-group O(1) ratios, not by exponents.
- The μP arm runs every group at one lr on PyTorch inits (std 1/√(3·fan-in)).
- The unit arm's matrices step by c/√fan-in, ≈ 2^−8.3 at its optimum, about the μP arm's 2^−8.43. Its embedding and
  norm gains step by c ≈ 2^−4.8, about 3.5 octaves more.
- So the μP shifts were probably mostly a mis-set vector / embedding lr, which a structural change exposes.
- The unit gauge sets that ratio from the base gain (1/√fan-in), and that is what transfers. A per-group ablation
  (vector lr alone) would test this.
- What remains (res4, ffn4, batch) is the size of a genuine structural or batch effect at this scale, which no
  O(1)-constant theory in the engine predicts.

## Files

- `PREREG.md`: frozen, plus the mechanical grid amendment.
- `unit_arm.py`: trace, unit-gauge rules, `GraphModel`, the graph-equals-module check, coefficients.
- `run.py`, `sweep.py`: runs.
- `analyze.py`: estimator, null, plant, verdicts.
- `results/U.jsonl`, `results/pilot.jsonl`: raw, one line per run.
- `results/mup_reference.json`: prior ER optima.
- `logs/`:
  - `coefficients.txt`: engine coefficients before any run;
  - `sweep_*.log`;
  - `analyze.txt`.
- **Reproduce:**
  - `PYTHONPATH=<cl-weak-force-premise>:<cl-model-kappa-replication>/research/absolute_lr_adam:<cl-verify-p131>/pro_answers/verify/p131_checks`
    and `P131_DATA=<tinyshakespeare>`.
  - `python sweep.py U 4 dense:-6.5,…,-3:1,2,3 …`, then `python analyze.py`.
