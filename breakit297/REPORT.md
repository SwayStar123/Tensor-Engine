# Break-it review of PR #297 (head 19e0e02e6)

Scripts and raw outputs are in this directory. Run them from the repo root with `PYTHONPATH=/path/to/tree`; master is 8b4a9bc.

## Must-fix

| # | Finding | Reproducer | Raw numbers |
|---|---|---|---|
| M1 | **SOAP / Shampoo / exact-polar Muon refuse on every attention model at seq > 1.** `W_k0`'s gradient is rank-deficient (softmax shift invariance), the polar map has infinite slope at 0, and the inputs reach the null space. This hits gpt, transformer, deep_transformer, deep_modern, transformer_glu, transformer_qknorm and parallel_block. | `verify_r2_tau.py` | master: soap and shampoo derive, `W_k0` gain 0.9766. PR: "Stein divergence: the map's slope at a zero singular value is not finite …" |
| M2 | **Plain i.i.d. square gradients are refused at random widths.** The refusal is "fixed point did not converge", a numerical failure, not a principled refusal. | `square_refusal.py` (PR) vs `square_refusal_master.txt` | (64,64,K=512) and (128,128,K=1024): PR refuses, master gives 818.7 and 3352. (256,256,K=2048) derives on the PR. Small squares (2..16, K ≥ 4n) also refuse. |
| M3 | **`SPECTRAL_EQUIVALENT`'s rate is false for strongly correlated uses.** At across ≥ 0.8 the Muon gain is 10–17% low. The error does not shrink with size, against a stated rate of 0.8–3%. Its K_eff is not K; the shared spike's normalised value fluctuates O(1). | `mc_spectral_across.py`, `across.txt` | (64,64,K=64,b=4,across=0.95): engine 195.9, MC 227.6 (−13.9%), rate 1.6%. (128,128,K=256): −14.3%, rate 0.8%. |
| M4 | **Correlated or spiked laws that derived on master now refuse at ordinary shapes.** | `verify_both_trees.py` | (64,64,K=64,b=4, all correlations 0.9): master 177.9, PR "0.0717 … above normalised singular value 1". "Left the Stieltjes branch" at (16,128,K=128) and (8,64,K=32) with rho=0.95. A row spike gives non-convergence and a column spike gives mass above 1. |
| M5 | **Sinkhorn's `tau` is silently ignored by the mean field.** The stated assumption reads rows below `tau` as having probability zero, which is false for large `tau`. | `verify_r2_tau.py` | Engine gain is 1191 at `tau` = 1e-3, 0.5 and 0.9. Master at `tau` = 0.9: 864. Against measurement on an MLP at `tau` = 0.9, predicted/measured goes from 1.33 to 1.86. |
| M6 | **The stated Stein shortfall is false.** The PR says "4–10% at K/cols ≤ 1/4, 29% at K = cols, up to 29%". The bound's direction holds everywhere. | `stein_bound.py`, `stein_gpt.py` | The GPT's own laws are 13–18% short, including 17.8% at K/cols = 1/8 (`W_down0`). Synthetic laws: 25% at (8,64,K=16) with K/cols = 1/4; 59% at (16,8,K=32); 72% at (32,4,K=32); 38% at (64,16,K=256). The PR body, `STEIN_MEAN`, findings.md, findings_log and todo all need correcting. |

## Should-fix

1. **AdaMuon on more than one use is refused.** This covers every batched model: all 34 derivable zoo configs, and gelu MLP at batch 8. The cause is principled (no equivalent for NS(Sign)), but AdaMuon is a shipped preset and loses first-step constants everywhere except at one use. Track it in todo, or derive it.
2. **`HAAR_FRAMES` under probe spectra always under-states the step.** Every significant case is low: gain −5% to −17% (−47% with a spike), sign agreement −5% to −35%. Example: (64,64,K=256) power-law, 0.626 vs 0.852, z = −188. The statement says "approximate", but the size and one-sided direction should be stated.
3. **`NORMALISED_MEAN_FIELD` under probe spectra and skewed lookups is far outside its rate.**
   - Factored size always returns √(mn), which is 7–58% wrong.
   - Factored action ratio is up to +271% at (512,8,K=16) with a spike.
   - Lookup factored size is −58% at (16,31) and +27% at (24,8).
   - On flat laws the gain is consistently over-stated by about 3–4% (z up to 14). This is within the rate but one-sided.
4. **Action-ratio rate constant.** Rows action at small K is n+2 against an executed n, so the error is 2/n, not ≤ 1/m+1/n. Example: (40,2,K=1) gives 4 against an executed 2. Note that Identity's and Elementwise's K = 1 conventions differ: Identity returns 1 and Elementwise returns the raw value.
5. **Tests are too loose to pin the "within 1.5%" headline.** `_spectral_rate` gives a 25% tolerance at K = 4 and 100% at K = 1, with 30 reps. The K = 1 frame action ratio is wrong by a factor of n and passes the formula. No test covers probe spectra for the mean field or frames, across ≥ 0.8, K ≥ 4n squares, or `tau`.
6. **Silent fallback in `stein_shared`.** `tr ≤ 0` returns `None`, and `ParamStep.shared_factor` then uses the entrywise `Coherence.shared` without stating it. This predates the PR but is on a line the PR touched.
7. **Cross-parameter templates have no bound direction.** `cross_factor` uses the mean S_D's templates, and Jensen does not order E tr(A Bᵀ) against tr(EA EBᵀ). `STEIN_MEAN` implies a lower bound throughout.
8. **Bound direction under the user's criterion.** A lower R lowers `function_space` rms and raises greedy, so the engine reports a smaller update and a looser margin. On GPT(2) with Muon, R×1.41 changes greedy by −3.5% and R×3.5 by −18% (spectral group). This matches the documented direction (rms is a lower bound, greedy an upper bound). It reaches no derived rule (see "Direction" below), so it is should-fix: state it in `STEIN_MEAN`.
9. **The PR body's "derivation golden: no diff ⇒ no row class changed" is vacuous.** The golden never imports `step_constants`.

## Code quality (should-fix)

- `use_kernels.project` is now dead code with no callers, and `dense` and `project` are dead imports in `step_constants.py` (pyflakes).
- Stale docstring references:
  - `step_constants.py:726` cites `spectral_divergence`, which now lives in tests.
  - `step_constants.py:889` cites `input_energy`, which is unrelated.
- `_solve_chunk` checks convergence of `step1` only at the last level, never of `delta2`.
- Non-convergence at intermediate levels is silent. That would be acceptable, except that the final check is where M2 fires.
- `_integral` discards `quad_vec`'s error estimate, against O17's own standard ("a quadrature with a certified bound"). Probed values are accurate to ≤ 1e-6 up to K = 1e9 (`integral_probe.py`), so this is low risk.
- `Grafted.first_step` now silently uses a ratio of expectations instead of a same-draw ratio, without stating it.
- `pro_prompt_O17b.md` at the repo root makes `test_release_tree` fail. The PR already says it will be removed before merge.

## Fine / verified

- **No derived rule is touched.** `derive_for` and `parameterize` never import `step_constants` or `equivalents` (checked via `sys.modules`). The derivation golden reproduces with no diff on both trees across 25 shards, and the README examples give identical output.
- **The Jensen lower bound is valid.** M is PSD, so tr((AM)²) = ‖M^½AM^½‖²_F is convex, and the trace is linear. It held in every case tested. The `max(R, 1)` clip is harmless because R ≥ 1 by Cauchy–Schwarz.
- **Row and column blocks are exact** on flat, correlated and lookup laws: 212 comparisons, max |z| 3.5, clean on recheck.
- **The spectral equivalent is within its rate** on independent uses: rectangular shapes, K near max(m,n), K ≫ max(m,n), half-zero and 1/i profiles, and lookups with inactive columns. It is usually ≤ 1%.
- **Corrections, not regressions:**
  - NorMuon one-use action ratio 8 → 1 (verified against the executed step).
  - Master's Stein values were single-draw noise; up to 65% changes.
- **Pre-existing issues the PR did not cause** (same values on master):
  - The K = 1 row block ignores probe profiles: gain 20.11 for spike and flat, against an executed 10.7. This is `block_rank_one_step`.
  - Lookup Sinkhorn with one active column.
- **Population-mean refusals (`_no_mean`) are never reached by any zoo model**, including skewed `DataLaw` targets.

## Direction (task 1)

The changed quantities reach only:

- `StepConstants`, through:
  - `gain`, which feeds `group_constants`;
  - `fro`, which feeds `step_fro` / `incoherent` and the sphere gain `radius / fro`;
  - `action_ratio`, which feeds `incoherent`;
  - `shared` and the templates, which feed `function_space`'s coherent energy.
- `validate.measure_first_step`
- `experiments/step_group_constants.py`

No lr multiplier, ε, exponent, rank crossing or regime solve reads them. `muon_rank_cap_range` is test-only; the solver uses `calculus._rank_cap` at exponent level.

Within `StepConstants`, the directions are:

- **Stein (R low):** rms under-states and greedy over-states. This is the unsafe direction, consistent with the documented direction.
- **Frames under probes:** gain and fro under-stated.
- **Mean field on flat laws:** gain over-stated by about 3%, factored size under-stated by about 2%. On the sphere this over-states the gain via `radius / fro`.
- **Small-shape spectral:** gain and fro over-stated by 5–26% (also so on master; within the rate).
