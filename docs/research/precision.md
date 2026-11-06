# Precision: open work (todo P0.10, tasks 16 and 17)

## Precision theory (task 16)

Built in `tensor_engine/precision/`, see `docs/done.md`. Open:
- Stagnation: batch / tokens / depth crossings are checked only on shipped transforms with synthetic gradients,
  not as stored-weight stalls on a model; the experiment uses first steps (width axis only). SGD's step-law shape
  changes with width below about 1024, so a base-width law misses by 0.01-0.02 (experiment `KNOWN_GAPS`).
- SGD memory class: a fixed beta1 is the linear-scaling regime (lr ~ B); the default slow SGD now gets lr
  B^2 D^-3/2. Decide which class presets declare.
- Stochastic rounding: explain the W_out width slope of the SR/batch ratio (+0.12 vs 0; readout |A|/sigma_B ~ 0.5);
  the dominance rule keeps pure power laws while A/sigma < 1, so a 0.2-0.5 ratio bends slopes by up to 0.1
  unflagged (report a finite-ratio correction or flag it); `expected_variance` for a measured step law.
- Range: a readout-aware entry law (softmax minus one-hot) where the Gaussian law fails; Adam's v as its EMA, not
  the instantaneous square; an init-scale reading for outputs of zero-init parameters (`d.forward` gives b_out 1
  instead of n^-1/2: lint misses the logits' init drift, `precision_lint.py`); a zero-init bias's trained RMS
  shrinks with width (-0.14 to -0.28) against `DOMINANT_PART` (findings 2026-10-30); the fraction check sees
  finite-size exponent corrections (up to ~15%) and is reported, not asserted. Adam's first moment m has no
  stored-tensor row (`Precision.moments` covers v only). `precision_lint.py` covers MLPs only (no transformer).
- Accumulation: sinkhorn's backward sums stay undeclared (they cancel beyond independent terms, against
  `BOUNDED_PARTIAL_SUMS`; the per-sweep rate is not derived), so `lint` reports its ops unchecked. Measure the
  trained gains (contract, attend, softmax / norm / residual gradients, expand, feature_reduce, pool, grouped,
  mix, route, sink_softmax, depth_read); the residual depth gain reaches slope ~0.65, not its declared 1, in short
  training; the depth read's mixture grows with slope 0.42 at K = 16-256 (bound-only, its sources not
  exchangeable); delta_rule and the fixed-K sums have hand-derived declarations only; the normalised residual with
  a branch above unit scale is untested (no derivable graph); cross-attention query count. A one-hot row's count
  follows the encoding's uniform-id law (`UNIFORM_IDS`): a Zipf vocabulary gives the top id more. LayerNorm's
  feature mean is read at the uncorrelated gain sqrt(K) (`LAYER_NORM_UNCORRELATED`: latest swamping onset), sums stating
  `TRAINED_GAIN_READING` / `SHARED_BATCH_MEAN` at the aligned gain (earliest): decide one reading or report both.
- AdEMAMix's `bias_corrected` is its inner Adam's: the slow EMA added to the numerator is uncorrected, its
  partial sum O(1) on its clock, so the exponents hold, but the flag test covers one-filter steps only.
- `sde._filter_gain` reads a filter's coefficient exponent (0 or 1 in 1 - beta1) at two beta1 probes; kept over a
  `Transform` flag, which would restate the declared `step_scale_filter` and could disagree with it.
- `lint` does not report `stagnation.schedule_tail` (the last T% of a schedule that stalls): it needs base values.

## Pathwise precision effects (cloud task 17; findings 2026-10-29/30)

Open:

- seeded escape (`seeded`): λ where the path's curvature block outgrows the cross block (its sign, a task
  statistic, picks x ∈ [x²/y, y]); a trainable op between the factors (a bias over the copies is a third factor
  of the mode); a norm / softmax between them (its internal sums are no declared reduction, so the seed is
  undetermined); equal-row neurons (the IR expresses copies only through `expand`: an init override marking a
  parameter's slices along a dim equal, read by `copies.computed`, would express them); λ for Adam / sign / Muon
  (a noise statistic); λ under gradient-coupled L2 and unequal 1-β₁ or lr·wd exponents of the two factors; λ's
  batch exponent (SGD's SDE lr ∝ B makes the coupling grow along B; `sde` has no critical batch to saturate it);
  the O(1) projection of a rounding error onto the mode (shuffled predictions are anchored); `coupling` on a
  right factor dominated by its random init; sparse seeds (bf16 round-to-nearest storage); the curved shipped
  path's bf16 SR escapes run ~1 step late for tanh and ReLU alike (40 seeds, +1.0 ± 0.35 pooled, findings
  2026-10-30): candidates are the seed's projection constant (`mode_seed`, E ln|Z|), the step-1 entry offset,
  and kink crossings under rounding (ReLU);
- `adam_eps_above_noise` (fires when `first_update != 1`): decide whether its "finite-width noise" is the TP
  limit's sampling noise (then it stands) or rounding (then zero-init exact zeros carry none and it belongs to
  the `onset.cancelled` parameters);
- compounding (`compounding`): the sign of v's bias and the noisy-accumulation onset need per-entry gradient SNR
  (task statistics; both branches reported); fused Adam kernel unmodelled; no error bound for the mean-field
  ratchet / sum; the feedback of deviation-independent multipliers (Adam's stalled-low v: ×1.4-1.95 moves the linear edge to
  m·f < 1 until frozen v rises), loss spikes at scale and the duration stall; its structured-step update ratio
  and `precision.stagnation.ratio`'s noise-averaged one are two readings of one step (Adam W_q: (B/D)^1/2 vs
  B/D under weak force): state when each holds, or derive one;
- width and divergence: the TP σ bound needs a forward-mode tangent of a `Series` and an iid-perturbed matrix
  kind (the tape is reverse-mode), and the r^-1/2 rate after init (item 5); widths ≥ 1024 at saturation;
  escape-time distribution for reordered fp32;
- frontend: base init stds are the sample std of unseeded draws (`frontend.py`, `base_init`), so constants move
  1-3% between processes; derive them from the declared init law;
- release power (`PROTOCOL.md`, "Noise floor and power"): measure r̂ from Stage 2's P residuals before go / no-go
  on gates 2.1 / 2.3. User decisions: an all-seed fit window, an SE-based claim rule, the seed count if
  r̂ ≳ 0.75; whether "P optimum" is seed 1's argmin (`sweep.proxy_lr`, as implemented) or the parabola fit.
