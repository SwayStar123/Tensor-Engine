F200-G01f | DONE | 12 of 18 optimizer-step op rows (67%) are certifiable by existing core checkers with zero new core code; 3 more need one small case each in Core/Degree; 3 need a new checker

Census by source reading at master bbf02df; nothing was built or run (bare VM, no compiled core). The 12 rest on a
reader lowering the step to a `defn` term over the gradient history plus a `linear_filter.Filter`; torch's in-place
recurrence is tied to that normal form only by differential test, as today. Zero-code rows: EMAs (lerp_, mul_+add_,
squares), bias correction, sqrt, addcdiv with either eps site, same-degree max, norms, trust ratio, factored second
moment at fixed beta2, undamped Newton-Schulz. Small Degree cases: sign, clamp against a constant, damped
Newton-Schulz. New checkers: step-indexed gaps (Adafactor beta2_t, Adagrad), schedule-free averaging, Adamax's
running max. Up to ~495 of 641 per-class reader lines would go (AST count, upper bound).

## What reads optimizer steps today

- `calculus.py` and its registrants (`filter_transforms`, `update_norms`, `relative`, `dual`): 17 `Transform` classes,
  3,097 class lines. Each hand-declares its step: `output` / `damped_quantities` (grade records, `grades.py`,
  "unverified"), `entry` / `eps` (width exponents), `momentum_filter` / `second_moment_filter` / `step_bounds`
  (time), plus ~25 boolean flags. `fleet/G01f/census.py` counts 641 lines of these declarations.
- `stock_reading.py`: `READERS` maps 5 torch classes to transform compositions; `_REFUSALS` refuses 11 by class name.
- `torch_optim.py`: no per-class reading. It dispatches `Transform.execute` and checks eps uses against the declared
  `damped_quantities` (`damped.recording`).
- Core today: `Structure`/`Rank` decide from the trusted `descriptor`; `TimeFilter`, `StepBound`, `TimeProgram`
  decide on the declared filters. No core checker reads an optimizer step's own formula. `Core/Degree` already
  decides positive homogeneity and the two eps factorizations (`splitAtDegree`), but only for primitive terms.

## Table

Verdict: **Z** = an existing checker certifies the proposal as is; **S** = small new case in an existing checker;
**N** = new checker. "Reader" is a generic step-program reader: the torch step lowered through `aten_lowering` to a
term whose one input is the gradient history (time as a label), each EMA as an `ein` with its weight table.

| # | Op (where it occurs) | Read per class today | Generic reader proposes | Certified by | New core |
|---|---|---|---|---|---|
| 1 | EMA `lerp_(g, 1-b)` (Adam m) | `Elementwise.moments`, `momentum_filter` | degree 1; filter = EMA of gap 0; memory = group's class on that gap | Degree (`ein` total); `StepBound.Filter.isEma`; `TimeFilter.report`; `TimeProgram.valid` | Z |
| 2 | `mul_(b).add_(g)` heavy ball, Nesterov, dampening | `Identity.form`, `Momentum`; dampening refused | degree 1; taps + one tail | same; `TimeFilter` heads + tails | Z (lifts the dampening refusal) |
| 3 | `mul_(b2).addcmul_(g, g)` EMA of squares | `SecondMoment.update`, `second_moment_filter` | degree 2; EMA of gap 1 | Degree (`sq` doubles); `isEma 1` | Z |
| 4 | bias correction `/ (1 - b^t)` | `_bias_correction`, `bias_corrected` flags, `zero_state_term` | degree 0 literal per step; truncated filter | Degree (literal); `TimeFilter` partial sums; `stepBound_adam_unbounded` | Z |
| 5 | `sqrt`, `rsqrt`, `square`, literal `pow` | grade records (`Grade(second=2)`, `** Fraction`) | degree halves / doubles | Degree `unary`, `.power` | Z |
| 6 | `addcdiv`, eps outside the root | `damped_quantities`, `eps()`, `damped.consumed` | eps site = the add node; eps tracks degree 1 | Degree `plus` -> `floor` answer (signal 0, dominant 1) | Z |
| 7 | eps inside the root (`power=2`, Adafactor eps1) | same, per class | eps site on g^2; eps tracks degree 2 | same | Z |
| 8 | `maximum(v_max, v)` (amsgrad) | `Elementwise(amsgrad)` | degree 2 kept; denominator >= v | Degree `max` -> `equal`; `StepBound` on (m, v), monotone in the denominator | Z |
| 9 | Frobenius / RMS norm (clip norm, `UnitRMS`) | `scaled_l2`, `_frobenius`, `Norm` records | degree 1; count from the reduction | Degree `reduction` + `sqrt`; `Scale` arithmetic | Z |
| 10 | trust ratio `norm(w) / norm(u)` (LARS, LAMB) | `Relative`, `weight_relative` flag | weight-slot degree 1, gradient degree 0 | Degree slot `none` (params) and slot `g` | Z |
| 11 | factored second moment `R C^T / sum R`, fixed beta2 | `SecondMoment.FACTORED.estimate` / `statistics` | degree 2; two EMAs of gap 1 | Degree (`red`, `ein`, `div`); `isEma 1` | Z |
| 12 | Newton-Schulz matmul chain, eps = 0 | `Orthogonal`, `newton_schulz.py` | degree 0 (X normalised, odd polynomial of degree-0 terms) | Degree (`ein` total, `add` equal) | Z |
| 13 | `sign` (Lion, signSGD) | `Elementwise(damped=False)`, `sign_type` | degree 0 | none: lowers to step leaves, Degree `unary` answers `fixed x` | S: 0-homogeneous step leaves in `Degree.unary` |
| 14 | `clamp` / `max` / `min` against a constant (clip `min(1, c/norm)`, LAMB clamp, Muon `max(norm, eps)`, Adafactor `max(eps2, RMS w)`) | `Clipped`, `clip_premise`, `clip_binds`; Muon and Adafactor refused | two regimes, split at the max node; which binds | none for the split (`max` and `sub` need equal degrees); `Scale.le` for which side binds | S: `splitAtDegree` for max / min with a constant |
| 15 | Newton-Schulz with eps in the normaliser | `Orthogonal.damped_quantities` | signal degree 0; eps-dominant regime not homogeneous | Degree finds the signal profile; `read` returns none because the dominant profile fails | S: signal-only answer in `Degree.read` |
| 16 | decayed running max `max(b u, abs(g) + eps)` (Adamax) | refused | degree 1 denominator | Degree yes; no bound for a max denominator | N: `StepBound` for max-type denominators |
| 17 | step-indexed gaps (Adafactor `beta2_t`, Adagrad's sum, NAdam `mu_t`, RAdam `r_t`, ASGD) | refused | gap order t^-p | none: `TimeFilter.Gaps` run on constant clocks | N: time-varying filter orders |
| 18 | schedule-free interpolation `y = (1-b) z + b x`, `x` a 1/t average | not in the engine | degree 1 displacement; polynomial-memory average; gradient read at y | Degree for the affine mix; nothing for the 1/t average or the read point | N: with #17, plus the evaluation point |

Totals: Z 12, S 3, N 3. The three S cases are each a few lines in `Core/Degree.lean` plus one lemma shaped like
`plus`'s. The N cases reduce to two checkers (time-varying gaps; max-denominator bound).

## Limits of the zero-code claim

- **Recurrence tie.** `Degree.transfer` has no `fold` / `recur` case and scales one input slot at a time, so it
  cannot check a one-step body over (g, m, v) directly. The Z rows use the solved form (filter weights contracted
  with the history). The step from torch's recurrence to that filter is the reader's proposal, checked only
  differentially. Certifying it in the core needs graded slots (a weight per input in place of the indicator) and a
  shift-closure check built from `Gaps.equiv`; both are small, and Adadelta / Rprop-style fed-back states need the
  first anyway.
- **Memory class is declared, not proposed.** The reader proposes which settings are gaps and which filter each
  feeds; the group still declares slow / hybrid / fixed.
- **Beta domain.** `StepBound` certifies the numerator-over-denominator bound; hypotheses of other claims a
  transform reads (`Claim.betas`) stay claim-side.
- **Width exponents.** Degree gives the gradient and weight degrees. `entry` / `eps` exponents of norm-type steps
  still rest on counted rank (`Core/Rank`, stated premise); spectral ops (`svd`, `eigh`, matrix roots) are `opaque`
  to Degree and were not in the task's list.
- **Not homogeneous by design:** centred RMSprop, Adadelta, Rprop, Muon's bfloat16 path stay refused; a reader
  proposes and the checker rejects.

## Per-class reader lines that would go

AST count by attribute (`python3 fleet/G01f/census.py`), over 17 classes, 641 declaration lines:

| Replaced by | Attributes | Lines |
|---|---|---|
| Degree on the step term | `output`, `damped_quantities`, `damping`, `shifted_quantities`, `covariant`, `homogeneity`, `gradient_free_step`, `weight_relative`, `linear`, `separate_damping` | 162 |
| Degree + counts (partly) | `entry`, `eps` | 92 |
| TimeFilter / StepBound on the read filter | `momentum_filter`, `second_moment_filter`, `step_scale_filter`, `step_bounds`, `zero_state_term`, `filtered`, `bias_corrected`, `second_moment_bias_corrected`, `keeps_second_moment`, `second_moment_sized`, `normalises_after_filter`, `step_size_fixed`, `beta_domain`, `also_reads`, `matched_memory` | 224 |
| Term read map (`point` mode) | `entrywise`, `second_moment_entrywise` | 17 |
| **Would go (upper bound)** | | **495** |
| Stay | `sign_type`, `monotonicity`, `one_use_direction`, `keeps_sign`, `memory_class`, `step_form`, `plain_step` | 146 |

Also `grades.py`'s hand-recorded expressions (its docstring: "unverified") become Degree answers, and
`stock_reading.READERS` (5 readers, ~50 lines) becomes one reader. Of the 11 class refusals: SGD dampening lifts
with Z; Muon's `max(norm, eps)` and Adafactor's relative lr with S; Adafactor `beta2_t`, Adagrad, NAdam, RAdam,
ASGD `lambd`, Adamax with N; the rest stay refused on theory.
