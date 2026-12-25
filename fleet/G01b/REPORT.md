F200-G01b | DONE | norms and divisors: 10 of 25 ops (40%) certifiable with zero new core code; one new checker (`Core/Ratio`) takes 12 more (92%); 2 never

By reading only, at master bbf02df: nothing was run (bare VM, no compiled core), so every "today" is a reading of the
checkers, not a `cert` verdict. The core accepts a row only as a replay of a generated rule (`Cert.lean`: "the rule model
refused the call"), so a proposer replaces finder code, never the rule instance. In this class the finder is 13 lines
(`defn.normalise.normalise`); the hand bulk (labels, first-step constants, limit guards) is not rows. About 100 lines
go for certain (`_canonical_norms`, as aten I9 already plans), up to about 560 if terms come from lowering.
Float hazard: one base point sees one floor branch, and a centred reciprocal fits a finite exponent to an infinite
moment; both fail closed today.

## What the core checks today

| fact a proposer would emit | checker | status |
|---|---|---|
| homogeneity degree per slot, per-row ray (gauge, abc-symmetry) | `Core/Degree.lean` (`degrees`, `ray`; `exact_sound`, `floor_sound`, `ray_sound`) | generic over any term; `clamp` at a nonzero floor and `min`/`max` of unequal degrees are undecided |
| eps floor: both branches (signal, floor-bound) | `Degree.read`'s `.floor` + `Proofs/Core/Floor.lean` | upper rows certified; the branch read rests on `floored divisor ... branch at <op>` (stated) |
| forward level, change `min(gain + dx - x, gain)`, backward `g + gain - x` | `cert` replay of `Rules/Gen.lean` `norm*` + `Core/Divisor.lean` (divisor reads at the cap, `matchesDemand`) | only for kind `norm`; claims `rms/l2_norm_output` exact, `*_backward` one-sided |
| LP optimality of the proposed exponents | `Core/Lp.lean` duals, `Chain.lean` | generic |
| quotient by anything but the numerator's own statistic | none (`defn/rules.py`: "Need a certified nonzero denominator and inverse moments at both endpoints") | refused |

Not certified for any op, stated instead: NONZERO_NORM_ROWS, BOUNDED_RADIAL_SHARE, BOUNDED_CENTRED_SHARE,
LAYER_NORM_UNCORRELATED, NORM_EPS_NEGLIGIBLE, BATCH_COUPLED_STATISTICS. Trusted: the op-to-rule binding
(`normalise.parts` / `applies`, Python) and the replay link (`Cert.lean` header).

## The one new checker

`Core/Ratio.lean`: a quotient `u / d` gets the generated quotient rows where `d` is (a) at least a positive literal
(max / clamp floor, added eps: extends `Degree`'s floor split to `max(f, c)`), (b) at least the root of `u`'s own
reduced p-th power (Cauchy-Schwarz / Hölder; ports `structure.core` + `normalise.parts/applies`, 67 Python lines), or
(c) a leaf with a certified inverse moment (`param.support`, `init.moment`). (a) and (b) are deterministic.

## Ops

H = hand-ruled, R = refused. "Lines" = hand-written lines that go once a proposer plus lowering supplies the term.

| # | op | now | proposable | certifiable | lines that go |
|---|---|---|---|---|---|
| 1 | `nn.RMSNorm`, `F.rms_norm` | H | yes | today: Degree floor + `norm` replay + Divisor | arm, `frontend.py` 7439-7511 (72, with 2) |
| 2 | `nn.LayerNorm`, `F.layer_norm` | H | yes | today (centring's coherence stated) | `feature_norm_module` (74, with 1 and 4) |
| 3 | `nn.GroupNorm`, `F.group_norm` | H | yes | today | `group_norm*` (37) |
| 4 | BatchNorm, batch statistics | H | width rows yes; the batch-rate law no | today for the rows; batch coupling stays stated | in 2 |
| 5 | BatchNorm, running statistics (buffer `rsqrt` gain) | H | yes | today: Degree (constant buffer) + fixed-multiplier rule | `sampling_drift` (15) |
| 6 | hand spellings `x * rsqrt(mean(x^2) + eps)`, `x / sqrt(var + eps)` | H | yes | today, as 1-2 | `_reduced_dims`, `_centered`, `_norm_statistic`, `_canonical_norms` (100) |
| 7 | tensor / scalar, tensor / nonzero fixed table | H | yes | today: Degree `div` by a literal or buffer | `multiply`'s divide arms (about 20) |
| 8 | `F.normalize` p=2 (clamped) | H | yes | rows today; its degree is undecided (`clamp`): Ratio (a) | arm (11) |
| 9 | QK-norm (two of 8 plus a learned scale; no arm of its own) | H | yes | as 8: Ratio (a) | 0 |
| 10 | `F.embedding` `max_norm` (norm ball) | H | piecewise (two regimes) | Ratio (a) | `norm_ball.py` reads (part of 118) |
| 11 | nGPT normalised residual | H | yes | rows today, but it has no term for Degree: needs a `Defn`, zero core lines | 0 |
| 12 | Sinkhorn step `y / (sum y + eps)` | H | yes | Ratio (b), p=1, positive numerator (todo: `reads.norms`) | Sinkhorn's hand Lipschitz |
| 13 | `nn.InstanceNorm*` | R | yes | today: it is 3 with one group per channel; only a frontend arm is missing | - |
| 14 | functional `F.batch_norm(training=True)` | R | as 4 | today, as 4 | - |
| 15 | fixed (non-trainable) norm gain or bias | R | yes | today: fixed-multiplier rule | 3 refusals |
| 16 | `F.normalize` p != 2 | R | yes | Ratio (b) | 1 refusal |
| 17 | `(x - mean) / (std + eps)` (eps outside the root), unbiased std | R | yes | Ratio (b): denominator above the root | - |
| 18 | `F.cosine_similarity` | R | yes | Ratio (a)+(b), bilinear | - |
| 19 | `weight_norm` parametrization | R | yes (degree 0 exact) | Ratio (b) over a `Param` numerator | parametrization refusal |
| 20 | `x / (stat(y) + eps)`, another tensor's floored statistic | R | yes | Ratio (a) | "division of two tensors" refusal |
| 21 | `nn.LocalResponseNorm` | R | yes | Ratio (a) (Degree already reads both branches) | - |
| 22 | `x / y`, two tensors, no floor | R | yes, but unreliable | Ratio (c) where an inverse moment exists; else never | - |
| 23 | division by a parameter | R | yes | Ratio (c) via `param.support` | 1 refusal |
| 24 | `c / x`, `reciprocal`, `rsqrt`, negative powers of a centred activation | R | exponent yes, and it is wrong | never: Degree gives -1 but the moment is infinite (correct refusal) | - |
| 25 | `spectral_norm` | R | no (power-iteration buffers) | never by a divisor fact: needs an operator-norm law | - |

Totals: today 10 (1-7, 13-15); zero core lines but a missing term 1 (11); `Core/Ratio` 12; never 2.
Hand-ruled alone: 7 of 12 today (58%); refused alone: 3 of 13 (23%).

## Lines

- Go for certain: the spelling canonicaliser, 100 lines.
- Go if lowering supplies the terms: the frontend arms (about 230) and `primitives/norm.py`'s label and layout builders
  plus `Norm.norm` / `defn` (about 190) and `invariance` / `_position_ray` (42, already `degrees` / `ray` underneath).
- Move to Lean with `Core/Ratio`: `structure.core`, `projection`, `normalise.parts/matches/applies` (67).
- Stay: the rule instance (`normalise`, `through_floor`, 17), `sum_rule`, and about 600 lines of first-step constants,
  clamp error bounds and limit guards in `norm.py`. They are theory constants and refusals, not rows, and a float
  proposer may not supply them (theory-only engine).

## Caveats

- Softmax (`exp / sum exp`) is left to its own class; the optimizer's `Sphere` retraction is not a traced op.
- Row 4 and 14: the aten plan lists `_native_batch_norm_legit` as a gap wanting a batch-axis law; "today" means the
  width and depth rows under the premise the module path already states.
- Line counts are function spans (`ast`), not a deletion diff.
