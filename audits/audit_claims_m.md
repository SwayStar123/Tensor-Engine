# Statement audit: engine-read claims, `tensor_engine/claims/[m-z]*.py`

origin/master `b7a039b1a9`, read-only (nothing built, run or executed; every finding is from the text).
Method: seven Sonnet readers, one per claim group, then I re-read the cited Lean and Python for every item marked
**verified** below. Items marked *reader only* I did not re-read.

## Scope

- The m-z modules hold 971 claims. Audited: the 92 the engine computes from (`credit.BRIDGES`) and 15 more that
  engine code names (beta admission, discharges, `min_width`, premise texts): 107.
- **Not audited:** the other ~860 (TP, vardim, programs, trained_*, outer, nonsmooth, ...). No derivation code reads
  them; they are research or `special_cases` citations.
- Trusted path: grep of the audited areas' `Proofs/` found no `sorry`, `axiom`, `native_decide`, `implemented_by`
  (grep level only; group G's proof files were not grepped).
- No wrong width, depth, batch or duration exponent was found in a normal configuration. The defects are in what is
  credited, which premises reach the user, and one first-step constant.

## Counts

| severity | count |
|---|---|
| soundness (wrong number, or a credited/unpremised reading Lean does not justify) | 5 |
| over-strong credit or premise not surfaced | 13 |
| wording | 5 |

## Root cause shared by S1, O1, O5, O6, O7

`Claim.bounds` is declared by hand and Lean never checks it. Several claims are declared `EXACT` on an identity that
is pure algebra (a split, an unrolling, an equality of sums) and pins no magnitude from below. Two mechanisms then
turn the declaration into a lower bound:
- `Core/Credit.lean:24` `fits`: an exact credit backs a lower-bound or desideratum row.
- `Core/Attained.lean` `attainment` (doc at ~l.312: "Only where this use has no rows do we rely on an exact or lower
  claim alone"): an op kind with no `Readings` rows for a non-UPPER claim is attained with no premises.
  `claims/attainment.py:239` agrees (non-UPPER claims are skipped).

Fix at the root: an `EXACT` declaration needs a Lean conjunct of the form lower ≤ quantity ≤ upper (or an equality of
the read quantity to a positive monomial), checked by `#check_credits`; otherwise the claim is `UPPER` and needs rows.

## Soundness

**S1. `fixed_sum_annihilation`: EXACT, but Lean has no size statement; `mix` reads it as attained with no premise.**
verified (text), reachability not executed.
- Lean `Generated/StreamMix.lean:189`: `∑ j, D j k * X j r = ∑ j, D j k * (X j r - m r) + (∑ j, D j k) * m r` and the
  zero-sum case. Scaling is the tautology `(N^c * N^v)^2 = (N^(c+v))^2`.
- Counterexample: n = 3, D_{·k} = (1, −1, 0), X − m = (1, 1, −2): change and deviation Θ(1), D·(X − m) = 0.
- Reader: `primitives/mix.py:146` `annihilated`, on `FixedSums(0, AXIS)` (l.205-208).
- `Generated/Readings.lean:578-584` has rows for `hyper_residual` only (all unattained); none for `mix`, so the root
  mechanism gives `mix`'s changed output as a proved lower reading. `Generated/Credit.lean:115`: `.exact, []`.
- The sibling rows in `claims/streammix.py` already call this reading upper_only ("ties can cancel").
- Fix: `bounds=Bounds.UPPER`, `terms_kind="bound"`, upper_only ATTAINS rows for mix delta.

**S2. `centred_mean_square`: LayerNorm's first-step constant uses 1 − 1/n where the engine itself derived a nonzero
input mean.** verified (text), magnitude not executed.
- Lean `Generated/Sums.lean:61`: premise `∑ i≠j E[X_i X_j] = 0`.
- Reader `primitives/norm.py:468`: `ms = CENTRED_MEAN_SQUARE.evaluate(ms=x.rms ** 2, n=n)` for `kind == "layer"`.
  `x.along.mean` is read a few lines later, only to set the output's `along` to `Along(0.0)`; `ms` never subtracts
  mean².
- Case: linear → sigmoid → LayerNorm. `along.mean ≈ 0.92`, so the true centred mean square is ms·(1 − mean²)(1 − 1/n),
  about 6.8× below what is used; the backward divides by `ms + eps`, so the gradient mean square into the sigmoid and
  its weight is ~6.8× low. softplus and gelu inputs alike; relu is refused earlier (atom).
- Affects `step_constants` (first-step constants, not in `__all__`), not exponents.
- Not in `docs/todo.md` (l.71 covers `pointwise_rule`'s refusal; l.82 the −1/(N−1) correlation only).
- Fix: use `(1 - mean²)` where the mean is derived, refuse where it is not.

**S3. Normalised residual: the stream gradient is credited to `add_backward`, a theorem about a plain sum.**
verified (text).
- `defn/fold.py:284`: `yield from x.pull(claim("ADD_BACKWARD", g=g))` for plain and normalised residuals; only the
  branch (l.285) switches to `NORMALIZED_RESIDUAL_BACKWARD`. `claims/positivity.py:1378`:
  `('residual','backward','add_backward',0,'in0: g'): 'exact'`.
- The executed stream VJP goes through the normaliser (radial projection, 1/rms(h)); no Lean statement bounds its
  size. `normalized_residual_backward_identity` (`Generated/Norm.lean:182`) proves the adjoint only.
- Counterexample to exactness: branch cancelling the stream (rms(h) → 0), or dy parallel to h (dx = 0).
- The user does see `normalised-stream transport` (`fold.py:270`), but the certified row rests on `add_backward`
  (bridge `rule`, no conditions), not on that premise.
- Fix: a conjunct bounding ms(vjpX) by ms(dy)/(ms h + eps) under an `hp_` lower bound on ms h; the normalised path
  reads that claim with its own row.

**S4. `clockBound` emits no step-bound premise when β1 moves and β2 is fixed.** *reader only* for reachability; the
Lean text is verified.
- `Core/TimeProgram.lean:190`: `if !i.sized || i.seen i.clocks.second == [] then .none`; l.206: `.none => []`. Only
  the second clock is tested.
- With `MemoryClocks(H, ONE)` on Adam (public `memory_clocks`), β1 → 1 at fixed β2 reaches β1² ≥ β2, where
  `adam_clock_bound` (c) gives an unbounded worst-case step. `MOVING_BETA_STEP_BOUND`'s text (`assumptions.py:1681`)
  lists only "b1 fixed while b2 moves".
- `param_groups` still refuses such betas at render through `check_betas`, so the hole is in the schedule's
  exponents and premise list. `TimeProgramEvidence.lean:57` states the same `.none` condition.
- Fix: `.none` only when neither clock moves.

**S5. `hyper_depth_bound`: declared LOWER; Lean proves an upper bound on a bare arithmetic expression.** verified.
- `claims/streammix.py:384` `bounds=Bounds.LOWER`. Lean (l.396-399): `L * ((c * L^(-α))^2 * s^2) ≤ c^2 * s^2` for
  α ≥ 1/2, and unboundedness for α < 1/2. No writes, stream, or orthogonality appear (prose only).
- Read by `primitives/hyper_residual.py:119` in a `Require`, which `rowSide` reads `.upper`: a lower-only credit is
  refused there (safe, but the untied mHC forward row cannot certify), and any lower row reading it would be credited
  with nothing lower proved.
- Fix: restate over `Ops.hyperUpdate` with orthogonality as `hp_`, declare UPPER like `hyper_depth_sum_coherent`.

## Over-strong credit, or premise not surfaced

**O1. `rms_norm_output`, `l2_norm_output`, `normalized_residual_forward`: EXACT with conditions `[]`; Lean gives only
the upper side unconditionally.** verified. `Generated/Norm.lean:11`: `ms(out) = g² · ms/(ms+eps) ∧ … ≤ g²`.
eps = 1, input RMS N^-1/2 gives output N^-1/2 against the reading N^0. The rule switches reading only when
`floor_bound` decides it; otherwise attainment is a stated floor premise that is in no `rests` / `identity_under`, so
the certificate does not require it. Fix: UPPER plus the existing `*_lower` claims, or the floor premise in
`identity_under`.

**O2. Upstream premises are dropped when no trainable parameter is upstream.** verified. `solve.py:4920`
`if not names: continue` in `_state_upstream_premises`. Input → RMSNorm(eps > 0) → linear: the linear's coefficients
read the norm's eps-free output scale and no floor premise is stated. With O1 the certificate asks for none.

**O3. `transpose_reuse_stein`: `smooth Z-dot input` never reaches `Derivation.stated`.** verified.
`solve.py:10348` puts the premise name in a note string only (`OwnFraction.inexact`); grep finds no other use of
`SMOOTH_ZDOT_INPUT` outside its definition and the claim's `rests`. `ZDOT_OWN_TERM` is stated only for non-Gaussian
init (`init_law.py`). The Z-dot own term replaces the coherent forward reading silently.

**O4. Four `credit.TOTAL` claims are credited exact on tautologies.** verified. `sde_transform_response`:
`∀ x y, exp (x + y) = exp x * exp y` (`Generated/Schedules.lean:50`); `sde_decay_displacement`:
`s + K + d = dl ↔ d = -K + dl - s` (l.123); `sde_step_rms`, `sde_fixed_matching` alike. None mentions the response,
step RMS or displacement. "Total" (no domain hypotheses) rewards vacuity; the modelling premise (decay moves a weight
by s·K·lr·wd) is in no `rests`. The exponents match `Core/TimeForms.lean`; the defect is the credit. Related to the
todo's audit leftover on TOTAL credit (l.2094), which does not name this.

**O5. `delta_rule_unroll`: EXACT on an algebraic unrolling.** *reader only*. q = e1, all k_s = e2 gives read 0. Python
ATTAINS marks both readings upper_only; the core has no such guard. The upper side also needs the contraction premise,
absent from `rests` (it is stated to the user by `_stated`). Fix: UPPER, contraction premise in `rests`.

**O6. `route_weight_change`: EXACT, reading is an upper bound.** *reader only*. s = (1,1) → (1+δ, 1+δ) gives Δw = 0;
so does k = 1. Every ATTAINS role is upper_only; `Credit.lean:232` still says `.exact`. Its identity is eps-free but
read on eps > 0 routes, and "selected-mean centering" is not stated there (rows should come out uncertified).

**O7. `flat_update_action`: EXACT only for inputs with a Θ(1) share in the update's row space; no premise on the
claim.** *reader only*. Lean: ‖y‖² = k²(‖x‖² − ‖x − Px‖²). Linear/grouped rows carry `ROW_SPACE_SHARE`; `shortconv`
reads the claim with no rows (root mechanism), harmless while taps do not scale.

**O8. Clamped L2 norm is credited to claims about `x / sqrt(S + eps)`.** *reader only*. `defn/normalise.py:75,110`
read `L2_NORM_OUTPUT` / `L2_NORM_BACKWARD` whether or not `clamp` is set; there is no clamp op in Lean. The bounds
hold by hand, so no exponent moves.

**O9. Unnormalised routes: `spread routing weights` is not a premise of `route_forward` / `route_backward_values`
rows.** *reader only*. Both read Σ_selected w² = k·(N^weight)² with weight = the all-member score RMS
(`defn/selection.py:78`). A biased top-1 picking a 1e-6 score breaks it. The user sees the premise; the certified
row (`.exact []`, `Credit.lean:228`) does not rest on it.

**O10. Norm backward at eps = 0 reads a per-row bound on aggregates with no premise on the row-energy spread.**
*reader only*. Rows with m = N^-2 at probability 1/N: E m ≈ 1, E[ms dx] ≈ N, rule reads N^0. Only "nonzero norm
rows" is stated; the mean-moment gradient premise is stated only when eps > 0.

**O11. `step_constants`: Gaussian-coordinate, gradient-independence and eps-negligible assumptions (module docstring
(1), (2), (6)) reach no `stated` list.** *reader only*. `conditional_on` is never logged; `ConstClaim.value` calls
only `_read_rests`. Todo l.1807 covers the forward-Gaussian part only.

**O12. `shortconv_window`: bridge `rule`, no conditions, but its random-taps term assumes uncorrelated taps
independent of the window.** *reader only*. Constant or tied taps violate it; exponent differs (K^1/2 vs K) only if
the kernel dim scales.

**O13. `normalized_residual_backward` (UPPER): Lean bounds ms(vjpBranch) by ms(rmsnormVjp …), not by ms(dy).**
*reader only*. The composition with `rms_norm_backward` is valid but only in prose; the `g + factor` reading also
needs ms h bounded below (transport premise).

Also, over-strong in the other direction (*reader only*): `sparse_aligned_sum` logs `regime=ALIGNED_MEMBERS` on a
Cauchy-Schwarz bound that holds without it.

## Wording

- `ATTAINED_SCAN_GRADIENT` text says the key/beta/decay gradients are bounded by "sqrt(2) times" the larger path;
  Lean's `dk² ≤ 2(write² + erase²)` gives 2× (write = 1, erase = −1).
- `sparse_rms` `used_by` names the grouped broadcast backward; only the route backward reads it.
- `step_function_space_sign` `used_by` names an engine reader; `sign_function_space` is called by a test only.
- `NORMALIZER_EPS` text says no rule reads the eps-free centred-change identity; `DWEIGHT` does.
- `roles.depth_tied_streams` cites `residual_depth_sums` for vanishing cross terms, which that claim assumes.

## Checked and clean

rates (4 evaluators equal the Lean recursions), monomial_exponent, round_nearest_stall, per_token_step0_backward
(`band_eps` equals the three inequalities), bounded_decay_forward, delta_rule_contraction / state_bound /
readout_moment / backward_*, route_normalizer, route_weights_split, selected_rms, routed_effective_positions,
act_softplus_*, route_flip, forced_response_near_identity, propagation_split (O33 items skipped), sde_steps,
sde_fixed_integrated_covariance, sde_horizon_response, sde_step_diffusion, weight_decay_equilibrium (exponents),
step_first_order_gain, quintic_divided_difference, the three sign_flip facts, sum_of_mean_plus_noise,
weighted_sum_vjp, sinkhorn_* (the eps = 0 fact is consumed only when the core reports `fixed`),
column_substochastic_transport, hyper_depth_sum_coherent, unit_rms_rescale, orthogonal_full_rank_rms,
aligned / independent_update_action, sign_update_coherence, newton_schulz_band (5 steps and coefficients match),
power_direction_bound and adam_first_step_pairing (beta predicates equal the Lean hypotheses at every endpoint),
adam_clock_bound's discharge branch, noncancel_correlated, mse_window, sinkhorn_column_sensitivity.

## What would settle the open points (needs a sandbox)

- S1: derive `mix(sinkhorn(eps=0), copies + deviation)` and print the delta row's premises.
- S2: measured first step on linear → sigmoid → LayerNorm → linear.
- S3, S5: certificate on one nGPT graph and on the untied mHC conformance graph.
- S4: `schedule(..., memory_clocks=MemoryClocks(H, ONE), betas=(0.9, 0.999))` and check `.assumes`.
- Several route / scan rows probably come out uncertified because `claimRests` demands premises the primitive states
  only conditionally (normaliser eps at eps = 0, selection bias without a bias, effective memory on undecayed scans):
  conservative, an instance of O36 per-read rests; a certificate on `moe_block` shows it.
