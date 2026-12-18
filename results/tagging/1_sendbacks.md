# Hypothesis send-backs: batches 1 and 2

Theorems are in `TensorEngine`. Grouped rows cover repeated occurrences. A missing key in
`side_premises` need not mean a missing user-facing premise; per-op activation families and
auxiliary conditional bounds are distinguished below.

## 1 — Calculus

Theorem | Hypothesis | Why
---|---|---
spectral_entry_scale_identity_holds | 0 ≤ t, t ≤ 1 (twice), tmin ≤ t | The scalar Newton–Schulz orbit bounds need a normalised input in the given interval. No check on t in the generic claim.
spectral_entry_scale_identity_holds | 0 < tmin (twice), lo ≤ growth^k tmin (twice), 0 ≤ tmin, tmin (√r smax + eps) ≤ s i | The lower band needs a threshold, sufficient iterations and the stated spectral cutoff. Flatness alone does not ensure these at fixed k.
max_norm_step_identity_holds | e : Fin w → Fin n; e : ∀ k, Fin (w k) → Fin n; k : Fin K | Data binders for column inclusions and the governing index, absent from some conclusions but referenced in the body.
max_norm_step_identity_holds | D is a (1 − γ)-maximiser on P in the k-ball | A guarantee about the chosen step, not just feasibility. The generic statement has no such premise; the implemented certificates depend on the step.
max_norm_step_identity_holds | 0 < μ and every nonzero line has norm ≥ μ (rows and columns) | Extra quantitative floor in the sharper damped bound. No uniform floor on nonzero lines is checked.
kronecker_singular_map_identity_holds | ∀ k, 0 < σ k | Strict positivity on the represented spectrum matters for inverse powers. A diagonal gradient can have zero singular values.
adam_step_bound_identity_holds | 0 < b2, b1² < b2 | The time-uniform corollary has stricter conditions than the finite-step domain; (0,0) is admitted.
adam_step_bound_identity_holds | 0 < gmin, ∀ t, gmin ≤ g t ≤ gmax | Persistent positive gradients are sufficient for the two-sided bound, not implied by attained magnitude or a damping floor.
adam_step_bound_scaling_holds | ADAM_BETAS (5) | Checked by calculus.check_betas, but the joint-domain test requires literal arrow syntax here.
shampoo_step_bound_identity_holds | ADAM_BETAS (5) | Same joint-domain test, on the identity.
adam_damping_scaling_holds | 0 ≤ b2, b2 < 1 | Same joint-domain test, on the scaling.
rotated_damping_identity_holds | ADAM_BETAS (5) | Same joint-domain test, on the fixed-basis bound.
adam_damping_identity_holds | 0 < eps | The small-gradient approximation divides by eps. EngineOptimizer._validate allows zero.
kronecker_damping_identity_holds | 0 < lam + ε | A zero eigenvalue with zero damping is not excluded by nonnegative eps.
rotated_rank_one_identity_holds | a ≠ 0 (twice), b ≠ 0, eps = 0 | A nonzero leading direction and the undamped support-count case are not guaranteed by the rotation.
rotated_rank_one_own_eigenbasis_sign_step_is_unit_rank_one_holds | a ≠ 0, b ≠ 0 | Unit vectors need nonzero gradient factors; no declared nonvanishing premise.
rotated_damping_identity_holds | a ≠ 0, b ≠ 0, 0 < ε | Neither the spread reduction nor the later-step reading guarantees nonzero factors or strictly positive eps.

Joint-domain test: `tests/test_calculus.py::test_each_claim_states_its_declared_beta_hypotheses_jointly_in_the_statement_reading_the_betas`.
ADAM_BETAS means 0 ≤ b1, b1 < 1, 0 ≤ b2, b2 < 1, and (0 < b2 or b1 = 0). Tagging those
occurrences would need a coordinated test change; the other occurrences are tagged.

## 2 — Elementwise

Theorem | Hypothesis | Why
---|---|---
mul_forward_identity_holds | IndepFun X Y | No premise declares independence. Even independent projections can share a random input norm; uncorrelated entries are insufficient.
add_forward_identity_holds | E[XY] = 0; E[X] = 0 | Exact variance addition and the offset identity need these equalities. Noncancellation is weaker and the offset condition is lower-only.
residual_forward_identity_holds | E[b l · b l′] = 0 for l ≠ l′ | Mean-zero writes alone do not rule out correlations across layers.
lerp_forward_identity_holds | E[XY] = 0 | Needed for the exact identity, not for the separate deterministic upper bound. No declared premise.
act_bounded_forward_identity_holds | all entries in [−R,R]; R ≤ 3 | RMS control is not a uniform range bound. The hard-swish lower estimate also needs its specific threshold.
act_sigmoid_forward_identity_holds | all entries in [−R,R]; meanSquare x ≤ M | Distinct input range and moment bounds. The stated exponent requirement supplies no numeric R or M.
act_exp_forward_identity_holds | all entries in [−R,R] | Bounded-input-range family at the op, not a side key; persistence through training is assumed.
act_exp_lipschitz_identity_holds | both x and x+d in [−R,R] | Same family; the init range does not certify the changed input.
act_exp_backward_identity_holds | all entries in [−R,R] | Same family; no side key.
act_exp_subgaussian_forward_identity_holds | MGF bounds at ±2 | Per-op subgaussian_input states these, not listed in side_premises. Integrability alone gives no such bounds.
act_exp_subgaussian_change_identity_holds | MGF bounds at ±4 on x and x+d, 0 ≤ k, fourth moment ≤ k² times squared second moment | Same per-op family; no side key for the exponential moments or the kurtosis bound.
act_exp_subgaussian_backward_identity_holds | MGF bounds at ±2 | Same per-op family. Gradient independence does not bound the input law.
act_exp_nonpositive_forward_identity_holds | meanSquare x ≤ M | The graph decides the sign, not the moment bound; nonpositive_input is per-op.
act_exp_nonpositive_backward_identity_holds | E[x²] ≤ M | Same distinction for the per-entry law.
act_gaussian_moments_identity_holds | v : NNReal | Data binder with a nonnegativity proof, used in the body.
act_backward_adjoint_identity_holds | x ≠ 0 (ReLU, abs, leaky ReLU), x outside {0,6} (ReLU6), x outside {−3,3} (hard-swish, hard-sigmoid), exp(−5 sigmoid x) ≠ 1 − 2⁻²⁴ (bounded decay) | Classical derivatives only off the kinks; executed inputs may hit them. The separate VJP bounds do not require these exclusions.

## 2 — RouteFlips

The `route_flip_identity_holds` conjunction inherits the send-backs of `route_change_split_identity_holds`,
`route_flip_rms_identity_holds` and `route_flip_probability_identity_holds`. Its margin and uncorrelated-member
readings do not discharge the full auxiliary hypotheses, especially the lower bounds the rule does not read.

Theorem | Hypothesis | Why
---|---|---
route_change_split_identity_holds | i ∈ A, j ∉ A in the TopK conclusion | Membership guards arise by unfolding RouteFlips.TopK in Proofs/RouteFlips/Gate.lean; not binders in the claim string.
route_change_split_identity_holds | common scores ≥ z; 0 ≤ B0 and common scores ≤ z + B0 | Extra score restrictions for the tie-weight bounds, not guaranteed by the tie alone.
route_flip_rms_identity_holds | hjlo, hjhi, hlo, hhi | Nonnegative conditional jump scales with two moment bounds; no declared jump law.
route_flip_rms_identity_holds | hjD | Generic absolute jump envelope; not stipulated for arbitrary j and D.
route_flip_rms_identity_holds | hspan, hgram, hLam and their repeated forms on G | Score spans and two-sided Gram bounds with a nonnegative upper constant are not implied by uncorrelated members. The lower bound can fail by dimension.
route_flip_rms_identity_holds | hjLower, hjUpper, hon | Nonnegative bounds and a pointwise jump bracket on every flipping token are not checked.
route_flip_probability_identity_holds | hA, hB (both strict selections, twice), hnoTie | Strict or almost-sure cutoff separation is stronger than returning a top-k set.
route_flip_probability_identity_holds | hτ, hr, hC, ha, hq, hscale (twice) | Positive scales, nonnegative conditional factor and the small-gap regime are not enforced by the margin exponent.
route_flip_probability_identity_holds | hgapLower, hgapUpper, hflipUpper, hwitnessFlip, hconditional | No side premise on this claim for the gap power law, event inclusions or favorable-event probability. The executed corollary likewise assumes both gap bounds and the favorable-event conditions.
route_flip_identity_holds | S : X → ι in the distance bound | Data binder used in the hypotheses but absent from the conclusion; renaming requires body edits.
route_flip_identity_holds | local constancy of S off K (twice) | Generic selection regularity; the executed top-k instance proves its own case, not the assertion for arbitrary S and K.
route_two_scale_identity_holds | i ∈ S, j ∉ S (twice) | As for TopK, these arise inside the shared StrictTopK predicate, outside the claim string.
route_two_scale_identity_holds | hw, hlex, hc, hρ, hm; hδ, hlex, hb, hR, h0, h1 | The qualitative two-scale reading gives no finite bounds on the coefficients and remainder or quantitative gap dominance. The first conjunct even allows arbitrarily many levels.
