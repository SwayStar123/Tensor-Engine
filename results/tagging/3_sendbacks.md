# Hypothesis send-backs: batches 3 and 4

Each row lists the remaining conditions, grouping repeats. Names without a suffix denote `<name>_identity_holds`.
A missing premise means no matching key on the guarded sides, not necessarily a missing check in all engine paths.
Some conditions are only for sharpness examples or special cases.

## 3

Theorem | Hypothesis | Why
---|---|---
weighted_sum_coherent | every weighted term equals u | Coherence at scale does not give termwise equality in Cauchy–Schwarz.
coefficient_gradient | zero off-diagonal products in expectation, centered noise, common second moment | Independence of g from the vector does not impose these within-vector moments.
sinkhorn_executed | K entries comparable by κ; A nonnegative | Bounded logits alone do not identify arbitrary K or A with an exponentiated score matrix.
hyper_stream_deviation | nonnegative δ, M entries ≥ δ, column masses between 1−ηHi and 1−ηLo | Needs certified mixing bounds for this M; no matching premise for the margins.
column_substochastic_transport | P, Q nonnegative | Arbitrary product factors with bounded column sums need not be nonnegative.
hyper_depth_bound | α ≥ 1/2 or α < 1/2; cs ≠ 0 | Separate depth regimes and nonzero divergence witness, no premise for the exponents or amplitude.
delta_rule_state_bound | a ≥ 0, A contracts at a, writes bounded by b, a < 1 or a ≤ 1 | Effective memory does not certify these pointwise hypotheses for generic operators and writes.
delta_rule_readout_moment | off-diagonal score moments vanish | Attainment of the CLT order is weaker than exact orthogonality.
delta_rule_shared_projection | factorized fourth moments, nonnegative weights, unit vectors | No premise gives independent projections, the sign of arbitrary weights or exact normalization.
delta_rule_self_read | e = 1 and β‖k‖² = 1 | Optional erasure and exact replacement are not automatic for a scan.
delta_rule_decay_weights_scaling_holds | B > 0 and the two geometric bounds on S₁ and S₂ | A horizon bound does not certify positive amplitude or the two sums for arbitrary inputs.
delta_rule_state_cap | unit or nonexpanding α; C ≥ 0 and 0 ≤ β ≤ Cθ; constant β and key energy; orthogonal values of common second moment ν², ν² ≥ 0 | A horizon estimate does not give these per-step restrictions or the value law.
delta_rule_state_cap_scaling_holds | dk ≤ K N^g | No explicit width-growth witness for this normalization.
shortconv_window | tap orthogonality, common second moment, independence from window | The primitive has TAP_INDEPENDENCE but the theorem's claim has no corresponding side key.
lipschitz_composition | nonnegative L, Lipschitz bounds for f and u, image inclusion | Generic map bounds and domain compatibility need certification; they are not regularity of all ops.
lipschitz_growth_algebra | eventual signs, power envelopes, log growth limits (finite or infinite), cap by C | Generic functions need these growth assumptions. Exponent arithmetic does not check the underlying growth laws; see lipschitz_growth.ASSUMED.
lipschitz_residual_product | nonnegative c; positive ε,a,A,γ; truncated-sum lower bound; growth bounds on counts and uniform upper/lower bounds on block terms; d + e < 0 | The O(1)-sum premise does not imply these other regimes. The exponent branch also admits equality, not strict negativity.
lipschitz_stack_recurrence | a ≥ 0, upper/lower recurrence inequalities, a ≥ 1, b and x₀ nonnegative | No matching premise for the comparison recurrences and sign restrictions.
contract_self_diagonal | common second and cross moments, common fourth moments, factorized squared entries, nonnegative factor | Self-contraction alone gives none of these restrictions.
contract_backward_keys, contract_backward_queries | orthogonal, centered, equal-variance operand noise | Independence from the score gradient is not an across-position law.
softmax_derivative | probabilities equal c on the gradient support; p·dP = 0 | Spread does not imply either equality.
attend_backward_values | orthogonal, centered, equal-variance gradient noise | Independence from weights does not give these moments.
attend_backward_probs | orthogonal, centered, equal-variance value noise | Independence from the output gradient does not give these moments.
norm_sign_equivariant, norm_sign_equivariant_rms_sign_equivariant_holds, norm_sign_equivariant_l2_sign_equivariant_holds | permutations σ | Used data bundles: Equiv carries inverse laws, not an engine premise.

Additional `bundle@-` data binders (left unnamed by the tagging scheme per the brief):

Theorem | Hypothesis | Why
---|---|---
delta_rule_state_bound | A : ℕ → E → E, w : ℕ → E | Operator and writes in the recurrence, not a proof.
contract_self_diagonal | q : Fin T | Row index used in the statement.

## 4

Theorem | Hypothesis | Why
---|---|---
sde_gradient_noise | independent centered samples of common second moment | No side premise excludes correlations or heterogeneous noise.
sde_step_diffusion | absolute geometric ratio below one | Linear response need not give this particular summable geometric series.
gradient_noise_scale | exact quadratic loss, independent centered examples with common covariance, c > 0, T ≥ 0, positive Δ, pmax and Bn | Neither the model, noise law nor curvature and progress signs have matching premises.
weight_decay_equilibrium | tangent constant-norm updates, restrictions on η·wd, positive η,U,r₀ and ηU < r₀, initial orthogonality, stationary lag products, normalized bounded ρ, stable a, geometric ρ and bounds on r and ar | Equilibrium at scale does not impose these exact dynamical, stability or correlation conditions.
step_gaussian_atoms | NNReal variance v; v ≠ 0 | Used subtype data; a Gaussian at the predicted moment need not be nondegenerate.
step_gain_gaussian | standard Gaussian noise | No side premise for the law.
step_function_space_sign | positive σ, nonzero squared norm of l, independent standard Gaussian rows | No premise for nondegeneracy or the noise law.
step_norm_mean | standard Gaussian noise, K = 1, σ ≠ 0 | Scalar special case, sign restriction and law not declared.
softmax_backward_second_moment, sink_softmax_backward_second_moment | uncorrelated dP of common second moment | No side premise.
weighted_sum_fourth_moment | independent centered standardized v with common fourth moment | No side premise.
step_function_space_coherent | independent Gaussian rows, nonzero position variance, measurable unit-bounded s, structured second moments of W | A ratio-of-expectations reading does not give the noise or covariance law, or certify a generic transform.
readout_coherence | independent Gaussian rows and symmetric A | Coherence ratios do not give the Wishart inputs.
block_softmax_weights | score range bounded by 2M | Pooling and feature spread are distinct premises; no single key identifies which guards this reading.
convex_mean_plus_noise | common variance | Uncorrelated copies alone do not give equality of variances.
keymask_restriction | V nonempty | The restriction identity allows empty masks; a nonempty normalization needs a separate guarantee.
keymask_hidden_diagonal | W covariance pattern, independence, centering, common second and fourth moments, same vs distinct ids | A shared-input Gram at scale does not imply an exact draw law or decide equality of ids.
linear_init_forward | W entries orthogonal with common second moment | Row/input independence alone does not give this law.
linear_init_coherent | W orthogonality and second/fourth moments, factorized squares, centered z | The own-row decomposition does not state these moments.
linear_zero_init_grown | orthogonal or identical directions; orthogonal, centered, common-variance noise | One update's structure and scale do not give the exact extremal cases or noise law.
linear_lookup_rows | injective ids | Repeated ids are possible; no premise limits this to position indices.
linear_lookup_rows_scaling_holds | share or one-use power bound | The encoding law is not a premise on this claim.
linear_backward_random | W orthogonality and common second moment; independence from g | Backward independence states CLT order with a possible Z-dot term, weaker than exact independence.
grouped_member_sum | each gradient centered at the same μ | Uncorrelated copies need not share the same mean.
route_weight_change | both selected sums strictly positive | Centering does not establish positivity of either denominator.
route_weights_split | NNReal variance s and independent Gaussian values | Used subtype; the descent exponent does not require the exact Gaussian example.
sparse_aligned_sum | identical active terms | Alignment does not force equality of magnitudes.
act_softplus_lipschitz_scaling_holds | deterministic straddling fraction bounded by K times mean-square change | Rare straddles is in expectation, not pointwise.
act_softplus_backward | x ≠ 20 | No premise excludes an atom at the executed threshold.
independent_update_action | independent centered entries of common variance, independent of X | Scale attainment does not state this law.
sign_update_coherence | NNReal v and v ≠ 0 | Used subtype; nondegenerate total gradient does not exclude zero residual variance.
sign_update_coherence_scaling_holds | N^(−p) ≤ 1 | The coherence relationship alone does not certify this count bound.
rms_norm_output_nonuniform | positive input mean square | Zero rows are not excluded by nonnegative eps.
rms_norm_backward, l2_norm_backward | positive denominator; c ≥ 0 and upper bound on squared alignment | eps may vanish; no declared angle bound.
rms_norm_backward_adjoint, l2_norm_backward_adjoint | positive denominator | Zero row with eps = 0 is not excluded.
layer_norm_backward | positive centered denominator and bound on projection onto constant and centered input | A constant row with eps = 0 is possible; no declared alignment bound.
layer_norm_backward_adjoint | positive centered denominator | eps may vanish on constant rows.
orthogonal_full_rank_rms | r = min(m,n) | Orthonormal factors do not imply full rank.
balanced_unit_rows | nonzero row energy | Thresholding can zero rows.
qk_clip | η positive or nonnegative, τ > 0, M > 0 | ScoreClip accepts τ without a positivity check, and a zero score maximum is possible.
qk_clip_scaling_holds | positive C and τ | No positive amplitude or threshold premise.
dropout_forward, dropout_noise, dropout_noise_sum, dropout_fresh_pair | q > 0 | Dropout.dropout checks the base p only. defn.mask.probability(0.5, 1e9) rounds to 1.0, so execution can have q = 0.
dropout_noise_sum | pairwise independent masks and mask vector independent of weights and inputs | No fresh-masks premise on this particular claim.

Additional `bundle@-` data binders:

Theorem | Hypothesis | Why
---|---|---
weight_decay_equilibrium | W, u : ℕ → E | Weight and update paths, not proofs.
step_function_space_sign | v : Fin V | Coordinate index.
block_softmax_weights, sink_softmax_normalisation | _k : Fin n | A slot witness restricts n even though unused.
linear_zero_init_grown | i : Fin m | Output index.
linear_lookup_rows | ids : Fin U → Fin V | The lookup data itself.
