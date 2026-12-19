# Batches 21–22: untagged hypotheses

Each row groups related binders of one theorem. Counts are occurrences in the Lean dump, including binders exposed by unfolding a conclusion. No premise was added. The dump counts 244 remaining occurrences in batch 21 and 110 in batch 22.

## ProgramsAS

Theorem | Hypothesis | Count | Why
---|---|---:|---
`as_rate_ideals_identity_holds` | a n ≤ 1 for all n; InvSqRate a; I a | 3 | The rate comparisons require a range bound and membership hypotheses on an arbitrary sequence.
`as_rate_ideals_identity_holds` | I : (ℕ → ENNReal) → Prop | 1 | Used rate predicate over a restricted domain; renaming changes the body.
`as_rate_ideals_identity_holds` | a : ℕ → ENNReal | 1 | Used data in the extended nonnegative reals.
`as_coupling_identity_holds` | summable ε-deviation probabilities for all ε > 0 | 1 | A convergence-rate assumption, not mere measurability.
`netsor_general_master_as_identity_holds` | P.map (W n) = matsLaw … n for every n | 1 | Requires the specific iid Gaussian array law, not just a probability space.
`netsor_general_master_as_identity_holds` | PseudoLipschitz for each φ k and for ψ | 2 | Arbitrary program and test functions need not satisfy the growth bounds.
`netsor_bplike_master_as_identity_holds` | P.map (W n) = matsLaw … n for every n | 1 | Requires the specific iid Gaussian array law, not just a probability space.
`netsor_bplike_master_as_identity_holds` | PseudoLipschitz for each φ k and for ψ | 2 | Arbitrary program and test functions need not satisfy the growth bounds.
`netsor_bplike_master_as_identity_holds` | BPLike mat tr φ rd K | 1 | Readout orientation and flip parity are restrictions on the program.
`netsor_bplike_witness_identity_holds` | BPLike: k < K and readout flag true, for both witnesses | 4 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`netsor_moment_master_rate_identity_holds` | P.map (W n) = matsLaw … n for every n | 1 | Requires the specific iid Gaussian array law, not just a probability space.
`netsor_moment_master_rate_identity_holds` | JointPL φ; JointPL ψ | 2 | Joint pseudo-Lipschitz bounds are not automatic for arbitrary programs.
`netsor_moment_master_rate_identity_holds` | RankStableI at I and at SummableRate | 2 | Zero-pivot stability is an additional probabilistic assumption.
`netsor_moment_master_rate_identity_holds` | PseudoLipschitz f (rate and a.s.) | 2 | Generic test-function regularity has no declared premise.
`netsor_moment_master_rate_identity_holds` | I : (ℕ → ENNReal) → Prop | 1 | Used rate predicate over a restricted domain; renaming changes the body.
`netsor_moment_master_stable_as_identity_holds` | P.map (W n) = matsLaw … n for every n | 1 | Requires the specific iid Gaussian array law, not just a probability space.
`netsor_moment_master_stable_as_identity_holds` | StableLipAt for φ and ψ at their limit inputs | 2 | Local regularity and growth at the limit are not guaranteed.
`netsor_moment_master_stable_as_identity_holds` | PseudoLipschitz f (rate and a.s.) | 2 | Generic test-function regularity has no declared premise.
`netsor_moment_master_complete_identity_holds` | P.map (W n) = matsLaw … n for every n | 1 | Requires the specific iid Gaussian array law, not just a probability space.
`netsor_moment_master_complete_identity_holds` | JointPL φ; JointPL ψ | 2 | Joint pseudo-Lipschitz bounds are not automatic for arbitrary programs.
`netsor_moment_master_complete_identity_holds` | PseudoLipschitz for f and joint h, each for the rate and a.s. | 4 | Generic test functions need not meet these growth bounds.
`netsor_moment_norm_complete_identity_holds` | JointPL φ; JointPL ψ | 2 | Joint pseudo-Lipschitz bounds are not automatic for arbitrary programs.
`netsor_rank_stability_rate_identity_holds` | JointPL φ; JointPL ψ | 2 | Joint pseudo-Lipschitz bounds are not automatic for arbitrary programs.
`netsor_rank_stability_rate_identity_holds` | NonDegenerateG; DegMomentFree; MomentFree; RankStableI | 4 | Separate sufficient conditions on pivots, moment dependence and rank, none declared.
`netsor_rank_stability_rate_identity_holds` | RankStableG/I (×4): u < j, j < K, mat u = mat j, zero limit pivot | 16 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`netsor_rank_stability_rate_identity_holds` | I : (ℕ → ENNReal) → Prop | 1 | Used rate predicate over a restricted domain; renaming changes the body.
`netsor_asrankstab_bridge_identity_holds` | P.map (W n) = matsLaw … n for every n | 1 | Requires the specific iid Gaussian array law, not just a probability space.
`netsor_asrankstab_bridge_identity_holds` | JointPL φ; JointPL ψ | 2 | Joint pseudo-Lipschitz bounds are not automatic for arbitrary programs.
`netsor_asrankstab_bridge_identity_holds` | RankStableG/I (×3): u < j, j < K, mat u = mat j, zero limit pivot | 12 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`netsor_asrankstab_bridge_identity_holds` | YangRankStable (arbitrary and product couplings); YangRankStableCond (product) | 3 | Eventual rank equality, even conditional on Gram convergence, is not guaranteed.
`netsor_asrankstab_witness_identity_holds` | RankStableG/I (×2): u < j, j < K, mat u = mat j, zero limit pivot | 8 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`netsor_asrankstab_witness_identity_holds` | YangRankStable and conditional variant: u < K and same-class subset condition twice; a.s. Gram convergence once | 5 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`netsor_mlp_sgd_step_rate_identity_holds` | P.map (W n) = matsLaw … n for every n | 1 | Requires the specific iid Gaussian array law, not just a probability space.
`netsor_mlp_sgd_step_rate_identity_holds` | PseudoLipschitz f (rate and a.s.) | 2 | Generic test-function regularity has no declared premise.
`netsor_mlp_sgd_step_rate_identity_holds` | act and dact each nonzero somewhere; dl 0 ≠ 0 | 3 | Nondegeneracy excludes allowed functions and losses.
`netsor_mlp_sgd_step_rate_identity_holds` | Lip act, Lip dact, Lip dl | 3 | No general Lipschitz guarantee for activations, derivatives and loss derivatives.
`netsor_mlp_t_steps_as_identity_holds` | P.map (W n) = matsLaw … n for every n | 1 | Requires the specific iid Gaussian array law, not just a probability space.
`netsor_mlp_t_steps_as_identity_holds` | PseudoLipschitz f (rate and a.s.) | 2 | Generic test-function regularity has no declared premise.
`netsor_mlp_t_steps_as_identity_holds` | Lip act, Lip dact, Lip dl | 3 | No general Lipschitz guarantee for activations, derivatives and loss derivatives.
`netsor_mlp_t_steps_as_identity_holds` | η ≠ 0; act injective; dact nowhere zero and nonconstant; dl nowhere zero; act bounded | 6 | Learning-rate and function restrictions are not declared or enforced.
`netsor_mlp_sgd_step_free_as_identity_holds` | P.map (W n) = matsLaw … n for every n | 1 | Requires the specific iid Gaussian array law, not just a probability space.
`netsor_mlp_sgd_step_free_as_identity_holds` | PseudoLipschitz f (rate and a.s.) | 2 | Generic test-function regularity has no declared premise.
`netsor_mlp_sgd_step_free_as_identity_holds` | Lip act, Lip dact, Lip dl | 3 | No general Lipschitz guarantee for activations, derivatives and loss derivatives.
`netsor_mlp_sgd_step_free_as_identity_holds` | uniform bound on dact | 1 | No bound for an arbitrary derivative.
`netsor_mlp_t_steps_free_as_identity_holds` | P.map (W n) = matsLaw … n for every n | 1 | Requires the specific iid Gaussian array law, not just a probability space.
`netsor_mlp_t_steps_free_as_identity_holds` | PseudoLipschitz f (rate and a.s.) | 2 | Generic test-function regularity has no declared premise.
`netsor_mlp_t_steps_free_as_identity_holds` | Lip act, Lip dact, Lip dl | 3 | No general Lipschitz guarantee for activations, derivatives and loss derivatives.
`netsor_mlp_t_steps_free_as_identity_holds` | uniform bound on dact | 1 | No bound for an arbitrary derivative.
`netsor_mlp_t_steps_executed_as_identity_holds` | P.map (Θ n) = netLawD 2 n for every n | 1 | Requires iid Gaussian network initialization.
`netsor_mlp_t_steps_executed_as_identity_holds` | Lip act, Lip dact, Lip dl | 3 | No general Lipschitz guarantee for activations, derivatives and loss derivatives.
`netsor_mlp_t_steps_executed_as_identity_holds` | η ≠ 0; act injective; dact nowhere zero and nonconstant; dl nowhere zero; act bounded | 6 | Learning-rate and function restrictions are not declared or enforced.
`netsor_mlp_t_steps_executed_free_as_identity_holds` | P.map (Θ n) = netLawD 2 n for every n | 1 | Requires iid Gaussian network initialization.
`netsor_mlp_t_steps_executed_free_as_identity_holds` | Lip act, Lip dact, Lip dl | 3 | No general Lipschitz guarantee for activations, derivatives and loss derivatives.
`netsor_mlp_t_steps_executed_free_as_identity_holds` | uniform bound on dact | 1 | No bound for an arbitrary derivative.
`netsor_mlp_tanh_logistic_as_identity_holds` | P.map (Θ n) = netLawD 2 n for every n | 1 | Requires iid Gaussian network initialization.
`netsor_mlp_step_executed_free_as_identity_holds` | P.map (Θ n) = netLawD 2 n for every n | 1 | Requires iid Gaussian network initialization.
`netsor_mlp_step_executed_free_as_identity_holds` | Lip act, Lip dact, Lip dl | 3 | No general Lipschitz guarantee for activations, derivatives and loss derivatives.
`netsor_mlp_step_executed_free_as_identity_holds` | uniform bound on dact | 1 | No bound for an arbitrary derivative.
`rank_stability_witness_identity_holds` | RankStableG/I (×1): u < j, j < K, mat u = mat j, zero limit pivot | 4 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`block_master_rate_identity_holds` | S : Blocks.Spec D | 1 | Used bundle. Prop fields: hD (positive D), hO and hI (channel sizes ≤ D), lab_inj (distinct valid blocks get distinct labels).
`block_master_rate_identity_holds` | BlockPL S; pseudo-Lipschitz blockFlat f twice | 3 | Block maps and test functions need not satisfy growth bounds.
`block_master_rate_identity_holds` | BlockMomentFree S ∨ RankStableI … at I and SummableRate | 2 | Requires absence of moment feedback or a rank condition.
`block_master_rate_identity_holds` | P.map (W m) = denseLaw S m | 1 | Requires the specific block draw law.
`block_master_rate_identity_holds` | I : (ℕ → ENNReal) → Prop | 1 | Used rate predicate over a restricted domain; renaming changes the body.
`block_master_rate_identity_holds` | W : ∀ m, Ω → Blocks.DIdx S m → ℝ | 1 | Used bundle@- with a domain depending on the proof-bearing Spec.
`netsor_initial_vectors_identity_holds` | PseudoLipschitz for f and joint h, each for the rate and a.s. | 4 | Generic test functions need not meet these growth bounds.
`netsor_initial_vectors_identity_holds` | P.map (q n) = ivLaw M n μ S | 1 | Specific initial vector and matrix law, not generic coupling.
`netsor_initial_vectors_identity_holds` | JointPLV φ and ψ | 2 | Joint pseudo-Lipschitz bounds are not automatic.
`netsor_initial_vectors_identity_holds` | mat : ℕ → Fin M | 1 | Used in some but not all conjuncts; the binder requires an index in Fin M.
`netsor_bplike_inputs_identity_holds` | PseudoLipschitz f (rate and a.s.) | 2 | Generic test-function regularity has no declared premise.
`netsor_bplike_inputs_identity_holds` | P.map (q n) = ivLaw M n μ S | 1 | Specific initial vector and matrix law, not generic coupling.
`netsor_bplike_inputs_identity_holds` | PseudoLipschitz for φ; PSD S; zero readout means; zero cross-covariances; BPLikeV | 5 | Program regularity, covariance, centering and flip symmetry need explicit hypotheses.
`netsor_bplike_inputs_identity_holds` | I : (ℕ → ENNReal) → Prop | 1 | Used rate predicate over a restricted domain; renaming changes the body.
`netsor_bplike_inputs_identity_holds` | tr k = false for every k | 1 | The forward-only case restricts instruction orientation; no premise or decision names it.
`netsor_bplike_inputs_identity_holds` | k < K inside BPLikeV | 1 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`netsor_initial_scalars_identity_holds` | P.map (W n) = matsLaw … n for every n | 1 | Requires the specific iid Gaussian array law, not just a probability space.
`netsor_initial_scalars_identity_holds` | StableLipAt for φ and ψ at their limit inputs | 2 | Local regularity and growth at the limit are not guaranteed.
`netsor_initial_scalars_identity_holds` | Tendsto c atTop (nhds c₀) | 1 | Requires convergence of the initial scalars.
`netsor_initial_scalars_identity_holds` | PseudoLipschitz f (rate and a.s.) | 2 | Generic test-function regularity has no declared premise.
`netsor_initial_scalars_identity_holds` | I : (ℕ → ENNReal) → Prop | 1 | Used rate predicate over a restricted domain; renaming changes the body.
`netsor_initial_scalars_identity_holds` | PseudoLipschitz (g k) L q | 1 | The scalar-product example still needs a regularity bound on g.

## Positivity

Theorem | Hypothesis | Count | Why
---|---|---:|---
`noncancel_correlated_identity_holds` | 0 ≤ ρ; E[XY] ≥ −ρ√(E[X²]E[Y²]); ρ ≤ 1 twice | 4 | No declared correlation floor or range.
`noncancel_correlated_scaling_holds` | ρ ≤ 1 | 1 | Nonnegative lower-bound coefficient is not enforced.
`centred_sum_noncancel_identity_holds` | E[AB] = 0; E abs(A+B) = E abs(A−B) | 2 | Orthogonality and symmetry of the absolute moments are not implied by integrability.
`noncancel_strict_dominance_identity_holds` | 4 E[Y²] ≤ E[X²]; 4 ms(y) ≤ ms(x) | 2 | Neither expected nor realized dominance is guaranteed.
`noncancel_strict_dominance_scaling_holds` | a > 0; b ≥ 0; e′ < e | 3 | Coefficient signs and strict exponent ordering lack a declared premise.
`rms_norm_output_lower_identity_holds` | positive row statistic; eps ≤ that statistic | 2 | A nonnegative epsilon neither excludes zero rows nor limits attenuation.
`rms_norm_output_lower_scaling_holds` | c > 0; eps > 0; ξ < 0; N ≤ (c/eps)^(−1/(2ξ)) | 4 | Positive constants, decreasing scale and the pre-crossover regime are not enforced.
`l2_norm_output_lower_identity_holds` | positive row statistic; eps ≤ that statistic | 2 | A nonnegative epsilon neither excludes zero rows nor limits attenuation.
`rms_norm_backward_lower_init_identity_holds` | row statistic + eps > 0; E[uᵢuⱼ] = 0 off diagonal; E[uⱼ²] = s² for all j | 3 | Zero denominators are not excluded by eps ≥ 0; isotropic cotangent moments need a law.
`rms_norm_backward_lower_init_identity_holds` | eps > 0 | 1 | Norm.norm permits zero.
`layer_norm_backward_lower_init_identity_holds` | row statistic + eps > 0; E[uᵢuⱼ] = 0 off diagonal; E[uⱼ²] = s² for all j | 3 | Zero denominators are not excluded by eps ≥ 0; isotropic cotangent moments need a law.
`l2_norm_backward_lower_init_identity_holds` | row statistic + eps > 0; E[uᵢuⱼ] = 0 off diagonal; E[uⱼ²] = s² for all j | 3 | Zero denominators are not excluded by eps ≥ 0; isotropic cotangent moments need a law.
`attend_noise_lower_identity_holds` | ξ pairwise orthogonal, centered, with common second moment s² | 3 | Gradient independence does not impose these value-noise moments.
`attend_noise_lower_identity_holds` | q : Fin T | 1 | The first conjunct does not use this index; the causal-row conjunct does. Renaming changes the body.
`softmax_backward_lower_init_identity_holds` | off-diagonal E[vⱼvₖ] = 0; common E[vₖ²] = s² | 2 | An isotropic second moment is not guaranteed.
`softmax_backward_lower_init_identity_holds` | 0 < q.val | 1 | The first causal row has only one visible key and violates this condition.
`contract_self_lower_identity_holds` | E[x_qc²] = s² for all c | 1 | Common second moments across channels are not automatic.
`lerp_lower_identity_holds` | E[XY] = 0; abs(w) ≤ 1/2 | 2 | Orthogonality and the weight range are not enforced.
`mul_lower_glu_identity_holds` | independent entries within both rows; independence between rows; both centered; common second moments s₁² and s₂² within each row | 7 | Requires joint weight-law hypotheses beyond finite second moments.
`gaussian_layer_kurtosis_identity_holds` | lo > 0; lo ≤ ‖x‖² ≤ hi everywhere (two bounds) | 3 | Uniform positive lower and finite upper input energy are not guaranteed.
`normalized_residual_forward_lower_identity_holds` | a > 0; a ≤ 1 − 4 eps; branch and initial mean squares ≥ a; scaled cross term ≤ a/4 | 5 | Uniform energy floors and a correlation cap are not consequences of the update.

## AttentionAdam

Theorem | Hypothesis | Count | Why
---|---|---:|---
`attention_adam_rank_s_outer_identity_holds` | β₂ > 0; ε > 0 | 2 | Adam checks allow zero (in particular β₁ = β₂ = 0); strict positivity is stronger.
`attention_adam_rank_s_outer_regular_identity_holds` | β₂ > 0; ε > 0 | 2 | Adam checks allow zero (in particular β₁ = β₂ = 0); strict positivity is stronger.
`attention_adam_matrix_invariant_identity_holds` | β₂ > 0; ε > 0 | 2 | Adam checks allow zero (in particular β₁ = β₂ = 0); strict positivity is stronger.
`attention_adam_run_executed_identity_holds` | β₂ > 0; every per-matrix eps > 0 | 2 | Nonnegative beta and epsilon domains do not ensure strict positivity.
`attention_adam_weights_rank_s_identity_holds` | β₂ > 0; every per-matrix eps > 0 | 2 | Nonnegative beta and epsilon domains do not ensure strict positivity.
`attention_adam_outer_consistent_identity_holds` | AsNet.Reg c | 1 | Bundles dl (Lipschitz losses’ derivatives), β₂pos, β₂lt, εpos. Only β₂lt follows from check_betas.
`attention_adam_outer_consistent_identity_holds` | Consistent: matching forward/backward instruction and transpose flag | 1 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`attention_adam_outer_consistent_identity_holds` | x : Fin (t * (net c).oP k) → ℝ | 1 | Used bundle@- inside the shared Consistent definition, not a local hypothesis.
`attention_adam_limit_identity_holds` | AsNet.Reg c | 1 | Bundles dl (Lipschitz losses’ derivatives), β₂pos, β₂lt, εpos. Only β₂lt follows from check_betas.
`attention_adam_limit_identity_holds` | positive tolerance in ToConst (outputs, scores, weights, backward signal) | 4 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`attention_adam_avg_limit_identity_holds` | AsNet.Reg c | 1 | Bundles dl (Lipschitz losses’ derivatives), β₂pos, β₂lt, εpos. Only β₂lt follows from check_betas.
`attention_adam_avg_limit_identity_holds` | positive tolerance in ToConst | 1 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`attention_adam_avg_limit_identity_holds` | PseudoLipschitz f L 1 | 1 | The test-function bound is not guaranteed for arbitrary f.
`attention_adam_step1_output_sign_identity_holds` | AsNet.Reg c | 1 | Bundles dl (Lipschitz losses’ derivatives), β₂pos, β₂lt, εpos. Only β₂lt follows from check_betas.
`attention_adam_step1_output_sign_identity_holds` | LinearIndependent ℝ c.x; η⟨x₀,kTok⟩ ≠ 0 | 2 | Token independence and a nonvanishing pairing are not enforced.
`attention_adam_step1_pivot_vanishes_identity_holds` | AsNet.Reg c | 1 | Bundles dl (Lipschitz losses’ derivatives), β₂pos, β₂lt, εpos. Only β₂lt follows from check_betas.

## AttentionLimit

Theorem | Hypothesis | Count | Why
---|---|---:|---
`attention_t_steps_executed_identity_holds` | Ws : Programs.Idx (nMat (numbering S d T) 4) n → ℝ | 1 | Used bundle@- with a program-dependent index domain.
`attention_t_steps_executed_identity_holds` | q : Fin S | 1 | The output conjunct does not use this index; the score conjunct does. Renaming changes the body.
`attention_backward_is_gradient_identity_holds` | HasDerivAt (ℓ p) (dl p f) f for all p,f | 1 | Requires differentiability everywhere, not just naming a backward function.
`attention_limit_identity_holds` | PseudoLipschitz f L 1 | 1 | The test-function bound is not guaranteed for arbitrary f.
`attention_limit_identity_holds` | Lip (dl p) at all positions | 1 | Loss derivatives need not be Lipschitz.
`attention_limit_identity_holds` | f : (Fin (nIns (numbering S d T)) → ℝ) → ℝ | 1 | Used bundle@- with a program-dependent test domain.
`attention_t_steps_limit_identity_holds` | Lip (dl p) at all positions | 1 | Loss derivatives need not be Lipschitz.
`attention_t_steps_limit_identity_holds` | positive tolerance in CvP (×4) | 4 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`attention_t_steps_limit_identity_holds` | q : Fin S | 1 | The output conjunct does not use this index; the score conjunct does. Renaming changes the body.
`attention_init_uniform_identity_holds` | Lip (dl p) at all positions | 1 | Loss derivatives need not be Lipschitz.
`attention_init_uniform_identity_holds` | positive tolerance in CvP (×2) | 2 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`attention_step2_closed_form_identity_holds` | η ≠ 0; y₀ ≠ 0; (1−3η/2)y₁ ≠ (3η/2)y₀ | 3 | Nonzero learning rate and noncancellation of label terms are not enforced.
`attention_step2_limit_general_identity_holds` | positive tolerance in CvP (×2) | 2 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`attention_step2_limit_general_identity_holds` | η, c₁ₚ, Pₚq, and gq − Σ gq′Pₚq′ all nonzero | 4 | Nonzero learning rate, visible weight and nondegenerate label factors are not universal.
`attention_step2_tokens_identity_holds` | positive tolerance in CvP (×2) | 2 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`attention_step2_limit_identity_holds` | positive tolerance in CvP | 1 | Unfolded conclusion; no local binder. A shared definition edit would reach other claims.
`attention_step2_limit_identity_holds` | η ≠ 0; y₀ ≠ 0; (1−3η/2)y₁ ≠ (3η/2)y₀ | 3 | Nonzero learning rate and noncancellation of label terms are not enforced.
`attention_step2_general_closed_form_identity_holds` | η, c₁ₚ, Pₚq, and gq − Σ gq′Pₚq′ all nonzero | 4 | Nonzero learning rate, visible weight and nondegenerate label factors are not universal.
`attention_adam_first_step_identity_holds` | g 0 ≠ 0; ε > 0 twice; a ≠ 0 | 4 | Zero gradients, zero factors and zero epsilon are not excluded.

## AttnBall

Theorem | Hypothesis | Count | Why
---|---|---:|---
`attention_one_dim_norm_vjp_zero_identity_holds` | x 0 ≠ 0 | 1 | The scalar input may vanish.
`attention_scalar_gain_norm_vjp_identity_holds` | some q i ≠ 0 | 1 | No nonzero-query premise.
`gaussian_matrix_fourth_identity_holds` | AdamPositions.StdNoise g | 1 | Independent standard Gaussian noise is an additional law.
`gaussian_norm_moments_identity_holds` | AdamPositions.StdNoise g | 1 | Independent standard Gaussian noise is an additional law.
`paley_zygmund_finite_identity_holds` | all yᵢ ≥ 0; mu > 0; nu > 0 | 3 | Nonnegative samples and nonzero moments are not implied by the moment definitions.
`paley_zygmund_identity_holds` | Y ≥ 0 everywhere; E[Y] > 0 | 2 | Measurability and L² do not imply either sign condition.
`gaussian_norm_small_ball_identity_holds` | AdamPositions.StdNoise g | 1 | Independent standard Gaussian noise is an additional law.
`gaussian_matrix_small_ball_identity_holds` | AdamPositions.StdNoise g | 1 | Independent standard Gaussian noise is an additional law.
`gaussian_matrix_small_ball_identity_holds` | ‖M‖²_F > 0 | 1 | A zero matrix is not excluded.
`conditional_gaussian_matrix_small_ball_identity_holds` | AdamPositions.StdNoise g | 1 | Independent standard Gaussian noise is an additional law.
`conditional_gaussian_matrix_small_ball_identity_holds` | ‖M(w)‖²_F > 0 throughout E | 1 | Measurability of E does not guarantee positive matrix energy.
`attention_score_bound_identity_holds` | f ≥ 0 | 1 | No verified sign restriction on the contraction factor.
`attention_query_conditional_trace_identity_holds` | rho > 0 | 1 | No positive radius guarantee.
`gaussian_rms_direction_moment_identity_holds` | v > 0 | 1 | Variance can vanish even in NNReal.
`gaussian_rms_direction_moment_identity_holds` | v : NNReal | 1 | Used variance subtype carries nonnegativity.
`attention_reverse_markov_identity_holds` | X ≥ 0; E[X] ≥ mu; mu > 0; alpha·mu < M | 4 | Sign, positive mean floor and strict denominator gap are not declared.
`attention_spread_radius_event_identity_holds` | S ≥ 0; S ≤ M; rho2 ≥ 0; mu > 0; alpha·mu < M | 5 | Global spread/radius constraints, positive mean and strict gap do not follow from integrability.
`conditional_event_small_ball_identity_holds` | AdamPositions.StdNoise g | 1 | Independent standard Gaussian noise is an additional law.
`conditional_event_small_ball_identity_holds` | d ≥ 2; K ≥ 2; f, sigma, glo and s positive | 6 | Counts may be one; strict scale and gain bounds are not declared.
`attention_query_backward_energy_identity_holds` | AdamPositions.StdNoise g | 1 | Independent standard Gaussian noise is an additional law.
`attention_query_backward_energy_identity_holds` | vq > 0 | 1 | NNReal permits zero query variance.
`attention_query_backward_energy_identity_holds` | vq and vk : NNReal | 2 | Both variance subtypes carry nonnegativity and occur in the body.
`attention_query_backward_abs_identity_holds` | AdamPositions.StdNoise g | 1 | Independent standard Gaussian noise is an additional law.
`attention_query_backward_abs_identity_holds` | vq > 0 | 1 | NNReal permits zero query variance.
`attention_query_backward_abs_identity_holds` | vq and vk : NNReal | 2 | Both variance subtypes carry nonnegativity and occur in the body.
`attention_query_backward_energy_upper_identity_holds` | AdamPositions.StdNoise g | 1 | Independent standard Gaussian noise is an additional law.
`attention_query_backward_energy_upper_identity_holds` | vq > 0 | 1 | NNReal permits zero query variance.
`attention_query_backward_energy_upper_identity_holds` | d ≥ 3 | 1 | A positive width need not be at least three.
`attention_query_backward_energy_upper_identity_holds` | vq and vk : NNReal | 2 | Both variance subtypes carry nonnegativity and occur in the body.

**Outside the ledger count.** In `conditional_event_small_ball_identity_holds`, the dump stops at the local lets for beta and L. The remaining implications require s²/R² < beta, P(E) ≥ beta − s²/R² and ‖M(w)‖²_F ≥ L on E. These are additional quantitative assumptions, not guaranteed by measurability.
