# Hypothesis send-backs: batches 5 and 6

Each row names the remaining binder(s) and why they stay in the ledger. Multiplicities include repeated conjuncts.
“Shared” means the dump unfolded a Lean definition: there is no binder in the claim string, and changing the
definition would affect other theorems. No new premises or case splits made.

## Shipped reads first

Theorem | Hypothesis | Why
--- | --- | ---
`attention_score_scale_moment_identity_holds` | MemLp 2 for Q, K, V | Regularity in principle, but naming the three binders (separately or grouped) hits Lean’s 200,000-heartbeat limit in the moment equality. Left anonymous without changing the limit or the statement.
`attention_score_scale_moment_identity_holds` | `IndepFun Wq Wk`; `IndepFun Wv (Wq,Wk)` | Neither score remainder nor attained scale states independence of the draws.
`attention_score_scale_moment_identity_holds` | Q, K, V delta second-moment laws; zero mean of K | Four distributional constraints, not just finite moments or names for variances. Neither declared premise supplies them.
`attention_score_scale_moment_identity_holds` | squared norm of every input equals d; `0 ≤ lam` | Exact normalization is stronger than an RMS scale. The intended λ formula is nonnegative, but this conjunct takes a free real, with no checked formula or declared sign.
`per_token_step0_backward_identity_holds`, `per_token_step0_backward_any_token_count_holds` | χ² lower and upper deviations for fan-in minus one; upper deviation for fan-out (three each) | The evaluator takes the maximum in floating point, without certifying the exact inequalities (below).
`per_token_step0_backward_identity_holds` | `4096 ≤ n_out` | Specific release bound, not a minimum enforced by the general reader.
`mlp_init_rate_identity_holds` | Lipschitz ψ | The activation check does not supply a Lipschitz bound on an arbitrary test function.
`netsor_moment_master_joint_pl_identity_holds` | `JointPL φ`, `JointPL ψ` | Neither TP coefficient reader checks joint pseudo-Lipschitzness. Non-PL uses are explicitly outside the bridge in `tp/claim_bridge.py`.
`muon_rank_cap_identity_holds` | `0 ≤ eps` | `step_constants.muon_rank_cap_range` accepts its own eps argument without the base-hyperparameter check.
`muon_rank_cap_identity_holds` | `rank g ≤ R` | The reader counts singular values above a relative threshold, not an exact rank upper bound. Flatness and saturation do not certify this cap.

**Per-token check.** With Q = 2¹⁸, δ = 10⁻⁶ and the reader's u = 27.390772096711398,
`PER_TOKEN_STEP0_BACKWARD.evaluate` gives ε = 0.25749952990625746 at (d,n) = (2048,4096)
and 0.17692500690475937 at (4096,4096). Treating the returned floats as exact rationals, respectively
`(1 + dε − 2u)² − 4(d−1)u` and `(nε − 2u)² − 4nu` are negative (about −3.32e−10 and −5.88e−11).
These violate the two upper conditions by rounding; no failure of the lower inequality observed.

## Batch 5: other conditions

Theorem | Hypothesis | Why
--- | --- | ---
`transpose_sandwich_identity_holds` | orthonormal ξ and dir; H orthogonal to dir; ‖H‖² = ρ ‖X‖²; ρ > 0 | Geometric and aspect assumptions for the ordered bound and equality cases, not guaranteed by the space.
`transpose_sandwich_limit_identity_holds` | PLProgram; positive class ratios; ordering of prior matrix uses; convergence of n/m | Program regularity, orientation discipline and width-ray limits are substantive restrictions.
`transpose_event_core_identity_holds` | ρ,x ≥ 0 (twice each); 0 ≤ q ≤ x (twice); Δ,P ≥ 0 | Free reals, not dimensions or squared norms by construction.
`transpose_event_core_identity_holds` | adjoint identity on S; T bound; Pc orthogonality; projected Ξ bound; p ∈ S; y split; ‖c‖ = ‖δ‖ | Requires an actual orthogonal representation and two table events, not just naming the vectors.
`transpose_event_core_identity_holds` | upper bound on P; absolute deviation of V; 0 < ε ≤ 1; x ≤ ε²/(64(1+ρ)) | Quantitative band hypotheses, not a convergence quantifier.
`transpose_event_program_identity_holds` | ordered uses; two support conditions; cap on both use counts | Structural and support restrictions on the program, not checked here.
`transpose_event_program_identity_holds` | cap ≤ u; 0 < ε ≤ 1; failure budget ≤ δ; per-source u/d bound | Nontrivial budget and aspect-dependent width constraints.
`transpose_unordered_identity_holds` | orthonormal ξ and dir; q,h ≥ 0; ‖H‖² = q ‖X‖² | Geometry and free ratios, not consequences of the ambient space.
`radial_share_bound_identity_holds` | ρ > 0; a orthogonal to y,x,d; ‖d‖² ≤ ρ ‖a‖² | Assumed step geometry, including a sign and a norm bound.
`radial_share_bound_identity_holds` | per-j product guard; R ≥ 0; H orthogonal to y,D; ‖D‖² ≤ R ‖H‖² | The product and separated bounds need extra aspect, orthogonality and energy hypotheses.
`mlp_pair_rate_identity_holds` | S.a > 0; nonnegative Schur complement; positive pivots through l; n ≥ 2 | Covariance nondegeneracy and two-column width are not guaranteed.
`mlp_pair_rate_identity_holds` | Lipschitz φ; bounded φ; Lipschitz ψ | Generic functions here, not the checked single-input chain.
`gauss_iter_wsum_identity_holds` | La ≥ 0; PL1 f La p; v : Fin m → NNReal | Generic growth and constant; v is a used, restricted data binder.
`rms_window_identity_holds` | Mₐ ≥ 0; per-position MSE ≤ Mₐ/n; aggregate MSE ≤ M/n | The rate bounds are inputs, not checked facts about arbitrary X.
`rms_window_identity_holds`, `mse_window_interval_identity_holds` | rlo ≤ x; x ≤ rhi | The computed hull includes the prediction; containment of the true limit requires separate enclosure guarantees.
`residual_init_window_identity_holds` | lower and upper enclosure of √Σ wₐvₐ | The same issue for the actual weighted limit, not the computed prediction.
`mse_window_interval_identity_holds` | MSE ≤ M/n | Requires a rate estimate about X.

## Batch 6: other explicit conditions

Theorem | Hypothesis | Why
--- | --- | ---
`muon_batch_gradient_identity_holds` | HasDerivAt for act/dact and every loss/dl | Requires derivatives everywhere, not true of generic activations and losses.
`muon_batch_limit_identity_holds`, `muon_batch_trained_averages_identity_holds`, `muon_batch_repeated_identity_holds` | Lip act, dact, each dl; bounded dact; ε₀ ≥ 0; ε₀ positive or all τ positive | Six each: smoothness, damping and nondegeneracy are not automatic in this generic model.
`muon_batch_limit_identity_holds`, `muon_batch_pivots_identity_holds` | pseudo-Lipschitz f (degree 1, respectively p) | Assumption on arbitrary test.
`muon_batch_trained_averages_identity_holds` | Lip φ | Assumption on arbitrary test.
`muon_batch_pivots_identity_holds` | FwdCond; Lip act, dact, each dl; bounded act; dact nowhere zero and nonconstant; dl nonzero on batch | Requires Gram nonsingularity/injectivity or ridge separation/derivative identity, plus substantive function restrictions.
`muon_batch_pivots_identity_holds` | ε₀ ≥ 0; η ≠ 0; μ ≠ −1 | No declared sign or exclusion for these free parameters.
`muon_batch_repeated_identity_holds` | Agg; act scaling; dact invariance; m ≥ 2 | Requires agreement of the two supplied losses under aggregation, scaling symmetry and enough repeats for singularity.
`muon_batch_tanh_weighted_identity_holds` | s in {0,±1}; label compatibility for nonzero s; all multiplicities positive | Restrictions on the data, not implied by the index map or counts.
`muon_batch_tanh_weighted_identity_holds` | ε₀ ≥ 0; positive damping, positive pivots or sign-distinct inputs with κ,η nonzero and μ ≠ −1 | Sign and nondegeneracy alternatives not checked.
`netsor_moment_master_moments_identity_holds` | JointPL φ,ψ; MomBdd twice | Generic regularity and empirical moment bounds, not implied by program shape.
`netsor_moment_master_rank_opp_identity_holds` | RankStableG; no opposite use; JointPL φ,ψ and RankStableOpp twice each | Restrictions on pivots, use order and kernels.
`netsor_moment_master_zdot_identity_holds` | input MS tightness twice; ZdotMom twice; direction moments bounded; no opposite use; JointPL φ,ψ twice each; RankStableOpp | Substantive stochastic, orientation and regularity conditions.
`netsor_moment_joint_pl_witness_identity_holds` | RateIdeal I 2 | Requires closure (zero, mono, add), null and inv_pow laws for a supplied rate predicate.
`netsor_moment_stable_all_degrees_identity_holds` | no opposite use twice; input MS tightness; MsStab and AvgStab twice each; MomBdd | Orientation, stability and moment restrictions.
`netsor_moment_factor_rewrite_identity_holds` | σφ = cω; PL c; JointPL φ,ψ; rewritten MomBdd | Not every gate factors as required or has this regularity and moment control.
`netsor_mlp_sgd_step_all_degrees_identity_holds` | Lip act, dact, dl | No global Lipschitz guarantee on these functions.
`netsor_moment_random_scalars_identity_holds` | JointPLS φ,ψ; θ tightness; coordinate convergence; PL h | Regularity of kernels and test, and stochastic restrictions on external scalars.
`master_initial_in_probability_identity_holds`, `master_initial_ae_identity_holds`, `master_initial_vectors_ae_identity_holds`, `master_initial_complete_identity_holds`, `master_initial_identification_identity_holds` | hφ, hψ | Joint PL inputs and joint PL or continuous parameter-only moments are not guaranteed.
`master_initial_in_probability_identity_holds`, `master_initial_ae_identity_holds`, `master_initial_vectors_ae_identity_holds`, `master_initial_complete_identity_holds` | hQ, hθ | Gaussian draw law and scalar convergence in the named mode are assumptions.
`master_initial_in_probability_identity_holds`, `master_initial_complete_identity_holds` | hm | Measurability of external θ, not an executed op.
`master_initial_in_probability_identity_holds`, `master_initial_ae_identity_holds`, `master_initial_complete_identity_holds` | ho | Requires a regular readout.
`master_initial_vectors_ae_identity_holds` | hv, hf | Requires joint PL tests and a PL combining function.
`linear_rank_free_rate_identity_holds`, `all_degree_reduction_identity_holds`, `local_joint_lip_rate_identity_holds`, `local_joint_pl_rate_identity_holds`, `mixed_growth_rate_identity_holds`, `exact_opposite_rate_identity_holds` | P : RankFree.Program | Used data binder. Prop fields: ordered (stage monotone), terminal (each scalar scheduled by K). Both constrain the schedule.
`linear_rank_free_rate_identity_holds` | gateCont 1, scalarCont 2, HCont 2 f | Gate, scalar and test growth/continuity not checked.
`all_degree_reduction_identity_holds` | existence of gateCont and scalarCont degrees | No such continuity guaranteed.
`local_joint_lip_rate_identity_holds` | gatePL 0; existence of scalarCont degree | Local Lipschitz and scalar continuity restrictions.
`local_joint_pl_rate_identity_holds` | gatePL p, scalarPL p, global PL tails implication | Regularity plus a separate tail estimate for all eligible programs.
`mixed_growth_rate_identity_holds`, `exact_opposite_rate_identity_holds` | Mixed S (gate and scalar fields); Admissible f; admits on S or exactOpposite respectively | Requires growth and oscillation control and a further program condition.

## Data binders and shared definitions

Theorem | Hypothesis | Why
--- | --- | ---
`transpose_sandwich_identity_holds` | dir, H | Both `bundle@-`: used data omitted in some conjuncts.
`transpose_event_core_identity_holds` | S : Submodule; T, Ξ, Pc : LinearMap; p, c | Used data. The first four carry subspace/linearity laws; p and c are `bundle@-`.
`transpose_sandwich_limit_identity_holds` | ε > 0 twice | Shared CvP for output and input.
`muon_batch_pivots_identity_holds` | b < (depCfg T B).B | Shared RidgeSep index.
`netsor_moment_joint_pl_witness_identity_holds` | I : (ℕ → ENNReal) → Prop | Used `bundle@-` rate predicate.
`netsor_moment_master_moments_identity_holds`, `netsor_moment_master_joint_pl_identity_holds`, `netsor_moment_master_rank_opp_identity_holds`, `netsor_moment_master_zdot_identity_holds`, `netsor_moment_rank_unstable_witness_identity_holds`, `netsor_moment_joint_pl_witness_identity_holds`, `netsor_moment_factor_rewrite_identity_holds`, `netsor_mlp_sgd_step_all_degrees_identity_holds`, `netsor_moment_random_scalars_identity_holds` | PL f; ε > 0 twice per theorem | Shared ConvDeg (test and tolerance) and CvP (moment tolerance).
`netsor_moment_stable_all_degrees_identity_holds` | PL f and ε > 0 twice each | Shared ConvDeg twice.
`netsor_moment_random_scalars_identity_holds`, `master_initial_in_probability_identity_holds` | ε > 0 (two additional, one respectively) | Shared CvP for other convergence conclusions.
`netsor_moment_master_joint_pl_identity_holds`, `netsor_moment_master_rank_opp_identity_holds`, `netsor_moment_joint_pl_witness_identity_holds`, `netsor_moment_stable_all_degrees_identity_holds`, `netsor_moment_random_scalars_identity_holds`, `netsor_moment_master_zdot_identity_holds` | δ : ENNReal and 0 < δ (one pair each, four pairs for zdot) | Shared bounded-in-probability quantifiers, including used restricted data.
`netsor_moment_master_rank_opp_identity_holds` | u < j; j < K; same matrix; opposite orientation; zero limit pivot (twice each) | Shared RankStableOpp.
`netsor_moment_master_zdot_identity_holds` | k < K; t < k; opposite class (three times each) | Shared ZdotMom.
`linear_rank_free_rate_identity_holds`, `mixed_growth_rate_identity_holds`, `exact_opposite_rate_identity_holds`, `local_joint_lip_rate_identity_holds`, `local_joint_pl_rate_identity_holds` | ε > 0 three times; l < count; f : RankFree.Kernel | Shared frozen, scalar and test convergence. Used kernel binder (a function alias with no Prop fields) depends on P; in the local results it is also shared.
`local_joint_lip_rate_identity_holds`, `local_joint_pl_rate_identity_holds` | k < K; r > 0; HCont p f | Shared zdotSumMom and allDegree; the latter also requires test regularity.
