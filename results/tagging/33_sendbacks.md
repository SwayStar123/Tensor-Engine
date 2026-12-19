# Hypothesis send-backs: 33 and 34

Each row groups all remaining ledger binders of one theorem. Counts include repeats. PL = pseudo-Lipschitz. No matching side premise or exhaustive engine check was found for the substantive restrictions below. None of these claims has a shipped read in the batch inventory.

Shared predicates expose binders only after unfolding. Naming those would change declarations outside this batch:

- `CvP`: ε > 0. `NonDegenerateG`: u < j, j < K, mat u = mat j. `RankStableG`: the same three and zero limit pivot u.
- `FwdThenBwd`: s < k, k < K, mat s = mat k. `NonDegenerateT`: k < K, tr k, earlier use of the same matrix.
- `PhiReg`: a ≤ K, ‖m₀‖ ≤ Θ; `QPL`: the three unit-neighborhood tests on θ and θ′.

Proof fields in the data and predicate bundles (data used in the statement is not renamed):

- `RowProgram` P: borel, psd. `GP.Readouts` R: borel, controlled. `GaussianDraws`: covariance, measurable, law.
- `BackwardPass` B has no direct proof fields. Its source, adjoint and vector signals require `Signal` (borel, bound) or `VariableWidth.Read` (regular, homogeneous, continuous). `BackpropLike`: centered, independent, parity.
- `ClassSeeds` E: prefix_le, source_eq, target_eq, forward, distinct, reserved, psd. `FeedbackPLProgram` P: L_nonneg, input_pl, moment_pl.
- `Axes`, `Spec` and `GaussianInputs` have no direct proof fields. The variable-width sample contains dependent indices; `ClassSeeds.Weight` excludes reserved matrices. `AttnNet.Numbering` has inj, lt_card, mono (in the types of Ws and f, not new program assumptions).
- `MLP.Activation`: regular, derivative, borel, growth. `Network.Regular`: inputGate, momentGate, outputGate.
- `TrainedAttn.Cond`: pos, mult, opE/Q/K/V/O/U, eE/Q/K/V/O/U, gain, eps, low, xpos, last. `ShareSup`: hq, hk, hv, hdq, hdk, hdv.

## Batch 33 — 265 untagged

Theorem | Hypothesis (grouped) | Why
---|---|---
`netsor_reuse_master_theorem_identity_holds` | 2: PL φ, PL ψ | Neither program nor test functions are universally PL.
`netsor_reuse_limit_kernel_identity_holds` | 1: PL φ | Program inputs need not be PL.
`netsor_transpose_resample_law_identity_holds` | 1: FwdThenBwd | Excludes general matrix reuse and ordering.
`netsor_transpose_master_theorem_identity_holds` | 4: PL φ, FwdThenBwd, PL ψ, all θ*.2 = 0 | Regularity, use pattern and vanishing corrections are independent assumptions.
`gaussian_stein_identity_holds` | 8: HasDerivAt/HasFDerivAt and polynomial bounds on f and f′ in both formulas; v : NNReal, f′ : … →L … | Generic differentiability and growth; restricted variance and linear-map data occur in the body.
`netsor_transpose_zdot_identity_holds` | 6: PL φ, differentiable φ, FwdThenBwd, a*_s ≠ 0 ×2, input invariant to ξ_s replacement | Generic nonlinearities, use order, pivot and dependence conditions.
`netsor_used_once_from_reuse_identity_holds` | 4: PL φ, distinct matrices before k, PL ψ ×2 | No general regularity or no-reuse guarantee.
`netsor_general_master_theorem_identity_holds` | 2: PL φ, PL ψ | Generic nonlinearities and tests.
`netsor_general_special_cases_identity_holds` | 2: PL φ, FwdThenBwd | Regularity and use order restrict the program.
`netsor_hypotheses_satisfiable_identity_holds` | 13: σ 0 ≠ 0 and σ 1 ≠ 0 (each twice); NonDegenerateG, FwdThenBwd, NonDegenerateT | No nonzero scale guarantee; remaining nine binders in shared definitions.
`netsor_moment_master_theorem_identity_holds` | 4: JointPL φ, JointPL ψ, RankStableG, PL f | Joint regularity and rank stability are substantive.
`netsor_rank_stability_identity_holds` | 18: JointPL φ/ψ, NonDegenerateG, DegMomentFree, zero pivot u, MomentFree; RankStableG ×3 | Generic regularity and pivot/feedback restrictions; 12 binders in shared definitions.
`netsor_rank_stability_general_identity_holds` | 16: JointPL φ/ψ, DegMomentFree; in each part: continuity of y and all fᵢ, a.e. linear relation, PL f, f ≥ 0, average tends to zero; PL φ in second part | Feedback restriction, regularity and a.e./limit hypotheses are not automatic.
`netsor_moment_master_stable_identity_holds` | 3: MsStab φ, AvgStab ψ, PL f | Stability along good arrays and test regularity are not guaranteed.
`netsor_mlp_sgd_step_limit_free_identity_holds` | 5: Lip act/dact/dl, bounded dact, PL f | Generic activation, loss and test regularity.
`netsor_mlp_t_steps_free_identity_holds` | 5: Lip act/dact/dl, bounded dact, PL f | Generic activation, loss and test regularity.
`netsor_mlp_t_steps_executed_free_identity_holds` | 4: Lip act/dact/dl, bounded dact | Generic activation and loss regularity.
`netsor_first_use_pivot_identity_holds` | 2: JointPL φ, no earlier use of this class | Regularity and first-use restriction.
`netsor_moment_zdot_stein_identity_holds` | 2: JointPL φ, differentiable φ at fixed moments | Generic nonlinearities can fail either condition.
`netsor_mlp_sgd_step_limit_identity_holds` | 10: Lip act/dact/dl, act and dact each nonzero somewhere, dl 0 ≠ 0, PL f; NonDegenerateG | Regularity and nondegeneracy; three shared binders.
`netsor_mlp_sgd_step_executed_identity_holds` | 2: derivatives of act and ℓ everywhere | Requires genuine derivatives, not arbitrary backward maps.
`netsor_mlp_tanh_logistic_identity_holds` | 1: y ≠ 0 | No nonzero label guarantee.
`netsor_later_use_pivot_identity_holds` | 4: JointPL φ, earlier same-class pivots nonzero, those uses precede j, input changes on varying ξ_j | Regularity, pivot, order and sensitivity tests are substantive.
`netsor_mlp_t_steps_identity_holds` | 13: Lip act/dact/dl, η ≠ 0, injective act, dact never zero and nonconstant, dl never zero, bounded act, PL f; NonDegenerateG | Nondegenerate SGD and regularity restrictions; three shared binders.
`netsor_yang_zdot_identity_holds` | 3: JointPL φ, nonzero opposite pivots, differentiable φ at fixed moments | Generic regularity and invertibility.
`netsor_zdot_identification_identity_holds` | 5: JointPL φ, differentiable Φ, PL Φ, xStar factors through Φ, differentiable φ at fixed moments | Smoothness and existence of a suitable representation of the input are not automatic.
`netsor_mlp_t_steps_executed_identity_holds` | 9: Lip act/dact/dl, η ≠ 0, injective act, dact never zero and nonconstant, dl never zero, bounded act | Extra SGD and nonlinearity conditions.
`training_step_exact_identity_holds` | 2: loss derivative at output, activation derivative everywhere | Backward maps need not be mathematical derivatives.
`training_step_mup_limit_identity_holds` | 15: Lip φ, bounded φ′, dloss continuous at zero, positive derivative energy, η·dloss(0)·gram ≠ 0, ξ ≠ 0, c ≠ 0 ×3, Gaussian ν with specified mean and covariance; CvP ×3 | Regularity, signal, data, scale and law conditions; tolerances in shared CvP.
`training_step_ntk_contrast_identity_holds` | 4: Lip φ, bounded φ′, continuous dloss; CvP | Generic regularity; shared tolerance.
`training_multistep_mup_limit_identity_holds` | 6: Lip φ/φ′, continuous dloss; CvP ×3 | Generic regularity; shared tolerances.
`training_adam_step_limit_identity_holds` | 6: Lip φ, bounded φ′, dloss continuous at zero, ε > 0; CvP ×2 | Regularity; optimizer permits ε = 0; shared tolerances.
`training_adam_feature_positivity_identity_holds` | 8: Lip φ, bounded φ′, dloss continuous at zero, η ≠ 0, ε > 0, dloss 0 ≠ 0, ξ ≠ 0, positive mass of φ′ ≠ 0 | Strict damping, signal, regularity and data conditions.
`training_batch_sgd_limit_identity_holds` | 7: Lip φ, continuous batch loss slopes, x ≠ 0, derivative regularity/no-atom disjunction; CvP ×3 | The named no-atom premise does not cover the whole disjunction or nonzero input; shared tolerances.
`training_adam_multistep_limit_identity_holds` | 7: Lip φ, continuous batch loss slopes, ε > 0, derivative regularity/no-atom disjunction; CvP ×3 | The no-atom premise does not cover the whole disjunction or strict damping; shared tolerances.
`netsor_gp_marginal_identity_holds` | 4: htr, hφ; P, R | Forward-only controlled functions; proof-bearing row and readout data.
`netsor_gp_kernel_ae_identity_holds` | 5: htr, hφ, hq; P, R | As above plus Gaussian draw law.
`gp_marginal_identity_holds` | 4: hf, hφ, hF, hmin | Forward-only, PL inputs and features, all dimensions diverge.
`vardim_gp_kernel_ae_identity_holds` | 6: hf, hφ, hF, hs, hq; q : Sample family | Forward-only, PL inputs and features, inverse-width summability and input law; q is data used in the body.
`network_ntk_at_init_identity_holds` | 7: hb, hφ, hq, hgrad; P, B, parameter equivalence e | Centered independent readout and parity, polynomial growth, Gaussian draws and gradient identification; restricted data.
`mlp_ntk_at_init_identity_holds` | 2: h, hlaw | Activation regularity and standard Gaussian parameter law.
`mlp_trace_kernel_identity_holds` | 1: h | Activation regularity.
`ntk_at_real_ratios_identity_holds` | 13: P, hT, hρ, hBP, hw, hN, hgrad; E, B, A, f, u; CvP | PL gates and moments, positive limiting ratios, readout symmetry, divergence and gradient identification; bundled data and shared tolerance.
`rectangular_transpose_ntk_identity_holds` | 4: hρ, hw, hN; CvP | Positive ratios and asymptotic width restrictions; shared tolerance.
`independent_widths_no_output_limit_identity_holds` | 3: hN, hg, ha | Network regularity, complete Gram limit and nonzero limiting variance.
`training_on_coupling_identity_holds` | 4: hN, ht, hu, h₀ | Network regularity, complete tangent kernel limit, Gaussian marginals and a.s. coupled initialization.
`ntk_training_dynamics_identity_holds` | 1: hN | Network regularity.
`ntk_trajectory_in_distribution_identity_holds` | 1: hN | Network regularity.
`head_share_sup_identity_holds` | 6: NW > 0, Cond, β ≥ 0, ShareSup; A : Finset String, r : String → ℝ | Scale and share bounds not guaranteed by trained attention; A and r are bundle@- data.

## Batch 34 — 253 untagged

Theorem | Hypothesis (grouped) | Why
---|---|---
`heads_t_steps_executed_identity_holds` | 3: Ws, hd : Fin H, q : Fin S | All bundle@-: draws use numbered program; indices restrict nonemptiness in some conjuncts.
`heads_backward_is_gradient_identity_holds` | 1: HasDerivAt for each position and output | A loss slope need not be a derivative everywhere.
`heads_limit_identity_holds` | 3: Lip dl, PL f; f | Generic loss and test regularity; test data indexed by the numbering (bundle@-).
`heads_t_steps_limit_identity_holds` | 8: Lip dl; CvP ×5; hd : Fin H, q : Fin S | Loss regularity and shared tolerances; bundle@- indices restrict nonemptiness in some conjuncts.
`heads_init_uniform_identity_holds` | 3: Lip dl; CvP ×2 | Loss regularity and shared tolerances.
`heads_first_step_attention_identity_holds` | 5: Lip dl; CvP ×4 | Loss regularity and shared tolerances.
`heads_onehot_embedding_identity_holds` | 1: Ws | Draw data indexed by the numbering (bundle@-).
`heads_step2_limit_identity_holds` | 4: CvP ×3; hd : Fin H | Shared tolerances; bundle@- head index unused in some conjuncts.
`heads_step2_tokens_identity_holds` | 4: CvP ×3; hd : Fin H | Shared tolerances; bundle@- head index unused in some conjuncts.
`netsor_first_layer_joint_clt_identity_holds` | 1: PL ψ | Arbitrary tests need not be PL.
`homogeneous_energy_clt_identity_holds` | 1: positive homogeneity of φ | Not a property of all activations.
`network_joint_readout_clt_identity_holds` | 4: JointPL φ/ψ, PL F, RankStableG | Generic regularity and pivot stability.
`network_joint_readout_clt_free_identity_holds` | 4: JointPL φ/ψ, PL F, MomentFree | Generic regularity and absence of moment feedback.
`network_layer_clt_identity_holds` | 4: JointPL φ/ψ, PL F, RankStableG | Generic regularity and pivot stability.
`network_layer_clt_free_identity_holds` | 4: JointPL φ/ψ, PL F, MomentFree | Generic regularity and absence of moment feedback.
`init_mlp_readout_clt_identity_holds` | 1: Lip act | Not universal for an arbitrary activation.
`mlp_readout_test_bound_identity_holds` | 3: Lip φ, positive postKernel, Lip H | Activation/test regularity and nondegenerate variance.
`linear_mlp_readout_test_bound_identity_holds` | 1: Lip H | Generic test regularity.
`layered_joint_energy_statistic_clt_identity_holds` | 5: continuous φ/ψ, polynomial bounds on each, positive postKernel through l | Regularity and strictly positive variances.
`two_layer_joint_statistic_clt_identity_holds` | 4: continuous φ/ψ, polynomial bounds on each | Generic regularity.
`layered_energy_clt_identity_holds` | 3: continuous φ, polynomial growth, positive postKernel before l | Regularity and nondegeneracy.
`layered_pseudolipschitz_clt_identity_holds` | 4: continuous φ, polynomial growth, PL ψ, positive postKernel through l | Activation/test regularity and nondegeneracy.
`layered_finite_pseudolipschitz_clt_identity_holds` | 4: continuous φ, polynomial growth, PL ψ, positive postKernel through l | Activation/test regularity and nondegeneracy.
`layered_gram_clt_identity_holds` | 4: σ ≠ 0, continuous φ, polynomial growth, positive definite kernels before l | Scale, regularity and rank conditions.
`layered_gram_statistic_joint_clt_identity_holds` | 6: σ ≠ 0, continuous φ/ψ, polynomial bounds on each, positive definite kernels through l | Scale, regularity and rank conditions.
`mlp_gram_statistic_joint_clt_identity_holds` | 7: σ ≠ 0, continuous φ/ψ, polynomial bounds on each, nonconstant φ, positive definite input Gram | Scale, regularity, activation and data restrictions.
`layered_gram_statistic_joint_clt_smooth_identity_holds` | 2: SmoothGrowth φ/ψ | Smoothness and growth are not universal.
`mlp_gram_statistic_joint_clt_smooth_identity_holds` | 3: C² φ, polynomial bounds through second derivative, SmoothGrowth ψ | Activation and test regularity.
`netsor_clt_identity_holds` | 3: PL φ, positive netsorVar before k, PL ψ | Regularity and nondegenerate variances.
`readout_first_chaos_identity_holds` | 1: MemLp f 2 under stdPi | Generic Gaussian L² assumption, not a finite executed tensor.
`readout_init_second_moment_identity_holds` | 1: MemLp φ 2 under gaussianReal | A real nonlinearity on unbounded Gaussian inputs need not have finite variance.
`trained_reader_transcript_identity_holds` | 4: ηu·chi·gram ≠ 0, equal initial outputs, continuous dloss, differentiable dloss at zero | Signal, transcript equality and loss regularity.
`hyper_feedback_expansion_identity_holds` | 21: interval agreement, A > 0, C² ≤ AB, common-ray conditions ×2, z ≥ 0 ×2, C¹ Mplus/cplus/βplus; linear maps A and B ×5 each, u : E | Polynomial agreement, Gram feasibility, alignment, sign and smoothness restrictions; map data and bundle@- ray witness.
`hyper_feedback_secant_identity_holds` | 17: derivative identities for M/c/β, C¹ M/c/β and Mplus/cplus/βplus; M′/c′/β′, linear maps A and B ×2 each, k : WithTop ℕ∞ | Generic differentiability and smoothness, derivative and linear map data, bundle@- differentiability order.
`hyper_feedback_truncation_identity_holds` | 18: 1 ≤ a ×3, z ≥ 0 ×2, segment bound and continuity of P, C¹ Mplus/cplus/βplus; continuous linear maps A and B ×3 each, P ×2 | Auxiliary range, uniform segment and regularity restrictions; map data used in body.
`lora_gaussian_projection_law_identity_holds` | 1: v : NNReal | Restricted variance data used in the body.
`lora_structural_onset_identity_holds` | 6: B = 0, x ≠ 0, g ≠ 0, Ax ≠ 0, etaA > 0, etaB > 0 | Fixed gradients do not imply zero initialization, nondegenerate data/projection or positive rates.
`mlp_kernel_rate_identity_holds` | 6: PSD S, continuous f, Lip φ, positive spectral floors before/through l, Lip Ψ | Regularity and kernel restrictions.
`mlp_pair_rate_unbounded_identity_holds` | 11: S.a > 0 ×2, positive/nonnegative Schur complements, continuous g, Lip φ ×2, kernel pivot conditions ×3, Lip ψ | Positive pivots and regularity not universal.
`mlp_training_step_rate_identity_holds` | 4: Lip φ, bounded φ′, bounded and Lipschitz dloss | Generic activation and loss restrictions.
`netsor_master_rate_identity_holds` | 4: PhiReg φ/ψ, lam > 0, PivotOK | Quantitative regularity and pivot separation not implied by a bound on limit parameters.
`netsor_limit_param_bound_identity_holds` | 4: PhiReg φ/ψ, lam > 0, PivotOK | Quantitative regularity and pivot separation not implied by a bound on limit parameters.
`netsor_mlp_t_steps_rate_identity_holds` | 18: Lip act/dact/dl, κ bounds on act 0/dact/dl 0, lam > 0, PivotOK; PhiReg ×2 | No general regularity or pivot guarantee; ten binders in shared definitions.
`netsor_mlp_t_steps_rate_witness_identity_holds` | 2: y ≠ 0, η ≠ 0 | Label and learning rate can vanish.
`rate_to_width_identity_holds` | 4: CvR, xs > 0, F > 1, δ > 0 | Tail law and parameter ranges; no consumer of this general rate.
`mse_window_identity_holds` | 4: xs > 0, F > 1, individual and family MSE bounds | No general positivity, factor or moment guarantee for the abstract window.
`muon_mlp_t_steps_limit_identity_holds` | 6: Lip act/dact/dl, bounded dact, ε0 positive or all τ positive, PL f | Regularity and strict damping/pivot alternative.
`muon_mlp_trained_averages_identity_holds` | 6: Lip act/dact/dl, bounded dact, ε0 positive or all τ positive, Lip φ | Regularity and strict damping/pivot alternative.
`muon_mlp_t_steps_pivots_identity_holds` | 11: Lip act/dact/dl, η ≠ 0, injective act, dact never zero and nonconstant, dl never zero, bounded act, μ ≠ −1, PL f | Activation, loss, learning rate, momentum and test restrictions.
`muon_eps0_degenerate_no_limit_identity_holds` | 2: lam ≠ 0, ε0 > 0 | Step can vanish; ε0 = 0 is accepted.
`muon_eps0_degenerate_undetermined_identity_holds` | 2: lam ≠ 0, dl₂ 0 = 0 | No nonzero step or zero-at-origin loss slope guarantee.
