# Batches 39 and 40: untagged hypotheses

Numbers are one-based positions among each theorem’s original ledger hypotheses (dump order, exemptions omitted). Repeated binders are counted separately. Names omit the common `TensorEngine.` namespace. Shared predicates are not edited outside the brief’s claim sources. No shipped reads were listed for these batches.

## Bundled conditions

- Soundness.Hyp: depth, input, mono, oddOrOneSigned, smooth, derivNull, lip, lipDeriv, loss, loss0, lossNull, consts, eps. The depth is an index condition; nonzero input, activation and loss restrictions, and positive constants and ε are substantive.
- TP4Class.Analytic.Routine carries diff and continuousGrad (differentiable losses with continuous derivatives).
- TP4bLimits.Experiment carries activation (ReluLike: diff, pl, derivative, nonneg, positive, asymptote), optimizer (Admissible: regular and first) and nonzero data. Schedule.regular requires pseudo-Lipschitz errors.
- KetTable returns Readout: regular on the test and inherited ScalarKernels.regular on its program require pseudo-Lipschitz bounds.
- Transformer.Reg requires dl, act, dact, dactB, εN, β₂pos, β₂lt and eps. The Lipschitz and bound conditions, strict positivity of norm and group epsilons and strict β₂ floor are not automatic. Cfg itself has no Prop fields.
- Transformer.Witness requires tokens, act, loss (Loss.lip, Loss.ne), c₀, εN, β₁, β₂, eps and lr: orthonormal inputs, specified activation/VJP, Lipschitz nonzero loss gradient, nonzero residual and parameter ranges.
- VarDim.Program inherits Program.ordered (monotone moment times; vacuous at zero moments). Usage.causal needs earlier reads of matching classes; Refocusing.root needs an opposite use and derive carries the read and opposite-use proofs. Tower.Witness adds reads, simple, fresh and clean.

The one declared conditional premise, the prefix Stein estimate in `vardim_borel_pivot_floor`, occurs inside an existential conclusion; the dump does not expose it as a hypothesis. It does not cover the separate gate or graph conditions.

## 39 · Soundness

Theorem | Hypothesis | Why
---|---|---
`soundness_stage1_identity_holds` | 1 `Soundness.Hyp S` | Mixed Hyp fields; no matching premise.
`soundness_stage1_identity_holds` | 8 `0 < δ` | Tolerance inside shared Programs.Tight; not a claim-local binder.
`soundness_stage1_identity_holds` | 10,11 `δ : ENNReal` | Used ENNReal data binder.
`soundness_init_facts_identity_holds` | 1,5,7,10 `Soundness.Hyp S` | Mixed Hyp fields in the four init predicates; no matching premise.
`soundness_init_facts_identity_holds` | 3,9 `0 < δ` | Tolerance inside shared Programs.Tight; not a claim-local binder.
`soundness_init_facts_identity_holds` | 8 `p agrees with xstar on σ through layer m` | Restricts initialization exponents; no declared premise.
`soundness_init_facts_identity_holds` | 12,13,14,15,16 `δ : ENNReal` | Used ENNReal data binder.
`soundness_hyp_witness_identity_holds` | 2 `x ≠ 0` | Nonzero data not assured.
`soundness_hyp_witness_identity_holds` | 3 `∀ (i : Soundness.Coord k), 0 < c i`; 4 `0 < ε₀` | Strict positivity of user constants or ε is not enforced.
`soundness_shipped_xstar_identity_holds` | 1 `Soundness.Hyp S` | Mixed Hyp fields; no matching premise.
`soundness_shipped_xstar_identity_holds` | 2,3 `0 < δ` | Tolerance inside shared Programs.Tight; not a claim-local binder.
`soundness_shipped_xstar_identity_holds` | 5,6,7 `δ : ENNReal` | Used ENNReal data binder.

## 39 · LrTransfer

Theorem | Hypothesis | Why
---|---|---
`tanh_crossing_zero_stability_identity_holds` | 5 `opposite residual signs at ξ ± h` | The crossing is a substantive sign assumption on the limit.
`tanh_crossing_zero_stability_identity_holds` | 6 `0 < y`; 7 `y < 1 / 240` | No premise restricts the target to this range.
`tanh_horizon_noncollapse_identity_holds` | 2 `\|η\| ≤ etaOne y t` | Local expansion restricts the actual rate.
`tanh_horizon_noncollapse_identity_holds` | 3 `y ≠ 0` | Target need not be nonzero.
`tanh_one_step_noncollapse_identity_holds` | 1 `y ≠ 0`; 4 `0 < \|y\|`; 5 `\|y\| < 1 / 240` | The target restrictions do not follow from the loss.
`tanh_one_step_noncollapse_identity_holds` | 6 `2 ≤ b`; 7 `b ≤ 1 / (60 * \|y\|)` | Quantitative search bounds depend on this example.
`sp_tanh_min_argmin_rate_identity_holds` | 3 `y ∈ Set.Icc 0 ηbar` | Competitor index inside IsArgminOn; not a claim-local binder.

## 39 · StreamTransport

Theorem | Hypothesis | Why
---|---|---
`stream_transport_doob_intervals_identity_holds` | 5 `∀ (j : ℕ), Measurable (A j)`; 7 `∀ (j : ℕ), Integrable (A j) μ` | Generic algebra-valued process, not necessarily an executed finite tensor.
`stream_transport_doob_intervals_identity_holds` | 6 `iIndepFun A μ`; 8 `lam ≠ 0`; 9 `∀ (j : ℕ), ∫ (ω : Ω), A j ω ∂μ = lam • 1` | Independence and a common nonzero scalar mean are law assumptions.
`stream_transport_frame_change_identity_holds` | 4 `Qⱼ₊₁ Qⱼ₊₁* Aⱼ Qⱼ = Aⱼ Qⱼ` | A must map one frame range into the next.
`stream_transport_frame_change_identity_holds` | 5 `Aⱼ Qⱼ Qⱼ* = Aⱼ` | A must annihilate the orthogonal complement.
`stream_transport_frame_change_identity_holds` | 7 `A : ℕ → E →L[ℝ] E`; 8 `Q : ℕ → V →L[ℝ] E` | Used continuous-linear-map data.
`stream_transport_scalar_mean_identity_holds` | 2 `IdentDistrib B (reflection v ∘ B ∘ reflection v) for all v` | Reflection invariance is a law assumption.
`stream_transport_scalar_mean_identity_holds` | 3 `B : Ω → V →L[ℝ] V` | Used continuous-linear-map data.
`stream_transport_moving_frame_identity_holds` | 11 `F equivariant under every U`; 12 `J equivariant under every U`; 13 `R equivariant under every U` | Equivariance is not automatic.
`stream_transport_moving_frame_identity_holds` | 14 `R h h′ unitary` | An arbitrary map need not return rotations.
`stream_transport_moving_frame_identity_holds` | 15 `r ≠ 0` | Nonzero scale not checked.
`stream_transport_moving_frame_identity_holds` | 16 `R h (F h w) h = F h w on the sphere` | Sphere transport is a substantive identity.
`stream_transport_moving_frame_identity_holds` | 17 `x ⟂ h implies J h w x ⟂ F h w` | Tangent preservation not established for arbitrary J.
`stream_transport_moving_frame_identity_holds` | 18 `Measurable (Function.uncurry act)`; 19 `Measurable (Function.uncurry F)`; 20 `Measurable (Function.uncurry J)`; 21 `Measurable (Function.uncurry R)`; 22 `∀ (j : ℕ), Measurable (Wt j)` | Abstract action, maps and draws on generic measurable spaces, not guaranteed executed ops.
`stream_transport_moving_frame_identity_holds` | 23 `iIndepFun Wt μ`; 24 `∀ (j : ℕ), IdentDistrib (Wt j) (Wt 0) μ μ` | Independent and identically distributed draws required.
`stream_transport_moving_frame_identity_holds` | 25 `law of Wt 0 invariant under act U` | Invariance of the draw law is not automatic.
`stream_transport_moving_frame_identity_holds` | 26 `Integrable (fun ω => J (r • e) (Wt 0 ω)) μ` | Generic operator moment need not exist.
`stream_transport_moving_frame_identity_holds` | 29 `J : E → W → E →L[ℝ] E`; 30 `R : E → E → E →L[ℝ] E`; 31 `ι : V →L[ℝ] E`; 32 `O0 : E →L[ℝ] E` | Used continuous-linear-map data.
`stream_transport_moving_frame_identity_holds` | 33 `act : (E →L[ℝ] E) → W → W`; 34 `e : E` | bundle@-; cannot relabel a data argument.

## 39 · TPRMT

Theorem | Hypothesis | Why
---|---|---
`tp3_semicircle_trace_moments_identity_holds` | 2 `X : SquareDraw P 1` | Used draw bundle; law requires a measure-preserving map to the specified Gaussian law at every width.
`tp3_semicircle_esd_identity_holds` | 2 `X : SquareDraw P 1` | Used draw bundle; law requires a measure-preserving map to the specified Gaussian law at every width.
`tp3_marchenko_pastur_trace_moments_identity_holds` | 2 `Aspect m ρ` | Requires positive row counts and a positive limiting aspect ratio.
`tp3_marchenko_pastur_trace_moments_identity_holds` | 3 `X : RectDraw P m` | Used draw bundle; law requires a measure-preserving map to the specified Gaussian law at every width.
`tp3_marchenko_pastur_esd_identity_holds` | 2 `Aspect m ρ` | Requires positive row counts and a positive limiting aspect ratio.
`tp3_marchenko_pastur_esd_identity_holds` | 3 `X : RectDraw P m` | Used draw bundle; law requires a measure-preserving map to the specified Gaussian law at every width.
`tp3_gaussian_diagonal_free_identity_holds` | 2 `\|b n ω d i\| ≤ R` | Uniform diagonal bound over widths and outcomes is not finite-width regularity.
`tp3_gaussian_diagonal_free_identity_holds` | 3 `0 < k`; 4 `v.length = k`; 5 `List.IsChain (fun a b => a.color ≠ b.color) v` | Nonempty alternating-word test inside AsymptoticallyFree / CenteredWordsVanish, not claim-local.
`tp3_gaussian_diagonal_free_identity_holds` | 6 `X : SquareDraw P M` | Used draw bundle; law requires a measure-preserving map to the specified Gaussian law at every width.
`tp3_gaussian_diagonal_free_identity_holds` | 7 `v : List (Block M D)` | bundle@- data inside CenteredWordsVanish; Block is a weight or external polynomial, no direct Prop fields.
`tp3_gaussian_deterministic_free_identity_holds` | 2 `OpNormLe (B n d) R` | Uniform operator bound over widths not automatic.
`tp3_gaussian_deterministic_free_identity_holds` | 3 `0 < k`; 4 `v.length = k`; 5 `List.IsChain (fun a b => a.color ≠ b.color) v` | Nonempty alternating-word test inside AsymptoticallyFree / CenteredWordsVanish, not claim-local.
`tp3_gaussian_deterministic_free_identity_holds` | 6 `X : SquareDraw P M` | Used draw bundle; law requires a measure-preserving map to the specified Gaussian law at every width.
`tp3_gaussian_deterministic_free_identity_holds` | 7 `v : List (Block M D)` | bundle@- data inside CenteredWordsVanish; Block is a weight or external polynomial, no direct Prop fields.
`tp3_body_gram_trace_moments_identity_holds` | 3 `GateData φ g` | GateData bundles activation_measurable, activation_growth, gate_measurable and gate_bound; growth and boundedness are substantive.
`tp3_body_gram_trace_moments_identity_holds` | 4 `X : MLPDraw P d s` | Used draw bundle; law requires a measure-preserving map to the specified Gaussian law at every width.
`tp3_mlp_body_gate_spectra_identity_holds` | 3 `GateData φ g` | GateData bundles activation_measurable, activation_growth, gate_measurable and gate_bound; growth and boundedness are substantive.
`tp3_mlp_body_gate_spectra_identity_holds` | 4 `X : MLPDraw P d s` | Used draw bundle; law requires a measure-preserving map to the specified Gaussian law at every width.
`tp3_mlp_body_derivative_esd_identity_holds` | 3 `GateData φ g` | GateData bundles activation_measurable, activation_growth, gate_measurable and gate_bound; growth and boundedness are substantive.
`tp3_mlp_body_derivative_esd_identity_holds` | 4 `∀ᵐ (z : ℝ), HasDerivAt φ (g z) z` | An arbitrary gate need not be the derivative a.e.
`tp3_mlp_body_derivative_esd_identity_holds` | 5 `positive kernel variance or HasDerivAt φ (g 0) 0` | Differentiability at zero is not automatic for a degenerate preactivation.
`tp3_mlp_body_derivative_esd_identity_holds` | 6 `X : MLPDraw P d s` | Used draw bundle; law requires a measure-preserving map to the specified Gaussian law at every width.

## 39 · TP4Class

Theorem | Hypothesis | Why
---|---|---
`tp4_standard_positive_rate_identity_holds` | 2 `(TP4Class.standard L c).Pseudostable` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_quotient_chart_identity_holds` | 2 `p.Pseudostable`; 3 `q.Pseudostable`; 4 `x ∈ TP4Class.poly L` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_nontrivial_facets_identity_holds` | 2 `p.Pseudostable` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_certified_gauges_vs_tp4_identity_holds` | 1 `0 ≤ s`; 2 `0 ≤ t` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_certified_gauges_vs_tp4_identity_holds` | 3 `r ∈ u0.lp.rows`; 4 `d ∈ u0.disjunctions` | Membership inside Solver.FeasibleS; shared solver definitions.
`tp4_stable_of_conditions_identity_holds` | 2 `Smooth N.act`; 3 `∃ x, N.act x ≠ 0` | Smoothness and a nonzero activation are not automatic.
`tp4_stable_of_conditions_identity_holds` | 4 `N.param.Pseudostable` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_stable_of_conditions_identity_holds` | 5 `ξ ≠ 0` | Nonzero input required inside InitialStable; not guaranteed for arbitrary data.
`tp4_stable_of_conditions_identity_holds` | 6 `u : Routine d` | Used Routine bundle; both loss regularity fields are premises.
`tp4_uniform_stable_identity_holds` | 2 `t ∈ Set.Icc 0 (1 / 2)` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_positive_r_kernel_identity_holds` | 1 `Smooth N.act` | Smooth requires differentiability and pseudo-Lipschitz conditions not guaranteed for arbitrary activations.
`tp4_positive_r_kernel_identity_holds` | 2 `N.param.Pseudostable`; 3 `0 < N.param.r` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_gram_change_vanishes_identity_holds` | 1 `Smooth N.act` | Smooth requires differentiability and pseudo-Lipschitz conditions not guaranteed for arbitrary activations.
`tp4_gram_change_vanishes_identity_holds` | 2 `N.param.Pseudostable`; 3 `0 < N.param.r` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_gram_change_vanishes_identity_holds` | 4 `ε > 0` | Tolerance inside shared Programs.CvP.
`tp4_gram_change_vanishes_identity_holds` | 5 `u : Routine d` | Used Routine bundle; both loss regularity fields are premises.
`tp4_trivial_of_strict_facets_identity_holds` | 1 `Smooth N.act` | Smooth requires differentiability and pseudo-Lipschitz conditions not guaranteed for arbitrary activations.
`tp4_trivial_of_strict_facets_identity_holds` | 2 `N.param.Pseudostable`; 3 `¬N.param.ReadoutTight`; 5 `1 / 2 < N.param.initCost (Fin.last (k + 1))` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_trivial_of_strict_facets_identity_holds` | 4 `ε > 0` | Tolerance inside shared Programs.CvP.
`tp4_trivial_of_strict_facets_identity_holds` | 6,7 `u : Routine d` | Used Routine bundle; both loss regularity fields are premises.
`tp4_fixes_of_prefix_pos_identity_holds` | 1 `Smooth N.act` | Smooth requires differentiability and pseudo-Lipschitz conditions not guaranteed for arbitrary activations.
`tp4_fixes_of_prefix_pos_identity_holds` | 2 `N.param.Pseudostable`; 3 `1 / 2 < N.param.initCost (Fin.last (k + 1))`; 4 `0 < prefixRate N.param l` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_fixes_of_prefix_pos_identity_holds` | 5 `u : Routine d` | Used Routine bundle; both loss regularity fields are premises.
`tp4_action_upper_identity_holds` | 1 `Smooth N.act` | Smooth requires differentiability and pseudo-Lipschitz conditions not guaranteed for arbitrary activations.
`tp4_action_upper_identity_holds` | 2 `N.param.Pseudostable`; 3 `1 / 2 < N.param.initCost (Fin.last (k + 1))` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_action_upper_identity_holds` | 4 `u : Routine d` | Used Routine bundle; both loss regularity fields are premises.
`tp4_deterministic_of_zero_r_identity_holds` | 1 `Smooth N.act` | Smooth requires differentiability and pseudo-Lipschitz conditions not guaranteed for arbitrary activations.
`tp4_deterministic_of_zero_r_identity_holds` | 2 `N.param.Pseudostable`; 3 `N.param.r = 0` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_deterministic_of_zero_r_identity_holds` | 4 `u : Routine d` | Used Routine bundle; both loss regularity fields are premises.
`tp4_nontrivial_of_readout_tight_identity_holds` | 2 `p.Pseudostable`; 3 `p.ReadoutTight` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_maximal_of_rate_zero_identity_holds` | 2 `p.Pseudostable`; 3 `Action.rate p a = 0` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_nontriviality_iff_identity_holds` | 2 `p.Pseudostable` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_moves_of_zero_prefix_identity_holds` | 2 `p.Pseudostable`; 3 `prefixRate p l = 0` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_feature_learning_iff_identity_holds` | 2 `p.Pseudostable` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_kernel_regime_iff_identity_holds` | 2 `p.Pseudostable` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_dynamical_dichotomy_identity_holds` | 2 `p.Pseudostable` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_classification_identity_holds` | 2 `p.Pseudostable` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_maximal_hidden_iff_identity_holds` | 2 `p.Pseudostable` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_maximal_readout_iff_identity_holds` | 2 `p.Pseudostable` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_maximal_mup_orbit_identity_holds` | 2 `p.Pseudostable` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4_engine_step_identity_holds` | 1 `Differentiable ℝ φ` | Generic activation need not be differentiable.
`tp4_engine_step_identity_holds` | 3 `u : Routine d` | Used Routine bundle; both loss regularity fields are premises.
`tp4_certified_matrix_trajectory_identity_holds` | 1 `Differentiable ℝ φ` | Generic activation need not be differentiable.
`tp4_certified_matrix_trajectory_identity_holds` | 3 `u : Routine d` | Used Routine bundle; both loss regularity fields are premises.
`tp4_trajectory_mup_identity_holds` | 1 `∀ (t : ℕ), u.sample t = ξ`; 2 `∀ (t : ℕ), u.loss t = loss` | Forces the same data and loss at every step; not a property of all routines.
`tp4_trajectory_mup_identity_holds` | 4 `u : Routine d` | Used Routine bundle; both loss regularity fields are premises.

## 39 · TP4ClassCert

Theorem | Hypothesis | Why
---|---|---
`tp4_certified_optimum_identity_holds` | 1 `r ∈ u0.lp.rows`; 2 `d ∈ u0.disjunctions`; 3 `k < u0.lp.order.length`; 4 `Solver.FeasibleS u0 x`; 5 `∀ j ∈ u0.lp.pins ++ List.take k u0.lp.order, x j = TP4Class.MlpSgd.solution j` | These indices and competitors come from Solver.LexMaxS / FeasibleS, shared with the solver batch.

## 39 · TP4bDich

Theorem | Hypothesis | Why
---|---|---
`tp4b_init_scales_identity_holds` | 1 `E : Experiment H d B` | Used Experiment bundle; activation, optimizer and nonzero are premises.
`tp4b_init_gradient_scales_identity_holds` | 1 `p.InitStable` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4b_init_gradient_scales_identity_holds` | 2 `E : Experiment H d B` | Used Experiment bundle; activation, optimizer and nonzero are premises.
`tp4b_stable_faithful_identity_holds` | 1 `E : Experiment H d B` | Used Experiment bundle; activation, optimizer and nonzero are premises.
`tp4b_fixes_before_active_identity_holds` | 1 `p.InitStable`; 2 `p.InitFaithful`; 3 `p.TrainBounds`; 4 `∀ j ≤ l, 0 < p.radius j.castSucc` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4b_fixes_before_active_identity_holds` | 5 `E : Experiment H d B` | Used Experiment bundle; activation, optimizer and nonzero are premises.
`tp4b_fixes_before_active_identity_holds` | 6 `S : Schedule B` | Used Schedule bundle; regular is a premise.
`tp4b_positive_operator_identity_holds` | 1 `p.InitStable`; 2 `p.InitFaithful`; 3 `p.TrainBounds`; 4 `0 < p.r` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4b_positive_operator_identity_holds` | 5 `E : Experiment H d B` | Used Experiment bundle; activation, optimizer and nonzero are premises.
`tp4b_nontrivial_iff_identity_holds` | 1 `p.InitStable`; 2 `p.InitFaithful`; 3 `p.TrainBounds` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4b_nontrivial_iff_identity_holds` | 4 `E : Experiment H d B` | Used Experiment bundle; activation, optimizer and nonzero are premises.
`tp4b_feature_output_limit_identity_holds` | 1 `p.InitStable`; 2 `p.InitFaithful`; 3 `p.TrainBounds`; 4 `p.r = 0` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4b_feature_output_limit_identity_holds` | 5 `E : Experiment H d B` | Used Experiment bundle; activation, optimizer and nonzero are premises.
`tp4b_feature_output_limit_identity_holds` | 6 `S : Schedule B` | Used Schedule bundle; regular is a premise.
`tp4b_learns_iff_prefix_zero_identity_holds` | 1 `p.InitStable`; 2 `p.InitFaithful`; 3 `p.TrainBounds` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4b_learns_iff_prefix_zero_identity_holds` | 4 `E : Experiment H d B` | Used Experiment bundle; activation, optimizer and nonzero are premises.
`tp4b_feature_iff_zero_identity_holds` | 1 `p.InitStable`; 2 `p.InitFaithful`; 3 `p.TrainBounds` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4b_feature_iff_zero_identity_holds` | 4 `E : Experiment H d B` | Used Experiment bundle; activation, optimizer and nonzero are premises.
`tp4b_nonresonant_dichotomy_identity_holds` | 1 `p.InitStable`; 2 `p.InitFaithful`; 3 `p.TrainBounds`; 4 `p.ActiveOutput` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4b_nonresonant_dichotomy_identity_holds` | 5 `¬E.Resonant p` | Nonresonance is an additional condition on data and dynamics.
`tp4b_nonresonant_dichotomy_identity_holds` | 6 `E : Experiment H d B` | Used Experiment bundle; activation, optimizer and nonzero are premises.
`tp4b_inactive_layer_power_identity_holds` | 1 `0 < ε` | Tolerance inside ReluAsymptote, not claim-local.
`tp4b_inactive_layer_power_identity_holds` | 2 `ReluAsymptote E.φ 2` | Requires the specific power-two activation asymptote.
`tp4b_inactive_layer_power_identity_holds` | 3 `∃ i, E.data a i ≠ 0` | Nonzero data somewhere does not guarantee this particular example is nonzero.
`tp4b_inactive_layer_power_identity_holds` | 4 `E : Experiment 1 d B` | Used Experiment bundle; activation, optimizer and nonzero are premises.
`tp4b_mup_feature_learning_identity_holds` | 1 `E : Experiment H d B` | Used Experiment bundle; activation, optimizer and nonzero are premises.
`tp4b_ntp_operator_identity_holds` | 1 `E : Experiment H d B` | Used Experiment bundle; activation, optimizer and nonzero are premises.
`tp4b_uniform_unique_identity_holds` | 2 `0 ≤ s`; 3 `s ≤ 1 / 2` | Exponent equalities or bounds are substantive; no matching premise or decision.
`tp4b_zero_signal_gradient_identity_holds` | 1 `S.error t = fun x => 0` | Exact zero error is a special signal condition.
`tp4b_zero_signal_gradient_identity_holds` | 2 `E : Experiment H d B` | Used Experiment bundle; activation, optimizer and nonzero are premises.
`tp4b_zero_signal_gradient_identity_holds` | 3 `S : Schedule B` | Used Schedule bundle; regular is a premise.
`tp4b_integral_mul_pos_of_overlap_identity_holds` | 1 `∀ (x : ℝ), 0 ≤ F x`; 2 `∀ (x : ℝ), 0 ≤ G x`; 3 `∀ (x : ℝ), 0 < x → 0 < F x`; 4 `∀ (x : ℝ), 0 < x → 0 < G x` | Sign preservation is not assured for generic F, G.
`tp4b_integral_mul_pos_of_overlap_identity_holds` | 5 `Integrable (fun w => F (X w) * G (Y w)) μ` | Generic functions and measure; not integrability of an executed float tensor.
`tp4b_integral_mul_pos_of_overlap_identity_holds` | 6 `0 < μ {w \| 0 < X w ∧ 0 < Y w}` | Strict overlap probability is a joint law assumption.
`tp4b_jacobian_ket_identity_holds` | 1 `Differentiable ℝ φ`; 2 `Blocks.PLx fun z => deriv φ (z 0)` | Generic activation need not be differentiable with pseudo-Lipschitz derivative.
`tp4b_jacobian_ket_identity_holds` | 3 `NT.SitePL F` | No pseudo-Lipschitz guarantee on the test.
`tp4b_jacobian_ket_identity_holds` | 4 `∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)` | Specified Gaussian draw law required.
`tp4b_baseline_gp_identity_holds` | 1 `Differentiable ℝ φ`; 2 `Blocks.PLx fun z => deriv φ (z 0)` | Generic activation need not be differentiable with pseudo-Lipschitz derivative.
`tp4b_nt_memoryful_identity_holds` | 1 `Smooth φ R` | Smooth bundles diff, derivative, signals and optimizer; arbitrary routines and activations need not meet them.
`tp4b_nt_transport_identity_holds` | 1 `Smooth φ R` | Smooth bundles diff, derivative, signals and optimizer; arbitrary routines and activations need not meet them.
`tp4b_nt_transport_identity_holds` | 2 `∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)` | Specified Gaussian draw law required.
`tp4b_nt_transport_identity_holds` | 3 `initial NT.output → f₀ a.s.` | Pathwise convergence under the coupling is substantive.
`tp4b_mu_bar_energy_identity_holds` | 1 `Smooth φ R` | Smooth bundles diff, derivative, signals and optimizer; arbitrary routines and activations need not meet them.
`tp4b_mu_bar_energy_identity_holds` | 3 `∀ k b, RowKet (trainedRow … k b) (m k b)` | Requires a representing readout for every pseudo-Lipschitz test, not just a probability measure.
`tp4b_mu_bar_energy_identity_holds` | 4 `A : KetTable H d B` | Used KetTable bundle; test and kernel regularity are premises.
`tp4b_clipped_mu_limit_identity_holds` | 1 `Smooth φ R` | Smooth bundles diff, derivative, signals and optimizer; arbitrary routines and activations need not meet them.
`tp4b_clipped_mu_limit_identity_holds` | 2 `θ : Threshold H` | Used threshold family carries strict positivity at every layer; cannot tag the data binder.
`tp4b_clipped_nt_limit_identity_holds` | 1 `Smooth φ R` | Smooth bundles diff, derivative, signals and optimizer; arbitrary routines and activations need not meet them.
`tp4b_clipped_nt_limit_identity_holds` | 2 `θ : Threshold H` | Used threshold family carries strict positivity at every layer; cannot tag the data binder.
`tp4b_clipped_nt_transport_identity_holds` | 1 `Smooth φ R` | Smooth bundles diff, derivative, signals and optimizer; arbitrary routines and activations need not meet them.
`tp4b_clipped_nt_transport_identity_holds` | 2 `∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)` | Specified Gaussian draw law required.
`tp4b_clipped_nt_transport_identity_holds` | 3 `baseline logits → g a.s.` | Pathwise convergence under the coupling is substantive.
`tp4b_clipped_nt_transport_identity_holds` | 4 `θ : Threshold H` | Used threshold family carries strict positivity at every layer; cannot tag the data binder.
`tp4b_clip_multiplier_limit_identity_holds` | 1 `Smooth φ R` | Smooth bundles diff, derivative, signals and optimizer; arbitrary routines and activations need not meet them.
`tp4b_clip_multiplier_limit_identity_holds` | 3 `∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)` | Specified Gaussian draw law required.

## 40 · TrainingNoAtom

Theorem | Hypothesis | Why
---|---|---
`training_sgd_piecewise_linear_identity_holds` | 1 `η ^ 2 * ∑ j, w j ^ 2 ≠ 1` | Injectivity excludes a singular step; no such learning-rate test.
`training_noatom_sgd_identity_holds` | 1 `η² times squared norm of the θ-weighted sum ≠ B²d for every step and slope pattern` | No all-pattern nonresonance test.
`training_noatom_sgd_identity_holds` | 2 `x ≠ 0` | Nonzero probe not automatic.
`training_batch_sgd_relu_limit_identity_holds` | 1 `∀ (b : ℕ), Continuous (dloss b)` | Generic loss derivative need not be continuous.
`training_batch_sgd_relu_limit_identity_holds` | 2 `∀ b < B, ξs b ≠ 0` | Nonzero training examples not guaranteed.
`training_batch_sgd_relu_limit_identity_holds` | 3 `θStarB nonresonance at all steps and patterns` | Limit-gradient nonresonance not decided.
`training_batch_sgd_relu_limit_identity_holds` | 5,6,7 `ε > 0` | Tolerance inside shared Programs.CvP.
`training_batch_sgd_relu_limit_bounded_identity_holds` | 1 `∀ (b : ℕ), Continuous (dloss b)` | Generic loss derivative need not be continuous.
`training_batch_sgd_relu_limit_bounded_identity_holds` | 2 `∀ (b : ℕ) (x : ℝ), \|dloss b x\| ≤ M` | Uniform loss-derivative bound not automatic.
`training_batch_sgd_relu_limit_bounded_identity_holds` | 3 `∀ b < B, ξs b ≠ 0` | Nonzero training examples not guaranteed.
`training_batch_sgd_relu_limit_bounded_identity_holds` | 4 `η² M² max(\|α\|,\|β\|)² Σ ξ² < B d` | Small-step inequality involves the data, derivative bound and slopes.
`training_batch_sgd_relu_limit_bounded_identity_holds` | 6,7,8 `ε > 0` | Tolerance inside shared Programs.CvP.
`training_batch_sgd_relu_limit_horizon_identity_holds` | 2 `∀ (b : ℕ), Continuous (dloss b)` | Generic loss derivative need not be continuous.
`training_batch_sgd_relu_limit_horizon_identity_holds` | 3 `∀ b < B, ξs b ≠ 0` | Nonzero training examples not guaranteed.
`training_batch_sgd_relu_limit_horizon_identity_holds` | 4 `θStarB nonresonance at s < T for every pattern` | Limit-gradient nonresonance not decided.
`training_batch_sgd_relu_limit_horizon_identity_holds` | 8,10,12 `ε > 0` | Tolerance inside shared Programs.CvP.
`training_adam_relu_limit_horizon_identity_holds` | 2 `∀ (b : ℕ), Continuous (dloss b)` | Generic loss derivative need not be continuous.
`training_adam_relu_limit_horizon_identity_holds` | 3 `0 ≤ M` | Sign of the proposed bound not checked independently.
`training_adam_relu_limit_horizon_identity_holds` | 4 `\|thetaStarA p\| ≤ M before T B` | Prescribed bound enters the small-step hypothesis.
`training_adam_relu_limit_horizon_identity_holds` | 5 `∀ b < B, ξs b ≠ 0` | Nonzero training examples not guaranteed.
`training_adam_relu_limit_horizon_identity_holds` | 8 `0 < β₂`; 10 `0 < ε` | The optimizer admits zero; strict positivity is stronger.
`training_adam_relu_limit_horizon_identity_holds` | 11 `(lipSeq (wBound …) η β₁ β₂ ε T).1 < 1` | No test ensures the finite-horizon Lipschitz bound is below one.
`training_adam_relu_limit_horizon_identity_holds` | 15,17,19 `ε > 0` | Tolerance inside shared Programs.CvP.
`training_noatom_sgd_sharp_identity_holds` | 1 `η ≠ 0` | Nonzero learning rate required by the counterexample.

## 40 · TransformerAdam

Theorem | Hypothesis | Why
---|---|---
`transformer_adam_executed_identity_holds` | 1 `Ws : Idx ((tfF c).net.nMat T) n → ℝ` | bundle@- data used in the execution.
`transformer_own_executed_identity_holds` | 1 `Ws : Idx ((tfF c).net.nMat T) n → ℝ` | bundle@- data used in the execution.
`transformer_adam_gradient_identity_holds` | 1 `0 < c.εN` | Norm.norm permits zero; strict positivity is not enforced.
`transformer_adam_gradient_identity_holds` | 2 `∀ u ∈ K, AdamNet.LipAt c.act u`; 3 `∀ u ∉ K, HasDerivAt c.act (c.dact u) u` | Regularity on K and derivative agreement off K need not hold for arbitrary functions.
`transformer_adam_gradient_identity_holds` | 4 `HasFDerivAt (c.loss p) with c.dl at every f` | The supplied gradient need not be the Fréchet derivative.
`transformer_adam_spec_identity_holds` | 1 `Transformer.Reg c` | Mixed Transformer.Reg conditions; no premise covering the bundle.
`transformer_adam_spec_identity_holds` | 2 `a : (Transformer.tfF c).GTag` | Used GTag data inside AdamNet.WF; index alias, no independent Prop fields.
`transformer_adam_limit_program_identity_holds` | 1 `Transformer.Reg c` | Mixed Transformer.Reg conditions; no premise covering the bundle.
`transformer_adam_limit_program_identity_holds` | 3,4,5,6,8,11 `0 < ε` | Tolerance inside shared InProb.ToZero via ToConst.
`transformer_adam_limit_program_identity_holds` | 10 `Limits.PseudoLipschitz F K 1` | Generic test need not be pseudo-Lipschitz.
`transformer_adam_limit_identity_holds` | 1 `Transformer.Reg c` | Mixed Transformer.Reg conditions; no premise covering the bundle.
`transformer_adam_limit_identity_holds` | 2 `Limits.PseudoLipschitz F K 1` | Generic test need not be pseudo-Lipschitz.
`transformer_adam_qk_step1_identity_holds` | 1 `Transformer.Reg c` | Mixed Transformer.Reg conditions; no premise covering the bundle.
`transformer_adam_qk_step1_identity_holds` | 3,4,5,6 `0 < ε` | Tolerance inside shared InProb.ToZero via ToConst.
`transformer_adam_witness_reg_identity_holds` | 1 `Transformer.Witness c` | Mixed Transformer.Witness conditions; no premise covering the bundle.
`transformer_adam_witness_gram_pos_identity_holds` | 1 `Transformer.Witness c` | Mixed Transformer.Witness conditions; no premise covering the bundle.
`transformer_adam_feature_learning_identity_holds` | 1 `Transformer.Witness c` | Mixed Transformer.Witness conditions; no premise covering the bundle.
`transformer_adam_qk_step1_law_identity_holds` | 1 `Transformer.Reg c` | Mixed Transformer.Reg conditions; no premise covering the bundle.
`transformer_adam_qk_step1_law_identity_holds` | 2,3,4,5 `ε > 0` | Tolerance inside shared Programs.CvP.

## 40 · WidthRegion

Theorem | Hypothesis | Why
---|---|---
`two_use_width_region_identity_holds` | 3 `min(a j, b j) → ∞` | Width schedule need not make both dimensions diverge.
`two_use_width_region_identity_holds` | 4 `WidthRegion.PolyBdd h`; 5 `WidthRegion.PolyBdd f`; 6 `WidthRegion.PolyBdd v` | Measurability and polynomial growth of the generic functions not assured.
`two_use_width_region_identity_holds` | 7 `0 < ε`; 8 `1 ≤ t` | Tolerance and rate index inside TwoUseUniform, not a claim-local binder.

## 40 · DyckTower

Theorem | Hypothesis | Why
---|---|---
`vardim_borel_tower_identity_holds` | 2 `0 ≤ R` | Sign condition on a bound for width-ratio products.
`vardim_borel_tower_identity_holds` | 4 `U : Usage C M 0`; 5 `W : Tower.Witness U k r` | Used Usage / Tower.Witness bundles; see structural conditions above.
`vardim_tower_window_identity_holds` | 2 `0 ≤ R` | Sign condition on a bound for width-ratio products.
`vardim_tower_window_identity_holds` | 3 `1 < t` | Window condition needs a strict margin above one.
`vardim_tower_window_identity_holds` | 4 `U : Usage C M 0`; 5 `W : Tower.Witness U k r` | Used Usage / Tower.Witness bundles; see structural conditions above.
`vardim_shifted_variance_identity_holds` | 1 `0 < m`; 2 `p.natDegree ≤ m` | Top-degree estimate requires a positive degree cap on the polynomial.
`vardim_shifted_variance_identity_holds` | 3 `0 < q` | Strictly positive variance not automatic.
`vardim_shifted_variance_identity_holds` | 4 `p : Polynomial ℝ` | Used polynomial data; not a claim premise.
`vardim_polynomial_pivot_floor_identity_holds` | 2 `Tower.Once P.mat P.tr K` | No repeated oriented matrix uses allowed before K.
`vardim_polynomial_pivot_floor_identity_holds` | 4 `∀ (i : ℕ), Measurable.PolyBounded fun u => P.gate i u 0` | Polynomial growth of arbitrary gates not guaranteed.
`vardim_polynomial_pivot_floor_identity_holds` | 5 `∀ j < K, Tower.Leading fun u => P.gate j u 0` | Leading polynomial term and nonvanishing are extra conditions.
`vardim_polynomial_pivot_floor_identity_holds` | 6 `P : Program C M 0` | Used Program data with inherited ordered field.
`vardim_borel_pivot_floor_identity_holds` | 2 `Tower.Once P.mat P.tr K` | No repeated oriented matrix uses allowed before K.
`vardim_borel_pivot_floor_identity_holds` | 4 `∀ (i : ℕ), Measurable.PolyBounded fun u => P.gate i u 0` | Polynomial growth of arbitrary gates not guaranteed.
`vardim_borel_pivot_floor_identity_holds` | 5 `∀ j < K, gate j not a.e. zero under stdPi j` | Each gate must be nonzero on positive Gaussian mass.
`vardim_borel_pivot_floor_identity_holds` | 6 `P : Program C M 0` | Used Program data with inherited ordered field.

## 40 · DyckConverse

Theorem | Hypothesis | Why
---|---|---
`vardim_stein_inner_variance_identity_holds` | 2 `mat j ≠ mat r on T.derive.chain.tail` | Requires the root matrix not be reused inside the chain.
`vardim_stein_inner_variance_identity_holds` | 4 `U : Usage C M 0`; 5 `T : Refocusing U k r` | Used Usage / Refocusing bundle; see structural conditions above.
`vardim_stein_inner_variance_identity_holds` | 6 `n : PosProfile C` | Used PosProfile data; subtype proof requires positive widths in every class.
`vardim_stein_downstream_converse_identity_holds` | 2 `List.IsChain (fun i j => i ∈ U.reads j) (k :: (t ++ [a]))` | Requires every downstream edge to be a declared read.
`vardim_stein_downstream_converse_identity_holds` | 3 `∀ (i : Fin j), ↑i ∈ U.reads j → u i = v i` | Agreement on read indices inside ChainAdmissible, not claim-local.
`vardim_stein_downstream_converse_identity_holds` | 4,5 `k < a + 1` | Instruction bounds inside shared integrands and constantRelations.
`vardim_stein_downstream_converse_identity_holds` | 6 `chainProgram pivot = 0` | Zero-pivot branch inside shared constantRelations.
`vardim_stein_downstream_converse_identity_holds` | 7 `0 < p` | Positive test power; the zeroth power has no fluctuation.
`vardim_stein_downstream_converse_identity_holds` | 8 `1 ≤ 2 * δ * ↑p` | Quantitative threshold on the growth exponent and test power.
`vardim_stein_downstream_converse_identity_holds` | 9 `output width^δ ≤ T.monomial U n` | Width-ratio growth is a substantive schedule restriction.
`vardim_stein_downstream_converse_identity_holds` | 10 `frequently output width^δ ≤ T.monomial U (n j)` | Repeated growth is not assured along every schedule.
`vardim_stein_downstream_converse_identity_holds` | 11 `U : Usage C M 0`; 12 `T : Refocusing U k r` | Used Usage / Refocusing bundle; see structural conditions above.
`vardim_stein_downstream_converse_identity_holds` | 13,14 `n : PosProfile C`; 15 `n : ℕ → PosProfile C` | Used PosProfile data; subtype proof requires positive widths in every class.
`vardim_stein_moving_centre_converse_identity_holds` | 2 `∀ (i : Fin j), ↑i ∈ U.reads j → u i = v i` | Agreement on read indices inside ChainAdmissible, not claim-local.
`vardim_stein_moving_centre_converse_identity_holds` | 3,4 `k < k✝ + 1` | Instruction bounds inside shared integrands and constantRelations.
`vardim_stein_moving_centre_converse_identity_holds` | 5 `chainProgram pivot = 0` | Zero-pivot branch inside shared constantRelations.
`vardim_stein_moving_centre_converse_identity_holds` | 6 `1 ≤ 2 * δ * ↑p` | Quantitative threshold on the growth exponent and test power.
`vardim_stein_moving_centre_converse_identity_holds` | 7 `output width^δ ≤ T.monomial U n` | Width-ratio growth is a substantive schedule restriction.
`vardim_stein_moving_centre_converse_identity_holds` | 8 `frequently output width^δ ≤ T.monomial U (n j)` | Repeated growth is not assured along every schedule.
`vardim_stein_moving_centre_converse_identity_holds` | 9 `U : Usage C M 0`; 10 `T : Refocusing U k r` | Used Usage / Refocusing bundle; see structural conditions above.
`vardim_stein_moving_centre_converse_identity_holds` | 11,12 `n : PosProfile C`; 13 `n : ℕ → PosProfile C` | Used PosProfile data; subtype proof requires positive widths in every class.
`vardim_stein_inner_converse_identity_holds` | 2 `mat j ≠ mat r on T.derive.chain.tail` | Requires the root matrix not be reused inside the chain.
`vardim_stein_inner_converse_identity_holds` | 4 `∀ (i : Fin j), ↑i ∈ U.reads j → u i = v i` | Agreement on read indices inside ChainAdmissible, not claim-local.
`vardim_stein_inner_converse_identity_holds` | 5,6 `k < k✝ + 1` | Instruction bounds inside shared integrands and constantRelations.
`vardim_stein_inner_converse_identity_holds` | 7 `chainProgram pivot = 0` | Zero-pivot branch inside shared constantRelations.
`vardim_stein_inner_converse_identity_holds` | 8 `0 < p` | Positive test power; the zeroth power has no fluctuation.
`vardim_stein_inner_converse_identity_holds` | 9 `1 ≤ 2 * δ * ↑p` | Quantitative threshold on the growth exponent and test power.
`vardim_stein_inner_converse_identity_holds` | 10 `output width^δ ≤ T.monomial U n` | Width-ratio growth is a substantive schedule restriction.
`vardim_stein_inner_converse_identity_holds` | 11 `frequently output width^δ ≤ T.monomial U (n j)` | Repeated growth is not assured along every schedule.
`vardim_stein_inner_converse_identity_holds` | 12 `U : Usage C M 0`; 13 `T : Refocusing U k r` | Used Usage / Refocusing bundle; see structural conditions above.
`vardim_stein_inner_converse_identity_holds` | 14,15 `n : PosProfile C`; 16 `n : ℕ → PosProfile C` | Used PosProfile data; subtype proof requires positive widths in every class.
