/- Checked CDC-network claims for commensurate, real-ratio and varying profiles. -/
import TensorEngine.Generated.Vardim
import TensorEngine.Proofs.BorelFeedback.VarDim.Necessity
import TensorEngine.Proofs.BorelFeedback.VarDim.Counterexamples
import TensorEngine.Proofs.BorelFeedback.VarDim.DecoderCounterexample
import TensorEngine.Proofs.BorelFeedback.VarDim.SpikePopulation
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectNecessity
import TensorEngine.Proofs.BorelFeedback.VarDim.CompanionIdentification
import TensorEngine.Proofs.Blocks.CDCExpansionCorrection
import TensorEngine.Proofs.Blocks.CDCMomentWitnessFinite
import TensorEngine.Proofs.Blocks.CDCMomentWitnessLimit
import TensorEngine.Proofs.Blocks.UniversalWitness
import TensorEngine.Proofs.VardimRate.BorelInitial
import TensorEngine.Proofs.VardimRate.ForwardFeedback
import TensorEngine.Proofs.VardimRate.SharedRate
import TensorEngine.Proofs.VardimRate.SharedStepWitness
import TensorEngine.Proofs.VardimRate.TransposeExponent

namespace TensorEngine

theorem rectangular_master_univ_identity_holds : rectangular_master_univ_identity :=
  fun S => Blocks.block_master_univ S

theorem rectangular_relu_backprop_identity_holds : rectangular_relu_backprop_identity :=
  fun d hd => ⟨Blocks.CDC.Backprop.master_forward_executed d hd, Blocks.CDC.Backprop.master_executed d hd⟩

theorem rectangular_transpose_limit_identity_holds : rectangular_transpose_limit_identity :=
  ⟨Blocks.RectangularTranspose.mse, Blocks.RectangularTranspose.mean_tendsto⟩

theorem rectangular_univ_witness_identity_holds : rectangular_univ_witness_identity :=
  Blocks.block_univ_rademacher_witness

theorem stacked_relu_backprop_identity_holds : stacked_relu_backprop_identity :=
  fun d hd => ⟨Blocks.CDC.Backprop.Stacked.master_forward_executed d hd,
    Blocks.CDC.Backprop.Stacked.master_executed d hd⟩

theorem cdc_class_master_identity_holds : cdc_class_master_identity :=
  fun S hφ hψ => Blocks.CDC.classRows_master_stable (Blocks.CDC.blockPL_of_jointPL hφ hψ)

theorem cdc_channel_factorization_identity_holds : cdc_channel_factorization_identity :=
  fun S hφ hψ => Blocks.CDC.classLimit_factorization_all_stable (Blocks.CDC.blockPL_of_jointPL hφ hψ)

theorem cdc_expansion_witness_identity_holds : cdc_expansion_witness_identity :=
  fun d hd => ⟨Blocks.CDC.expansion_canonicalDot d hd, Blocks.CDC.expansion_canonical_master d hd⟩

theorem cdc_class_universality_identity_holds : cdc_class_universality_identity :=
  fun S => Blocks.CDC.netsor_master_vardim_commensurate_univ S

theorem cdc_master_commensurate_identity_holds : cdc_master_commensurate_identity :=
  fun S => Blocks.CDC.netsor_master_vardim_commensurate S

theorem cdc_plus_master_commensurate_identity_holds : cdc_plus_master_commensurate_identity :=
  fun S => Blocks.CDC.netsor_plus_master_vardim_commensurate S

theorem cdc_moment_feedback_witness_identity_holds : cdc_moment_feedback_witness_identity :=
  ⟨Blocks.CDC.MomentWitness.not_momentFree, Blocks.CDC.MomentWitness.rankStable,
    Blocks.CDC.MomentWitness.empirical_moment_not_ae_constant,
    Blocks.CDC.MomentWitness.final_input_not_ae_fixed_scale,
    Blocks.CDC.MomentWitness.plus_master_energy⟩

theorem cdc_silu_universality_witness_identity_holds : cdc_silu_universality_witness_identity :=
  ⟨Blocks.CDC.silu_not_affine, Blocks.CDC.rademacher_ne_gaussian,
    Blocks.CDC.siluExpansion_rademacher_master⟩

theorem cdc_zdot_identification_identity_holds : cdc_zdot_identification_identity := by
  intro C _ D S hφ hψ hMF K k
  exact ⟨fun ξ => Blocks.CDC.blockZ_eq_canonicalRow S
    (Blocks.CDC.blockPL_of_jointPL hφ hψ) (Blocks.CDC.momentFree_blocks hMF) K ξ k,
    fun {_} hi hic => Blocks.CDC.canonicalDot_normal S
      (Blocks.CDC.blockPL_of_jointPL hφ hψ) (Blocks.CDC.momentFree_blocks hMF) k hi hic⟩

theorem cdc_plus_zdot_identification_identity_holds : cdc_plus_zdot_identification_identity := by
  intro C _ S ρ T L p P hρ hT
  exact VardimReal.cdc_plus_zdot_identification S ρ P hρ hT

theorem cdc_plus_zdot_derivative_identity_holds : cdc_plus_zdot_derivative_identity := by
  intro C _ S ρ T L p P hρ k hd
  exact VardimReal.cdc_plus_zdot_derivative S ρ P hρ k hd

theorem cdc_iid_law_identity_holds : cdc_iid_law_identity :=
  fun S hφ hψ => Blocks.CDC.classZ_iid_stable (Blocks.CDC.blockPL_of_jointPL hφ hψ)

theorem cdc_gaussian_kernel_identity_holds : cdc_gaussian_kernel_identity :=
  fun S hφ hψ hMF K => ⟨Blocks.CDC.hasGaussianLaw_blockHat S K,
    Blocks.CDC.integral_blockHat S, Blocks.CDC.blockHat_kernel_canonical S
      (Blocks.CDC.blockPL_of_jointPL hφ hψ) (Blocks.CDC.momentFree_blocks hMF)⟩

theorem cdc_channel_witness_identity_holds : cdc_channel_witness_identity :=
  ⟨Blocks.CDC.fourFactor_nonconstant, Blocks.CDC.fourExpansion_factorization,
    Blocks.CDC.constantUse_forward_variance, Blocks.CDC.constantUse_transpose_variance⟩

theorem cdc_master_real_ratios_identity_holds : cdc_master_real_ratios_identity :=
  fun S => VardimReal.netsor_master_vardim_real_deg1_test S

theorem cdc_plus_master_real_ratios_identity_holds : cdc_plus_master_real_ratios_identity :=
  ⟨fun S _ _ _ P ρ hρ c ψ _ _ hψ n hn => VardimReal.netsor_plus_master_vardim_real_feedback_pl S P ρ hρ c ψ hψ n hn,
    fun _ _ _ J => J.toPL⟩

theorem cdc_plus_real_ratio_witness_identity_holds : cdc_plus_real_ratio_witness_identity :=
  ⟨⟨_, VardimReal.feedbackSpec_feedback 3⟩, VardimReal.feedbackSpec_not_degree_two,
    VardimReal.feedbackSpec_reads_moment, fun ρ hρ n hn => VardimReal.moment_feedback_real_ratio_instance ρ hρ n hn,
    VardimReal.moment_feedback_ratio_sensitive⟩

-- These identities quantify over the full theorem signatures, including implicit parameters and instances.
theorem vardim_forward_rate_identity_holds : vardim_forward_rate_identity :=
  @VardimReal.vardim_forward_rate

theorem vardim_complete_of_summable_identity_holds : vardim_complete_of_summable_identity :=
  @VardimReal.vardim_complete_of_summable

theorem vardim_as_of_summable_identity_holds : vardim_as_of_summable_identity :=
  @VardimReal.vardim_as_of_summable

theorem vardim_as_balanced_profiles_identity_holds : vardim_as_balanced_profiles_identity :=
  @VardimReal.vardim_as_balanced_profiles

theorem vardim_gaussian_forward_rate_identity_holds : vardim_gaussian_forward_rate_identity :=
  fun I S φ _ _ _ hf hφ c ψ _ _ hψ ε hε s => I.realLimit_encoded_eq_pl S φ hf hφ c hψ.continuous.measurable ▸
    I.forward_rate S φ hf hφ c ψ hψ ε hε s

theorem vardim_gaussian_as_of_summable_identity_holds : vardim_gaussian_as_of_summable_identity :=
  fun I S φ _ _ _ hf hφ c ψ _ _ hψ n hn _ hs _ _ μ q hq hlaw =>
    I.realLimit_encoded_eq_pl S φ hf hφ c hψ.continuous.measurable ▸
      I.as_of_summable S φ hf hφ c ψ hψ n hn hs μ q hq hlaw

theorem vardim_balanced_rate_identity_holds : vardim_balanced_rate_identity :=
  @VardimReal.vardim_balanced_rate

theorem vardim_balanced_complete_identity_holds : vardim_balanced_complete_identity :=
  @VardimReal.vardim_balanced_complete

theorem vardim_balanced_as_of_summable_identity_holds : vardim_balanced_as_of_summable_identity :=
  @VardimReal.vardim_balanced_as_of_summable

theorem vardim_feedback_balanced_rate_identity_holds : vardim_feedback_balanced_rate_identity :=
  @VardimReal.vardim_feedback_balanced_rate

theorem vardim_feedback_forward_rate_identity_holds : vardim_feedback_forward_rate_identity :=
  fun S _ _ _ _ _ _ _ P hfw hf c => ⟨fun _ hρ => VardimReal.Forward.classRowLimit_eq_one S hfw hρ c _,
    fun hε s => VardimReal.vardim_feedback_forward_rate S P hfw hf c hε s⟩

theorem vardim_feedback_as_of_summable_identity_holds : vardim_feedback_as_of_summable_identity :=
  @VardimReal.vardim_feedback_as_of_summable

theorem vardim_feedback_as_balanced_profiles_identity_holds : vardim_feedback_as_balanced_profiles_identity :=
  @VardimReal.vardim_feedback_as_balanced_profiles

theorem vardim_feedback_as_of_ratio_identity_holds : vardim_feedback_as_of_ratio_identity :=
  @VardimReal.vardim_feedback_as_of_ratio

theorem vardim_feedback_balanced_witness_identity_holds : vardim_feedback_balanced_witness_identity :=
  @VardimReal.feedbackSpec_alternating_as

/-- The one- and two-layer native input experiments both use TP1's width product. -/
theorem vardim_slow_min_not_as_identity_holds : vardim_slow_min_not_as_identity :=
  VardimRate.vardim_slow_min_not_as

theorem vardim_unbalanced_transpose_not_prob_identity_holds : vardim_unbalanced_transpose_not_prob_identity :=
  VardimRate.vardim_unbalanced_transpose_not_prob

theorem localize_moment_feedback_identity_holds : localize_moment_feedback_identity := by
  intro C _ _ S T ρ r L p ν n P hρ hν hn
  exact VardimReal.localize_moment_feedback P hρ hν hn

theorem local_feedback_master_real_ratios_identity_holds : local_feedback_master_real_ratios_identity := by
  intro C _ _ S T ρ r L p ν n P hρ hν hn
  exact VardimReal.local_feedback_master_real_ratios P hρ hν hn

theorem rms_norm_layer_norm_real_ratios_identity_holds : rms_norm_layer_norm_real_ratios_identity := by
  intro ρ hρ n ν hν hn
  exact VardimReal.rmsNorm_layerNorm_real_ratios ρ hρ hν hn

theorem uniform_tight_empirical_abs_power_identity_holds : uniform_tight_empirical_abs_power_identity := by
  intro C _ _ _ S T R hR hlocal k hk q hq δ hδ
  exact VardimReal.uniform_tight_empiricalAbsPower S hR hlocal hk hq hδ

theorem cdc_bplike_plus_master_real_ratios_identity_holds : cdc_bplike_plus_master_real_ratios_identity := by
  intro C _ _ S D T E ρ L p P hT hρ rd hBP n w hw hn
  exact VardimReal.cdc_bplike_plus_master_real_ratios E ρ P hT hρ rd hBP n w hw hn

open Filter Topology MeasureTheory ProbabilityTheory VardimReal VardimReal.VarDimWitness in
theorem cdc_bplike_plus_witness_identity_holds : cdc_bplike_plus_witness_identity := by
  obtain ⟨⟨L, p, P⟩, hT⟩ := regular
  have hpop (r : ℝ) (hr : 0 < r) :
      let ρ : Fin 2 → ℝ := ![1, r]
      seeds.Covariance ρ ∧ seeds.encoded.alpha ρ 2 = 2 ∧ seeds.rowCov ρ 1 2 2 = 2 ∧
        seeds.rowCov ρ 0 3 3 = 18 * r ∧ seeds.encoded.alpha ρ 4 = 18 * r := by
    obtain ⟨hc, hθ, hfwd, hback, henergy, -⟩ := population r hr
    exact ⟨hc, hθ, hfwd, hback, henergy⟩
  let n (m : ℕ) (c : Fin 2) := if c = 0 then m else 2 * m
  let ρ : Fin 2 → ℝ := ![1, 2]
  have hn (c : Fin 2) : Tendsto (fun m : ℕ => (n m c : ℝ) / m) atTop (𝓝 (ρ c)) := by
    apply tendsto_const_nhds.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with m hm
    have hne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
    fin_cases c <;> simp [n, ρ, hne, mul_div_assoc]
  have hρ (c : Fin 2) : 0 < ρ c := by fin_cases c <;> norm_num [ρ]
  obtain ⟨_, _, _, _, hm⟩ := cdc_bplike_plus_master_real_ratios seeds ρ P hT hρ rd bplike n id tendsto_id hn
  obtain ⟨_, hθ, _, _, henergy⟩ := hpop 2 (by norm_num)
  refine ⟨⟨L, p, P⟩, hT, bplike, ?_, hpop, ?_, ?_⟩
  · norm_num [ClassSeeds.body, spec]
  · simpa only [ρ, hθ] using hm 2 (by decide)
  · simpa only [ρ, henergy, show (18 : ℝ) * 2 = 36 by norm_num] using hm 4 le_rfl

theorem vardim_feedback_initial_balanced_rate_identity_holds : vardim_feedback_initial_balanced_rate_identity := by
  intro C _ _ _ S D T E L R p P c f hf ε hε s
  exact VardimReal.vardim_feedback_initial_balanced_rate E P c hf hε s

theorem vardim_feedback_initial_as_of_summable_identity_holds : vardim_feedback_initial_as_of_summable_identity := by
  intro C _ _ _ S D T E L R p P c n hbox s hs Ω _ Pr q hq hlaw
  exact VardimReal.vardim_feedback_initial_as_of_summable E P c n hbox hs Pr q hq hlaw

theorem vardim_feedback_initial_as_balanced_profiles_identity_holds :
    vardim_feedback_initial_as_balanced_profiles_identity := by
  intro C _ _ _ S D T E L R p P hR c f hf Ω _ Pr q hq hlaw
  exact VardimReal.vardim_feedback_initial_as_balanced_profiles E P hR c hf Pr q hq hlaw

theorem vardim_feedback_initial_as_of_ratio_identity_holds : vardim_feedback_initial_as_of_ratio_identity := by
  intro C _ _ _ S D T E L p P c ρ hρ n w hn s hs Ω _ Pr q hq hlaw
  exact VardimReal.vardim_feedback_initial_as_of_ratio E P c hρ n hn hs Pr q hq hlaw

theorem vardim_feedback_initial_bplike_law_identity_holds : vardim_feedback_initial_bplike_law_identity := by
  intro C _ _ S D T E L p P ρ hρ rd hBP
  exact E.rowLimit_bplike P hρ rd hBP

open VardimReal VardimReal.VarDimWitness in
theorem vardim_feedback_initial_witness_identity_holds : vardim_feedback_initial_witness_identity := by
  refine ⟨regular.1, bplike, fun i => ⟨rfl, Matrix.one_apply_eq i⟩, by norm_num [ClassSeeds.body, spec],
    fun m => ⟨rfl, rfl⟩, ?_⟩
  intro Ω _ Pr q hq hlaw
  exact initial_alternating_as Pr q hq hlaw

theorem vardim_shared_innovations_as_identity_holds : vardim_shared_innovations_as_identity :=
  @VardimReal.vardim_shared_innovations_as

theorem vardim_gaussian_shared_innovations_as_identity_holds : vardim_gaussian_shared_innovations_as_identity :=
  fun S _ I φ hf hφ => (I.shared_innovations_as S φ hf hφ).imp_right fun h => h.mono fun _ hE c ψ hψ =>
    I.realLimit_encoded_eq_pl S φ hf hφ c hψ.choose_spec.choose_spec.continuous.measurable ▸ hE c ψ hψ

theorem vardim_shared_feedback_as_identity_holds : vardim_shared_feedback_as_identity :=
  @VardimReal.vardim_shared_feedback_as

theorem vardim_shared_feedback_witness_identity_holds : vardim_shared_feedback_witness_identity :=
  VardimReal.rmsVarSpec_shared_feedback_as

theorem vardim_shared_vs_product_identity_holds : vardim_shared_vs_product_identity :=
  VardimRate.vardim_shared_vs_product

theorem vardim_shared_innovations_rate_identity_holds : vardim_shared_innovations_rate_identity :=
  fun S _ P hf hφ hφc c ψ hψm hψ hψc ε hε s =>
    VardimReal.vardim_shared_innovations_rate S P hf hφ hφc c ψ hψm hψ hψc ε hε s

theorem vardim_borel_forward_rate_identity_holds : vardim_borel_forward_rate_identity :=
  ⟨fun S _ _ _ hmf hm hf hφ _ _ hψm hψ _ hε s =>
    VardimReal.Forward.vardim_borel_forward_rate S ⟨hmf, hm⟩ hf hφ _ hψm hψ hε s,
    fun S _ _ _ hmf hm hf hφ _ _ hψm hψ _ hε s =>
      VardimReal.Forward.vardim_controlled_forward_rate S ⟨hmf, hm⟩ hf hφ _ hψm hψ hε s⟩

theorem vardim_borel_as_of_summable_identity_holds : vardim_borel_as_of_summable_identity :=
  ⟨fun S _ _ _ hmf hm hf hφ _ _ hψm hψ n hn s hs _ _ μ W hW hlaw => VardimReal.Forward.ae_tendsto_of_profileBound S
      (fun _ hε => VardimReal.Forward.vardim_borel_forward_rate S ⟨hmf, hm⟩ hf hφ _ hψm hψ hε s) n hn hs μ W hW hlaw,
    fun S _ _ _ hmf hm hf hφ _ _ hψm hψ n hn s hs _ _ μ W hW hlaw => VardimReal.Forward.ae_tendsto_of_profileBound S
      (fun _ hε => VardimReal.Forward.vardim_controlled_forward_rate S ⟨hmf, hm⟩ hf hφ _ hψm hψ hε s) n hn hs μ W
      hW hlaw⟩

theorem vardim_controlled_as_poly_profiles_identity_holds : vardim_controlled_as_poly_profiles_identity :=
  fun S _ _ _ hmf hm hf hφ c _ hψm hψ D _ _ μ W hW hlaw =>
    VardimReal.Forward.vardim_controlled_as_poly_profiles S ⟨hmf, hm⟩ hf hφ c hψm hψ D μ W hW hlaw

theorem vardim_borel_gaussian_forward_rate_identity_holds : vardim_borel_gaussian_forward_rate_identity :=
  ⟨fun I S φ _ _ _ hf hφm hφ => I.forward_limit_of_class S φ
      (fun _ _ hA hr hf => TPCor.polynomial_comp_of_growth hf hA hr) hf hφm
      (Programs.Measurable.polyClass (VardimReal.Forward.measurable_rowGate _ (I.encoded_measProgram S φ hφm)))
      (fun _ => Programs.Measurable.PolyBounded.const 0) (fun _ => Programs.Measurable.PolyBounded.const 1) hφ,
    fun I S φ _ _ _ hf hφm hφ => I.forward_limit_of_class S φ
      (fun _ _ hA hr hf => TPCor.controlled_comp_of_growth hf hA hr) hf hφm
      (Programs.Measurable.ctrlClass (fun _ _ _ => rfl)
        (VardimReal.Forward.measurable_rowGate _ (I.encoded_measProgram S φ hφm)))
      (fun _ => Programs.Measurable.controlled_const 0) (fun _ => Programs.Measurable.controlled_const 1) hφ⟩

theorem vardim_borel_gaussian_as_of_summable_identity_holds : vardim_borel_gaussian_as_of_summable_identity :=
  have h := vardim_borel_gaussian_forward_rate_identity_holds
  ⟨fun I S φ _ _ _ hf hφm hφ c ψ hψm hψ n hn s hs _ _ μ q hq hlaw =>
    ProgramsAS.ae_tendsto_of_summable (X := fun m => I.inputAverage S φ (n m) c ψ) (fun ε hε =>
      (((h.1 I S φ hf hφm hφ).2.2.2.2 c ψ hψm hψ).2 ε hε s).tsum_ne_top n hn hs) μ q hq hlaw,
    fun I S φ _ _ _ hf hφm hφ c ψ hψm hψ n hn s hs _ _ μ q hq hlaw =>
    ProgramsAS.ae_tendsto_of_summable (X := fun m => I.inputAverage S φ (n m) c ψ) (fun ε hε =>
      (((h.2 I S φ hf hφm hφ).2.2.2.2 c ψ hψm hψ).2 ε hε s).tsum_ne_top n hn hs) μ q hq hlaw⟩

theorem vardim_borel_gaussian_witness_identity_holds : vardim_borel_gaussian_witness_identity :=
  have hφm : ∀ k < 1, Measurable fun u => VardimRate.gaussStepSpec.σ k * VardimRate.gaussStepGate k u := fun k _ => by
    simpa only [VardimRate.gaussStepSpec, one_mul] using VardimRate.gaussStepGate_measurable k
  have hφ : ∀ k < 1, Programs.Measurable.PolyBounded fun u =>
      VardimRate.gaussStepSpec.σ k * VardimRate.gaussStepGate k u := fun k _ => by
    simpa only [VardimRate.gaussStepSpec, one_mul] using VardimRate.gaussStepGate_polyBounded k
  have hf : VardimRate.gaussStepSpec.Forward 1 := fun _ _ => rfl
  have hrate := ((vardim_borel_gaussian_forward_rate_identity_holds.1 VardimRate.gaussStepInputs
    VardimRate.gaussStepSpec VardimRate.gaussStepGate hf hφm hφ).2.2.2.2 false VardimRate.gaussStepTest
    VardimRate.gaussStepTest_measurable VardimRate.gaussStepTest_polyBounded).2
  have hs : (∑' m, ((VardimReal.minDim (VardimRate.stepProfile m) : ENNReal)⁻¹) ^ 2) ≠ ⊤ := by
    convert Rate.tsum_inv_sq_ne_top (C := 1) ENNReal.one_ne_top using 2
    funext m
    rw [VardimRate.minDim_stepProfile, ← ENNReal.inv_pow, one_div, Nat.cast_add_one]
  ⟨fun h0 => by simpa using congrFun h0 0, VardimRate.classLoading_block.1, VardimRate.classLoading_block.2,
    by simp, hf, hφm, hφ, VardimRate.gaussStepTest_measurable, VardimRate.gaussStepTest_polyBounded,
    VardimRate.not_continuous_gaussStepGate, VardimRate.not_continuous_gaussStepTest, VardimRate.integral_test,
    by simpa only [VardimRate.integral_test] using hrate,
    fun μ q hq hlaw => by
      have h := vardim_borel_gaussian_as_of_summable_identity_holds.{_, 0}.1 VardimRate.gaussStepInputs
        VardimRate.gaussStepSpec VardimRate.gaussStepGate hf hφm hφ false VardimRate.gaussStepTest
        VardimRate.gaussStepTest_measurable VardimRate.gaussStepTest_polyBounded VardimRate.stepProfile
        VardimRate.stepProfile_pos 2 hs μ q hq hlaw
      rw [VardimRate.integral_test] at h
      exact h⟩

theorem vardim_borel_step_witness_identity_holds : vardim_borel_step_witness_identity :=
  have hP := VardimRate.stepGate_program (S := VardimRate.stepSpec) (fun _ => rfl) rfl
  ⟨rfl, rfl, rfl, rfl, by simp [VardimRate.stepSpec], fun _ => ⟨rfl, rfl⟩, rfl, rfl, fun _ => rfl,
    VardimRate.stepGate_not_pl, hP.1, fun _ _ => rfl, hP.2,
    (VardimRate.measurable_step 1).comp (measurable_pi_apply 1), VardimRate.polyBounded_step 1 1,
    fun _ hε s => VardimRate.step_forward_rate hε s, fun μ W hW hlaw => VardimRate.step_as μ W hW hlaw⟩

theorem vardim_shared_step_witness_identity_holds : vardim_shared_step_witness_identity :=
  VardimRate.step_shared_as

theorem vardim_borel_local_rate_identity_holds : vardim_borel_local_rate_identity :=
  fun S _ hmf hm hφ c _ hψm hψ _ hρ _ hε s =>
    VardimReal.Forward.vardim_borel_local_rate S hρ ⟨hmf, hm⟩ hφ c hψm hψ hε s

theorem vardim_borel_balanced_rate_identity_holds : vardim_borel_balanced_rate_identity :=
  fun S _ hmf hm hφ c _ hψm hψ _ _ hε s =>
    VardimReal.Forward.vardim_borel_balanced_rate S ⟨hmf, hm⟩ hφ c hψm hψ hε s

theorem vardim_borel_balanced_as_of_summable_identity_holds : vardim_borel_balanced_as_of_summable_identity :=
  fun S _ hmf hm hφ c _ hψm hψ _ n hbox _ hs _ _ μ W hW hlaw =>
    VardimReal.Forward.vardim_borel_balanced_as_of_summable S ⟨hmf, hm⟩ hφ c hψm hψ n hbox hs μ W hW hlaw

theorem vardim_borel_ratio_tendsto_identity_holds : vardim_borel_ratio_tendsto_identity :=
  fun S _ hmf hm hφ c _ hψm hψ _ hρ n _ hn =>
    VardimReal.Forward.vardim_borel_ratio_tendsto S ⟨hmf, hm⟩ hφ c hψm hψ hρ n hn

theorem vardim_borel_reallimit_continuous_identity_holds : vardim_borel_reallimit_continuous_identity :=
  fun S _ hmf hm hφ c _ hψm hψ => VardimReal.Forward.continuousOn_realLimit S ⟨hmf, hm⟩ hφ c hψm hψ

theorem vardim_borel_witness_identity_holds : vardim_borel_witness_identity :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun _ => rfl, rfl, rfl, fun _ => rfl, VardimRate.stepGate_not_pl,
    VardimRate.transpose_hyps.1.momentFree, VardimRate.transpose_hyps.1.measurable, VardimRate.transpose_hyps.2.1,
    VardimRate.transpose_hyps.2.2.1, VardimRate.transpose_hyps.2.2.2, VardimRate.transpose_profile_balanced,
    fun _ hρ => VardimRate.transpose_realLimit hρ, fun _ _ hε s => VardimRate.transpose_balanced_rate hε s⟩

theorem vardim_companion_identify_identity_holds : vardim_companion_identify_identity := by
  intro C _ _ _ M L K P σ₀ σ hσ h
  exact BorelFeedback.VarDim.vardim_companion_identify P σ₀ σ hσ h

theorem vardim_stein_direct_necessity_identity_holds : vardim_stein_direct_necessity_identity := by
  intro C _ _ _ M U r k hr hread
  exact BorelFeedback.VarDim.vardim_stein_direct_necessity U hr hread

theorem vardim_counterexample_6a_identity_holds : vardim_counterexample_6a_identity :=
  BorelFeedback.VarDim.vardim_counterexample_6A

theorem vardim_counterexample_6b_identity_holds : vardim_counterexample_6b_identity :=
  BorelFeedback.VarDim.vardim_counterexample_6B

theorem vardim_counterexample_76_identity_holds : vardim_counterexample_76_identity :=
  BorelFeedback.VarDim.vardim_counterexample_76

theorem vardim_stein_monomial_necessity_identity_holds : vardim_stein_monomial_necessity_identity := by
  intro C _ _ _ M U k r T
  exact BorelFeedback.VarDim.vardim_stein_monomial_necessity U T

theorem vardim_transpose_spike_degree_identity_holds : vardim_transpose_spike_degree_identity :=
  VardimRate.spikeDegree_le

theorem vardim_transpose_refocus_identity_holds : vardim_transpose_refocus_identity :=
  ⟨VardimRate.aat_row_eq, VardimRate.reflection_half, VardimRate.gaussian_sqnorm_half⟩

end TensorEngine
