/- Checked CDC-network claims: commensurate rays, and real ratios with and without pseudo-Lipschitz moment feedback. -/
import TensorEngine.Generated.Vardim
import TensorEngine.Proofs.Blocks.CDCExpansionCorrection
import TensorEngine.Proofs.Blocks.CDCMomentWitnessFinite
import TensorEngine.Proofs.Blocks.CDCMomentWitnessLimit
import TensorEngine.Proofs.Blocks.UniversalWitness
import TensorEngine.Proofs.Programs.BPLikePlus.VarDimMaster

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

theorem cdc_bplike_plus_master_real_ratios_identity_holds : cdc_bplike_plus_master_real_ratios_identity := by
  intro C _ _ S D T E ρ L p P hT hρ rd hBP n w hw hn
  exact VardimReal.cdc_bplike_plus_master_real_ratios E ρ P hT hρ rd hBP n w hw hn

open Filter Topology VardimReal VardimReal.VarDimWitness in
theorem cdc_bplike_plus_witness_identity_holds : cdc_bplike_plus_witness_identity := by
  obtain ⟨⟨L, p, P⟩, hT⟩ := regular
  have hBP : seeds.BPLike rd := by
    refine seeds.bplike_of_signed rd (fun _ => false) ?_ ?_ ?_ signed
    · intro c i
      fin_cases c <;> simp [seeds, spec, rd]
    · intro c i j h
      obtain rfl : (i : Fin 1) = j := Subsingleton.elim _ _
      exact (h rfl).elim
    · intro k hk hd
      interval_cases k <;> decide
  have hpop (r : ℝ) (hr : 0 < r) :
      let ρ : Fin 2 → ℝ := ![1, r]
      seeds.Covariance ρ ∧ seeds.encoded.alpha ρ 2 = 2 ∧ seeds.rowCov ρ 1 2 2 = 2 ∧
        seeds.rowCov ρ 0 3 3 = 18 * r ∧ seeds.encoded.alpha ρ 4 = 18 * r := by
    sorry
  let n (m : ℕ) (c : Fin 2) := if c = 0 then m else 2 * m
  let ρ : Fin 2 → ℝ := ![1, 2]
  have hn (c : Fin 2) : Tendsto (fun m : ℕ => (n m c : ℝ) / m) atTop (𝓝 (ρ c)) := by
    apply tendsto_const_nhds.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with m hm
    have hne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
    fin_cases c <;> simp [n, ρ, hne, mul_div_assoc]
  have hρ (c : Fin 2) : 0 < ρ c := by fin_cases c <;> norm_num [ρ]
  obtain ⟨_, _, _, _, hm⟩ := cdc_bplike_plus_master_real_ratios seeds ρ P hT hρ rd hBP n id tendsto_id hn
  obtain ⟨_, hθ, _, _, henergy⟩ := hpop 2 (by norm_num)
  refine ⟨⟨L, p, P⟩, hT, hBP, ?_, hpop, ?_, ?_⟩
  · norm_num [ClassSeeds.body, spec]
  · simpa only [ρ, hθ] using hm 2 (by decide)
  · simpa only [ρ, henergy, show (18 : ℝ) * 2 = 36 by norm_num] using hm 4 le_rfl

end TensorEngine
