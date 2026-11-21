/- Checked CDC-network claims for commensurate, real-ratio and varying profiles. -/
import TensorEngine.Generated.Vardim
import TensorEngine.Proofs.Blocks.CDCExpansionCorrection
import TensorEngine.Proofs.Blocks.CDCMomentWitnessFinite
import TensorEngine.Proofs.Blocks.CDCMomentWitnessLimit
import TensorEngine.Proofs.Blocks.UniversalWitness
import TensorEngine.Proofs.VardimRate.BalancedTracking
import TensorEngine.Proofs.VardimRate.Forward
import TensorEngine.Proofs.VardimRate.Initial
import TensorEngine.Proofs.VardimRate.SlowMin
import TensorEngine.Proofs.VardimRate.Summability
import TensorEngine.Proofs.VardimRate.Unbalanced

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

theorem vardim_forward_rate_identity_holds : vardim_forward_rate_identity :=
  fun S P hf c ψ hψ ε hε s => VardimReal.vardim_forward_rate S P hf c ψ hψ ε hε s

theorem vardim_complete_of_summable_identity_holds : vardim_complete_of_summable_identity :=
  fun S P hf c ψ hψ n hn hs ε hε => VardimReal.vardim_complete_of_summable S P hf c ψ hψ n hn hs ε hε

theorem vardim_as_of_summable_identity_holds : vardim_as_of_summable_identity :=
  fun S P hf c ψ hψ n hn hs μ W hW hlaw => VardimReal.vardim_as_of_summable S P hf c ψ hψ n hn hs μ W hW hlaw

theorem vardim_as_balanced_profiles_identity_holds : vardim_as_balanced_profiles_identity :=
  fun S P hf c ψ hψ R hR μ W hW hlaw => VardimReal.vardim_as_balanced_profiles S P hf c ψ hψ R hR μ W hW hlaw

theorem vardim_gaussian_forward_rate_identity_holds : vardim_gaussian_forward_rate_identity :=
  fun I S φ hf hφ c ψ hψ ε hε s => I.forward_rate S φ hf hφ c ψ hψ ε hε s

theorem vardim_gaussian_as_of_summable_identity_holds : vardim_gaussian_as_of_summable_identity :=
  fun I S φ hf hφ c ψ hψ n hn hs μ q hq hlaw => I.as_of_summable S φ hf hφ c ψ hψ n hn hs μ q hq hlaw

theorem vardim_balanced_rate_identity_holds : vardim_balanced_rate_identity :=
  fun S P hψ hR c hε s => VardimReal.vardim_balanced_rate S P hψ hR c hε s

theorem vardim_balanced_complete_identity_holds : vardim_balanced_complete_identity :=
  fun S P hψ hR c n hN hbox hs hε => VardimReal.vardim_balanced_complete S P hψ hR c n hN hbox hs hε

theorem vardim_balanced_as_of_summable_identity_holds : vardim_balanced_as_of_summable_identity :=
  fun S P hψ hR c n hN hbox hs μ W hW hlaw =>
    VardimReal.vardim_balanced_as_of_summable S P hψ hR c n hN hbox hs μ W hW hlaw

theorem vardim_slow_min_not_as_identity_holds : vardim_slow_min_not_as_identity :=
  VardimRate.vardim_slow_min_not_as

theorem vardim_unbalanced_transpose_not_prob_identity_holds : vardim_unbalanced_transpose_not_prob_identity :=
  VardimRate.vardim_unbalanced_transpose_not_prob

end TensorEngine
