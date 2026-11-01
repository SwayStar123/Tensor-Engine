/- Checked commensurate CDC-network claims. Arbitrary asymptotic dimension ratios remain open. -/
import TensorEngine.Generated.Vardim

namespace TensorEngine

theorem rectangular_master_univ_identity_holds : rectangular_master_univ_identity :=
  fun S => Blocks.block_master_univ S

theorem rectangular_relu_mlp_identity_holds : rectangular_relu_mlp_identity :=
  Blocks.RectMLP.master_meanSquare

theorem rectangular_transpose_limit_identity_holds : rectangular_transpose_limit_identity :=
  ⟨Blocks.RectangularTranspose.mse, Blocks.RectangularTranspose.mean_tendsto⟩

theorem rectangular_univ_witness_identity_holds : rectangular_univ_witness_identity :=
  Blocks.block_univ_rademacher_witness

theorem stacked_relu_mlp_identity_holds : stacked_relu_mlp_identity :=
  Blocks.StackedMLP.master

theorem cdc_class_master_identity_holds : cdc_class_master_identity :=
  fun S hφ hψ => Blocks.CDC.classRows_master_stable (Blocks.CDC.blockPL_of_jointPL hφ hψ)

theorem cdc_channel_factorization_identity_holds : cdc_channel_factorization_identity :=
  fun S hφ hψ => Blocks.CDC.classLimit_factorization_all_stable (Blocks.CDC.blockPL_of_jointPL hφ hψ)

theorem cdc_expansion_witness_identity_holds : cdc_expansion_witness_identity :=
  fun d hd => ⟨Blocks.CDC.expansion_classLimit d hd, Blocks.CDC.expansion_master d hd⟩

theorem cdc_class_universality_identity_holds : cdc_class_universality_identity :=
  fun S => Blocks.CDC.netsor_master_vardim_commensurate_univ S

theorem cdc_master_commensurate_identity_holds : cdc_master_commensurate_identity :=
  fun S => Blocks.CDC.netsor_master_vardim_commensurate S

theorem cdc_plus_master_commensurate_identity_holds : cdc_plus_master_commensurate_identity :=
  fun S => Blocks.CDC.netsor_plus_master_vardim_commensurate S

theorem cdc_zdot_identification_identity_holds : cdc_zdot_identification_identity := by
  intro C _ D S hφ hψ hMF K k
  exact ⟨fun ξ => Blocks.CDC.blockZ_eq_canonicalRow S
    (Blocks.CDC.blockPL_of_jointPL hφ hψ) (Blocks.CDC.momentFree_blocks hMF) K ξ k,
    fun {_} hi hic => Blocks.CDC.canonicalDot_normal S
      (Blocks.CDC.blockPL_of_jointPL hφ hψ) (Blocks.CDC.momentFree_blocks hMF) k hi hic⟩

theorem cdc_iid_law_identity_holds : cdc_iid_law_identity :=
  fun S hφ hψ => Blocks.CDC.classZ_iid_stable (Blocks.CDC.blockPL_of_jointPL hφ hψ)

theorem cdc_gaussian_kernel_identity_holds : cdc_gaussian_kernel_identity :=
  fun S hφ hψ hMF => Blocks.CDC.blockHat_kernel S
    (Blocks.CDC.blockPL_of_jointPL hφ hψ) (Blocks.CDC.momentFree_blocks hMF)

theorem cdc_channel_witness_identity_holds : cdc_channel_witness_identity :=
  ⟨Blocks.CDC.fourFactor_nonconstant, Blocks.CDC.fourExpansion_factorization,
    Blocks.CDC.constantUse_forward_variance, Blocks.CDC.constantUse_transpose_variance⟩

end TensorEngine
