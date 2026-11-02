/- Proofs of the generated claims of area VardimUniform (round B of the pseudo-Lipschitz VarDim uniform moments). -/
import TensorEngine.Generated.VardimUniform

namespace TensorEngine

theorem operator_norm_tail_kstar_identity_holds : operator_norm_tail_kstar_identity :=
  fun _ hB hJ hJ1 => ⟨VardimReal.operatorEvent_compl_Kstar _ hB hJ hJ1,
    fun _ hs => VardimReal.opNormMax_excess_tail _ hB hJ hJ1 hs⟩

theorem gaussian_tail_moments_identity_holds : gaussian_tail_moments_identity :=
  fun _ _ hV hV0 _ hK htail a ha _ hc => VardimReal.eLpNorm_add_const_le hV hV0 hK htail a ha hc

theorem operator_norm_moments_identity_holds : operator_norm_moments_identity :=
  fun _ hB hJ hJ1 => ⟨VardimReal.operatorEvent_Kstar_pos _ hB hJ hJ1,
    fun _ ha _ hc => VardimReal.eLpNorm_add_opNormMax_le _ hB hJ hJ1 ha hc⟩

theorem complement_moment_bound_identity_holds : complement_moment_bound_identity :=
  fun _ hV he hh hV0 he0 hind _ _ _ _ _ _ hR hν ha hd hEc hIp hOp hS h317 hVn hen =>
    VardimReal.eLpNorm_complement_le hV he hh hV0 he0 hind hR hν ha hd hEc hIp hOp hS h317 hVn hen

theorem energy_polynomial_growth_identity_holds : energy_polynomial_growth_identity :=
  fun _ _ _ _ hb hℓ k _ ht => VardimReal.energy_le hb hℓ k ht

theorem swap_mean_bound_identity_holds : swap_mean_bound_identity :=
  fun S _ _ _ _ hE hL hM hB hP ξ i j => VardimReal.eventMean_swap_bound S _ _ _ hE hL hM hB hP ξ i j

theorem gram_swap_bound_identity_holds : gram_swap_bound_identity :=
  ⟨fun S _ w _ hK hP ξ i j => VardimReal.gram_swap_bound S w hK hP ξ i j,
    fun S _ _ _ P K k i j => VardimReal.eventMean_execute S P K k i j⟩

end TensorEngine
