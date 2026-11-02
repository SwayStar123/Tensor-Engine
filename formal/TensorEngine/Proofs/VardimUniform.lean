/- Proofs of the generated claims of area VardimUniform. -/
import TensorEngine.Generated.VardimUniform
import TensorEngine.Proofs.VardimReal.UniformJoint

namespace TensorEngine

theorem operator_norm_tail_kstar_identity_holds : operator_norm_tail_kstar_identity := by
  intro C S N R ν J hB hJ hJ1
  exact ⟨VardimReal.operatorEvent_compl_Kstar S N hB hJ hJ1,
    fun s hs => VardimReal.opNormMax_tail_Kstar S N hB hJ hJ1 hs⟩

theorem gaussian_tail_moments_identity_holds : gaussian_tail_moments_identity := by
  intro Ω _ P _ V hV hV0 K hK htail a ha c hc
  exact VardimReal.eLpNorm_add_const_le hV hV0 hK htail a ha hc

theorem operator_norm_moments_identity_holds : operator_norm_moments_identity := by
  intro C S N R ν J hB hJ hJ1
  exact ⟨VardimReal.operatorEvent_Kstar_pos S N hB hJ hJ1,
    fun a ha c hc => VardimReal.eLpNorm_add_opNormMax_le S N hB hJ hJ1 ha hc⟩

theorem complement_moment_bound_identity_holds : complement_moment_bound_identity := by
  intro Ω _ P V e h hV he hh hV0 he0 hind R ν K Ecoef Ip Op a d hR hν ha hd hEc hIp hOp hS h317 hVn hen
  exact VardimReal.eLpNorm_complement_le hV he hh hV0 he0 hind hR hν ha hd hEc hIp hOp hS h317 hVn hen

theorem complement_moment_opnorm_identity_holds : complement_moment_opnorm_identity := by
  intro C S N Ω _ μ _ e h he hh he0 R ν J Ecoef Ip a d hB hJ hJ1 ha hd hEc hIp h317 hen
  exact VardimReal.complement_moment_opNormMax S N he hh he0 hB hJ hJ1 ha hd hEc hIp h317 hen

theorem energy_polynomial_growth_identity_holds : energy_polynomial_growth_identity := by
  intro b ℓ isVec R hb hℓ k
  exact ⟨(VardimReal.energy_spec hb hℓ k).1, (VardimReal.energy_spec hb hℓ k).2,
    fun ht => VardimReal.energy_le hb hℓ k ht⟩

theorem swap_mean_bound_identity_holds : swap_mean_bound_identity := by
  intro C _ S N a cls c h K H hE hL hM hB hP ξ i j
  exact VardimReal.eventMean_swap_bound S cls c h hE hL hM hB hP ξ i j

theorem gram_swap_bound_identity_holds : gram_swap_bound_identity := by
  refine ⟨?_, ?_⟩
  · intro C _ S N w K hK hP ξ i j
    exact VardimReal.gram_swap_bound S w hK hP ξ i j
  · intro C _ S N T L P K k i j
    exact VardimReal.eventMean_execute S P K k i j

theorem gram_mean_moment_identity_holds : gram_mean_moment_identity := by
  intro C _ S N w K hK hN hP Ω _ μ _ X hX p hp I hI0 hI i
  exact VardimReal.gram_mean_lp S w hK hN hP μ X hX hp hI0 hI i

end TensorEngine
