/- Claims for the engine's two-matrix identity residual graph. -/
import TensorEngine.Generated.BlockDepthTwo
import TensorEngine.Proofs.BlockDepthTwo.HalfTwoStepLimit
import TensorEngine.Proofs.BlockDepthTwo.MeanLower
import TensorEngine.Proofs.BlockDepthTwo.TwoStepSeparation

namespace TensorEngine

theorem block_depth_two_separation_identity_holds : block_depth_two_separation_identity :=
  BlockDepthTwo.secondSGD_depth_scale_separation

theorem block_depth_two_half_second_sgd_identity_holds : block_depth_two_half_second_sgd_identity := by
  intro anet t c0 η H K hnet hnet2 ht hc0 hK hH nN LN hn hL hspec hint ℓ hℓ hderiv u v hu hv ε hε
  exact BlockDepthTwo.half_secondSGD_probability_joint hnet hnet2 ht hc0 hK hH nN LN hn hL hspec hint
    ℓ hℓ hderiv u v hu hv ε hε

theorem block_depth_two_one_second_sgd_identity_holds : block_depth_two_one_second_sgd_identity :=
  BlockDepthTwo.one_secondSGD_relative_gaussian_theta

theorem block_depth_two_learned_mean_identity_holds : block_depth_two_learned_mean_identity :=
  BlockDepthTwo.gauss_sgd_corr_mean_negative_quartic_ray

theorem block_depth_two_half_sgd_identity_holds : block_depth_two_half_sgd_identity := by
  intro anet t c0 η H K hnet hnet2 ht hc0 hK hH nN LN hn hL hspec hint ℓ hℓ hderiv u v hu hv ε hε
  exact BlockDepthTwo.half_actualSGD_probability_joint hnet hnet2 ht hc0 hK hH nN LN hn hL hspec hint
    ℓ hℓ hderiv u v hu hv ε hε

theorem block_depth_two_sgd_joint_identity_holds : block_depth_two_sgd_joint_identity := by
  intro anet t c0 η H K hnet hnet2 ht hc0 hK hH nN LN hn hL hq ℓ hℓ hderiv u v hu hv ε hε
  exact BlockDepthTwo.actualSGD_probability_tendsto hnet hnet2 ht hc0 hK hH nN LN hn hL hq
    ℓ hℓ hderiv u v hu hv ε hε

theorem block_depth_two_init_energy_identity_holds : block_depth_two_init_energy_identity := by
  intro n L hn hL c0 α hα u v k hk
  exact BlockDepthTwo.gauss_init_stable_ray hn hL c0 α hα u v hk

theorem block_depth_two_correlation_identity_holds : block_depth_two_correlation_identity := by
  intro n L hn c u v l hl
  exact ⟨BlockDepthTwo.gauss_corr_mean hn c u v hl, BlockDepthTwo.gauss_corr_sq hn c u v hl⟩

end TensorEngine
