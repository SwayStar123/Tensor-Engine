import TensorEngine.Generated.TP4bMu
import TensorEngine.Proofs.TP4bLimits.Mu.Positivity

namespace TensorEngine

universe w

theorem shallow_mu_limit_identity_holds : shallow_mu_limit_identity.{w} := by
  intro d B D T φ hφ ξ u hu q hq
  exact Programs.Mu.shallow_mu_limit.{w} φ hφ ξ u hu q hq

theorem mlp_mu_limit_identity_holds : mlp_mu_limit_identity.{w} := by
  intro H d B D T φ hφ ξ u hu q hq
  exact Programs.Mu.mlp_mu_limit.{w} φ hφ ξ u hu q hq

theorem mlp_test_predictions_identity_holds : mlp_test_predictions_identity.{w} := by
  intro H d B D T φ hφ ξ u hu t test
  exact Programs.Mu.mlp_test_predictions.{w} φ hφ ξ u hu t test

theorem prediction_trajectory_ae_identity_holds : prediction_trajectory_ae_identity.{w} := by
  intro M V S B D u hu o ho test ht
  exact Programs.Mu.prediction_trajectory_ae.{w} u hu o ho test ht

theorem architecture_mu_limit_identity_holds : architecture_mu_limit_identity.{w} := by
  intro M V S B D T u hu o ho q hq
  exact Programs.Mu.architecture_mu_limit.{w} u hu o ho q hq

theorem primitive_architecture_mu_limit_identity_holds :
    primitive_architecture_mu_limit_identity.{w} := by
  intro M V S d B D T P k hs ξ out u hu q hq
  exact Programs.Mu.primitive_architecture_mu_limit.{w} P k hs ξ out u hu q hq

theorem random_scalar_mu_limit_identity_holds : random_scalar_mu_limit_identity.{w} := by
  intro M V S B D T u o ho q C Ω _ μ X hX θ c hθ
  exact Programs.Mu.random_scalar_mu_limit u o ho q C X hX θ c hθ

theorem random_scalar_mu_limit_in_probability_identity_holds :
    random_scalar_mu_limit_in_probability_identity.{w} := by
  intro M V S B D T u o ho q C Ω _ μ X hX θ c hθ f L p hf hc
  exact Programs.Mu.random_scalar_mu_limit_in_probability u o ho q C X hX θ c hθ f L p hf hc

theorem shipped_adam_mu_limit_identity_holds : shipped_adam_mu_limit_identity.{w} := by
  intro H d B D T φ hφ ξ c h₁ h₁' h₂ h₂' he ε hε q hq
  exact Programs.Mu.shipped_adam_mu_limit.{w} φ hφ ξ c h₁ h₁' h₂ h₂' he ε hε q hq

theorem history_mu_limit_identity_holds : history_mu_limit_identity.{w} := by
  intro V B D T u o ho hε hc q hq Ω _ ν X hX
  exact Programs.Mu.history_mu_limit u o ho hε hc q hq X hX

theorem history_mu_limit_complete_identity_holds : history_mu_limit_complete_identity := by
  intro V B D T u o ho hε hc q hq f L p hf
  exact Programs.Mu.history_mu_limit_complete u o ho hε hc q hq f L p hf

theorem nondegenerate_history_mu_limit_identity_holds : nondegenerate_history_mu_limit_identity := by
  intro M V B D T u o ho q C δ keep hr hm f L p hf
  exact Programs.Mu.nondegenerate_history_mu_limit u o ho q C δ keep hr hm f L p hf

theorem adam_eps0_shallow_predictions_identity_holds : adam_eps0_shallow_predictions_identity.{w} := by
  intro B d D T c he h₂ h₂' φ hφ ξ error herr t test u o q h₀ Ω _ ν X hX
  exact Programs.Mu.adam_eps0_shallow_predictions c he h₂ h₂' φ hφ ξ error herr t test h₀ X hX

theorem adam_eps0_two_step_counterexample_identity_holds : adam_eps0_two_step_counterexample_identity :=
  Programs.Mu.EpsZeroFrontier.adam_eps0_two_step_counterexample

theorem sign_degenerate_readout_identity_holds : sign_degenerate_readout_identity :=
  Programs.Mu.sign_degenerate_readout

theorem relu_positive_product_counterexample_identity_holds :
    relu_positive_product_counterexample_identity :=
  Programs.Mu.relu_positive_product_counterexample

theorem scalar_readout_gradient_identity_holds : scalar_readout_gradient_identity := by
  intro M V B n hn weights χ
  exact Programs.Mu.scalar_readout_gradient hn weights χ

end TensorEngine
