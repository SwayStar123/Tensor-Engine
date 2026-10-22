import TensorEngine.Generated.LoraOnset

namespace TensorEngine

 theorem lora_structural_onset_identity_holds : lora_structural_onset_identity := by
  intro n r o A B x g hB
  subst B
  dsimp
  constructor
  · funext k j
    simp
  · rfl

 theorem lora_sgd_history_identity_holds : lora_sgd_history_identity := by
  intro n r o A x g rho etaA etaB
  dsimp
  constructor
  · intro i
    rw [show rho * (∑ k, (-etaB * rho * g i * (∑ j, A k j * x j)) *
        (∑ j, A k j * x j)) = ∑ k, rho * ((-etaB * rho * g i *
        (∑ j, A k j * x j)) * (∑ j, A k j * x j)) from Finset.mul_sum ..]
    calc
      ∑ k, rho * ((-etaB * rho * g i * (∑ j, A k j * x j)) * (∑ j, A k j * x j)) =
          ∑ k, (-etaB * rho ^ 2 * g i) * (∑ j, A k j * x j) ^ 2 := by
            apply Finset.sum_congr rfl
            intro k _
            ring
      _ = _ := by rw [← Finset.mul_sum]
  · intro i
    have hinner : ∀ k, (∑ j, (A k j + etaA * etaB * rho ^ 2 * (∑ i, g i ^ 2) *
        (∑ j, A k j * x j) * x j) * x j) =
        (∑ j, A k j * x j) *
          (1 + etaA * etaB * rho ^ 2 * (∑ i, g i ^ 2) * (∑ j, x j ^ 2)) := by
      intro k
      calc
        _ = ∑ j, (A k j * x j +
            (etaA * etaB * rho ^ 2 * (∑ i, g i ^ 2) * (∑ j, A k j * x j)) * x j ^ 2) := by
              apply Finset.sum_congr rfl
              intro j _
              ring
        _ = (∑ j, A k j * x j) + ∑ j,
            (etaA * etaB * rho ^ 2 * (∑ i, g i ^ 2) * (∑ j, A k j * x j)) * x j ^ 2 :=
              Finset.sum_add_distrib
        _ = _ := by rw [← Finset.mul_sum]; ring
    have hf2 : rho * (∑ k, (-2 * etaB * rho * g i * (∑ j, A k j * x j)) *
        (∑ j, (A k j + etaA * etaB * rho ^ 2 * (∑ i, g i ^ 2) *
          (∑ j, A k j * x j) * x j) * x j)) =
        rho * (∑ k, (-2 * etaB * rho * g i * (∑ j, A k j * x j)) *
          ((∑ j, A k j * x j) *
            (1 + etaA * etaB * rho ^ 2 * (∑ i, g i ^ 2) * (∑ j, x j ^ 2)))) := by
      apply congrArg (rho * ·)
      apply Finset.sum_congr rfl
      intro k _
      rw [hinner k]
    rw [hf2]
    calc
      _ = (∑ k, (-2 * etaB * rho ^ 2 * g i *
          (1 + etaA * etaB * rho ^ 2 * (∑ i, g i ^ 2) * (∑ j, x j ^ 2))) *
          (∑ j, A k j * x j) ^ 2) -
          (∑ k, (-etaB * rho ^ 2 * g i) * (∑ j, A k j * x j) ^ 2) := by
            apply congrArg₂ (· - ·)
            · rw [Finset.mul_sum]
              apply Finset.sum_congr rfl
              intro k _
              ring
            · rw [Finset.mul_sum]
              apply Finset.sum_congr rfl
              intro k _
              ring
      _ = (-2 * etaB * rho ^ 2 * g i *
          (1 + etaA * etaB * rho ^ 2 * (∑ i, g i ^ 2) * (∑ j, x j ^ 2))) *
          (∑ k, (∑ j, A k j * x j) ^ 2) -
          (-etaB * rho ^ 2 * g i) * (∑ k, (∑ j, A k j * x j) ^ 2) := by
            rw [← Finset.mul_sum, ← Finset.mul_sum]
      _ = _ := by ring

 theorem lora_two_step_moments_identity_holds : lora_two_step_moments_identity := by
  intro Ω _ _ U r sigma X etaA etaB rho q gi _ hU
  dsimp
  have h1 : ∫ w, (-etaB * rho ^ 2 * gi * U w) ^ 2 =
      (etaB ^ 2 * rho ^ 4 * gi ^ 2) * ∫ w, U w ^ 2 := by
    simp_rw [show ∀ w, (-etaB * rho ^ 2 * gi * U w) ^ 2 =
        (etaB ^ 2 * rho ^ 4 * gi ^ 2) * U w ^ 2 by intro w; ring]
    exact MeasureTheory.integral_const_mul _ _
  constructor
  · rw [h1, hU]
  constructor
  · simp_rw [show ∀ w, ((-etaB * rho ^ 2 * gi * U w) *
        (1 + 2 * etaA * etaB * rho ^ 2 * q * X)) ^ 2 =
        (1 + 2 * etaA * etaB * rho ^ 2 * q * X) ^ 2 *
          (-etaB * rho ^ 2 * gi * U w) ^ 2 by intro w; ring]
    rw [MeasureTheory.integral_const_mul, h1, hU]
    ring
  · intro w
    ring

 theorem lora_two_step_orders_identity_holds : lora_two_step_orders_identity := by
  intro s a b c1 c2 hc1 hc2
  constructor
  · ring
  constructor
  · ring
  constructor
  · positivity
  · positivity

end TensorEngine
