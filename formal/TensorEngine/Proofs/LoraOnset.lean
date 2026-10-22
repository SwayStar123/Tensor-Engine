import TensorEngine.Generated.LoraOnset

namespace TensorEngine

 theorem lora_gaussian_projection_law_identity_holds : lora_gaussian_projection_law_identity := by
  intro n r v x
  dsimp
  have hlinear := GaussianCond.map_linear_law (n := r) v 1 x
  simp only [one_pow, mul_one] at hlinear
  constructor
  · exact hlinear
  · rw [← hlinear]
    have hm : Measurable (fun A : Fin r → Fin n → ℝ => Ops.linear 1 A x) := by
      apply measurable_pi_lambda
      intro k
      simp only [Ops.linear_apply]
      fun_prop
    rw [MeasureTheory.Measure.map_map (by fun_prop) hm]
    apply congrArg (fun f => MeasureTheory.Measure.map f (GaussianCond.law r n v))
    rfl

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
  intro Ω _ _ r Z sigma X etaA etaB rho q gi hZ hX
  dsimp
  have hU : ∫ w, (sigma ^ 2 * X * ∑ k, Z k w ^ 2) ^ 2 =
      r * (r + 2) * (sigma ^ 2 * X) ^ 2 := by
    simp_rw [show ∀ w, (sigma ^ 2 * X * ∑ k, Z k w ^ 2) ^ 2 =
        (sigma ^ 2 * X) ^ 2 * (∑ k, Z k w ^ 2) ^ 2 by intro w; ring]
    rw [MeasureTheory.integral_const_mul, StepConstants.sum_sq_sq hZ]
    ring
  have h1 : ∫ w, (-etaB * rho ^ 2 * gi *
      (sigma ^ 2 * X * ∑ k, Z k w ^ 2)) ^ 2 =
      (etaB ^ 2 * rho ^ 4 * gi ^ 2) *
        ∫ w, (sigma ^ 2 * X * ∑ k, Z k w ^ 2) ^ 2 := by
    simp_rw [show ∀ w, (-etaB * rho ^ 2 * gi *
        (sigma ^ 2 * X * ∑ k, Z k w ^ 2)) ^ 2 =
        (etaB ^ 2 * rho ^ 4 * gi ^ 2) *
          (sigma ^ 2 * X * ∑ k, Z k w ^ 2) ^ 2 by intro w; ring]
    exact MeasureTheory.integral_const_mul _ _
  constructor
  · rw [h1, hU]
  constructor
  · simp_rw [show ∀ w, ((-etaB * rho ^ 2 * gi *
        (sigma ^ 2 * X * ∑ k, Z k w ^ 2)) *
        (1 + 2 * etaA * etaB * rho ^ 2 * q * X)) ^ 2 =
        (1 + 2 * etaA * etaB * rho ^ 2 * q * X) ^ 2 *
          (-etaB * rho ^ 2 * gi *
            (sigma ^ 2 * X * ∑ k, Z k w ^ 2)) ^ 2 by intro w; ring]
    rw [MeasureTheory.integral_const_mul, h1, hU]
    ring
  · intro w
    ring

 theorem lora_adam_history_identity_holds : lora_adam_history_identity := by
  intro eta eps h heta heps
  dsimp
  have hden : 0 < |h| + eps ↔ h ≠ 0 ∨ eps ≠ 0 := by
    constructor
    · intro hp
      by_contra hn
      push_neg at hn
      simp [hn] at hp
    · intro hn
      rcases hn with hh | he
      · positivity
      · have : 0 < eps := lt_of_le_of_ne heps (Ne.symm he)
        positivity
  constructor
  · constructor
    · intro hs
      by_contra hh
      have hd : |h| + eps ≠ 0 := ne_of_gt ((hden).2 (Or.inl hh))
      apply hh
      field_simp [hd] at hs
      simp only [mul_zero] at hs
      have heq : eta * h = 0 := by linarith
      exact (mul_eq_zero.mp heq).resolve_left heta
    · rintro rfl
      simp
  · intro hh
    have habs : 0 < |h| := abs_pos.mpr hh
    have hd : |h| + eps ≠ 0 := ne_of_gt (by positivity)
    field_simp [hd, ne_of_gt habs]
    ring

 theorem lora_adam_two_step_identity_holds : lora_adam_two_step_identity := by
  intro beta1 beta2 eps etaA etaB h0 h1 dA C hb10 hb11 hb20 hb21 heps hetaA hetaB hh0 hdA
  dsimp
  have hdenA : |dA| + eps ≠ 0 := ne_of_gt (by
    have : 0 < |dA| := abs_pos.mpr hdA
    positivity)
  have hdenB : |h0| + eps ≠ 0 := ne_of_gt (by
    have : 0 < |h0| := abs_pos.mpr hh0
    positivity)
  constructor
  · ring
  constructor
  · ring
  constructor
  · intro hz
    field_simp [hdenB] at hz
    have hz' : etaB * h0 = 0 := by linarith
    exact hh0 ((mul_eq_zero.mp hz').resolve_left hetaB)
  constructor
  · intro hz
    field_simp [hdenA] at hz
    have hz' : etaA * dA = 0 := by linarith
    exact hdA ((mul_eq_zero.mp hz').resolve_left hetaA)
  · rfl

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
