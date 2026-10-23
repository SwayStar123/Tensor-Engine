import TensorEngine.Generated.LoraOnset
import TensorEngine.Proofs.Gaussian.Basic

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
  intro n r o A B x g etaA etaB hB hx hg hu hetaA hetaB
  subst B
  dsimp
  classical
  have hx' : ∃ j, x j ≠ 0 := by
    by_contra h
    push_neg at h
    exact hx (funext h)
  have hg' : ∃ i, g i ≠ 0 := by
    by_contra h
    push_neg at h
    exact hg (funext h)
  have hu' : ∃ k, (∑ j, A k j * x j) ≠ 0 := by
    by_contra h
    push_neg at h
    exact hu (funext h)
  obtain ⟨j, hj⟩ := hx'
  obtain ⟨i, hi⟩ := hg'
  obtain ⟨k, hk⟩ := hu'
  have hq : 0 < ∑ i, g i ^ 2 := by
    apply Finset.sum_pos'
    · intro i _
      positivity
    · exact ⟨i, Finset.mem_univ i, sq_pos_iff.mpr hi⟩
  constructor
  · intro hzero
    have := congrFun (congrFun hzero i) k
    simp only [Pi.zero_apply] at this
    apply mul_ne_zero (mul_ne_zero (ne_of_gt hetaB) hi) hk
    linarith
  constructor
  · funext k j
    simp
  · have hsum : (∑ i, (0 - etaB * (g i * (∑ j, A k j * x j))) * g i) =
        -etaB * (∑ j, A k j * x j) * (∑ i, g i ^ 2) := by
      calc
        _ = ∑ i, (-etaB * (∑ j, A k j * x j)) * g i ^ 2 := by
          apply Finset.sum_congr rfl
          intro i _
          ring
        _ = _ := by rw [← Finset.mul_sum]
    have hentry : -etaB * (∑ j, A k j * x j) * (∑ i, g i ^ 2) * x j ≠ 0 :=
      mul_ne_zero (mul_ne_zero (mul_ne_zero (neg_ne_zero.mpr (ne_of_gt hetaB)) hk)
        (ne_of_gt hq)) hj
    have hgrad : (fun k j => (∑ i, (0 - etaB * (g i * (∑ j, A k j * x j))) * g i) * x j) ≠ 0 := by
      intro hzero
      have hz := congrFun (congrFun hzero k) j
      simp only [Pi.zero_apply] at hz
      rw [hsum] at hz
      exact hentry hz
    constructor
    · exact hgrad
    · intro heq
      have hz := congrFun (congrFun heq k) j
      have hgradEntry : (∑ i, (0 - etaB * (g i * (∑ j, A k j * x j))) * g i) * x j ≠ 0 := by
        rw [hsum]
        exact hentry
      apply mul_ne_zero (ne_of_gt hetaA) hgradEntry
      linarith

 theorem lora_fixed_gradient_history_identity_holds : lora_fixed_gradient_history_identity := by
  intro n r o A x g rho etaA etaB
  dsimp
  simp only [zero_mul, Finset.sum_const_zero, mul_zero, sub_zero, zero_sub]
  constructor
  · intro i
    calc
      _ = ∑ k, rho * (-(etaB * (rho * g i * (∑ j, A k j * x j))) *
          (∑ j, A k j * x j)) := Finset.mul_sum ..
      _ = ∑ k, (-etaB * rho ^ 2 * g i) * (∑ j, A k j * x j) ^ 2 := by
        apply Finset.sum_congr rfl
        intro k _
        ring
      _ = _ := by rw [← Finset.mul_sum]
  · intro i
    have hsum : ∀ k, (∑ i, -(etaB * (rho * g i * (∑ j, A k j * x j))) * g i) =
        -etaB * rho * (∑ j, A k j * x j) * (∑ i, g i ^ 2) := by
      intro k
      calc
        _ = ∑ i, (-etaB * rho * (∑ j, A k j * x j)) * g i ^ 2 := by
          apply Finset.sum_congr rfl
          intro i _
          ring
        _ = _ := by rw [← Finset.mul_sum]
    simp_rw [hsum]
    have hA : ∀ k j,
        A k j - etaA * (rho * ((-etaB * rho * (∑ j, A k j * x j)) *
          (∑ i, g i ^ 2)) * x j) =
        A k j + etaA * etaB * rho ^ 2 * (∑ i, g i ^ 2) *
          (∑ j, A k j * x j) * x j := by
      intro k j
      ring
    have hB : ∀ k,
        -(etaB * (rho * g i * (∑ j, A k j * x j))) -
          etaB * (rho * g i * (∑ j, A k j * x j)) =
        -2 * etaB * rho * g i * (∑ j, A k j * x j) := by
      intro k
      ring
    simp_rw [hA, hB]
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


end TensorEngine
