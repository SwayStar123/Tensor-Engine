/- Uniform empirical tails from an initialization envelope. -/
import TensorEngine.Proofs.LearningRateTransfer.Equicontinuity

open MeasureTheory Filter Topology Finset Set

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs

lemma empTail_of_abs_le {n : ℕ} (x y : Fin n → ℝ) {C R : ℝ}
    (hC : 0 ≤ C) (hCR : C ≤ R) (hxy : ∀ i, |x i| ≤ |y i| + C) :
    empTail x (2 * R) ≤ 4 * empTail y R := by
  unfold empTail
  rw [mul_div_assoc', mul_sum]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply sum_le_sum
  intro i _
  by_cases hx : 2 * R < |x i|
  · have hy : R < |y i| := by linarith [hxy i]
    rw [if_pos hx, if_pos hy]
    have hb : |x i| ≤ 2 * |y i| := by linarith [hxy i]
    have hs := pow_le_pow_left₀ (abs_nonneg (x i)) hb 2
    norm_num only [mul_pow, sq_abs] at hs
    exact hs
  · rw [if_neg hx]
    positivity

/-- A common coordinate envelope transfers the initialization's empirical uniform integrability. -/
theorem UniformEmpUI.of_abs_le_on_event {M : ℕ} {I : Set ℝ}
    {F : ∀ n, (Idx M n → ℝ) → ℝ → Fin n → ℝ}
    {V : ∀ n, (Idx M n → ℝ) → Fin n → ℝ}
    {E : ∀ n, Set (Idx M n → ℝ)} {C : ℝ} (hC : 0 ≤ C)
    (hV : Stab.EmpUI V) (hE : Tendsto (fun n => matsLaw M n (E n)) atTop (nhds 0))
    (hF : ∀ n Ws, Ws ∉ E n → ∀ η ∈ I, ∀ i, |F n Ws η i| ≤ |V n Ws i| + C) :
    UniformEmpUI I F := by
  intro ε hε
  obtain ⟨R0, hR0⟩ := hV (ε / 4) (by positivity)
  let R := max C R0
  have hR : 0 ≤ R := hC.trans (le_max_left _ _)
  refine ⟨2 * R, by positivity, Stab.tendsto_measure_zero_of_subset ?_ hE hR0⟩
  rintro n Ws ⟨η, hη, hb⟩
  by_cases hw : Ws ∈ E n
  · exact Or.inl hw
  · right
    have hc := empTail_of_abs_le (F n Ws η) (V n Ws) hC (le_max_left C R0)
      (hF n Ws hw η hη)
    have hm := empTail_antitone (V n Ws) (le_max_right C R0)
    change ε / 4 ≤ empTail (V n Ws) R0
    linarith

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.UniformEmpUI.of_abs_le_on_event
