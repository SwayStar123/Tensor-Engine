/- Uniform second-moment bounds for the training-program algebra. -/
import TensorEngine.Proofs.LearningRateTransfer.EquicontinuityAlgebra

open MeasureTheory Filter Topology Finset Set

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs Programs.Stab LearningRateTransferOneStep

variable {M : ℕ} {I : Set ℝ}
  {F G H : ∀ n, (Idx M n → ℝ) → ℝ → Fin n → ℝ}

theorem UniformEmpUI.toUniformMsBound (hF : UniformEmpUI I F) : UniformMsBound I F := by
  obtain ⟨B, hB, hbound⟩ := hF.uniform_ms_bound
  refine ⟨B, hB.le, tendsto_measure_zero_of_subset' ?_ hbound⟩
  rintro n Ws ⟨η, hη, hh⟩
  exact ⟨η, hη, hh.le⟩

theorem UniformMsBound.of_ms_le {B : ℝ} (hB : 0 ≤ B)
    (hbound : ∀ n Ws, ∀ η ∈ I, ms (F n Ws η) ≤ B) : UniformMsBound I F := by
  refine ⟨B, hB, ?_⟩
  have he : ∀ n, {Ws | ∃ η ∈ I, B < ms (F n Ws η)} = ∅ := by
    intro n
    apply Set.eq_empty_of_forall_notMem
    rintro Ws ⟨η, hη, hh⟩
    exact (not_lt_of_ge (hbound n Ws η hη)) hh
  simp only [he, measure_empty]
  exact tendsto_const_nhds

theorem UniformMsBound.bounded {B : ℝ}
    (hb : ∀ n Ws, ∀ η ∈ I, ∀ i, |F n Ws η i| ≤ B) : UniformMsBound I F := by
  apply UniformMsBound.of_ms_le (sq_nonneg B)
  intro n Ws η hη
  by_cases hn : n = 0
  · subst n
    simpa only [ms, Finset.univ_eq_empty, sum_empty, Nat.cast_zero, div_zero] using sq_nonneg B
  · have hi : ∀ i, F n Ws η i ^ 2 ≤ B ^ 2 := by
      intro i
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (hb n Ws η hη i) 2
    calc ms (F n Ws η) ≤ ms (fun _ : Fin n => B) :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => hi i) (Nat.cast_nonneg n)
      _ = B ^ 2 := ms_const_eq_square (Nat.pos_of_ne_zero hn) _

theorem UniformMsBound.add (hF : UniformMsBound I F) (hG : UniformMsBound I G) :
    UniformMsBound I (fun n Ws η i => F n Ws η i + G n Ws η i) := by
  obtain ⟨B, hB, hbadB⟩ := hF
  obtain ⟨D, hD, hbadD⟩ := hG
  refine ⟨2 * B + 2 * D, by positivity, tendsto_measure_zero_of_subset ?_ hbadB hbadD⟩
  rintro n Ws ⟨η, hη, hh⟩
  by_cases hf : B < ms (F n Ws η)
  · exact Or.inl ⟨η, hη, hf⟩
  · right
    refine ⟨η, hη, ?_⟩
    have h := ms_add_le (F n Ws η) (G n Ws η)
    change ms (fun i => F n Ws η i + G n Ws η i) ≤ _ at h
    linarith [le_of_not_gt hf]

theorem UniformMsBound.const_mul (hF : UniformMsBound I F) (c : ℝ) :
    UniformMsBound I (fun n Ws η i => c * F n Ws η i) := by
  obtain ⟨B, hB, hbad⟩ := hF
  refine ⟨c ^ 2 * B, mul_nonneg (sq_nonneg _) hB,
    tendsto_measure_zero_of_subset' ?_ hbad⟩
  rintro n Ws ⟨η, hη, hh⟩
  refine ⟨η, hη, ?_⟩
  rw [ms_mul_const] at hh
  by_contra hc
  exact (not_lt_of_ge (mul_le_mul_of_nonneg_left (le_of_not_gt hc) (sq_nonneg c))) hh

theorem UniformMsBound.neg (hF : UniformMsBound I F) :
    UniformMsBound I (fun n Ws η i => -F n Ws η i) := by
  simpa using hF.const_mul (-1)

theorem UniformMsBound.sub (hF : UniformMsBound I F) (hG : UniformMsBound I G) :
    UniformMsBound I (fun n Ws η i => F n Ws η i - G n Ws η i) := by
  simpa only [sub_eq_add_neg] using hF.add hG.neg

theorem UniformMsBound.mul_bounded (hF : UniformMsBound I F) {κ : ℝ}
    (hκ : 0 ≤ κ) (hb : ∀ n Ws, ∀ η ∈ I, ∀ i, |G n Ws η i| ≤ κ) :
    UniformMsBound I (fun n Ws η i => F n Ws η i * G n Ws η i) := by
  obtain ⟨B, hB, hbad⟩ := hF
  refine ⟨κ ^ 2 * B, mul_nonneg (sq_nonneg _) hB,
    tendsto_measure_zero_of_subset' ?_ hbad⟩
  rintro n Ws ⟨η, hη, hh⟩
  refine ⟨η, hη, ?_⟩
  by_contra hc
  have hmul := ms_mul_bounded (F n Ws η) (G n Ws η) hκ (hb n Ws η hη)
  have hle := mul_le_mul_of_nonneg_left (le_of_not_gt hc) (sq_nonneg κ)
  exact (not_lt_of_ge (hmul.trans hle)) hh

theorem UniformMsBound.of_le_mul (hF : UniformMsBound I F) (hG : UniformMsBound I G)
    (hbound : ∀ n Ws, ∀ η ∈ I, ms (H n Ws η) ≤ ms (F n Ws η) * ms (G n Ws η)) :
    UniformMsBound I H := by
  obtain ⟨B, hB, hbadB⟩ := hF
  obtain ⟨D, hD, hbadD⟩ := hG
  refine ⟨B * D, mul_nonneg hB hD, tendsto_measure_zero_of_subset ?_ hbadB hbadD⟩
  rintro n Ws ⟨η, hη, hh⟩
  by_cases hf : B < ms (F n Ws η)
  · exact Or.inl ⟨η, hη, hf⟩
  · right
    refine ⟨η, hη, ?_⟩
    by_contra hg
    have hm := mul_le_mul (le_of_not_gt hf) (le_of_not_gt hg) (ms_nonneg _) hB
    exact (not_lt_of_ge ((hbound n Ws η hη).trans hm)) hh

theorem UniformMsBound.scalar_mul {c : ∀ n, (Idx M n → ℝ) → ℝ → ℝ}
    (hc : UniformMsBound I (fun n Ws η _ => c n Ws η)) (hF : UniformMsBound I F) :
    UniformMsBound I (fun n Ws η i => c n Ws η * F n Ws η i) := by
  apply hc.of_le_mul hF
  intro n Ws η _
  by_cases hn : n = 0
  · subst n
    simp [ms]
  · rw [ms_mul_const, ms_const_eq_square (Nat.pos_of_ne_zero hn)]

theorem UniformMsBound.inner (hF : UniformMsBound I F) (hG : UniformMsBound I G) :
    UniformMsBound I (fun n Ws η _ => (∑ i, F n Ws η i * G n Ws η i) / n) := by
  apply hF.of_le_mul hG
  intro n Ws η _
  by_cases hn : n = 0
  · subst n
    simp [ms]
  · rw [ms_const_eq_square (Nat.pos_of_ne_zero hn)]
    exact avg_mul_sq_le _ _

theorem UniformMsBound.finset_sum {α : Type*} (s : Finset α)
    (F : α → ∀ n, (Idx M n → ℝ) → ℝ → Fin n → ℝ)
    (hF : ∀ k ∈ s, UniformMsBound I (F k)) :
    UniformMsBound I (fun n Ws η i => ∑ k ∈ s, F k n Ws η i) := by
  classical
  induction s using Finset.induction_on with
  | empty =>
      apply UniformMsBound.bounded (B := 0)
      simp
  | @insert k s hks ih =>
      have hk := hF k (mem_insert_self k s)
      have hs := ih (fun j hj => hF j (mem_insert_of_mem hj))
      simpa only [sum_insert hks] using hk.add hs

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.UniformEmpUI.toUniformMsBound
#print axioms TensorEngine.LearningRateTransfer.UniformMsBound.bounded
#print axioms TensorEngine.LearningRateTransfer.UniformMsBound.add
#print axioms TensorEngine.LearningRateTransfer.UniformMsBound.mul_bounded
#print axioms TensorEngine.LearningRateTransfer.UniformMsBound.scalar_mul
#print axioms TensorEngine.LearningRateTransfer.UniformMsBound.inner
#print axioms TensorEngine.LearningRateTransfer.UniformMsBound.finset_sum
