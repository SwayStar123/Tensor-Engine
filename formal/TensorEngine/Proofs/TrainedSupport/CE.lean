/- The sign and nonzero-score conditions of Gated for one-hot CE.
   No separation of logits and no assumption on class frequencies. -/
import TensorEngine.Proofs.TrainedSupport.Readout

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net.Sites.Head

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T : ℕ} {A : net.Sites T}

omit [Fintype Vec] [Fintype Mat] in
/-- More classes than sites in the initial batch suffices. Later targets
    can even be the chosen column. Softmax on the last row is unmasked. -/
theorem ce_column (H : A.Head) (i : Fin A.n) (hk : A.n < H.k)
    (logits : ℕ → Fin A.n → Fin H.k → ℝ) (label : ℕ → Fin A.n → Fin H.k)
    (c : ℕ → Fin A.n → ℝ) (hc : ∀ s ≤ T, ∀ j, 0 < c s j)
    (he : ∀ s ≤ T, ∀ j v, H.coeff s j v = c s j *
      (Ops.causalSoftmaxRow ⟨H.k - 1, by omega⟩ (logits s j) v - if v = label s j then 1 else 0)) :
    ∃ v, (∀ j, 0 < H.coeff 0 j v * 1) ∧ ∀ s ≤ T, H.coeff s i v ≠ 0 := by
  obtain ⟨v, hv⟩ : ∃ v, ∀ j, v ≠ label 0 j := by
    by_contra! h
    have := Fintype.card_le_of_surjective (label 0) (fun v =>
      let ⟨j, hj⟩ := h v
      ⟨j, hj.symm⟩)
    simp only [Fintype.card_fin] at this
    omega
  let q : Fin H.k := ⟨H.k - 1, by omega⟩
  have pos (s j u) : 0 < Ops.causalSoftmaxRow q (logits s j) u := by
    rw [causalSoftmaxRow_expW _ _ 0]
    refine div_pos ?_ (expW_sum_pos _ _ _ _)
    have hu : u ≤ q := Fin.le_def.mpr (by dsimp [q]; omega)
    simpa [expW, hu] using Real.exp_pos (logits s j u)
  refine ⟨v, fun j => ?_, fun s hs => ?_⟩
  · rw [he 0 (Nat.zero_le T), ite_eq_right (hv j), sub_zero, mul_one]
    exact mul_pos (hc 0 (Nat.zero_le T) j) (pos _ _ _)
  · rw [he s hs]
    refine mul_ne_zero (hc _ hs _).ne' ?_
    split
    · have hlt : Ops.causalSoftmaxRow q (logits s i) v < 1 := by
        rw [← Ops.causalSoftmaxRow_sum q (logits s i)]
        rw [← add_sum_erase _ _ (mem_univ v)]
        exact lt_add_of_pos_right _ (sum_pos (fun j _ => pos s i j)
          ⟨label 0 i, mem_erase.mpr ⟨(hv i).symm, mem_univ _⟩⟩)
      exact sub_ne_zero.mpr hlt.ne
    · rw [sub_zero]
      exact (pos _ _ _).ne'

end TensorEngine.Programs.AdamNet.Net.Sites.Head
