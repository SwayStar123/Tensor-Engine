import TensorEngine.Proofs.BorelFeedback.Master
import TensorEngine.Proofs.Programs.General.X.Step

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.GenX

variable {M n : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

/-- The standard basis vectors of rows with no retained leverage lie in the span of the projected directions. -/
lemma card_zero_rows_le {k : ℕ} (G : Fin n → Fin k → ℝ) (c : Fin (2 * M)) :
    (univ.filter fun i : Fin n => ∀ l, piPerp (cls mat tr) X G c i l = 0).card ≤ k := by
  classical
  let U : Finset (Fin k) := univ.filter fun s => cls mat tr s = c
  let q : Fin k → Fin n → ℝ := fun s => qd (cls mat tr) X G s
  let Z := univ.filter fun i : Fin n => ∀ l, piPerp (cls mat tr) X G c i l = 0
  have hmem (i : Fin n) (hi : i ∈ Z) : (Pi.single i 1 : Fin n → ℝ) ∈ Submodule.span ℝ (q '' (U : Set (Fin k))) := by
    have hl := (mem_filter.1 hi).2
    have heq : (Pi.single i 1 : Fin n → ℝ) = ∑ s ∈ U, q s i • q s := by
      funext l
      have := hl l
      simp only [piPerp] at this
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.single_apply, U, q, sum_filter]
      split_ifs at this ⊢ <;> simp_all <;> linarith
    rw [heq]
    exact Submodule.sum_mem _ fun s hs => Submodule.smul_mem _ _ (Submodule.subset_span ⟨s, hs, rfl⟩)
  have hli : LinearIndependent ℝ (fun i : Z => (Pi.single (i : Fin n) 1 : Fin n → ℝ)) :=
    (Pi.basisFun ℝ (Fin n)).linearIndependent.comp _ Subtype.val_injective
  have h1 := hli.fintype_card_le_finrank_span_of_mem (fun i => hmem i i.2)
  sorry

end TensorEngine.BorelFeedback
