import TensorEngine.Proofs.BorelFeedback.Master
import TensorEngine.Proofs.Programs.General.X.Step

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.GenX

variable {M n : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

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
      have h0 : (if i = l then (1:ℝ) else 0) = ∑ s : Fin k, if cls mat tr s = c then q s i * q s l else 0 := by
        have := hl l
        unfold piPerp at this
        linarith
      rw [Pi.single_apply, Finset.sum_apply]
      simp only [Pi.smul_apply, smul_eq_mul, U, sum_filter]
      rw [← h0]
      simp only [eq_comm]
    rw [heq]
    exact Submodule.sum_mem _ fun s hs => Submodule.smul_mem _ _ (Submodule.subset_span ⟨s, hs, rfl⟩)
  have hb : LinearIndependent ℝ (fun i : Fin n => (Pi.single i 1 : Fin n → ℝ)) := by
    have he : (⇑(Pi.basisFun ℝ (Fin n))) = fun i => (Pi.single i 1 : Fin n → ℝ) :=
      funext fun i => Pi.basisFun_apply ℝ (Fin n) i
    rw [← he]
    exact (Pi.basisFun ℝ (Fin n)).linearIndependent
  have hli : LinearIndependent ℝ (fun i : Z => (Pi.single (i : Fin n) 1 : Fin n → ℝ)) :=
    hb.comp _ Subtype.val_injective
  have hli' : LinearIndependent ℝ (fun i : Z =>
      (⟨Pi.single (i : Fin n) 1, hmem i i.2⟩ : Submodule.span ℝ (q '' (U : Set (Fin k))))) :=
    LinearIndependent.of_comp (Submodule.span ℝ (q '' (U : Set (Fin k)))).subtype hli
  have h1 := hli'.fintype_card_le_finrank
  have h2 : Module.finrank ℝ (Submodule.span ℝ (q '' (U : Set (Fin k)))) ≤ k := by
    rw [← Finset.coe_image]
    exact (finrank_span_finset_le_card _).trans
      (card_image_le.trans ((card_le_univ U).trans (by simp)))
  simpa using h1.trans h2

end TensorEngine.BorelFeedback
