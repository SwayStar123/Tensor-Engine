import TensorEngine.Proofs.BorelFeedback.GaussianColumn

open Finset MeasureTheory ProbabilityTheory
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

private lemma column_update_self {n : ℕ} (hn : 0 < n) (w : Fin 3) (i : Fin n) (W : Idx 3 n → ℝ) (x : ℝ) :
    gaussianColumn w (Function.update W (w, i, ⟨0, hn⟩) x) i =
      gaussianColumn w (Function.update W (w, i, ⟨0, hn⟩) 0) i + x / Real.sqrt n := by
  have hterm (l : Fin n) : Function.update W (w, i, ⟨0, hn⟩) x (w, i, l) =
      Function.update W (w, i, ⟨0, hn⟩) 0 (w, i, l) + if l = ⟨0, hn⟩ then x else 0 := by
    by_cases hl : l = ⟨0, hn⟩
    · subst hl
      simp
    · have hne : (w, i, l) ≠ (w, i, (⟨0, hn⟩ : Fin n)) := fun h => hl (by simpa using h)
      simp [Function.update_of_ne hne, hl]
  unfold gaussianColumn
  simp only [hterm, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  ring

private lemma column_update_other {n : ℕ} (hn : 0 < n) {w w' : Fin 3} (hw : w' ≠ w) (i j : Fin n)
    (W : Idx 3 n → ℝ) (x : ℝ) :
    gaussianColumn w' (Function.update W (w, i, ⟨0, hn⟩) x) j = gaussianColumn w' W j := by
  unfold gaussianColumn
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  exact Function.update_of_ne (fun h => hw (by simpa using (congrArg Prod.fst h))) _ _

/-- Entries of two distinct constant-input columns never coincide, almost surely. -/
lemma ae_column_ne {n : ℕ} (hn : 0 < n) {w w' : Fin 3} (hw : w ≠ w') (i j : Fin n) :
    ∀ᵐ W ∂matsLaw 3 n, gaussianColumn w W i ≠ gaussianColumn w' W j := by
  have hf : Measurable fun W : Idx 3 n → ℝ => gaussianColumn w W i - gaussianColumn w' W j :=
    ((measurable_pi_apply i).comp (measurable_gaussianColumn w)).sub
      ((measurable_pi_apply j).comp (measurable_gaussianColumn w'))
  haveI : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
  have hs : (Real.sqrt n)⁻¹ ≠ 0 := inv_ne_zero (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'
  have h := ae_ne_zero_of_polynomial_fibre (w, i, (⟨0, hn⟩ : Fin n)) (gaussianReal 0 1) hf (fun W' => by
    refine ⟨Polynomial.C (Real.sqrt n)⁻¹ * Polynomial.X + Polynomial.C
      (gaussianColumn w (Function.update W' (w, i, ⟨0, hn⟩) 0) i -
        gaussianColumn w' (Function.update W' (w, i, ⟨0, hn⟩) 0) j), ?_, fun x => ?_⟩
    · intro h0
      have h1 := congrArg (Polynomial.eval 1) h0
      have h2 := congrArg (Polynomial.eval 0) h0
      simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X,
        Polynomial.eval_zero, mul_one, mul_zero, zero_add] at h1 h2
      exact hs (by linarith)
    · simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X]
      beta_reduce
      rw [column_update_self hn, column_update_other hn hw.symm, column_update_other hn hw.symm]
      rw [div_eq_inv_mul]
      ring)
  filter_upwards [h] with W hW heq
  exact hW (sub_eq_zero.2 heq)

/-- Every entry of a constant-input column is nonzero, almost surely. -/
lemma ae_column_entry_ne_zero {n : ℕ} (w : Fin 3) (i : Fin n) :
    ∀ᵐ W ∂matsLaw 3 n, gaussianColumn w W i ≠ 0 := by
  haveI : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
  have h : ∀ᵐ y ∂gaussianReal 0 1, y ≠ 0 := by
    apply ae_iff.2
    rw [show {y : ℝ | ¬ y ≠ 0} = {0} by ext y; simp, measure_singleton]
  rw [← gaussianColumn_coordinate_law w i] at h
  exact ae_of_ae_map ((measurable_pi_apply i).comp (measurable_gaussianColumn w)).aemeasurable h

end TensorEngine.BorelFeedback
