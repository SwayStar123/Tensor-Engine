/- Exact resampling without transposes, as the row-wise GenX law at `tr = false`: no projection survives, and an answer
   zeroed by a zero residual only meets zero Cholesky coefficients. -/
import TensorEngine.Proofs.Programs.General.X.Step
import TensorEngine.Proofs.Programs.General.X.RowWise

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

lemma cls_false_iff {s t : ℕ} : cls mat (fun _ => false) s = cls mat (fun _ => false) t ↔ mat s = mat t := by
  rw [cls_eq_iff]
  simp

lemma not_opp_false (s t : ℕ) : ¬ cls mat (fun _ => false) t = oppClass mat (fun _ => false) s := by
  rw [cls_eq_opp_iff]
  simp

lemma cholRec_false (Γ : ℕ → ℕ → ℝ) (k s : ℕ) :
    cholRec (cls mat (fun _ => false)) Γ k s = cholRec mat Γ k s :=
  cholRec_classmap _ _ (fun _ _ => cls_false_iff mat) Γ k s

/-- Without transposes the GenX resampled program is `resG`, pointwise. -/
theorem resGen_false {n : ℕ} (k : ℕ) (E : Fin n → Fin k → ℝ) :
    GenX.resGen mat (fun _ => false) (rowX σ φ) k E = resG mat σ φ n k E := by
  induction k with
  | zero => rfl
  | succ k ih =>
    let G := GenX.resGen mat (fun _ => false) (rowX σ φ) k (initCol E)
    have hΓ : GenX.empGram (rowX σ φ) G = empGram σ φ G := by
      funext a b
      rw [GenX.empGram, xin_rowX, xin_rowX]
      rfl
    rw [GenX.resGen_succ, resG]
    change _ = fun i => Fin.snoc (α := fun _ => ℝ) (resG mat σ φ n k (initCol E) i)
      (∑ t : Fin (k + 1), cholRec mat (empGram σ φ (resG mat σ φ n k (initCol E))) k t * E i t)
    rw [← ih]
    funext i
    congr 1
    rw [GenX.newCoord, Finset.sum_apply]
    refine Finset.sum_congr rfl fun s _ => ?_
    have hs := Nat.lt_succ_iff.mp s.isLt
    simp only [Pi.smul_apply, smul_eq_mul, GenX.gam, not_opp_false, ite_false, Finset.sum_const_zero, add_zero]
    rw [GenX.answer_at mat _ _ hs]
    split_ifs with h
    · have hp : cholRec (cls mat (fun _ => false)) (GenX.empGram (rowX σ φ) G) s s = 0 :=
        (gs_chol _ _ s).2.symm.trans h
      rw [cholRec_of_pivot_zero hp, zero_mul, ← hΓ, ← cholRec_false, cholRec_of_pivot_zero hp, zero_mul]
    · simp only [GenX.projOut, not_opp_false, ite_false, Finset.sum_const_zero, sub_zero,
        GenX.colOf, dite_eq_left s.isLt, cholRec_false, hΓ, G]

/-- Exact resampling for programs without transposes. -/
theorem resample_law {n : ℕ} (hφ : ∀ k, Measurable (φ k)) (k : ℕ) :
    (matsLaw M n).map (gvarsR mat σ φ n k) = (Limits.weightLaw n k).map (resG mat σ φ n k) := by
  rw [← gvarsT_false, resampleGen_law mat _ σ φ hφ, ← funext (resGen_false mat σ k)]

end TensorEngine.Programs
