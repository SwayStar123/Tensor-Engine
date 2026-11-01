/- Exact pivots of the fresh placeholder instructions in the training program. -/
import TensorEngine.Proofs.LongTraining.RatePivot

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX

/-- Every instruction outside the reused hidden matrix has a fresh matrix and
    constant input, so its actual Gaussian pivot is exactly one. -/
theorem trainingPivot_nonW_eq_one (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ)
    {k : ℕ} (hk : k < tK T) (hW : ¬ isW T k) :
    trainingPivot act dact dl η T k = 1 := by
  have hcls (s : Fin k) : cls (tMat T) (tTr T) s ≠ cls (tMat T) (tTr T) k := by
    intro hc
    have hm := ((cls_eq_iff (tMat T) (tTr T)).mp hc).1
    by_cases hsW : isW T s
    · have hms : tMat T s = 0 := by simp only [tMat, if_pos hsW]
      exact tMat_ne_zero T hk hW (hm.symm.trans hms)
    · have he := tMat_inj T (s.isLt.trans hk) hk hsW hW hm
      exact Nat.ne_of_lt s.isLt he
  have hf : ¬ (2 ≤ k ∧ posOf T k = T) := by
    intro h
    exact hW ⟨h.1, Or.inl h.2⟩
  have hb : ¬ (2 ≤ k ∧ posOf T k = 2 * T + 2 ∧ stepOf T k < T) := by
    intro h
    exact hW ⟨h.1, Or.inr h.2⟩
  have hi : ∀ ξ : Fin k → ℝ,
      inpM (fun _ => 1) (tPhi act dact dl η T) (tTh act dact dl η T k) k k
        (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) k
          (tTh act dact dl η T k) ξ) = 1 := by
    intro ξ
    rw [t_inp]
    simp only [tPhi, if_neg hf, if_neg hb]
  unfold trainingPivot
  rw [cholRec_diag]
  simp only [hcls, ite_false, Finset.sum_const_zero, sub_zero]
  have hg : gramG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) k
      (tTh act dact dl η T k) k k = 1 := by
    simp only [GenX.gramG, hi, one_mul]
    simp
  rw [hg, Real.sqrt_one]

#print axioms trainingPivot_nonW_eq_one

end TensorEngine.LongTraining
