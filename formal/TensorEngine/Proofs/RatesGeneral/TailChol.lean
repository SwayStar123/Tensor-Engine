/- Tail constants `rChol` of the empirical Cholesky entries: nonnegative, monotone in the Gram constants and in the
   column index. -/
import TensorEngine.Proofs.Programs.Chol
import TensorEngine.Proofs.RatesGeneral.Tail

open MeasureTheory TensorEngine.Programs

noncomputable section

namespace TensorEngine.RatesGen

/-! ### The constants -/

/-- Constants of the residual Γ_ab − Σ_{t<j} L_jt L_at in `rChol`'s recursion. -/
def rRes (g : RC) (lam Θ : ℝ) (j : ℕ) : RC :=
  rAdd g (rSum j (rMul (rChol g lam Θ j) (rChol g lam Θ j) Θ Θ))

lemma rChol_succ (g : RC) (lam Θ : ℝ) (j : ℕ) :
    rChol g lam Θ (j + 1) = rMax (rChol g lam Θ j) (rMax (rSqrt (rRes g lam Θ j) lam)
      (rMul (rRes g lam Θ j) (rInv (rSqrt (rRes g lam Θ j) lam) lam) (Θ ^ 2) lam⁻¹)) := rfl

lemma rSqrt_le_rChol (g : RC) (lam Θ : ℝ) (j : ℕ) :
    (rSqrt (rRes g lam Θ j) lam).Le (rChol g lam Θ (j + 1)) := by
  rw [rChol_succ]
  exact (rMax_left _ _).trans (rMax_right _ _)

lemma rOff_le_rChol (g : RC) (lam Θ : ℝ) (j : ℕ) :
    (rMul (rRes g lam Θ j) (rInv (rSqrt (rRes g lam Θ j) lam) lam) (Θ ^ 2) lam⁻¹).Le (rChol g lam Θ (j + 1)) := by
  rw [rChol_succ]
  exact (rMax_right _ _).trans (rMax_right _ _)

lemma rChol_nonneg (g : RC) (lam Θ : ℝ) (j : ℕ) : (rChol g lam Θ j).Nn := by
  induction j with
  | zero => exact ⟨le_rfl, le_rfl⟩
  | succ j ih => exact rMax_nonneg ih

lemma rRes_nonneg {g : RC} (hg : g.Nn) (lam Θ : ℝ) (j : ℕ) : (rRes g lam Θ j).Nn :=
  rAdd_nonneg hg (rSum_nonneg j (rMul_nonneg _ _ (rChol_nonneg g lam Θ j) (rChol_nonneg g lam Θ j)))

lemma rChol_mono_succ (g : RC) (lam Θ : ℝ) (j : ℕ) : (rChol g lam Θ j).Le (rChol g lam Θ (j + 1)) :=
  rMax_left _ _

lemma rChol_mono_j (g : RC) (lam Θ : ℝ) {j j' : ℕ} (h : j ≤ j') :
    (rChol g lam Θ j).Le (rChol g lam Θ j') := by
  induction h with
  | refl => exact RC.Le.refl _
  | step _ ih => exact ih.trans (rChol_mono_succ g lam Θ _)

lemma rChol_mono_g {g g' : RC} (hg : g.Le g') (lam Θ : ℝ) (j : ℕ) : (rChol g lam Θ j).Le (rChol g' lam Θ j) := by
  induction j with
  | zero => exact RC.Le.refl _
  | succ j ih =>
    have hr : (rRes g lam Θ j).Le (rRes g' lam Θ j) :=
      rAdd_mono hg (rSum_mono j (rMul_mono Θ Θ ih ih))
    have hs := rSqrt_mono lam hr
    exact rMax_mono ih (rMax_mono hs (rMul_mono _ _ hr (rInv_mono lam hs)))

end TensorEngine.RatesGen
