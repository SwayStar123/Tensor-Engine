/- Conditional regression on an active window and its leverage correction. -/
import TensorEngine.Proofs.Programs.Measurable.CondFluct
import TensorEngine.Proofs.Programs.Measurable.SmoothStar

open Finset MeasureTheory ProbabilityTheory
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {n k : ℕ}
  {ν : Measure (Fin k → ℝ)} {X : GenX.InMap}

variable (mat tr σ φ ν X) in
/-- The empirical coefficients a_n = (c_n, w d_n) at the prefix f, on the population retained bases. -/
def regCoefN (w : ℝ) (f : Fin n → Fin k → ℝ) : EuclideanSpace ℝ (RegIdx mat tr σ φ ν) :=
  regCoef mat tr σ φ ν
    (cReg (GenX.xin X (GenX.resGen mat tr X k f)) (retained mat tr σ φ ν (cls mat tr k)) k)
    fun t => w * dReg (GenX.xin X (GenX.resGen mat tr X k f))
      (GenX.colOf (GenX.resGen mat tr X k f)) (retained mat tr σ φ ν (cls mat tr k))
      (retained mat tr σ φ ν (oppClass mat tr k)) k t

/-- a_i = ⟪a_n, v(u_i)⟫ at a row i where the opposite-class retained inputs are w times their row-wise values. -/
lemma condMean_eq_inner {f : Fin n → Fin k → ℝ} {w : ℝ} {i : Fin n}
    (hU : ∀ t ∈ retained mat tr σ φ ν (oppClass mat tr k),
      GenX.xin X (GenX.resGen mat tr X k f) t i = w * inp σ φ k t (GenX.resGen mat tr X k f i)) :
    condMean mat tr X (retained mat tr σ φ ν (cls mat tr k)) (retained mat tr σ φ ν (oppClass mat tr k)) f i
      = ⟪regCoefN mat tr σ φ ν X w f, regVec mat tr σ φ ν (GenX.resGen mat tr X k f i)⟫ := by
  rw [regCoefN, inner_regCoef_regVec, condMean]
  simp only [Pi.add_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  congr 1
  exact Finset.sum_congr rfl fun t ht => by rw [hU t ht]; ring

/-- |s√(1 − ℓ) − s₀| ≤ |s − s₀| + sℓ for s ≥ 0 and ℓ ∈ [0, 1] (1 − √(1 − ℓ) ≤ ℓ). -/
lemma abs_mul_sqrt_sub_le {s s₀ ℓ : ℝ} (hs : 0 ≤ s) (hℓ0 : 0 ≤ ℓ) (hℓ1 : ℓ ≤ 1) :
    |s * √(1 - ℓ) - s₀| ≤ |s - s₀| + s * ℓ := by
  have h1 : 1 - ℓ ≤ √(1 - ℓ) :=
    (Real.sqrt_sq (by linarith : 0 ≤ 1 - ℓ)).symm.le.trans (Real.sqrt_le_sqrt (by nlinarith))
  have h2 : √(1 - ℓ) ≤ 1 := (Real.sqrt_le_sqrt (by linarith : 1 - ℓ ≤ 1)).trans_eq Real.sqrt_one
  have h3 : |s * √(1 - ℓ) - s| ≤ s * ℓ := abs_le.2 ⟨by nlinarith [mul_le_mul_of_nonneg_left h1 hs],
    by nlinarith [mul_le_mul_of_nonneg_left h2 hs, mul_nonneg hs hℓ0]⟩
  linarith [abs_sub_le (s * √(1 - ℓ)) s s₀]

end TensorEngine.Programs.Measurable
