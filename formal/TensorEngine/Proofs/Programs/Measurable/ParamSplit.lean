/- The finite-width conditional means as smoothings (P76 (5.34), (5.36); gap G5a).

   With the population retained bases, at a row i where every opposite-class retained input is w times its row-wise
   value, the conditional mean of row i is a_i = ⟪a_n, v(u_i)⟫ with a_n = (c_n, w d_n) (`condMean_eq_inner`), so the
   conditional mean of a test is the smoothing K_f(a_n, σ_i; u_i) of `Smoothing.lean` (`condK_eq_smoothK`), compared
   with F_* = K_f(a_*, √q_*; ·) by (4.14). -/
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

/-- K_i = K_f(a_n, σ_i; u_i). -/
lemma condK_eq_smoothK (F : (Fin (k + 1) → ℝ) → ℝ) {f : Fin n → Fin k → ℝ} {w : ℝ} {i : Fin n}
    (hU : ∀ t ∈ retained mat tr σ φ ν (oppClass mat tr k),
      GenX.xin X (GenX.resGen mat tr X k f) t i = w * inp σ φ k t (GenX.resGen mat tr X k f i)) :
    condK mat tr X (retained mat tr σ φ ν (cls mat tr k)) (retained mat tr σ φ ν (oppClass mat tr k)) F f i
      = smoothK (fun u y => F (Fin.snoc (α := fun _ => ℝ) u y)) (regVec mat tr σ φ ν) (regCoefN mat tr σ φ ν X w f)
        (condScale mat tr X (retained mat tr σ φ ν (oppClass mat tr k)) f i)
        (GenX.resGen mat tr X k f i) := by
  simp only [condK, condF, smoothK, condMean_eq_inner hU]

end TensorEngine.Programs.Measurable
