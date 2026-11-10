import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Calculus.Gram

/-! Semi-orthogonal matrices: Frobenius and operator norms of `U diag(σ) Vᵀ`. -/

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Matrix Polynomial

/-- `‖U diag(σ) Vᵀ‖_F² = Σ σ_k²` for `U`, `V` with orthonormal columns. -/
lemma frob_sq_semi {m n r : ℕ} (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (σ : Fin r → ℝ) (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) :
    ∑ i, ∑ j, (U * diagonal σ * Vᵀ) i j ^ 2 = ∑ k, σ k ^ 2 := by
  set Q := U * diagonal σ * Vᵀ with hQ
  have h1 : ∑ i, ∑ j, Q i j ^ 2 = trace (Q * Qᵀ) := by
    simp [Matrix.trace, Matrix.mul_apply, sq]
  have h2 : Q * Qᵀ = U * (diagonal σ * diagonal σ) * Uᵀ := by
    have : Q * Qᵀ = U * diagonal σ * (Vᵀ * V) * diagonal σ * Uᵀ := by
      rw [hQ, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.diagonal_transpose,
        Matrix.transpose_transpose]
      simp only [Matrix.mul_assoc]
    rw [this, hV, Matrix.mul_one, Matrix.mul_assoc U, Matrix.mul_assoc U, Matrix.mul_assoc]
  have h3 : trace (U * (diagonal σ * diagonal σ) * Uᵀ) = trace (diagonal σ * diagonal σ) := by
    rw [Matrix.mul_assoc, Matrix.trace_mul_comm, Matrix.mul_assoc (diagonal σ * diagonal σ) Uᵀ U, hU, Matrix.mul_one]
  rw [h1, h2, h3, Matrix.diagonal_mul_diagonal, Matrix.trace_diagonal]
  exact Finset.sum_congr rfl fun k _ => by ring

/-- `‖A y‖² = ‖y‖²` for `A` with orthonormal columns. -/
lemma sum_sq_mulVec_semi {m r : ℕ} (A : Matrix (Fin m) (Fin r) ℝ) (hA : Aᵀ * A = 1) (y : Fin r → ℝ) :
    ∑ i, (A.mulVec y i) ^ 2 = ∑ k, y k ^ 2 := by
  have h : ∑ i, (A.mulVec y i) ^ 2 = (A.mulVec y) ⬝ᵥ (A.mulVec y) := by simp [dotProduct, sq]
  have h2 : ∑ k, y k ^ 2 = y ⬝ᵥ y := by simp [dotProduct, sq]
  rw [h, h2, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec, hA,
    Matrix.one_mulVec]

/-- Bessel: `‖Vᵀ x‖² ≤ ‖x‖²` for `V` with orthonormal columns. -/
lemma sum_sq_transpose_mulVec_le {n r : ℕ} (V : Matrix (Fin n) (Fin r) ℝ) (hV : Vᵀ * V = 1)
    (x : Fin n → ℝ) : ∑ k, (Vᵀ.mulVec x k) ^ 2 ≤ ∑ j, x j ^ 2 := by
  set z := Vᵀ.mulVec x with hz
  have h1 : ∑ j, x j * (V.mulVec z j) = ∑ k, z k ^ 2 := by
    have : x ⬝ᵥ V.mulVec z = z ⬝ᵥ z := by
      rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
    simpa [dotProduct, sq] using this
  have h2 := sum_sq_mulVec_semi V hV z
  have h3 : 0 ≤ ∑ j, (x j - V.mulVec z j) ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  have h4 : ∑ j, (x j - V.mulVec z j) ^ 2
      = ∑ j, x j ^ 2 - 2 * ∑ j, x j * (V.mulVec z j) + ∑ j, (V.mulVec z j) ^ 2 := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  linarith

/-- Hölder for the spectral ball of radius `c`: `⟨U diag s Vᵀ, D⟩ ≤ c Σ s` when `‖D x‖ ≤ c ‖x‖`. -/
lemma spectral_holder {m n r : ℕ} (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (s : Fin r → ℝ) (c : ℝ) (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (hs : ∀ k, 0 ≤ s k) (hc : 0 ≤ c)
    (D : Matrix (Fin m) (Fin n) ℝ)
    (hD : ∀ x : Fin n → ℝ, ∑ i, (D.mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2) :
    ∑ i, ∑ j, (U * diagonal s * Vᵀ) i j * D i j ≤ c * ∑ k, s k := by
  have hent : ∀ i j, (U * diagonal s * Vᵀ) i j = ∑ k, s k * (U i k * V j k) := fun i j => by
    rw [Matrix.mul_apply]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp [Matrix.mul_diagonal]
    ring
  have hcol : ∀ (A : Matrix (Fin m) (Fin r) ℝ) (k : Fin r), Aᵀ * A = 1 → ∑ i, A i k ^ 2 = 1 := by
    intro A k hA
    have := congrFun (congrFun hA k) k
    simpa [Matrix.mul_apply, sq] using this
  have hcolV : ∀ k, ∑ j, V j k ^ 2 = 1 := fun k => by
    have := congrFun (congrFun hV k) k
    simpa [Matrix.mul_apply, sq] using this
  have key : ∀ k, ∑ i, U i k * (D.mulVec (fun j => V j k)) i ≤ c := by
    intro k
    have hw' : ∑ i, (D.mulVec (fun j => V j k) i) ^ 2 ≤ c ^ 2 := by
      simpa [hcolV k] using hD (fun j => V j k)
    have cs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => U i k) (fun i => D.mulVec (fun j => V j k) i)
    rw [hcol U k hU, one_mul] at cs
    exact (abs_le_of_sq_le_sq' (cs.trans hw') hc).2
  calc ∑ i, ∑ j, (U * diagonal s * Vᵀ) i j * D i j
      = ∑ k, s k * ∑ i, U i k * (D.mulVec (fun j => V j k)) i := by
        simp only [hent, Finset.sum_mul]
        calc ∑ i, ∑ j, ∑ k, s k * (U i k * V j k) * D i j
            = ∑ i, ∑ k, ∑ j, s k * (U i k * V j k) * D i j :=
              Finset.sum_congr rfl fun i _ => Finset.sum_comm
          _ = ∑ k, ∑ i, ∑ j, s k * (U i k * V j k) * D i j := Finset.sum_comm
          _ = _ := by
            refine Finset.sum_congr rfl fun k _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => ?_
            simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
            exact Finset.sum_congr rfl fun j _ => by ring
    _ ≤ ∑ k, s k * c := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (key k) (hs k)
    _ = c * ∑ k, s k := by rw [← Finset.sum_mul, mul_comm]

/-- Spectral LMO: attains the nuclear norm at radius `c`. -/
lemma pair_spectral {m n r : ℕ} (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (s : Fin r → ℝ) (c : ℝ) (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) :
    ∑ i, ∑ j, (U * diagonal s * Vᵀ) i j * (c • (U * Vᵀ)) i j = c * ∑ k, s k := by
  simp only [Matrix.smul_apply, smul_eq_mul]
  have h1 : ∑ i, ∑ j, (U * diagonal s * Vᵀ) i j * (c * (U * Vᵀ) i j)
      = c * ∑ i, ∑ j, (U * diagonal s * Vᵀ) i j * (U * Vᵀ) i j := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  have h2 : ∑ i, ∑ j, (U * diagonal s * Vᵀ) i j * (U * Vᵀ) i j
      = trace ((U * diagonal s * Vᵀ) * (U * Vᵀ)ᵀ) := by
    simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  have h3 : (U * diagonal s * Vᵀ) * (U * Vᵀ)ᵀ = U * diagonal s * Uᵀ := by
    rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    calc U * diagonal s * Vᵀ * (V * Uᵀ) = U * diagonal s * (Vᵀ * V) * Uᵀ := by
          simp only [Matrix.mul_assoc]
      _ = _ := by rw [hV, Matrix.mul_one]
  rw [h1, h2, h3, Matrix.mul_assoc, Matrix.trace_mul_comm, Matrix.mul_assoc, hU, Matrix.mul_one,
    Matrix.trace_diagonal]

lemma op_spectral_le {m n r : ℕ} (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (c : ℝ) (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (x : Fin n → ℝ) :
    ∑ i, ((c • (U * Vᵀ)).mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2 := by
  simp only [Matrix.smul_mulVec, ← Matrix.mulVec_mulVec, Pi.smul_apply, smul_eq_mul, mul_pow]
  rw [← Finset.mul_sum, sum_sq_mulVec_semi U hU]
  exact mul_le_mul_of_nonneg_left (sum_sq_transpose_mulVec_le V hV x) (sq_nonneg c)

end TensorEngine
