import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Matrix.HermitianFunctionalCalculus

/-! Rank-one Gram matrices: `cfc` of a quadratic-spectrum matrix and the Gram of `a bᵀ`. -/

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Matrix Polynomial

/-- For a self-adjoint `A` with `A * A = lam • A`, `lam ≠ 0`, `cfc f A` is affine in `A`. -/
lemma cfc_of_quadratic {m : ℕ} [Nonempty (Fin m)] (A : Matrix (Fin m) (Fin m) ℝ) (hA : IsSelfAdjoint A)
    (lam : ℝ) (hlam : lam ≠ 0) (hq : A * A = lam • A) (f : ℝ → ℝ) :
    cfc f A = f 0 • (1 : Matrix (Fin m) (Fin m) ℝ) + ((f lam - f 0) / lam) • A := by
  have hspec : ∀ x ∈ spectrum ℝ A, x * (x - lam) = 0 := by
    intro x hx
    have h := spectrum.subset_polynomial_aeval A (X * (X - C lam) : ℝ[X]) ⟨x, hx, rfl⟩
    have hz : aeval A (X * (X - C lam) : ℝ[X]) = 0 := by
      simp [hq, mul_sub, Algebra.algebraMap_eq_smul_one]
    rw [hz, spectrum.zero_eq] at h
    simpa using h
  set q : ℝ[X] := C (f 0) + C ((f lam - f 0) / lam) * X with hqdef
  have hcongr : cfc f A = cfc (fun x => q.eval x) A := by
    apply cfc_congr'
    intro x hx
    have h := hspec x hx
    rcases mul_eq_zero.mp h with h0 | h1
    · subst h0; simp [hqdef]
    · have : x = lam := by linarith
      subst this
      simp [hqdef]
      field_simp
      ring
  have hpoly := cfc_polynomial q A hA
  rw [hcongr, hpoly]
  simp [hqdef, Algebra.algebraMap_eq_smul_one]


/-- `(a bᵀ)(b aᵀ) = |b|² a aᵀ` and `(a bᵀ)(b aᵀ)(a bᵀ) = |a|²|b|² a bᵀ`. -/
lemma gram_rank_one {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) :
    vecMulVec a b * (vecMulVec a b)ᵀ = vecMulVec a ((b ⬝ᵥ b) • a) := by
  rw [Matrix.transpose_vecMulVec, Matrix.vecMulVec_mul_vecMulVec]

lemma gram_mul_self {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) :
    (vecMulVec a b * (vecMulVec a b)ᵀ) * (vecMulVec a b * (vecMulVec a b)ᵀ)
      = ((a ⬝ᵥ a) * (b ⬝ᵥ b)) • (vecMulVec a b * (vecMulVec a b)ᵀ) := by
  rw [gram_rank_one, Matrix.vecMulVec_mul_vecMulVec, smul_dotProduct, smul_eq_mul]
  ext i j
  simp [Matrix.vecMulVec_apply, smul_eq_mul]
  ring

lemma gram_mul_G {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) :
    (vecMulVec a b * (vecMulVec a b)ᵀ) * vecMulVec a b = ((a ⬝ᵥ a) * (b ⬝ᵥ b)) • vecMulVec a b := by
  rw [gram_rank_one, Matrix.vecMulVec_mul_vecMulVec, smul_dotProduct, smul_eq_mul]
  ext i j
  simp [Matrix.vecMulVec_apply, smul_eq_mul]
  ring


lemma frob_rank_one {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) :
    ∑ i, ∑ j, (vecMulVec a b i j) ^ 2 = (a ⬝ᵥ a) * (b ⬝ᵥ b) := by
  simp only [vecMulVec_apply, dotProduct, Finset.sum_mul_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring

lemma cfc_gram_apply {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) (ha : a ≠ 0) (hb : b ≠ 0) (f : ℝ → ℝ) :
    cfc f (vecMulVec a b * (vecMulVec a b)ᵀ) * vecMulVec a b = f ((a ⬝ᵥ a) * (b ⬝ᵥ b)) • vecMulVec a b := by
  have hsa : a ⬝ᵥ a ≠ 0 := fun h => ha (dotProduct_self_eq_zero.mp h)
  have hsb : b ⬝ᵥ b ≠ 0 := fun h => hb (dotProduct_self_eq_zero.mp h)
  have : Nonempty (Fin m) := by
    by_contra h
    rw [not_nonempty_iff] at h
    exact ha (Subsingleton.elim _ _)
  have hsa' : IsSelfAdjoint (vecMulVec a b * (vecMulVec a b)ᵀ) := by
    show star _ = _
    rw [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.transpose_mul,
      Matrix.transpose_transpose]
  rw [cfc_of_quadratic _ hsa' _ (mul_ne_zero hsa hsb) (gram_mul_self a b), Matrix.add_mul, Matrix.smul_mul,
    Matrix.smul_mul, Matrix.one_mul, gram_mul_G, smul_smul]
  rw [← add_smul]
  congr 1
  field_simp
  ring


lemma cfc_gram_apply_right {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) (ha : a ≠ 0) (hb : b ≠ 0) (f : ℝ → ℝ) :
    vecMulVec a b * cfc f ((vecMulVec a b)ᵀ * vecMulVec a b) = f ((a ⬝ᵥ a) * (b ⬝ᵥ b)) • vecMulVec a b := by
  have hsa : a ⬝ᵥ a ≠ 0 := fun h => ha (dotProduct_self_eq_zero.mp h)
  have hsb : b ⬝ᵥ b ≠ 0 := fun h => hb (dotProduct_self_eq_zero.mp h)
  have : Nonempty (Fin n) := by
    by_contra h
    rw [not_nonempty_iff] at h
    exact hb (Subsingleton.elim _ _)
  have hT : (vecMulVec a b)ᵀ * vecMulVec a b = vecMulVec b a * (vecMulVec b a)ᵀ := by
    rw [Matrix.transpose_vecMulVec, Matrix.transpose_vecMulVec]
  have hsa' : IsSelfAdjoint (vecMulVec b a * (vecMulVec b a)ᵀ) := by
    show star _ = _
    rw [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.transpose_mul,
      Matrix.transpose_transpose]
  have hGA : vecMulVec a b * (vecMulVec b a * (vecMulVec b a)ᵀ)
      = ((a ⬝ᵥ a) * (b ⬝ᵥ b)) • vecMulVec a b := by
    rw [Matrix.transpose_vecMulVec, ← Matrix.mul_assoc, Matrix.vecMulVec_mul_vecMulVec,
      Matrix.vecMulVec_mul_vecMulVec, smul_dotProduct, smul_eq_mul]
    ext i j
    simp [Matrix.vecMulVec_apply, smul_eq_mul]
    ring
  rw [hT, cfc_of_quadratic _ hsa' ((b ⬝ᵥ b) * (a ⬝ᵥ a)) (mul_ne_zero hsb hsa) (gram_mul_self b a),
    Matrix.mul_add, Matrix.mul_smul, Matrix.mul_smul, Matrix.mul_one, hGA, smul_smul]
  rw [mul_comm (b ⬝ᵥ b) (a ⬝ᵥ a), ← add_smul]
  congr 1
  field_simp
  ring

end TensorEngine
