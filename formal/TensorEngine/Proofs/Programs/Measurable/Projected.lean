/- Standardised projected innovations (P76 Cor. 4.2, gap G5a).

   For an orthogonal projection P (symmetric, idempotent) with leverages P_ii ≤ ½, put D = diag(1 − P_ii). The
   coordinatewise standardised vector D^{-1/2}(I − P)e of e ~ N(0, I_n) has law N(0, R) with
   R = D^{-1/2}(I − P)D^{-1/2} (`map_stdGaussian_projStd`), and R_ii = 1, 0 ⪯ R ⪯ 2I (`projCorr_diag`,
   `projCorr_posSemidef`, `projCorr_le_two`): the hypotheses of Lemma 4.1. -/
import Mathlib.Probability.Distributions.Gaussian.Multivariate

open MeasureTheory ProbabilityTheory Matrix
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.Measurable

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- A linear image A e of a standard Gaussian vector has law N(0, AAᵀ). -/
lemma map_stdGaussian_toEuclideanCLM (A : Matrix ι ι ℝ) :
    (stdGaussian (EuclideanSpace ℝ ι)).map (toEuclideanCLM (𝕜 := ℝ) A) = multivariateGaussian 0 (A * Aᵀ) := by
  have hpsd : (A * Aᵀ).PosSemidef := by
    simpa [conjTranspose_eq_transpose_of_trivial] using posSemidef_self_mul_conjTranspose A
  have hadj : (toEuclideanCLM (𝕜 := ℝ) A).adjoint = toEuclideanCLM (𝕜 := ℝ) Aᵀ := by
    rw [← ContinuousLinearMap.star_eq_adjoint, ← map_star, star_eq_conjTranspose,
      conjTranspose_eq_transpose_of_trivial]
  refine IsGaussian.ext ?_ ?_
  · rw [integral_id_multivariateGaussian']
    simp only [id]
    rw [ContinuousLinearMap.integral_id_map IsGaussian.integrable_id,
      integral_id_stdGaussian, map_zero]
  · ext x y
    rw [covarianceBilin_map IsGaussian.memLp_two_id, covarianceBilin_stdGaussian,
      covarianceBilin_multivariateGaussian hpsd, innerSL_apply_apply,
      ContinuousLinearMap.adjoint_inner_left, hadj, ← ContinuousLinearMap.comp_apply,
      ← ContinuousLinearMap.mul_def, ← map_mul, inner_toEuclideanCLM]

variable (P : Matrix ι ι ℝ)

/-- The standardising weights (1 − P_ii)^{-1/2}. -/
def projScale (i : ι) : ℝ := (√(1 - P i i))⁻¹

/-- The standardised projector D^{-1/2}(I − P), D = diag(1 − P_ii). -/
def projStd : Matrix ι ι ℝ := diagonal (projScale P) * (1 - P)

/-- The correlation matrix R = D^{-1/2}(I − P)D^{-1/2}. -/
def projCorr : Matrix ι ι ℝ := diagonal (projScale P) * (1 - P) * diagonal (projScale P)

variable {P}

lemma projStd_mul_transpose (hs : Pᵀ = P) (hP : P * P = P) : projStd P * (projStd P)ᵀ = projCorr P := by
  have h1 : (1 - P) * (1 - P)ᵀ = 1 - P := by
    rw [transpose_sub, transpose_one, hs, sub_mul, mul_sub, mul_sub, hP]
    simp
  rw [projStd, projCorr, transpose_mul, diagonal_transpose, ← mul_assoc, mul_assoc _ (1 - P), h1]

/-- P76 Cor. 4.2, law: D^{-1/2}(I − P)e ~ N(0, R) for e ~ N(0, I). -/
theorem map_stdGaussian_projStd (hs : Pᵀ = P) (hP : P * P = P) :
    (stdGaussian (EuclideanSpace ℝ ι)).map (toEuclideanCLM (𝕜 := ℝ) (projStd P)) =
      multivariateGaussian 0 (projCorr P) := by
  rw [map_stdGaussian_toEuclideanCLM, projStd_mul_transpose hs hP]

/-- P76 Cor. 4.2: R_ii = 1 when every leverage is < 1. -/
theorem projCorr_diag (hlev : ∀ i, P i i < 1) (i : ι) : projCorr P i i = 1 := by
  have h : 0 < 1 - P i i := sub_pos.mpr (hlev i)
  have hs := Real.mul_self_sqrt h.le
  simp only [projCorr, projScale, mul_diagonal, diagonal_mul, Matrix.sub_apply, one_apply_eq]
  field_simp
  linarith

/-- P76 Cor. 4.2: R ⪰ 0. -/
theorem projCorr_posSemidef (hs : Pᵀ = P) (hP : P * P = P) : (projCorr P).PosSemidef := by
  rw [← projStd_mul_transpose hs hP]
  simpa [conjTranspose_eq_transpose_of_trivial] using posSemidef_self_mul_conjTranspose (projStd P)

/-- P76 Cor. 4.2: R ⪯ 2I when every leverage is ≤ ½, since 2I − R = D^{-1/2}(diag(1 − 2P_ii) + P)D^{-1/2}. -/
theorem projCorr_le_two (hs : Pᵀ = P) (hP : P * P = P) (hlev : ∀ i, P i i ≤ 1 / 2) :
    ((2 : ℝ) • 1 - projCorr P).PosSemidef := by
  have hsq : ∀ i, projScale P i * (1 - P i i) * projScale P i = 1 := fun i => by
    have h : 0 < 1 - P i i := by linarith [hlev i]
    have := Real.mul_self_sqrt h.le
    simp only [projScale]
    field_simp
    linarith
  have heq : (2 : ℝ) • 1 - projCorr P =
      (diagonal (projScale P))ᴴ * (diagonal (fun i => 1 - 2 * P i i) + P) * diagonal (projScale P) := by
    rw [diagonal_conjTranspose, star_trivial]
    ext i j
    simp only [projCorr, mul_diagonal, diagonal_mul, Matrix.sub_apply, Matrix.smul_apply, Matrix.add_apply,
      one_apply, diagonal_apply]
    by_cases hij : i = j
    · subst hij
      simp only [ite_true, smul_eq_mul]
      linarith [hsq i]
    · simp [hij]
  have hPpsd : P.PosSemidef := by
    have := posSemidef_conjTranspose_mul_self P
    rwa [conjTranspose_eq_transpose_of_trivial, hs, hP] at this
  rw [heq]
  refine PosSemidef.conjTranspose_mul_mul_same (.add (.diagonal fun i => ?_) hPpsd) _
  simp only [Pi.zero_apply]
  linarith [hlev i]

end TensorEngine.Programs.Measurable
