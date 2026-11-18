/- Gaussian integration by parts for N(0, R) on ℝⁿ (used by the product inequality (4.5), P76 §4).

   For T ~ N(0, R) with R ⪰ 0 and Φ differentiable with bounded value and partial derivatives,
   E[T_i Φ(T)] = Σ_j R_ij E[∂_jΦ(T)] (`stein_multivariateGaussian`). Proof: T = R^{1/2}ξ with ξ ~ N(0, I), and the
   standard-coordinate Stein identity `Programs.stein_stdPi` applied to Φ ∘ R^{1/2}. -/
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory Matrix
open scoped RealInnerProductSpace MatrixOrder

noncomputable section

namespace TensorEngine.Programs.Measurable

variable {n : ℕ}

/-- N(0, R) is the image of N(0, I) on `Fin n → ℝ` under ξ ↦ R^{1/2}ξ. -/
lemma multivariateGaussian_eq_map_stdPi (R : Matrix (Fin n) (Fin n) ℝ) :
    multivariateGaussian 0 R = (stdPi n).map fun ξ => WithLp.toLp 2 (CFC.sqrt R *ᵥ ξ) := by
  rw [multivariateGaussian, ← map_pi_eq_stdGaussian, Measure.map_map (by fun_prop) (by fun_prop)]
  congr 1
  ext ξ
  simp

/-- E[T_i Φ(T)] = Σ_j R_ij E[∂_jΦ(T)] for T ~ N(0, R), Φ with bounded value and partials. -/
theorem stein_multivariateGaussian {R : Matrix (Fin n) (Fin n) ℝ} (hR : R.PosSemidef) (i : Fin n)
    {Φ : EuclideanSpace ℝ (Fin n) → ℝ} {Φ' : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n) →L[ℝ] ℝ}
    (hΦ : ∀ T, HasFDerivAt Φ (Φ' T) T) {C : ℝ} (hb : ∀ T, |Φ T| ≤ C)
    (hb' : ∀ T j, |Φ' T (EuclideanSpace.single j 1)| ≤ C) :
    ∫ T, T i * Φ T ∂multivariateGaussian 0 R =
      ∑ j, R i j * ∫ T, Φ' T (EuclideanSpace.single j 1) ∂multivariateGaussian 0 R := by
  set S := CFC.sqrt R
  have hS : Sᵀ = S := by
    have := (CFC.sqrt_nonneg R).isHermitian
    rw [IsHermitian, conjTranspose_eq_transpose_of_trivial] at this
    simpa using this
  have hSS : S * S = R := CFC.sqrt_mul_sqrt_self R hR.nonneg
  -- L ξ = R^{1/2}ξ as a continuous linear map into Euclidean space
  set L : (Fin n → ℝ) →L[ℝ] EuclideanSpace ℝ (Fin n) :=
    (toEuclideanCLM (𝕜 := ℝ) S).comp (EuclideanSpace.equiv (Fin n) ℝ).symm.toContinuousLinearMap
  have hL : ∀ ξ, L ξ = WithLp.toLp 2 (S *ᵥ ξ) := fun ξ => rfl
  have hLe : ∀ k, L (Pi.single k 1) = ∑ j, S j k • EuclideanSpace.single j (1 : ℝ) := fun k => by
    ext j
    simp [hL, mulVec_single, Pi.single_apply]
  have hC : 0 ≤ C := (abs_nonneg _).trans (hb 0)
  have hΦm : Measurable Φ := (continuous_iff_continuousAt.2 fun T => (hΦ T).continuousAt).measurable
  have hΦ'eq : ∀ T j, Φ' T (EuclideanSpace.single j 1) = fderiv ℝ Φ T (EuclideanSpace.single j 1) :=
    fun T j => by rw [(hΦ T).fderiv]
  have hΦ'm : ∀ j, Measurable fun T => Φ' T (EuclideanSpace.single j 1) := fun j => by
    simp_rw [hΦ'eq]
    exact measurable_fderiv_apply_const ℝ Φ _
  have hD : ∀ j, Integrable (fun ξ => Φ' (L ξ) (EuclideanSpace.single j 1)) (stdPi n) := fun j =>
    integrable_stdPi_of_growth ((hΦ'm j).comp L.continuous.measurable).aestronglyMeasurable (r := 0)
      (fun ξ => by simpa using hb' (L ξ) j)
  -- push both sides to N(0, I)
  have hmapL : multivariateGaussian 0 R = (stdPi n).map L := multivariateGaussian_eq_map_stdPi R
  have hcoord : Measurable fun T : EuclideanSpace ℝ (Fin n) => T i := (EuclideanSpace.proj i).continuous.measurable
  have hm : Measurable fun T : EuclideanSpace ℝ (Fin n) => T i * Φ T := hcoord.mul hΦm
  rw [hmapL, integral_map L.continuous.aemeasurable hm.aestronglyMeasurable]
  simp_rw [integral_map L.continuous.aemeasurable (hΦ'm _).aestronglyMeasurable]
  -- coordinatewise Stein for f = Φ ∘ L
  have hstein : ∀ k, ∫ ξ, ξ k * Φ (L ξ) ∂stdPi n = ∫ ξ, Φ' (L ξ) (L (Pi.single k 1)) ∂stdPi n := fun k =>
    stein_stdPi k (f := fun ξ => Φ (L ξ)) (f' := fun ξ => (Φ' (L ξ)).comp L)
      (fun ξ => (hΦ (L ξ)).comp ξ L.hasFDerivAt) (C := C * (1 + ∑ j, |S j k|)) (q := 0)
      (fun ξ => by
        rw [pow_zero, mul_one]
        have hs0 : 0 ≤ ∑ j, |S j k| := Finset.sum_nonneg fun j _ => abs_nonneg _
        exact (hb _).trans (le_mul_of_one_le_right hC (by linarith)))
      (fun ξ => by
        rw [pow_zero, mul_one, ContinuousLinearMap.comp_apply, hLe, map_sum]
        refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
        simp_rw [map_smul, smul_eq_mul, abs_mul]
        calc ∑ j, |S j k| * |Φ' (L ξ) (EuclideanSpace.single j 1)| ≤ ∑ j, |S j k| * C :=
              Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hb' _ j) (abs_nonneg _)
          _ ≤ C * (1 + ∑ j, |S j k|) := by
              rw [← Finset.sum_mul]
              nlinarith)
  have hint : ∀ k, Integrable (fun ξ : Fin n → ℝ => ξ k * Φ (L ξ)) (stdPi n) := fun k =>
    integrable_stdPi_of_growth (((measurable_pi_apply k).mul (hΦm.comp L.continuous.measurable)).aestronglyMeasurable)
      (C := C) (r := 1) (fun ξ => by
        rw [abs_mul, pow_one]
        calc |ξ k| * |Φ (L ξ)| ≤ (1 + ‖ξ‖) * C :=
              mul_le_mul (by linarith [norm_le_pi_norm ξ k, Real.norm_eq_abs (ξ k)]) (hb _) (abs_nonneg _)
                (by positivity)
          _ = C * (1 + ‖ξ‖) := by ring)
  calc ∫ ξ, (L ξ) i * Φ (L ξ) ∂stdPi n
      = ∑ k, S i k * ∫ ξ, ξ k * Φ (L ξ) ∂stdPi n := by
        simp_rw [← integral_const_mul, ← integral_finsetSum _ fun k _ => (hint k).const_mul _]
        congr 1
        ext ξ
        rw [hL]
        simp [mulVec, dotProduct, Finset.sum_mul, mul_assoc]
    _ = ∑ k, S i k * ∑ j, S j k * ∫ ξ, Φ' (L ξ) (EuclideanSpace.single j 1) ∂stdPi n := by
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [hstein, hLe]
        simp_rw [map_sum, map_smul, smul_eq_mul]
        rw [integral_finsetSum _ fun j _ => (hD j).const_mul _]
        simp_rw [integral_const_mul]
    _ = ∑ j, R i j * ∫ ξ, Φ' (L ξ) (EuclideanSpace.single j 1) ∂stdPi n := by
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [← hSS, mul_apply, Finset.sum_mul]
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [show S k j = S j k by rw [← transpose_apply S j k, hS]]
        ring

end TensorEngine.Programs.Measurable
