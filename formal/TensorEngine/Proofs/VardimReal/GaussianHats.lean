/- Generic Gaussian facts behind the hats of the real-ratio recursion: hats padded by zero, a Gaussian truncated to
   its first coordinates, a centred Gaussian vector identified by its second moments, and Gram-type matrices being
   positive semidefinite. -/
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Basic

open MeasureTheory ProbabilityTheory
open scoped MatrixOrder RealInnerProductSpace Matrix

noncomputable section

namespace TensorEngine.VardimReal

/-- A hat vector on the first k instructions, padded by zero. -/
def padHats {k : ℕ} (h : EuclideanSpace ℝ (Fin k)) (i : ℕ) : ℝ := if hi : i < k then h ⟨i, hi⟩ else 0

/-- The first k coordinates of a vector of k' ≥ k coordinates. -/
def trunc {k k' : ℕ} (hk : k ≤ k') : EuclideanSpace ℝ (Fin k') →L[ℝ] EuclideanSpace ℝ (Fin k) :=
  LinearMap.toContinuousLinearMap
    { toFun := fun x => WithLp.toLp 2 fun i => x (Fin.castLE hk i)
      map_add' := fun x y => by
        ext
        simp
      map_smul' := fun c x => by
        ext
        simp }

lemma trunc_apply {k k' : ℕ} (hk : k ≤ k') (x : EuclideanSpace ℝ (Fin k')) (i : Fin k) :
    trunc hk x i = x (Fin.castLE hk i) := rfl

/-- Truncating a centred Gaussian with covariance A to the first k coordinates gives covariance B. -/
lemma map_trunc {k k' : ℕ} (hk : k ≤ k') {A : Matrix (Fin k') (Fin k') ℝ}
    {B : Matrix (Fin k) (Fin k) ℝ} (hA : A.PosSemidef) (hB : B.PosSemidef)
    (hAB : ∀ i j : Fin k, A (Fin.castLE hk i) (Fin.castLE hk j) = B i j) :
    (multivariateGaussian 0 A).map (trunc hk) = multivariateGaussian 0 B := by
  apply IsGaussian.ext
  · simp only [id_eq, integral_id_multivariateGaussian]
    rw [ContinuousLinearMap.integral_id_map, integral_id_multivariateGaussian, map_zero]
    exact IsGaussian.integrable_id
  · rw [← ContinuousLinearMap.toBilinForm_inj]
    refine LinearMap.BilinForm.ext_basis (EuclideanSpace.basisFun (Fin k) ℝ).toBasis fun i j ↦ ?_
    rw [ContinuousLinearMap.toBilinForm_apply, ContinuousLinearMap.toBilinForm_apply,
      covarianceBilin_apply_eq_cov, covariance_map]
    · have (i : Fin k) : (fun u ↦ ⟪(EuclideanSpace.basisFun (Fin k) ℝ).toBasis i, u⟫) ∘ trunc hk =
          fun u ↦ u (Fin.castLE hk i) := by
        ext
        simp [PiLp.inner_apply, trunc_apply]
      simp_rw [this, covariance_eval_multivariateGaussian hA, hAB,
        covarianceBilin_multivariateGaussian hB]
      simp
    any_goals exact Measurable.aestronglyMeasurable (by fun_prop)
    · fun_prop
    · exact IsGaussian.memLp_two_id

/-- A function of the first k hats has the same mean under a Gaussian on more coordinates with matching marginal. -/
lemma integral_trunc {k k' : ℕ} (hk : k ≤ k') {A : Matrix (Fin k') (Fin k') ℝ}
    {B : Matrix (Fin k) (Fin k) ℝ} (hA : A.PosSemidef) (hB : B.PosSemidef)
    (hAB : ∀ i j : Fin k, A (Fin.castLE hk i) (Fin.castLE hk j) = B i j) (f : (ℕ → ℝ) → ℝ)
    (hf : ∀ h h', (∀ i < k, h i = h' i) → f h = f h')
    (hm : AEStronglyMeasurable (fun h : EuclideanSpace ℝ (Fin k) => f (padHats h))
      (multivariateGaussian 0 B)) :
    ∫ h, f (padHats h) ∂multivariateGaussian 0 A = ∫ h, f (padHats h) ∂multivariateGaussian 0 B := by
  have hpad : ∀ h : EuclideanSpace ℝ (Fin k'), f (padHats h) = f (padHats (trunc hk h)) := fun h =>
    hf _ _ fun i hi => by simp [padHats, hi, hi.trans_le hk, trunc_apply]
  have hmap := map_trunc hk hA hB hAB
  calc ∫ h, f (padHats h) ∂multivariateGaussian 0 A
      = ∫ h, f (padHats (trunc hk h)) ∂multivariateGaussian 0 A := integral_congr_ae (.of_forall hpad)
    _ = ∫ h, f (padHats h) ∂(multivariateGaussian 0 A).map (trunc hk) :=
      (integral_map (trunc hk).continuous.aemeasurable (hmap ▸ hm)).symm
    _ = _ := by rw [hmap]

/-- A Gram-type matrix, constant weights on blocks of equal key, is positive semidefinite. -/
lemma posSemidef_gram {n : ℕ} {Ω κ : Type} [MeasurableSpace Ω] {μ : Measure Ω} [DecidableEq κ] [Fintype κ]
    (key : Fin n → κ) (w : κ → ℝ) (hw : ∀ q, 0 ≤ w q) (Y : Fin n → Ω → ℝ)
    (hY : ∀ i j, Integrable (fun ω => Y i ω * Y j ω) μ) :
    (Matrix.of fun i j => if key i = key j then w (key i) * ∫ ω, Y i ω * Y j ω ∂μ else 0).PosSemidef := by
  refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
  · ext i j
    simp only [Matrix.conjTranspose_apply, Matrix.of_apply, star_trivial]
    by_cases h : key i = key j
    · simp [h, mul_comm]
    · simp [h, Ne.symm h]
  · set g : Fin n → Fin n → Ω → ℝ := fun i j ω =>
      if key i = key j then w (key i) * (x i * x j * (Y i ω * Y j ω)) else 0 with hg
    have hint : ∀ i j, Integrable (g i j) μ := fun i j => by
      by_cases h : key i = key j
      · simp only [hg, h, ↓reduceIte]
        exact ((hY i j).const_mul _).const_mul _
      · simp [hg, h]
    have hpt : ∀ ω, ∑ q, w q * (∑ i, if key i = q then x i * Y i ω else 0) ^ 2 = ∑ i, ∑ j, g i j ω := by
      intro ω
      simp_rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.sum_eq_single (key i)]
      · by_cases h : key i = key j
        · simp only [hg, h, ↓reduceIte]
          ring
        · simp [hg, h, Ne.symm h]
      · intro q _ hq
        simp [Ne.symm hq]
      · simp
    have hq : star x ⬝ᵥ (Matrix.of fun i j => if key i = key j then w (key i) * ∫ ω, Y i ω * Y j ω ∂μ
        else 0) *ᵥ x = ∫ ω, ∑ q, w q * (∑ i, if key i = q then x i * Y i ω else 0) ^ 2 ∂μ := by
      simp_rw [hpt]
      rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j]
      simp only [dotProduct, Matrix.mulVec, star_trivial, Matrix.of_apply]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [integral_finsetSum _ fun j _ => hint i j, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      by_cases h : key i = key j
      · simp only [hg, h, ↓reduceIte]
        rw [integral_const_mul, integral_const_mul]
        ring
      · simp [hg, h]
    rw [hq]
    exact integral_nonneg fun ω => Finset.sum_nonneg fun q _ => mul_nonneg (hw q) (sq_nonneg _)

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] {m : ℕ} (X : ℕ → Ω → ℝ)

/-- A centered Gaussian vector with second moments Q has law N(0, Q). -/
theorem map_toLp_eq_multivariateGaussian
    (hX : HasGaussianLaw (fun ξ => WithLp.toLp 2 fun t : Fin m => X t ξ) μ)
    (hmean : ∀ t : Fin m, ∫ ξ, X t ξ ∂μ = 0) {Q : Matrix (Fin m) (Fin m) ℝ} (hQ : Q.PosSemidef)
    (hcov : ∀ t l : Fin m, ∫ ξ, X t ξ * X l ξ ∂μ = Q t l) :
    μ.map (fun ξ => WithLp.toLp 2 fun t : Fin m => X t ξ) = multivariateGaussian 0 Q := by
  have := hX.isGaussian_map
  have hL2 : ∀ t : Fin m, MemLp (X t) 2 μ := fun t => by
    simpa using (hX.map_fun (EuclideanSpace.proj t)).memLp_two
  refine IsGaussian.ext ?_ ?_
  · rw [integral_id_multivariateGaussian', integral_map hX.aemeasurable aestronglyMeasurable_id]
    ext t
    have h := ContinuousLinearMap.integral_comp_comm (EuclideanSpace.proj (𝕜 := ℝ) t) hX.integrable
    simp only [EuclideanSpace.coe_proj] at h
    simp only [id, ← h, hmean t]
    rfl
  · ext x y
    rw [covarianceBilin_apply_pi hL2, covarianceBilin_multivariateGaussian hQ]
    have hc : ∀ t l : Fin m, cov[X t, X l; μ] = Q t l := fun t l => by
      rw [covariance_eq_sub (hL2 t) (hL2 l), hmean, hmean, mul_zero, sub_zero]
      exact hcov t l
    simp only [hc, dotProduct, Matrix.mulVec, Finset.mul_sum]
    refine Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun l _ => ?_
    ring

end TensorEngine.VardimReal
