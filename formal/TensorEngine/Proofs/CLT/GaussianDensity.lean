/- A nondegenerate multivariate Gaussian has the Lebesgue density exp(−½ yᵀS⁻¹y), normalised by its mass. -/
import Mathlib.Probability.Distributions.Gaussian.Multivariate

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal MatrixOrder Matrix.Norms.L2Operator

noncomputable section

namespace TensorEngine.CLT

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- exp(−½ yᵀ S⁻¹ y): the N(0, S) density up to its normalising constant. -/
def gaussExp (S : Matrix ι ι ℝ) (y : EuclideanSpace ℝ ι) : ℝ :=
  Real.exp (-(y.ofLp ⬝ᵥ (S⁻¹ *ᵥ y.ofLp)) / 2)

/-- The Lebesgue mass of `gaussExp S`. -/
def gaussNorm (S : Matrix ι ι ℝ) : ℝ := ∫ y, gaussExp S y

/-- Pushing a density measure through a measurable equivalence composes the density with its inverse. -/
private lemma map_withDensity_equiv {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    (e : α ≃ᵐ β) {μ : Measure α} {ν : Measure β} (hν : μ.map e = ν) {f : α → ℝ≥0∞}
    (hf : Measurable f) :
    (μ.withDensity f).map e = ν.withDensity (f ∘ e.symm) := by
  ext s hs
  rw [Measure.map_apply e.measurable hs, withDensity_apply _ (e.measurable hs),
    withDensity_apply _ hs, ← hν, setLIntegral_map hs (hf.comp e.symm.measurable) e.measurable]
  simp

omit [DecidableEq ι] in
/-- A product of one-variable densities is a lintegral of the product. -/
private lemma lintegral_pi_prod_ofReal (h : ι → ℝ → ℝ) (hi : ∀ i, Integrable (h i))
    (h0 : ∀ i x, 0 ≤ h i x) :
    ∫⁻ x : ι → ℝ, ENNReal.ofReal (∏ i, h i (x i)) = ∏ i, ∫⁻ t, ENNReal.ofReal (h i t) := by
  rw [volume_pi, ← ofReal_integral_eq_lintegral_ofReal (Integrable.fintype_prod hi)
    (ae_of_all _ fun x => Finset.prod_nonneg fun i _ => h0 i _)]
  rw [integral_fintype_prod_eq_prod, ENNReal.ofReal_prod_of_nonneg
    fun i _ => integral_nonneg (h0 i)]
  exact Finset.prod_congr rfl fun i _ =>
    ofReal_integral_eq_lintegral_ofReal (hi i) (ae_of_all _ (h0 i))

private lemma pi_gaussianReal_eq :
    Measure.pi (fun _ : ι => gaussianReal 0 1) = (volume : Measure (ι → ℝ)).withDensity
      (fun x => ENNReal.ofReal (∏ i, gaussianPDFReal 0 1 (x i))) := by
  refine Measure.pi_eq fun s hs => ?_
  rw [withDensity_apply _ (MeasurableSet.univ_pi hs), ← lintegral_indicator (MeasurableSet.univ_pi hs)]
  have hind : (Set.univ.pi s).indicator (fun x : ι → ℝ => ENNReal.ofReal (∏ i, gaussianPDFReal 0 1 (x i)))
      = fun x => ENNReal.ofReal (∏ i, (s i).indicator (gaussianPDFReal 0 1) (x i)) := by
    ext x
    simp only [Set.indicator, Set.mem_univ_pi, Finset.prod_ite_zero]
    split_ifs <;> simp_all
  rw [hind, lintegral_pi_prod_ofReal _ (fun i => (integrable_gaussianPDFReal 0 1).indicator (hs i))
    (fun i x => Set.indicator_nonneg (fun t _ => gaussianPDFReal_nonneg 0 1 t) x)]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [gaussianReal_of_var_ne_zero _ one_ne_zero, withDensity_apply _ (hs i),
    ← lintegral_indicator (hs i)]
  simp only [Set.indicator, gaussianPDF]
  congr 1
  ext t
  split_ifs <;> simp



omit [DecidableEq ι] in
private lemma prod_gaussianPDFReal (x : ι → ℝ) :
    ∏ i, gaussianPDFReal 0 1 (x i) =
      (√(2 * Real.pi))⁻¹ ^ Fintype.card ι * Real.exp (-(x ⬝ᵥ x) / 2) := by
  simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
  rw [Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ, ← Real.exp_sum]
  congr 2
  simp [dotProduct, Finset.sum_div, neg_div, sq]

private lemma stdGaussian_eq_withDensity :
    stdGaussian (EuclideanSpace ℝ ι) = volume.withDensity
      (fun z : EuclideanSpace ℝ ι => ENNReal.ofReal (∏ i, gaussianPDFReal 0 1 (z.ofLp i))) := by
  rw [← map_pi_eq_stdGaussian, pi_gaussianReal_eq]
  exact map_withDensity_equiv (MeasurableEquiv.toLp 2 (ι → ℝ))
    (PiLp.volume_preserving_toLp ι).map_eq
    (ENNReal.measurable_ofReal.comp (Finset.measurable_prod _ fun i _ =>
      (measurable_gaussianPDFReal 0 1).comp (measurable_pi_apply i)))


private lemma exists_density {S : Matrix ι ι ℝ} (hS : S.PosDef) :
    ∃ K : ℝ, 0 < K ∧ multivariateGaussian 0 S =
      volume.withDensity (fun y => ENNReal.ofReal (K * gaussExp S y)) := by
  set A := CFC.sqrt S with hA
  have hAA : A * A = S := CFC.sqrt_mul_sqrt_self S hS.posSemidef.nonneg
  have hAt : Aᵀ = A := by
    have h := (CFC.sqrt_nonneg S).posSemidef.isHermitian
    exact h
  have hdet : IsUnit A.det := by
    rw [isUnit_iff_ne_zero]
    intro h
    have := hS.det_pos
    rw [← hAA, det_mul, h, zero_mul] at this
    exact lt_irrefl _ this
  have h1 : A⁻¹ * A = 1 := nonsing_inv_mul A hdet
  have h2 : A * A⁻¹ = 1 := mul_nonsing_inv A hdet
  have hL1 : toEuclideanCLM (𝕜 := ℝ) A⁻¹ * toEuclideanCLM (𝕜 := ℝ) A = 1 := by
    rw [← map_mul, h1, map_one]
  have hL2 : toEuclideanCLM (𝕜 := ℝ) A * toEuclideanCLM (𝕜 := ℝ) A⁻¹ = 1 := by
    rw [← map_mul, h2, map_one]
  let e : EuclideanSpace ℝ ι ≃L[ℝ] EuclideanSpace ℝ ι :=
    ContinuousLinearEquiv.equivOfInverse (toEuclideanCLM (𝕜 := ℝ) A)
      (toEuclideanCLM (𝕜 := ℝ) A⁻¹)
      (fun x => congrArg (fun f => f x) hL1) (fun x => congrArg (fun f => f x) hL2)
  set d := LinearMap.det (toEuclideanCLM (𝕜 := ℝ) A : EuclideanSpace ℝ ι →ₗ[ℝ] _) with hd
  have hdetL : d ≠ 0 := (LinearEquiv.isUnit_det' e.toLinearEquiv).ne_zero
  have hmap : (volume : Measure (EuclideanSpace ℝ ι)).map e =
      ENNReal.ofReal |d⁻¹| • volume :=
    Measure.map_linearMap_addHaar_eq_smul_addHaar volume hdetL
  have hf : Measurable (fun z : EuclideanSpace ℝ ι =>
      ENNReal.ofReal (∏ i, gaussianPDFReal 0 1 (z.ofLp i))) :=
    ENNReal.measurable_ofReal.comp (Finset.measurable_prod _ fun i _ =>
      (measurable_gaussianPDFReal 0 1).comp ((measurable_pi_apply i).comp
        (PiLp.continuous_ofLp 2 _).measurable))
  have key := map_withDensity_equiv e.toHomeomorph.toMeasurableEquiv hmap hf
  have hstd : multivariateGaussian 0 S = (volume.withDensity (fun z : EuclideanSpace ℝ ι =>
      ENNReal.ofReal (∏ i, gaussianPDFReal 0 1 (z.ofLp i)))).map e := by
    rw [multivariateGaussian, stdGaussian_eq_withDensity]
    simp
    rfl
  refine ⟨|d⁻¹| * (√(2 * Real.pi))⁻¹ ^ Fintype.card ι, by positivity, ?_⟩
  have hz : ∀ y : EuclideanSpace ℝ ι,
      (A⁻¹ *ᵥ y.ofLp) ⬝ᵥ (A⁻¹ *ᵥ y.ofLp) = y.ofLp ⬝ᵥ (S⁻¹ *ᵥ y.ofLp) := by
    intro y
    rw [dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, transpose_nonsing_inv, hAt,
      ← Matrix.mul_inv_rev, hAA, dotProduct_comm]
  rw [hstd]
  refine Eq.trans key ?_
  rw [withDensity_smul_measure, ← withDensity_smul _ (hf.comp e.toHomeomorph.toMeasurableEquiv.symm.measurable)]
  congr 1
  ext y
  simp only [Pi.smul_apply, Function.comp_apply, smul_eq_mul, gaussExp]
  rw [← ENNReal.ofReal_mul (abs_nonneg _), mul_assoc]
  congr 1
  rw [prod_gaussianPDFReal, ← hz y]
  rfl



private lemma continuous_gaussExp (S : Matrix ι ι ℝ) : Continuous (gaussExp S) := by
  unfold gaussExp
  refine Real.continuous_exp.comp (Continuous.div_const (Continuous.neg ?_) _)
  simp only [dotProduct, mulVec]
  fun_prop

private lemma gaussExp_pos (S : Matrix ι ι ℝ) (y : EuclideanSpace ℝ ι) : 0 < gaussExp S y :=
  Real.exp_pos _

private lemma mul_gaussNorm_eq_one {S : Matrix ι ι ℝ} {K : ℝ} (hK : 0 < K)
    (h : multivariateGaussian 0 S =
      volume.withDensity (fun y => ENNReal.ofReal (K * gaussExp S y))) :
    K * gaussNorm S = 1 := by
  have hnn : ∀ y, 0 ≤ K * gaussExp S y := fun y => (mul_pos hK (gaussExp_pos S y)).le
  have hprob : ∫⁻ y, ENNReal.ofReal (K * gaussExp S y) = 1 := by
    have := measure_univ (μ := multivariateGaussian 0 S)
    rwa [h, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ] at this
  have hint : Integrable (fun y => K * gaussExp S y) :=
    ⟨(continuous_const.mul (continuous_gaussExp S)).aestronglyMeasurable,
      (hasFiniteIntegral_iff_ofReal (ae_of_all _ hnn)).2 (hprob ▸ ENNReal.one_lt_top)⟩
  have := ofReal_integral_eq_lintegral_ofReal hint (ae_of_all _ hnn)
  rw [hprob, integral_const_mul] at this
  exact ENNReal.ofReal_eq_one.1 this

theorem gaussNorm_pos {S : Matrix ι ι ℝ} (hS : S.PosDef) : 0 < gaussNorm S := by
  obtain ⟨K, hK, h⟩ := exists_density hS
  have h1 := mul_gaussNorm_eq_one hK h
  by_contra hneg
  have := mul_nonpos_of_nonneg_of_nonpos hK.le (not_lt.1 hneg)
  linarith

theorem multivariateGaussian_eq_withDensity {S : Matrix ι ι ℝ} (hS : S.PosDef) :
    multivariateGaussian 0 S =
      volume.withDensity (fun y => ENNReal.ofReal (gaussExp S y / gaussNorm S)) := by
  obtain ⟨K, hK, h⟩ := exists_density hS
  have hKN : K = (gaussNorm S)⁻¹ := eq_inv_of_mul_eq_one_left (mul_gaussNorm_eq_one hK h)
  rw [h]
  congr 1
  ext y
  rw [hKN, div_eq_inv_mul]

theorem integral_multivariateGaussian_eq {S : Matrix ι ι ℝ} (hS : S.PosDef)
    (g : EuclideanSpace ℝ ι → ℝ) :
    ∫ y, g y ∂multivariateGaussian 0 S = (∫ y, g y * gaussExp S y) / gaussNorm S := by
  have hm : Measurable (fun y => ENNReal.ofReal (gaussExp S y / gaussNorm S)) :=
    ENNReal.measurable_ofReal.comp ((continuous_gaussExp S).div_const _).measurable
  rw [multivariateGaussian_eq_withDensity hS, integral_withDensity_eq_integral_toReal_smul hm
    (ae_of_all _ fun _ => ENNReal.ofReal_lt_top), ← integral_div]
  refine integral_congr_ae (ae_of_all _ fun y => ?_)
  beta_reduce
  rw [ENNReal.toReal_ofReal (div_nonneg (gaussExp_pos S y).le (gaussNorm_pos hS).le), smul_eq_mul]
  ring

/-- A nondegenerate Gaussian charges every open set: a continuous nonnegative function that is
    positive somewhere has positive mean. -/
theorem integral_multivariateGaussian_pos {S : Matrix ι ι ℝ} (hS : S.PosDef)
    {g : EuclideanSpace ℝ ι → ℝ} (hg : Continuous g) (h0 : ∀ y, 0 ≤ g y) (hpos : ∃ y, 0 < g y)
    (hint : Integrable g (multivariateGaussian 0 S)) :
    0 < ∫ y, g y ∂multivariateGaussian 0 S := by
  rw [integral_pos_iff_support_of_nonneg h0 hint]
  obtain ⟨y, hy⟩ := hpos
  have hopen : IsOpen (Function.support g) := isOpen_ne_fun hg continuous_const
  have hvol : 0 < (volume : Measure (EuclideanSpace ℝ ι)) (Function.support g) :=
    hopen.measure_pos _ ⟨y, hy.ne'⟩
  obtain ⟨K, hK, h⟩ := exists_density hS
  have hac : (volume : Measure (EuclideanSpace ℝ ι)) ≪ multivariateGaussian 0 S := by
    rw [h]
    refine withDensity_absolutelyContinuous' (ENNReal.measurable_ofReal.comp
      ((continuous_gaussExp S).const_mul K).measurable).aemeasurable (ae_of_all _ fun y => ?_)
    exact (ENNReal.ofReal_pos.2 (mul_pos hK (gaussExp_pos S y))).ne'
  exact pos_iff_ne_zero.2 fun h0 => hvol.ne' (hac h0)

#print axioms gaussNorm_pos
#print axioms multivariateGaussian_eq_withDensity
#print axioms integral_multivariateGaussian_eq
#print axioms integral_multivariateGaussian_pos

end TensorEngine.CLT
