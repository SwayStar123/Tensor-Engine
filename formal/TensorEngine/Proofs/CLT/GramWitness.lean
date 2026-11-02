/- A nondegeneracy witness for the multi-input Gram CLT: two orthonormal inputs through a linear
   Gaussian MLP, where the propagated term J V Jᵀ of the covariance recursion is nonzero; and the same MLP
   on two duplicated inputs, where the kernel is singular and the Hessian-slope theorems apply. -/
import TensorEngine.Proofs.CLT.LayeredGram

open MeasureTheory ProbabilityTheory Matrix Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

/-- The standard Gaussian on the plane. -/
private abbrev std : Measure (EuclideanSpace ℝ (Fin 2)) := stdGaussian (EuclideanSpace ℝ (Fin 2))

private lemma gaussian_unit_cov :
    multivariateGaussian (0 : EuclideanSpace ℝ (Fin 2)) ((1 : ℝ) ^ 2 • (1 : Matrix (Fin 2) (Fin 2) ℝ)) =
      std := by
  simp

/-- A function of one coordinate of the standard Gaussian averages under the standard normal. -/
private lemma integral_coord {f : ℝ → ℝ} (hf : Continuous f) (i : Fin 2) :
    ∫ y, f (y i) ∂std = ∫ z, f z ∂gaussianReal 0 1 := by
  have hp := measurePreserving_eval_multivariateGaussian (μ := 0)
    (S := (1 : Matrix (Fin 2) (Fin 2) ℝ)) (i := i) Matrix.PosSemidef.one
  simp only [multivariateGaussian_zero_one, PiLp.zero_apply, Matrix.one_apply_eq,
    Real.toNNReal_one] at hp
  rw [← hp.map_eq, integral_map hp.measurable.aemeasurable hf.aestronglyMeasurable]

/-- Functions of the two coordinates of the standard Gaussian on the plane are independent. -/
private lemma integral_two_coords {f g : ℝ → ℝ} (hf : Continuous f) (hg : Continuous g) :
    ∫ y, f (y 0) * g (y 1) ∂std =
      (∫ z, f z ∂gaussianReal 0 1) * ∫ z, g z ∂gaussianReal 0 1 := by
  rw [std, ← map_pi_eq_stdGaussian, integral_map (by fun_prop) (by fun_prop)]
  have h := integral_fintype_prod_eq_prod (μ := fun _ : Fin 2 => gaussianReal 0 1)
    (fun i => ![f, g] i)
  simpa [Fin.prod_univ_two] using h

private lemma gaussian_mean : ∫ z, z ∂gaussianReal 0 1 = 0 :=
  integral_id_gaussianReal

private lemma gaussian_second_moment : ∫ z, z ^ 2 ∂gaussianReal 0 1 = 1 := by
  have h := variance_of_integral_eq_zero (μ := gaussianReal 0 1) (X := id) aemeasurable_id
    gaussian_mean
  rw [variance_id_gaussianReal] at h
  simpa [eq_comm] using h

/-- The standard orthonormal-in-expectation pair of inputs: √2 times the basis vectors. -/
def witnessInputs : Fin 2 → Fin 2 → ℝ := fun a j => if a = j then Real.sqrt 2 else 0

lemma gram_witnessInputs : gram 2 witnessInputs = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [gram, witnessInputs]

/-- Monomials in the two coordinates of the standard Gaussian factor into normal moments. -/
private lemma integral_pow_pow (m n : ℕ) :
    ∫ y, y 0 ^ m * y 1 ^ n ∂std =
      (∫ z, z ^ m ∂gaussianReal 0 1) * ∫ z, z ^ n ∂gaussianReal 0 1 :=
  integral_two_coords (f := fun z => z ^ m) (g := fun z => z ^ n) (by fun_prop) (by fun_prop)

private lemma gaussian_pow_one : ∫ z, z ^ 1 ∂gaussianReal 0 1 = 0 := by
  simp

/-- Under the standard Gaussian, E[y₀y₁ · y_c y_d] is 1 off the diagonal and 0 on it. -/
private lemma integral_cross_pair (c d : Fin 2) :
    ∫ y, y 0 * y 1 * (y c * y d) ∂std = if c = d then 0 else 1 := by
  fin_cases c <;> fin_cases d
  · have h := integral_pow_pow 3 1
    simp only [gaussian_pow_one, mul_zero] at h
    refine (integral_congr_ae (Eventually.of_forall fun y => ?_)).trans h
    simp only [Fin.zero_eta]
    ring
  · have h := integral_pow_pow 2 2
    simp only [gaussian_second_moment, mul_one] at h
    refine (integral_congr_ae (Eventually.of_forall fun y => ?_)).trans h
    simp
    ring
  · have h := integral_pow_pow 2 2
    simp only [gaussian_second_moment, mul_one] at h
    refine (integral_congr_ae (Eventually.of_forall fun y => ?_)).trans h
    simp
    ring
  · have h := integral_pow_pow 1 3
    simp only [gaussian_pow_one, zero_mul] at h
    refine (integral_congr_ae (Eventually.of_forall fun y => ?_)).trans h
    simp
    ring

private lemma integral_cross : ∫ y, y 0 * y 1 ∂std = 0 := by
  simpa using integral_pow_pow 1 1

private lemma integral_coord_sq (i : Fin 2) : ∫ y, y i * y i ∂std = 1 := by
  simpa [sq] using (integral_coord (f := fun z => z ^ 2) (by fun_prop) i).trans
    gaussian_second_moment

private lemma mlpLayers_id_measurable (l : ℕ) (a : Fin 2) :
    Measurable (mlpLayers (id : ℝ → ℝ) l a) :=
  measurable_pi_apply a

/-- With K = 1 and σ = 1 the kernel recursion is stationary: E[U_a U_b] = δ_ab. -/
lemma gramKernel_witness (l : ℕ) :
    gramKernel 1 (mlpLayers (id : ℝ → ℝ)) (1 : Matrix (Fin 2) (Fin 2) ℝ) l = 1 := by
  induction l with
  | zero => rfl
  | succ l ih =>
      ext a b
      simp only [gramKernel, ih, Matrix.of_apply, gaussMean, gaussian_unit_cov]
      fin_cases a <;> fin_cases b
      · simpa [productTests, mlpLayers] using integral_coord_sq 0
      · simpa [productTests, mlpLayers] using integral_cross
      · simpa [productTests, mlpLayers, mul_comm] using integral_cross
      · simpa [productTests, mlpLayers] using integral_coord_sq 1

/-- The fresh covariance of the products U₀U₁ and U₁U₀ is 1 at the unit kernel. -/
lemma testCov_witness (l : ℕ) {p q : Fin 2 × Fin 2} (hp : p = (0, 1) ∨ p = (1, 0))
    (hq : q = (0, 1) ∨ q = (1, 0)) :
    gramTestCov 1 (productTests (mlpLayers (id : ℝ → ℝ) l)) (1 : Matrix (Fin 2) (Fin 2) ℝ) p q = 1 := by
  have hψ (p : Fin 2 × Fin 2) (hp : p = (0, 1) ∨ p = (1, 0)) :
      (fun y : EuclideanSpace ℝ (Fin 2) => productTests (mlpLayers (id : ℝ → ℝ) l) p y.ofLp) =
        fun y => y 0 * y 1 := by
    funext y
    rcases hp with rfl | rfl <;> simp [productTests, mlpLayers, mul_comm]
  have hm (p : Fin 2 × Fin 2) : MemLp
      (fun y : EuclideanSpace ℝ (Fin 2) => productTests (mlpLayers (id : ℝ → ℝ) l) p y.ofLp) 2 std := by
    rw [← gaussian_unit_cov]
    exact memLp_productTests (mlpLayers_id_measurable l)
      (mlpLayers_growth (φ := id) (Cφ := 1) (pφ := 1) (fun z => by simp) l) 1 p
  simp only [gramTestCov, testCov, gaussian_unit_cov]
  rw [covariance_eq_sub (hm p) (hm q), hψ p hp, hψ q hq]
  simp only [Pi.mul_apply]
  rw [integral_cross_pair 0 1, integral_cross]
  norm_num

/-- The covariance gradient of U₀U₁ at the unit kernel is ½ on the off-diagonal entries. -/
lemma gramSlope_witness (l : ℕ) (c d : Fin 2) :
    gramSlope 1 (productTests (mlpLayers (id : ℝ → ℝ) l)) (1 : Matrix (Fin 2) (Fin 2) ℝ) (0, 1) (c, d) =
      if c = d then 0 else 1 / 2 := by
  simp only [gramSlope, Matrix.of_apply, gaussCovGrad, gaussMean, one_pow, one_mul,
    PiLp.toLp_apply]
  simp [productTests, mlpLayers, integral_cross, integral_cross_pair]
  split_ifs <;> simp

private lemma gramVariance_witness_one :
    gramVariance 1 (mlpLayers (id : ℝ → ℝ)) (1 : Matrix (Fin 2) (Fin 2) ℝ) 1 =
      gramTestCov 1 (productTests (mlpLayers (id : ℝ → ℝ) 0)) (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
  rw [gramVariance_succ, gramVariance_zero, gramKernel_witness]
  simp

/-- At depth 1 the Gram variance of the pair is the fresh test covariance alone: Var(U₀U₁) = 1. -/
lemma gramVariance_witness_depth_one :
    gramVariance 1 (mlpLayers (id : ℝ → ℝ)) (1 : Matrix (Fin 2) (Fin 2) ℝ) 1 (0, 1) (0, 1) = 1 := by
  rw [gramVariance_witness_one]
  exact testCov_witness 0 (Or.inl rfl) (Or.inl rfl)

/-- At depth 2 the propagated term J V Jᵀ adds 1 to the fresh variance 1. -/
lemma gramVariance_witness_depth_two :
    gramVariance 1 (mlpLayers (id : ℝ → ℝ)) (1 : Matrix (Fin 2) (Fin 2) ℝ) 2 (0, 1) (0, 1) = 2 := by
  have h : gramVariance 1 (mlpLayers (id : ℝ → ℝ)) (1 : Matrix (Fin 2) (Fin 2) ℝ) 2 =
      gramTestCov 1 (productTests (mlpLayers (id : ℝ → ℝ) 1)) 1 +
        gramSlope 1 (productTests (mlpLayers (id : ℝ → ℝ) 1)) 1 *
          gramTestCov 1 (productTests (mlpLayers (id : ℝ → ℝ) 0)) 1 *
            (gramSlope 1 (productTests (mlpLayers (id : ℝ → ℝ) 1)) 1)ᵀ := by
    rw [gramVariance_succ, gramKernel_witness, gramVariance_witness_one]
  rw [h]
  simp only [Matrix.add_apply, Matrix.mul_apply, Fintype.sum_prod_type, Fin.sum_univ_two,
    Matrix.transpose_apply, gramSlope_witness]
  simp [testCov_witness 1 (Or.inl rfl) (Or.inl rfl), testCov_witness 0 (Or.inl rfl) (Or.inl rfl),
    testCov_witness 0 (Or.inl rfl) (Or.inr rfl), testCov_witness 0 (Or.inr rfl) (Or.inl rfl),
    testCov_witness 0 (Or.inr rfl) (Or.inr rfl)]
  norm_num

/-- **The multi-input Gram CLT is nondegenerate.** For the linear MLP on two orthonormal inputs the
    propagated term is nonzero (fresh variance 1 < total 2 at depth 2), and the CLT holds with that limit. -/
theorem linear_mlp_gram_clt_witness :
    (gramVariance 1 (mlpLayers (id : ℝ → ℝ)) (1 : Matrix (Fin 2) (Fin 2) ℝ) 1 (0, 1) (0, 1) = 1 ∧
      gramVariance 1 (mlpLayers (id : ℝ → ℝ)) (1 : Matrix (Fin 2) (Fin 2) ℝ) 2 (0, 1) (0, 1) = 2) ∧
    TendstoInDistribution
      (fun n (ω : Space 2 n 2) => (WithLp.toLp 2 fun ab => Real.sqrt n *
        (gram (fanIn 2 n 2) (fun a => post 2 n 1 id (witnessInputs a) 2 ω) ab.1 ab.2 -
          (1 : Matrix (Fin 2) (Fin 2) ℝ) ab.1 ab.2) : EuclideanSpace ℝ (Fin 2 × Fin 2)))
      atTop id (fun n => law 2 n 2)
      (multivariateGaussian 0 (gramVariance 1 (mlpLayers (id : ℝ → ℝ)) (1 : Matrix (Fin 2) (Fin 2) ℝ) 2)) := by
  refine ⟨⟨gramVariance_witness_depth_one, gramVariance_witness_depth_two⟩, ?_⟩
  have h := mlp_gram_clt (σ := 1) one_ne_zero continuous_id (Cφ := 1) (pφ := 1)
    (fun z => by simp) ⟨0, 1, by norm_num⟩ 2 witnessInputs
    (by rw [gram_witnessInputs]; exact Matrix.PosDef.one) 2
  rw [gram_witnessInputs, gramKernel_witness] at h
  exact h

/-! ### Duplicated inputs: a singular kernel -/

/-- The all-ones kernel, the Gram matrix of two identical inputs of dimension 1. -/
def onesKernel : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of fun _ _ => 1

/-- Two identical scalar inputs equal to 1. -/
def duplicatedInputs : Fin 2 → Fin 1 → ℝ := fun _ _ => 1

lemma gram_duplicatedInputs : gram 1 duplicatedInputs = onesKernel := by
  ext i j
  simp [gram, duplicatedInputs, onesKernel]

/-- Under N(0, 1 1ᵀ) both coordinates are one standard normal. -/
private lemma gaussMean_onesKernel {f : (Fin 2 → ℝ) → ℝ} (hf : Measurable f) :
    gaussMean f onesKernel = ∫ z, f (fun _ => z) ∂gaussianReal 0 1 := by
  have hA : (Matrix.of fun (_ : Fin 2) (_ : Fin 1) => (1 : ℝ)) *
      (Matrix.of fun (_ : Fin 2) (_ : Fin 1) => (1 : ℝ)).transpose = onesKernel := by
    ext i j
    simp [Matrix.mul_apply, onesKernel]
  rw [gaussMean, ← hA, ← Blocks.integral_mulVec_stdG _ f hf]
  have hp := measurePreserving_eval (fun _ : Fin 1 => gaussianReal 0 1) (0 : Fin 1)
  have h : ∀ Z : Fin 1 → ℝ, (Matrix.of fun (_ : Fin 2) (_ : Fin 1) => (1 : ℝ)) *ᵥ Z = fun _ => Z 0 := by
    intro Z
    funext i
    simp [Matrix.mulVec, dotProduct]
  simp only [h]
  have hm : AEStronglyMeasurable (fun z : ℝ => f fun _ => z) (gaussianReal 0 1) :=
    (hf.comp (by fun_prop : Measurable fun z : ℝ => fun _ : Fin 2 => z)).aestronglyMeasurable
  have h' := integral_map hp.measurable.aemeasurable (f := fun z : ℝ => f fun _ => z)
    (by rwa [hp.map_eq])
  rw [hp.map_eq] at h'
  exact h'.symm

private lemma gaussian_fourth_moment : ∫ z, z ^ 4 ∂gaussianReal 0 1 = 3 := by
  simpa using Limits.integral_pow_four_gaussianReal 1

private lemma productTests_id (l : ℕ) (p : Fin 2 × Fin 2) :
    productTests (mlpLayers (id : ℝ → ℝ) l) p = fun u => u p.1 * u p.2 :=
  rfl

private lemma measurable_productTests_id (l : ℕ) (p : Fin 2 × Fin 2) :
    Measurable (productTests (mlpLayers (id : ℝ → ℝ) l) p) := by
  rw [productTests_id]
  fun_prop

/-- Every Gram entry of the duplicated program is E G² = 1: the kernel recursion is stationary. -/
lemma gramKernel_duplicated (l : ℕ) :
    gramKernel 1 (mlpLayers (id : ℝ → ℝ)) onesKernel l = onesKernel := by
  induction l with
  | zero => rfl
  | succ l ih =>
      ext a b
      simp only [gramKernel, ih, Matrix.of_apply, one_pow, one_smul]
      rw [gaussMean_onesKernel (measurable_productTests_id l (a, b))]
      simpa [productTests_id, onesKernel, ← sq] using gaussian_second_moment

/-- Every pair of products has covariance Var(G²) = 2: the products coincide almost surely. -/
lemma testCov_duplicated (l : ℕ) (p q : Fin 2 × Fin 2) :
    gramTestCov 1 (productTests (mlpLayers (id : ℝ → ℝ) l)) onesKernel p q = 2 := by
  have hm (p : Fin 2 × Fin 2) : MemLp
      (fun y : EuclideanSpace ℝ (Fin 2) => productTests (mlpLayers (id : ℝ → ℝ) l) p y.ofLp) 2
        (multivariateGaussian 0 ((1 : ℝ) ^ 2 • onesKernel)) :=
    memLp_productTests (mlpLayers_id_measurable l)
      (mlpLayers_growth (φ := id) (Cφ := 1) (pφ := 1) (fun z => by simp) l) onesKernel p
  simp only [gramTestCov, testCov, one_pow, one_smul]
  rw [one_pow, one_smul] at hm
  rw [covariance_eq_sub (hm p) (hm q)]
  have h1 (p : Fin 2 × Fin 2) :
      ∫ y : EuclideanSpace ℝ (Fin 2), y.ofLp p.1 * y.ofLp p.2 ∂multivariateGaussian 0 onesKernel = 1 := by
    have h := gaussMean_onesKernel (f := fun u => u p.1 * u p.2) (by fun_prop)
    simp only [gaussMean] at h
    rw [h]
    simpa [← sq] using gaussian_second_moment
  have h3 (p q : Fin 2 × Fin 2) : ∫ y : EuclideanSpace ℝ (Fin 2),
      y.ofLp p.1 * y.ofLp p.2 * (y.ofLp q.1 * y.ofLp q.2) ∂multivariateGaussian 0 onesKernel = 3 := by
    have h := gaussMean_onesKernel (f := fun u => u p.1 * u p.2 * (u q.1 * u q.2)) (by fun_prop)
    simp only [gaussMean] at h
    rw [h]
    simpa [show ∀ z : ℝ, z * z * (z * z) = z ^ 4 from fun z => by ring] using gaussian_fourth_moment
  simp only [Pi.mul_apply, productTests_id]
  rw [h1 p, h1 q, h3 p q]
  norm_num

/-- The Hessian of u₀u₁ is the constant matrix with ones off the diagonal, so its Gaussian mean is
    that constant for every covariance, singular ones included. -/
private lemma gaussHessGrad_product (S : Matrix (Fin 2) (Fin 2) ℝ) (c d : Fin 2) :
    gaussHessGrad (fun u : Fin 2 → ℝ => u 0 * u 1) S (c, d) = if c = d then 0 else 1 / 2 := by
  have hD : fderiv ℝ (fun u : Fin 2 → ℝ => u 0 * u 1) = fun u =>
      u 0 • (ContinuousLinearMap.proj 1 : (Fin 2 → ℝ) →L[ℝ] ℝ) +
        u 1 • (ContinuousLinearMap.proj 0 : (Fin 2 → ℝ) →L[ℝ] ℝ) := by
    funext u
    exact ((hasFDerivAt_apply (0 : Fin 2) u).mul (hasFDerivAt_apply (1 : Fin 2) u)).fderiv
  have hH : ∀ u : Fin 2 → ℝ, fderiv ℝ (fderiv ℝ (fun u : Fin 2 → ℝ => u 0 * u 1)) u =
      (ContinuousLinearMap.proj 0 : (Fin 2 → ℝ) →L[ℝ] ℝ).smulRight
        (ContinuousLinearMap.proj 1 : (Fin 2 → ℝ) →L[ℝ] ℝ) +
        (ContinuousLinearMap.proj 1 : (Fin 2 → ℝ) →L[ℝ] ℝ).smulRight
          (ContinuousLinearMap.proj 0 : (Fin 2 → ℝ) →L[ℝ] ℝ) := fun u => by
    rw [hD]
    exact (((hasFDerivAt_apply (0 : Fin 2) u).smul_const _).add
      ((hasFDerivAt_apply (1 : Fin 2) u).smul_const _)).fderiv
  simp only [gaussHessGrad, hH, gaussMean, integral_const]
  fin_cases c <;> fin_cases d <;> simp

private lemma gramHessSlope_duplicated (l : ℕ) (c d : Fin 2) :
    gramHessSlope 1 (productTests (mlpLayers (id : ℝ → ℝ) l)) onesKernel (0, 1) (c, d) =
      if c = d then 0 else 1 / 2 := by
  simp only [gramHessSlope, Matrix.of_apply, productTests_id, one_pow, one_mul]
  exact gaussHessGrad_product _ c d

private lemma variance_duplicated_one (p q : Fin 2 × Fin 2) :
    gramVarianceWith (gramHessSlope 1) 1 (mlpLayers (id : ℝ → ℝ)) onesKernel 1 p q = 2 := by
  simpa [gramVarianceWith, gramKernel] using testCov_duplicated 0 p q

private lemma variance_duplicated_two :
    gramVarianceWith (gramHessSlope 1) 1 (mlpLayers (id : ℝ → ℝ)) onesKernel 2 (0, 1) (0, 1) = 4 := by
  have h : gramVarianceWith (gramHessSlope 1) 1 (mlpLayers (id : ℝ → ℝ)) onesKernel 2 =
      gramTestCov 1 (productTests (mlpLayers (id : ℝ → ℝ) 1)) onesKernel +
        gramHessSlope 1 (productTests (mlpLayers (id : ℝ → ℝ) 1)) onesKernel *
          gramVarianceWith (gramHessSlope 1) 1 (mlpLayers (id : ℝ → ℝ)) onesKernel 1 *
            (gramHessSlope 1 (productTests (mlpLayers (id : ℝ → ℝ) 1)) onesKernel)ᵀ := by
    rw [gramVarianceWith, gramKernel_duplicated]
  rw [h]
  simp only [Matrix.add_apply, Matrix.mul_apply, Fintype.sum_prod_type, Fin.sum_univ_two,
    Matrix.transpose_apply, gramHessSlope_duplicated, variance_duplicated_one,
    testCov_duplicated]
  norm_num

/-- The linear MLP on two identical inputs: the kernel is singular and the propagated term is nonzero. -/
theorem duplicated_mlp_gram_clt_witness :
    (gramVarianceWith (gramHessSlope 1) 1 (mlpLayers (id : ℝ → ℝ)) onesKernel 1 (0, 1) (0, 1) = 2 ∧
      gramVarianceWith (gramHessSlope 1) 1 (mlpLayers (id : ℝ → ℝ)) onesKernel 2 (0, 1) (0, 1) = 4) ∧
    TendstoInDistribution
      (fun n (ω : Space 1 n 2) => (WithLp.toLp 2 fun ab => Real.sqrt n *
        (gram (fanIn 1 n 2) (progPost 1 n 1 (mlpLayers (id : ℝ → ℝ)) duplicatedInputs 2 ω) ab.1 ab.2 -
          onesKernel ab.1 ab.2) : EuclideanSpace ℝ (Fin 2 × Fin 2)))
      atTop id (fun n => law 1 n 2)
      (multivariateGaussian 0
        (gramVarianceWith (gramHessSlope 1) 1 (mlpLayers (id : ℝ → ℝ)) onesKernel 2)) := by
  refine ⟨⟨variance_duplicated_one _ _, variance_duplicated_two⟩, ?_⟩
  have hg (z : ℝ) : |id z| ≤ 1 * (1 + |z| ^ 1) ∧ |deriv id z| ≤ 1 * (1 + |z| ^ 1) ∧
      |deriv (deriv id) z| ≤ 1 * (1 + |z| ^ 1) := by
    simp
    positivity
  have h := layered_gram_clt_smooth (σ := 1) (φ := mlpLayers (id : ℝ → ℝ))
    (fun l a => ⟨1, 1, mlpLayers_smoothGrowth contDiff_id hg l a⟩) 1 duplicatedInputs 2
  rw [gram_duplicatedInputs, gramKernel_duplicated] at h
  exact h

#print axioms linear_mlp_gram_clt_witness
#print axioms duplicated_mlp_gram_clt_witness

end TensorEngine.CLT
