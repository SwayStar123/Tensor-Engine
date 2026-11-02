/- A nondegeneracy witness for the multi-input Gram CLT: two orthonormal inputs through a linear
   Gaussian MLP, where the propagated term J V Jᵀ of the covariance recursion is nonzero. -/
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

private lemma mlpLayers_id_growth (l : ℕ) (a : Fin 2) (u : Fin 2 → ℝ) :
    |mlpLayers (id : ℝ → ℝ) l a u| ≤ 1 * (1 + ‖u‖ ^ 1) := by
  have h := norm_le_pi_norm u a
  simp only [Real.norm_eq_abs] at h
  simp only [mlpLayers, id_eq, pow_one, one_mul]
  linarith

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
    exact memLp_productTests (mlpLayers_id_measurable l) (mlpLayers_id_growth l) 1 p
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
  simp [gramVariance, gramKernel_witness]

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
    rw [gramVariance, gramKernel_witness, gramVariance_witness_one]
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

#print axioms linear_mlp_gram_clt_witness

end TensorEngine.CLT
