/- One Gaussian layer over several inputs: the fluctuation of the input Gram matrix propagates into the
   next statistics through the covariance gradient, on top of independent fresh row noise. -/
import TensorEngine.Proofs.CLT.GaussianCovSmooth
import TensorEngine.Proofs.CLT.GramLaw
import TensorEngine.Proofs.CLT.IndependentLimit
import TensorEngine.Proofs.CLT.LayeredLaw
import TensorEngine.Proofs.CLT.VectorDelta

open MeasureTheory ProbabilityTheory Matrix Filter Topology
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

/-- Joint covariance of an input fluctuation (covariance V) and statistics that add fresh noise
    (covariance C) to the input fluctuation propagated by J. -/
def gramStepCovariance {I T : Type*} [Fintype I] (V : Matrix I I ℝ) (C : Matrix T T ℝ)
    (J : Matrix T I ℝ) : Matrix (I ⊕ T) (I ⊕ T) ℝ :=
  Matrix.fromBlocks V (V * Jᵀ) (J * V) (C + J * V * Jᵀ)

/-- The quadratic form of the propagated covariance: the input fluctuation seen through J plus fresh noise. -/
lemma gramStepCovariance_quad {I T : Type*} [Fintype I] [Fintype T]
    {V : Matrix I I ℝ} (hV : V.IsSymm) (C : Matrix T T ℝ) (J : Matrix T I ℝ)
    (x : I → ℝ) (y : T → ℝ) :
    Sum.elim x y ⬝ᵥ (gramStepCovariance V C J *ᵥ Sum.elim x y) =
      (x + Jᵀ *ᵥ y) ⬝ᵥ (V *ᵥ (x + Jᵀ *ᵥ y)) + y ⬝ᵥ (C *ᵥ y) := by
  have hJ (z : I → ℝ) : y ⬝ᵥ (J *ᵥ z) = (Jᵀ *ᵥ y) ⬝ᵥ z := by
    rw [dotProduct_mulVec, mulVec_transpose]
  have hVx : x ᵥ* V = V *ᵥ x := by
    simpa only [hV.eq] using vecMul_transpose V x
  have h1 : (Jᵀ *ᵥ y) ⬝ᵥ (V *ᵥ x) = x ⬝ᵥ (V *ᵥ (Jᵀ *ᵥ y)) := by
    rw [dotProduct_comm (Jᵀ *ᵥ y), dotProduct_mulVec x V (Jᵀ *ᵥ y), hVx]
  rw [gramStepCovariance, fromBlocks_mulVec, sumElim_dotProduct_sumElim]
  simp only [Sum.elim_comp_inl, Sum.elim_comp_inr, Matrix.add_mulVec, Matrix.mul_assoc,
    ← Matrix.mulVec_mulVec, Matrix.mulVec_add, dotProduct_add, add_dotProduct, hJ]
  linarith

lemma gramStepCovariance_posSemidef {I T : Type*} [Fintype I] [Fintype T]
    {V : Matrix I I ℝ} {C : Matrix T T ℝ} (hV : V.PosSemidef) (hC : C.PosSemidef) (J : Matrix T I ℝ) :
    (gramStepCovariance V C J).PosSemidef := by
  have hVs : V.IsSymm := hV.isHermitian
  have hCs : C.IsSymm := hC.isHermitian
  refine posSemidef_iff_dotProduct_mulVec.2 ⟨?_, fun s => ?_⟩
  · change (gramStepCovariance V C J)ᴴ = _
    rw [conjTranspose_eq_transpose_of_trivial]
    simp only [gramStepCovariance, fromBlocks_transpose, transpose_mul, transpose_add, transpose_transpose,
      hVs.eq, hCs.eq, Matrix.mul_assoc]
  · rw [star_trivial, ← Sum.elim_comp_inl_inr s, gramStepCovariance_quad hVs]
    exact add_nonneg (hV.dotProduct_mulVec_nonneg _) (hC.dotProduct_mulVec_nonneg _)


/-- Covariance of the tests under the limiting rows N(0, σ² K). -/
def gramTestCov {k : ℕ} {T : Type*} (σ : ℝ) (ψ : T → (Fin k → ℝ) → ℝ) (K : Matrix (Fin k) (Fin k) ℝ) :
    Matrix T T ℝ :=
  testCov (multivariateGaussian 0 (σ ^ 2 • K)) (fun t y => ψ t y.ofLp)

/-- J t (a, b) = ∂ E ψ_t(N(0, σ² K)) / ∂K_ab (symmetrised). -/
def gramSlope {k : ℕ} {T : Type*} (σ : ℝ) (ψ : T → (Fin k → ℝ) → ℝ) (K : Matrix (Fin k) (Fin k) ℝ) :
    Matrix T (Fin k × Fin k) ℝ :=
  Matrix.of fun t ab => σ ^ 2 * gaussCovGrad (ψ t) (σ ^ 2 • K) ab

/-- The √n-centred input Gram matrix of a layer and statistics of its preactivation rows, one vector. -/
def gramStepStatistic {k : ℕ} {T : Type*} (σ : ℝ) (ψ : T → (Fin k → ℝ) → ℝ)
    (K : Matrix (Fin k) (Fin k) ℝ) (d n : ℕ) (a : Fin k → Fin d → ℝ) (W : Fin n → Fin d → ℝ) :
    EuclideanSpace ℝ ((Fin k × Fin k) ⊕ T) :=
  WithLp.toLp 2 (Sum.elim (fun ab => Real.sqrt n * (gram d a ab.1 ab.2 - K ab.1 ab.2))
    (fun t => Real.sqrt n * ((∑ i, ψ t (fun b => Ops.linear (σ / Real.sqrt d) W (a b) i)) / n -
      gaussMean (ψ t) (σ ^ 2 • K))))

/-- The matrix J as a continuous linear map between Euclidean spaces. -/
def jacobianCLM {I T : Type*} [Fintype I] [DecidableEq I] [Fintype T] [DecidableEq T]
    (J : Matrix T I ℝ) : EuclideanSpace ℝ I →L[ℝ] EuclideanSpace ℝ T :=
  LinearMap.toContinuousLinearMap (Matrix.toEuclideanLin J)

lemma jacobianCLM_apply {I T : Type*} [Fintype I] [DecidableEq I] [Fintype T] [DecidableEq T]
    (J : Matrix T I ℝ) (v : EuclideanSpace ℝ I) : (jacobianCLM J v).ofLp = J *ᵥ v.ofLp := by
  simp [jacobianCLM, Matrix.toLpLin_apply]

/-- Gram fluctuation, fresh noise and propagated fluctuation, arranged as one vector. -/
def stepSum {I T : Type*} [Fintype I] [Fintype T]
    (p : EuclideanSpace ℝ I × EuclideanSpace ℝ T × EuclideanSpace ℝ T) : EuclideanSpace ℝ (I ⊕ T) :=
  WithLp.toLp 2 (Sum.elim p.1.ofLp (p.2.1.ofLp + p.2.2.ofLp))

lemma continuous_stepSum {I T : Type*} [Fintype I] [Fintype T] :
    Continuous (stepSum : EuclideanSpace ℝ I × EuclideanSpace ℝ T × EuclideanSpace ℝ T → _) := by
  unfold stepSum
  refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun j => ?_)
  rcases j with i | t
  · simp only [Sum.elim_inl]
    fun_prop
  · simp only [Sum.elim_inr]
    fun_prop

/-- Symmetrising a scaled vector scales the matrix. -/
lemma covMat_smul {ι : Type*} [Fintype ι] [DecidableEq ι] (c : ℝ) (v : EuclideanSpace ℝ (ι × ι)) :
    covMat (c • v) = c • covMat v := by
  ext a b
  simp [covMat]
  ring

lemma covVec_smul {ι : Type*} [Fintype ι] [DecidableEq ι] (c : ℝ) (S : Matrix ι ι ℝ) :
    c • covVec S = covVec (c • S) := by
  ext ab
  simp [covVec]

/-- The Gaussian mean as an integral over standard Gaussian rows pushed through √S. -/
lemma gaussMean_eq_integral_sqrt {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} (hψ : Measurable ψ)
    (S : Matrix (Fin k) (Fin k) ℝ) :
    gaussMean ψ S = ∫ x, ψ (CFC.sqrt S *ᵥ x.ofLp) ∂stdGaussian (EuclideanSpace ℝ (Fin k)) := by
  unfold gaussMean multivariateGaussian
  have hm : Measurable (fun y : EuclideanSpace ℝ (Fin k) => ψ y.ofLp) :=
    hψ.comp (PiLp.continuous_ofLp 2 _).measurable
  rw [integral_map (by fun_prop) hm.aestronglyMeasurable]
  refine integral_congr_ae (Eventually.of_forall fun x => ?_)
  simp

/-- Gaussian means of a measurable test are measurable in the covariance, singular or not. -/
lemma measurable_gaussMean {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} (hψ : Measurable ψ) :
    Measurable (fun S : Matrix (Fin k) (Fin k) ℝ => gaussMean ψ S) := by
  have hF : Measurable (fun p : Matrix (Fin k) (Fin k) ℝ × EuclideanSpace ℝ (Fin k) =>
      ψ (CFC.sqrt p.1 *ᵥ p.2.ofLp)) :=
    hψ.comp (measurable_sqrt_mulVec.comp
      (measurable_fst.prodMk ((PiLp.continuous_ofLp 2 _).measurable.comp measurable_snd)))
  simp_rw [gaussMean_eq_integral_sqrt hψ]
  exact hF.stronglyMeasurable.integral_prod_right'.measurable

/-- Gradients of the Gaussian means of the tests in the Gram vector, within the covariances, are the
    rows of the Fréchet derivative of the stacked means. -/
lemma hasFDerivWithinAt_gaussMean_gram {k : ℕ} {T : Type*} [Fintype T] [DecidableEq T]
    {ψ : T → (Fin k → ℝ) → ℝ} {σ : ℝ} {K : Matrix (Fin k) (Fin k) ℝ} {J : Matrix T (Fin k × Fin k) ℝ}
    (hJ : ∀ t, HasGradientWithinAt (fun v => gaussMean (ψ t) (σ ^ 2 • covMat v)) (WithLp.toLp 2 (J t))
      {v | (covMat v).PosSemidef} (covVec K)) :
    HasFDerivWithinAt (fun v : EuclideanSpace ℝ (Fin k × Fin k) =>
      (WithLp.toLp 2 fun t => gaussMean (ψ t) (σ ^ 2 • covMat v) : EuclideanSpace ℝ T))
      (jacobianCLM J) {v | (covMat v).PosSemidef} (covVec K) := by
  refine (hasFDerivWithinAt_piLp (p := 2)).2 fun t => ?_
  convert (hJ t).hasFDerivWithinAt using 1
  ext v
  simp [jacobianCLM_apply, Matrix.mulVec, dotProduct, PiLp.inner_apply]
  exact Finset.sum_congr rfl fun i _ => mul_comm _ _

/-- Scaling the covariance by σ² scales the gradient of a Gaussian mean by σ². -/
lemma hasGradientWithinAt_gaussMean_smul {ι : Type*} [Fintype ι] [DecidableEq ι] {ψ : (ι → ℝ) → ℝ}
    (σ : ℝ) {g : EuclideanSpace ℝ (ι × ι)} {K : Matrix ι ι ℝ}
    (h : HasGradientWithinAt (fun v => gaussMean ψ (covMat v)) g {v | (covMat v).PosSemidef}
      (covVec (σ ^ 2 • K))) :
    HasGradientWithinAt (fun v => gaussMean ψ (σ ^ 2 • covMat v)) (σ ^ 2 • g)
      {v | (covMat v).PosSemidef} (covVec K) := by
  rw [← covVec_smul] at h
  have hmap : Set.MapsTo (fun v : EuclideanSpace ℝ (ι × ι) => σ ^ 2 • v) {v | (covMat v).PosSemidef}
      {v | (covMat v).PosSemidef} := fun v hv => by
    simpa only [Set.mem_ofPred_eq, covMat_smul] using hv.smul (sq_nonneg σ)
  have h2 := HasFDerivWithinAt.comp (covVec K) h
    ((σ ^ 2 • ContinuousLinearMap.id ℝ _).hasFDerivWithinAt) hmap
  show HasFDerivWithinAt _ (InnerProductSpace.toDual ℝ _ _) _ _
  convert h2 using 1
  · funext v
    simp [covMat_smul]
  · ext v
    simp

/-- Coordinatewise convergence in probability gives convergence in probability of the Euclidean vector. -/
lemma cvpDist_euclidean_of_cvp {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} {ι : Type*} [Fintype ι] {R : ι → ∀ n, Ω n → ℝ}
    (h : ∀ i, CvP μ (R i) 0) :
    CvPDist μ (fun n ω => (WithLp.toLp 2 fun i => R i n ω : EuclideanSpace ℝ ι)) 0 := by
  have hs := (CvP.finset_sum Finset.univ fun i _ => (h i).comp (fun x => x ^ 2)
    (continuous_pow 2).continuousAt).sqrt
  simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, Finset.sum_const_zero,
    Real.sqrt_zero] at hs
  intro ε hε
  refine (hs ε hε).congr fun n => ?_
  congr 1
  ext ω
  simp [EuclideanSpace.norm_eq, dist_eq_norm, abs_of_nonneg (Real.sqrt_nonneg _)]

/-- The image of independent Gram and fresh-noise Gaussians under the propagation map is the
    Gaussian with `gramStepCovariance`. -/
lemma gramStep_limit_map {I T : Type*} [Fintype I] [DecidableEq I] [Fintype T] [DecidableEq T]
    {V : Matrix I I ℝ} {C : Matrix T T ℝ} (hV : V.PosSemidef) (hC : C.PosSemidef) (J : Matrix T I ℝ) :
    ((multivariateGaussian 0 V).prod (multivariateGaussian 0 C)).map
      (fun ξ => stepSum (ξ.1, ξ.2, jacobianCLM J ξ.1)) =
      multivariateGaussian 0 (gramStepCovariance V C J) := by
  have hS := gramStepCovariance_posSemidef hV hC J
  have hc : Continuous (fun ξ : EuclideanSpace ℝ I × EuclideanSpace ℝ T =>
      stepSum (ξ.1, ξ.2, jacobianCLM J ξ.1)) := by
    refine continuous_stepSum.comp ?_
    fun_prop
  apply Measure.ext_of_charFun
  funext s
  let α : EuclideanSpace ℝ I := WithLp.toLp 2 (s.ofLp ∘ Sum.inl + Jᵀ *ᵥ (s.ofLp ∘ Sum.inr))
  let β : EuclideanSpace ℝ T := WithLp.toLp 2 (s.ofLp ∘ Sum.inr)
  have hinner (ξ : EuclideanSpace ℝ I × EuclideanSpace ℝ T) :
      inner ℝ (stepSum (ξ.1, ξ.2, jacobianCLM J ξ.1)) s = inner ℝ ξ.1 α + inner ℝ ξ.2 β := by
    simp only [EuclideanSpace.inner_eq_star_dotProduct, star_trivial, stepSum, α, β,
      jacobianCLM_apply]
    conv_lhs => rw [← Sum.elim_comp_inl_inr s.ofLp]
    rw [sumElim_dotProduct_sumElim]
    simp only [add_dotProduct, dotProduct_add, mulVec_transpose, dotProduct_mulVec]
    ring
  rw [charFun_apply, integral_map hc.aemeasurable (by fun_prop)]
  simp only [hinner, Complex.ofReal_add, add_mul, Complex.exp_add]
  rw [integral_prod_mul (fun x : EuclideanSpace ℝ I => Complex.exp (inner ℝ x α * Complex.I))
    (fun x : EuclideanSpace ℝ T => Complex.exp (inner ℝ x β * Complex.I)),
    ← charFun_apply, ← charFun_apply, charFun_multivariateGaussian hV,
    charFun_multivariateGaussian hC, charFun_multivariateGaussian hS, ← Complex.exp_add]
  have hVs : V.IsSymm := hV.isHermitian
  have hq := gramStepCovariance_quad hVs C J (s.ofLp ∘ Sum.inl) (s.ofLp ∘ Sum.inr)
  rw [Sum.elim_comp_inl_inr] at hq
  simp only [inner_zero_right, Complex.ofReal_zero, zero_mul, zero_sub, α, β]
  rw [hq]
  push_cast
  ring_nf

/-- A square-integrable test at a base law and at a perturbed law: the empirical fluctuation splits into the
    base fluctuation, the shift of the means and the centred fluctuation of the difference. -/
lemma centered_decomposition {A : Type*} [MeasurableSpace A] (ν : Measure A) [IsProbabilityMeasure ν]
    {f₀ f₁ : A → ℝ} (h₀ : MemLp f₀ 2 ν) (h₁ : MemLp f₁ 2 ν) (n : ℕ) (y : Fin n → A) :
    Real.sqrt n * ((∑ i, f₁ (y i)) / n - ∫ z, f₀ z ∂ν) =
      fluctuation ν f₀ n y + Real.sqrt n * (∫ z, f₁ z ∂ν - ∫ z, f₀ z ∂ν) +
        fluctuation ν (fun z => f₁ z - f₀ z) n y := by
  rw [fluctuation_eq_sqrt_mean, fluctuation_eq_sqrt_mean,
    integral_sub (h₁.integrable one_le_two) (h₀.integrable one_le_two)]
  simp only [Finset.sum_sub_distrib]
  ring

/-- The test ψ applied to standard rows pushed through √(σ² · covariance read from v). -/
def sqrtTest {k : ℕ} (σ : ℝ) (ψ : (Fin k → ℝ) → ℝ) (v : EuclideanSpace ℝ (Fin k × Fin k))
    (z : Fin k → ℝ) : ℝ :=
  ψ (CFC.sqrt (σ ^ 2 • covMat v) *ᵥ z)

lemma measurable_sqrtTest {k : ℕ} (σ : ℝ) {ψ : (Fin k → ℝ) → ℝ} (hψ : Measurable ψ) :
    Measurable (fun p : EuclideanSpace ℝ (Fin k × Fin k) × (Fin k → ℝ) => sqrtTest σ ψ p.1 p.2) :=
  hψ.comp (measurable_sqrt_mulVec.comp
    (((continuous_covMat.measurable.comp measurable_fst).const_smul (σ ^ 2)).prodMk measurable_snd))

/-- The statistic of a layer over rows `r` once the Gram matrix `Q` and the rows are separated. -/
def rowStat {k : ℕ} {T : Type*} (σ : ℝ) (ψ : T → (Fin k → ℝ) → ℝ) (K : Matrix (Fin k) (Fin k) ℝ)
    (n : ℕ) (Q : Matrix (Fin k) (Fin k) ℝ) (r : Fin n → Fin k → ℝ) :
    EuclideanSpace ℝ ((Fin k × Fin k) ⊕ T) :=
  WithLp.toLp 2 (Sum.elim (fun ab => Real.sqrt n * (Q ab.1 ab.2 - K ab.1 ab.2))
    (fun t => Real.sqrt n * ((∑ i, ψ t (r i)) / n - gaussMean (ψ t) (σ ^ 2 • K))))

lemma measurable_rowStat {k : ℕ} {T : Type*} [Fintype T] (σ : ℝ) {ψ : T → (Fin k → ℝ) → ℝ}
    (hψ : ∀ t, Measurable (ψ t)) (K : Matrix (Fin k) (Fin k) ℝ) (n : ℕ) :
    Measurable (fun p : Matrix (Fin k) (Fin k) ℝ × (Fin n → Fin k → ℝ) => rowStat σ ψ K n p.1 p.2) := by
  refine (PiLp.continuous_toLp 2 _).measurable.comp (measurable_pi_iff.2 fun j => ?_)
  rcases j with ab | t
  · simp only [Sum.elim_inl]
    have hQ : Measurable (fun Q : Matrix (Fin k) (Fin k) ℝ => Q ab.1 ab.2) := by fun_prop
    exact ((hQ.comp measurable_fst).sub_const _).const_mul _
  · simp only [Sum.elim_inr]
    have hs : Measurable (fun p : Matrix (Fin k) (Fin k) ℝ × (Fin n → Fin k → ℝ) => ∑ i, ψ t (p.2 i)) :=
      Finset.measurable_sum _ fun i _ => (hψ t).comp ((measurable_pi_apply i).comp measurable_snd)
    exact ((hs.div_const _).sub_const _).const_mul _

/-- A fluctuation of a test depending measurably on a random parameter is measurable. -/
lemma measurable_fluctuation_family {Ω P A : Type*} [MeasurableSpace Ω] [MeasurableSpace P]
    [MeasurableSpace A] (ν : Measure A) [IsProbabilityMeasure ν] {X : Ω → P} (hX : Measurable X)
    {H : P × A → ℝ} (hH : Measurable H) (n : ℕ) :
    Measurable (fun p : Ω × (Fin n → A) => fluctuation ν (fun z => H (X p.1, z)) n p.2) := by
  have hint : Measurable (fun v => ∫ z, H (v, z) ∂ν) :=
    hH.stronglyMeasurable.integral_prod_right'.measurable
  refine Measurable.const_mul ((Finset.measurable_sum _ fun i _ => ?_).sub
    ((hint.comp (hX.comp measurable_fst)).const_mul _)) _
  exact hH.comp ((hX.comp measurable_fst).prodMk ((measurable_pi_apply i).comp measurable_snd))

/-- Convergence to a pushforward law is convergence in distribution to the law itself. -/
lemma tendstoInDistribution_id_of_map_eq {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] {Ξ E : Type*} [MeasurableSpace Ξ]
    [TopologicalSpace E] [MeasurableSpace E] [OpensMeasurableSpace E]
    {ν : Measure Ξ} [IsProbabilityMeasure ν] {X : ∀ n, Ω n → E} {Z : Ξ → E}
    (h : TendstoInDistribution X atTop Z μ ν) {L : Measure E} [IsProbabilityMeasure L]
    (hZ : ν.map Z = L) : TendstoInDistribution X atTop id μ L := by
  refine ⟨h.forall_aemeasurable, aemeasurable_id, ?_⟩
  have ht := h.tendsto
  simpa only [hZ, Measure.map_id] using ht

/-- **One layer, several inputs, any slope.** If the input Gram matrix has a √n CLT around a covariance K and
    the Gaussian means of the tests have gradient J within the covariance cone, the Gram fluctuation and the
    statistics of the next preactivations converge jointly, with the fluctuation propagated through J. -/
theorem gaussian_gram_step_joint_clt_of_slope {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)] {k : ℕ}
    (d : ℕ → ℕ) (a : ∀ n, Ω n → Fin k → Fin (d n) → ℝ) (ha : ∀ n, Measurable (a n))
    {K : Matrix (Fin k) (Fin k) ℝ} (hK : K.PosSemidef)
    {V : Matrix (Fin k × Fin k) (Fin k × Fin k) ℝ} (hV : V.PosSemidef)
    (hQclt : TendstoInDistribution
      (fun (n : ℕ) ω => (WithLp.toLp 2 fun ab => Real.sqrt n * (gram (d n) (a n ω) ab.1 ab.2 - K ab.1 ab.2) :
        EuclideanSpace ℝ (Fin k × Fin k)))
      atTop id μ (multivariateGaussian 0 V))
    {σ : ℝ} {T : Type*} [Fintype T] [DecidableEq T]
    {ψ : T → (Fin k → ℝ) → ℝ} (hψc : ∀ t, Continuous (ψ t)) {C : ℝ} {p : ℕ}
    (hψ : ∀ t u, |ψ t u| ≤ C * (1 + ‖u‖ ^ p)) {J : Matrix T (Fin k × Fin k) ℝ}
    (hJ : ∀ t, HasGradientWithinAt (fun v => gaussMean (ψ t) (σ ^ 2 • covMat v)) (WithLp.toLp 2 (J t))
      {v | (covMat v).PosSemidef} (covVec K)) :
    TendstoInDistribution
      (fun n (ω : Ω n × (Fin n → Fin (d n) → ℝ)) => gramStepStatistic σ ψ K (d n) n (a n ω.1) ω.2)
      atTop id (fun n => (μ n).prod (weightLaw n (d n)))
      (multivariateGaussian 0 (gramStepCovariance V (gramTestCov σ ψ K) J)) := by
  have hKs : (σ ^ 2 • K).PosSemidef := hK.smul (sq_nonneg σ)
  have hψm : ∀ t, Measurable (ψ t) := fun t => (hψc t).measurable
  have hQps (n : ℕ) (ω : Ω n) : (gram (d n) (a n ω)).PosSemidef := gram_posSemidef _ _
  have hKsymm : K.IsSymm := hK.isHermitian
  let q : EuclideanSpace ℝ (Fin k × Fin k) := covVec K
  let u : ∀ n, Ω n → EuclideanSpace ℝ (Fin k × Fin k) := fun n ω => covVec (gram (d n) (a n ω))
  have hum (n : ℕ) : Measurable (u n) := by
    refine (PiLp.continuous_toLp 2 _).measurable.comp (measurable_pi_iff.2 fun ab => ?_)
    have hQ : Measurable (fun Q : Matrix (Fin k) (Fin k) ℝ => Q ab.1 ab.2) := by fun_prop
    exact hQ.comp (measurable_gram_comp (ha n))
  have hu : TendstoInDistribution (fun (n : ℕ) ω => Real.sqrt n • (u n ω - q)) atTop id μ
      (multivariateGaussian 0 V) := by
    convert hQclt using 3 with n ω
    ext ab
    simp [u, q, covVec]
  have hXq : CvPDist μ u q := cvpDist_of_sqrt_tendstoInDistribution hum hu
  let f₀ : T → (Fin k → ℝ) → ℝ := fun t z => ψ t (CFC.sqrt (σ ^ 2 • K) *ᵥ z)
  have hf₀m : ∀ t, Measurable (f₀ t) := fun t =>
    (hψm t).comp (measurable_sqrt_mulVec.comp (measurable_const.prodMk measurable_id))
  have hf₀2 : ∀ t, MemLp (f₀ t) 2 (stdPi k) := fun t => memLp_sqrt_stdPi (hψm t) (hψ t) _
  have hnoise := iid_joint_clt (stdPi k) hf₀m hf₀2
  have hpair := (independent_product_limit hu hnoise).continuous_comp (g := Prod.swap) continuous_swap
  let G : EuclideanSpace ℝ (Fin k × Fin k) → EuclideanSpace ℝ T := fun v =>
    WithLp.toLp 2 fun t => gaussMean (ψ t) (σ ^ 2 • covMat v)
  have hGm : Measurable G := by
    refine (PiLp.continuous_toLp 2 _).measurable.comp (measurable_pi_iff.2 fun t => ?_)
    exact (measurable_gaussMean (hψm t)).comp (continuous_covMat.measurable.const_smul (σ ^ 2))
  have hG : HasFDerivWithinAt G (jacobianCLM J) {v | (covMat v).PosSemidef} q :=
    hasFDerivWithinAt_gaussMean_gram hJ
  have hus (n : ℕ) (ω : Ω n) : u n ω ∈ {v | (covMat v).PosSemidef} := by
    have hQsymm : (gram (d n) (a n ω)).IsSymm := (hQps n ω).isHermitian
    simp only [Set.mem_ofPred_eq, u]
    rw [covMat_covVec hQsymm]
    exact hQps n ω
  have hd := varying_fderiv_delta_method_within
    (Ω := fun n => Ω n × (Fin n → Fin k → ℝ))
    (μ := fun n => (μ n).prod (Measure.pi fun _ : Fin n => stdPi k))
    (fun n => (hum n).comp measurable_fst) (fun n ω => hus n ω.1) hGm hG hpair
  have hrep (t : T) : CvP (fun n => (μ n).prod (Measure.pi fun _ : Fin n => stdPi k))
      (fun n p => fluctuation (stdPi k)
        (fun z => sqrtTest σ (ψ t) (u n p.1) z - sqrtTest σ (ψ t) q z) n p.2) 0 := by
    refine centered_noise_replacement_within (stdPi k) u hum q hXq
      {v | (covMat v).PosSemidef} hus (fun v z => sqrtTest σ (ψ t) v z)
      (measurable_sqrtTest σ (hψm t)) (fun v => memLp_sqrt_stdPi (hψm t) (hψ t) _) ?_
    have hc := continuousWithinAt_sqrt_L2 (hψc t) (hψ t) (σ ^ 2 • covMat q)
    refine hc.comp (f := fun v => σ ^ 2 • covMat v) ?_ fun v hv => ?_
    · exact (continuous_covMat.const_smul (σ ^ 2)).continuousWithinAt
    · exact hv.smul (sq_nonneg σ)
  let R : ∀ n, Ω n × (Fin n → Fin k → ℝ) → EuclideanSpace ℝ T := fun n p =>
    WithLp.toLp 2 fun t => fluctuation (stdPi k)
      (fun z => sqrtTest σ (ψ t) (u n p.1) z - sqrtTest σ (ψ t) q z) n p.2
  have hRm (n : ℕ) : Measurable (R n) := by
    refine (PiLp.continuous_toLp 2 _).measurable.comp (measurable_pi_iff.2 fun t => ?_)
    have hq2 : Measurable (fun z : Fin k → ℝ => sqrtTest σ (ψ t) q z) :=
      (measurable_sqrtTest σ (hψm t)).comp (f := fun z : Fin k → ℝ => (q, z))
        (measurable_const.prodMk measurable_id)
    have hH : Measurable (fun p : EuclideanSpace ℝ (Fin k × Fin k) × (Fin k → ℝ) =>
        sqrtTest σ (ψ t) p.1 p.2 - sqrtTest σ (ψ t) q p.2) :=
      (measurable_sqrtTest σ (hψm t)).sub (hq2.comp measurable_snd)
    exact measurable_fluctuation_family (stdPi k) (hum n) hH n
  have hR := cvpDist_euclidean_of_cvp hrep
  have hd' : TendstoInDistribution
      (fun n (ω : Ω n × (Fin n → Fin k → ℝ)) =>
        (Real.sqrt n • (u n ω.1 - q), jointFluctuation (stdPi k) f₀ n ω.2,
          Real.sqrt n • (G (u n ω.1) - G q)))
      atTop (fun ξ : EuclideanSpace ℝ (Fin k × Fin k) × EuclideanSpace ℝ T =>
        (ξ.1, ξ.2, jacobianCLM J ξ.1))
      (fun n => (μ n).prod (Measure.pi fun _ : Fin n => stdPi k))
      ((multivariateGaussian 0 V).prod (multivariateGaussian 0 (testCov (stdPi k) f₀))) := hd
  have hg : Continuous (fun p : (EuclideanSpace ℝ (Fin k × Fin k) × EuclideanSpace ℝ T ×
      EuclideanSpace ℝ T) × EuclideanSpace ℝ T => stepSum (p.1.1, p.1.2.1 + p.2, p.1.2.2)) :=
    continuous_stepSum.comp (by fun_prop)
  have hS := varying_continuous_comp_prodMk_cvpDist hd' hRm hR hg
  have hid (n : ℕ) (ω : Ω n × (Fin n → Fin k → ℝ)) :
      rowStat σ ψ K n (gram (d n) (a n ω.1))
        (fun i => CFC.sqrt (σ ^ 2 • gram (d n) (a n ω.1)) *ᵥ ω.2 i) =
      stepSum (Real.sqrt n • (u n ω.1 - q), jointFluctuation (stdPi k) f₀ n ω.2 + R n ω,
        Real.sqrt n • (G (u n ω.1) - G q)) := by
    have hQsymm : (gram (d n) (a n ω.1)).IsSymm := (hQps n ω.1).isHermitian
    ext j
    rcases j with ab | t
    · simp [rowStat, stepSum, u, q, covVec]
    · have hQs : (σ ^ 2 • gram (d n) (a n ω.1)).PosSemidef := (hQps n ω.1).smul (sq_nonneg σ)
      have hf₁ : MemLp (fun z => ψ t (CFC.sqrt (σ ^ 2 • gram (d n) (a n ω.1)) *ᵥ z)) 2 (stdPi k) :=
        memLp_sqrt_stdPi (hψm t) (hψ t) _
      have key := centered_decomposition (stdPi k) (hf₀2 t) hf₁ n ω.2
      simp only [rowStat, stepSum, jointFluctuation, R, G, u, q, sqrtTest, f₀, covMat_covVec hQsymm,
        covMat_covVec hKsymm, WithLp.ofLp_toLp, Sum.elim_inr, WithLp.ofLp_add, WithLp.ofLp_sub,
        WithLp.ofLp_smul, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      rw [integral_sqrt_stdPi hQs (ψ t) (hψm t), integral_sqrt_stdPi hKs (ψ t) (hψm t)] at key
      linarith
  have hfun : (fun (n : ℕ) (ω : Ω n × (Fin n → Fin k → ℝ)) => rowStat σ ψ K n (gram (d n) (a n ω.1))
        (fun i => CFC.sqrt (σ ^ 2 • gram (d n) (a n ω.1)) *ᵥ ω.2 i)) = fun (n : ℕ) ω => stepSum
      (Real.sqrt n • (u n ω.1 - q), jointFluctuation (stdPi k) f₀ n ω.2 + R n ω,
        Real.sqrt n • (G (u n ω.1) - G q)) :=
    funext fun n => funext fun ω => hid n ω
  have hCs : (testCov (stdPi k) f₀).PosSemidef := testCov_posSemidef (stdPi k) hf₀2
  have hCeq : testCov (stdPi k) f₀ = gramTestCov σ ψ K := testCov_sqrt_stdPi hKs hψm
  have hlimit : ((multivariateGaussian 0 V).prod (multivariateGaussian 0 (testCov (stdPi k) f₀))).map
      (fun ξ => stepSum (ξ.1, ξ.2, jacobianCLM J ξ.1)) =
      multivariateGaussian 0 (gramStepCovariance V (gramTestCov σ ψ K) J) := by
    rw [← hCeq]
    exact gramStep_limit_map hV hCs J
  have hraw := tendstoInDistribution_id_of_map_eq hS (by simpa only [add_zero] using hlimit)
  rw [← hfun] at hraw
  let P₁ : ∀ n, Ω n × (Fin n → Fin (d n) → ℝ) → Matrix (Fin k) (Fin k) ℝ × (Fin n → Fin k → ℝ) :=
    fun n ω => (gram (d n) (a n ω.1), fun i b => Ops.linear (σ / Real.sqrt (d n)) ω.2 (a n ω.1 b) i)
  let P₂ : ∀ n, Ω n × (Fin n → Fin k → ℝ) → Matrix (Fin k) (Fin k) ℝ × (Fin n → Fin k → ℝ) :=
    fun n ω => (gram (d n) (a n ω.1), fun i => CFC.sqrt (σ ^ 2 • gram (d n) (a n ω.1)) *ᵥ ω.2 i)
  have hP₁ (n : ℕ) : Measurable (P₁ n) := by
    refine ((measurable_gram_comp (ha n)).comp measurable_fst).prodMk
      (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun b => ?_)
    exact (measurable_pi_apply i).comp
      (measurable_linear_step (a := fun ω => a n ω b) ((measurable_pi_apply b).comp (ha n)) σ)
  have hP₂ (n : ℕ) : Measurable (P₂ n) := by
    refine ((measurable_gram_comp (ha n)).comp measurable_fst).prodMk
      (measurable_pi_iff.2 fun i => ?_)
    refine measurable_sqrt_mulVec.comp (((measurable_gram_comp (ha n)).comp measurable_fst
      |>.const_smul (σ ^ 2)).prodMk ((measurable_pi_apply i).comp measurable_snd))
  have hrow := measurable_rowStat σ hψm K
  refine tendstoInDistribution_of_map_eq hraw (fun n => ((hrow n).comp (hP₁ n)).aemeasurable)
    fun n => ?_
  change ((μ n).prod (weightLaw n (d n))).map ((fun p => rowStat σ ψ K n p.1 p.2) ∘ P₁ n) =
    ((μ n).prod (Measure.pi fun _ : Fin n => stdPi k)).map ((fun p => rowStat σ ψ K n p.1 p.2) ∘ P₂ n)
  rw [← Measure.map_map (hrow n) (hP₁ n), gram_layer_joint_law (μ n) (a n) (ha n) σ,
    Measure.map_map (hrow n) (hP₂ n)]

/-- At a nondegenerate kernel the covariance gradient is the slope of the test means in the covariance cone. -/
lemma hasGradientWithinAt_gramSlope {k : ℕ} {T : Type*} {σ : ℝ} (hσ : σ ≠ 0)
    {ψ : T → (Fin k → ℝ) → ℝ} (hψc : ∀ t, Continuous (ψ t)) {C : ℝ} {p : ℕ}
    (hψ : ∀ t u, |ψ t u| ≤ C * (1 + ‖u‖ ^ p)) {K : Matrix (Fin k) (Fin k) ℝ} (hK : K.PosDef) (t : T) :
    HasGradientWithinAt (fun v => gaussMean (ψ t) (σ ^ 2 • covMat v)) (WithLp.toLp 2 (gramSlope σ ψ K t))
      {v | (covMat v).PosSemidef} (covVec K) := by
  have hS : (σ ^ 2 • K).PosDef := hK.smul (by positivity)
  have h : HasGradientWithinAt (fun v => gaussMean (ψ t) (covMat v)) (gaussCovGrad (ψ t) (σ ^ 2 • K))
      {v | (covMat v).PosSemidef} (covVec (σ ^ 2 • K)) :=
    HasFDerivAt.hasFDerivWithinAt (gaussMean_hasGradientAt (hψc t).measurable (hψ t) hS)
  convert hasGradientWithinAt_gaussMean_smul σ h using 1
  ext ab
  simp [gramSlope]

/-- The derivative of the test means in the covariance, ½ σ² E ∂_a∂_b ψ, as a matrix. -/
def gramHessSlope {k : ℕ} {T : Type*} (σ : ℝ) (ψ : T → (Fin k → ℝ) → ℝ) (K : Matrix (Fin k) (Fin k) ℝ) :
    Matrix T (Fin k × Fin k) ℝ :=
  Matrix.of fun t ab => σ ^ 2 * gaussHessGrad (ψ t) (σ ^ 2 • K) ab

/-- For smooth tests the Hessian slope is the slope of the test means along the covariance cone, at every
    positive semidefinite kernel. -/
lemma hasGradientWithinAt_gramHessSlope {k : ℕ} {T : Type*} {σ : ℝ} {ψ : T → (Fin k → ℝ) → ℝ} {C : ℝ}
    {p : ℕ} (hψ : ∀ t, SmoothGrowth (ψ t) C p) {K : Matrix (Fin k) (Fin k) ℝ} (hK : K.PosSemidef)
    (t : T) :
    HasGradientWithinAt (fun v => gaussMean (ψ t) (σ ^ 2 • covMat v)) (WithLp.toLp 2 (gramHessSlope σ ψ K t))
      {v | (covMat v).PosSemidef} (covVec K) := by
  convert hasGradientWithinAt_gaussMean_smul σ
    (gaussMean_hasGradientWithinAt_smooth (hψ t) (hK.smul (sq_nonneg σ))) using 1
  ext ab
  simp [gramHessSlope]

/-- **One layer, several inputs.** If the input Gram matrix has a √n CLT around a nondegenerate K,
    the Gram fluctuation and finitely many statistics of the next preactivations converge jointly. -/
theorem gaussian_gram_step_joint_clt {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)] {k : ℕ}
    (d : ℕ → ℕ) (a : ∀ n, Ω n → Fin k → Fin (d n) → ℝ) (ha : ∀ n, Measurable (a n))
    {K : Matrix (Fin k) (Fin k) ℝ} (hK : K.PosDef)
    {V : Matrix (Fin k × Fin k) (Fin k × Fin k) ℝ} (hV : V.PosSemidef)
    (hQclt : TendstoInDistribution
      (fun (n : ℕ) ω => (WithLp.toLp 2 fun ab => Real.sqrt n * (gram (d n) (a n ω) ab.1 ab.2 - K ab.1 ab.2) :
        EuclideanSpace ℝ (Fin k × Fin k)))
      atTop id μ (multivariateGaussian 0 V))
    {σ : ℝ} (hσ : σ ≠ 0) {T : Type*} [Fintype T] [DecidableEq T]
    {ψ : T → (Fin k → ℝ) → ℝ} (hψc : ∀ t, Continuous (ψ t)) {C : ℝ} {p : ℕ}
    (hψ : ∀ t u, |ψ t u| ≤ C * (1 + ‖u‖ ^ p)) :
    TendstoInDistribution
      (fun n (ω : Ω n × (Fin n → Fin (d n) → ℝ)) => gramStepStatistic σ ψ K (d n) n (a n ω.1) ω.2)
      atTop id (fun n => (μ n).prod (weightLaw n (d n)))
      (multivariateGaussian 0 (gramStepCovariance V (gramTestCov σ ψ K) (gramSlope σ ψ K))) :=
  gaussian_gram_step_joint_clt_of_slope μ d a ha hK.posSemidef hV hQclt hψc hψ
    (hasGradientWithinAt_gramSlope hσ hψc hψ hK)

/-- **One layer, several inputs, smooth tests.** The Gram step CLT for a possibly singular covariance K and
    any σ, for tests with two polynomially bounded derivatives. -/
theorem gaussian_gram_step_joint_clt_smooth {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)] {k : ℕ}
    (d : ℕ → ℕ) (a : ∀ n, Ω n → Fin k → Fin (d n) → ℝ) (ha : ∀ n, Measurable (a n))
    {K : Matrix (Fin k) (Fin k) ℝ} (hK : K.PosSemidef)
    {V : Matrix (Fin k × Fin k) (Fin k × Fin k) ℝ} (hV : V.PosSemidef)
    (hQclt : TendstoInDistribution
      (fun (n : ℕ) ω => (WithLp.toLp 2 fun ab => Real.sqrt n * (gram (d n) (a n ω) ab.1 ab.2 - K ab.1 ab.2) :
        EuclideanSpace ℝ (Fin k × Fin k)))
      atTop id μ (multivariateGaussian 0 V))
    (σ : ℝ) {T : Type*} [Fintype T] [DecidableEq T]
    {ψ : T → (Fin k → ℝ) → ℝ} {C : ℝ} {p : ℕ} (hψ : ∀ t, SmoothGrowth (ψ t) C p) :
    TendstoInDistribution
      (fun n (ω : Ω n × (Fin n → Fin (d n) → ℝ)) => gramStepStatistic σ ψ K (d n) n (a n ω.1) ω.2)
      atTop id (fun n => (μ n).prod (weightLaw n (d n)))
      (multivariateGaussian 0 (gramStepCovariance V (gramTestCov σ ψ K) (gramHessSlope σ ψ K))) :=
  gaussian_gram_step_joint_clt_of_slope μ d a ha hK hV hQclt (fun t => (hψ t).1.continuous)
    (fun t u => (hψ t).2 u |>.1) (hasGradientWithinAt_gramHessSlope hψ hK)

#print axioms gramStepCovariance_posSemidef
#print axioms gaussian_gram_step_joint_clt_of_slope
#print axioms gaussian_gram_step_joint_clt
#print axioms gaussian_gram_step_joint_clt_smooth

end TensorEngine.CLT
