/- The single-input CLT stack is the k = 1 case of the multi-input Gram CLT: bridge lemmas identifying
   the Gram kernel, covariance gradient and limit covariance with the scalar ones. -/
import TensorEngine.Proofs.CLT.LayeredGram
import TensorEngine.Proofs.CLT.LayerTestCovariance

open MeasureTheory ProbabilityTheory Matrix Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

/-- A 1 x 1 matrix is positive semidefinite iff its entry is nonnegative. -/
lemma posSemidef_fin_one {S : Matrix (Fin 1) (Fin 1) ℝ} : S.PosSemidef ↔ 0 ≤ S 0 0 := by
  rw [posSemidef_iff_dotProduct_mulVec]
  constructor
  · rintro ⟨-, h⟩
    simpa [dotProduct, mulVec] using h (fun _ => 1)
  · intro h
    refine ⟨?_, fun x => ?_⟩
    · ext i j
      simp [Subsingleton.elim i 0, Subsingleton.elim j 0]
    · simp only [dotProduct, mulVec, Fin.sum_univ_one, star_trivial]
      nlinarith [sq_nonneg (x 0), mul_nonneg h (sq_nonneg (x 0))]

/-- A 1 x 1 matrix is positive definite iff its entry is positive. -/
lemma posDef_fin_one {S : Matrix (Fin 1) (Fin 1) ℝ} : S.PosDef ↔ 0 < S 0 0 := by
  rw [posDef_iff_dotProduct_mulVec]
  constructor
  · rintro ⟨-, h⟩
    simpa [dotProduct, mulVec] using h (x := fun _ => 1) (fun h0 => by simpa using congrFun h0 0)
  · intro h
    refine ⟨?_, fun x hx => ?_⟩
    · ext i j
      simp [Subsingleton.elim i 0, Subsingleton.elim j 0]
    · have : x 0 ≠ 0 := fun h0 => hx (funext fun i => by simpa [Subsingleton.elim i 0] using h0)
      simp only [dotProduct, mulVec, Fin.sum_univ_one, star_trivial]
      nlinarith [mul_pos h (sq_pos_of_ne_zero this)]

/-- A coordinate of a centred Gaussian vector is a centred Gaussian. -/
lemma map_eval_multivariateGaussian {S : Matrix (Fin 1) (Fin 1) ℝ} (hS : S.PosSemidef) :
    (multivariateGaussian 0 S).map (fun y : EuclideanSpace ℝ (Fin 1) => y.ofLp 0) =
      gaussianReal 0 (S 0 0).toNNReal :=
  (measurePreserving_eval_multivariateGaussian (μ := (0 : EuclideanSpace ℝ (Fin 1))) hS (i := 0)).map_eq

lemma integral_eval_multivariateGaussian {S : Matrix (Fin 1) (Fin 1) ℝ} (hS : S.PosSemidef)
    {g : ℝ → ℝ} (hg : Measurable g) :
    ∫ y, g (y.ofLp 0) ∂multivariateGaussian 0 S = ∫ z, g z ∂gaussianReal 0 (S 0 0).toNNReal := by
  rw [← map_eval_multivariateGaussian hS, integral_map (by fun_prop) hg.aestronglyMeasurable]

/-- Scaling a centred Gaussian scales its variance by the square. -/
lemma gaussianReal_map_mul (c : ℝ) (v : NNReal) :
    (gaussianReal 0 v).map (fun x => c * x) = gaussianReal 0 (c ^ 2 * v).toNNReal := by
  rw [gaussianReal_map_const_mul, mul_zero]
  congr 1
  apply NNReal.eq
  rw [NNReal.coe_mul, NNReal.coe_mk, Real.coe_toNNReal _ (mul_nonneg (sq_nonneg c) v.coe_nonneg)]

/-- The second moment of a centred Gaussian is its variance. -/
lemma integral_sq_gaussianReal (v : NNReal) : ∫ z, z ^ 2 ∂gaussianReal 0 v = v := by
  have h := variance_id_gaussianReal (μ := 0) (v := v)
  rw [variance_eq_integral aemeasurable_id] at h
  simpa [integral_id_gaussianReal] using h

/-- The covariance gradient of a 1 x 1 Gaussian mean is the scalar slope `scaledGaussianSlope`. -/
lemma gaussCovGrad_single {σ : ℝ} (hσ : σ ≠ 0) {ψ : ℝ → ℝ} (hm : Measurable ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ x, |ψ x| ≤ C * (1 + |x| ^ p)) {K : Matrix (Fin 1) (Fin 1) ℝ} (hK : 0 < K 0 0) :
    σ ^ 2 * gaussCovGrad (fun u : Fin 1 → ℝ => ψ (u 0)) (σ ^ 2 • K) (0, 0) =
      scaledGaussianSlope ψ σ (K 0 0) := by
  set P := K 0 0 with hP
  have hs : 0 < σ ^ 2 * P := by positivity
  have hS0 : (σ ^ 2 • K) 0 0 = σ ^ 2 * P := rfl
  have hSpsd : (σ ^ 2 • K).PosSemidef := posSemidef_fin_one.2 (by rw [hS0]; exact hs.le)
  have hinv (v : Fin 1 → ℝ) : ((σ ^ 2 • K)⁻¹ *ᵥ v) 0 = v 0 / (σ ^ 2 * P) := by
    simp only [inv_subsingleton, mulVec, dotProduct, Fin.sum_univ_one, diagonal_apply_eq, hS0,
      Ring.inverse_eq_inv', div_eq_inv_mul]
  set ν := gaussianReal 0 (σ ^ 2 * P).toNNReal with hν
  have hint (g : ℝ → ℝ) (hg : Measurable g) :
      ∫ y, g (y.ofLp 0) ∂multivariateGaussian 0 (σ ^ 2 • K) = ∫ z, g z ∂ν := by
    rw [integral_eval_multivariateGaussian hSpsd hg, hS0]
  have hmean : gaussMean (fun u : Fin 1 → ℝ => ψ (u 0)) (σ ^ 2 • K) = ∫ z, ψ z ∂ν :=
    hint ψ hm
  have hA : ∫ y, ψ (y.ofLp 0) * ((((σ ^ 2 • K)⁻¹ *ᵥ y.ofLp) 0) * (((σ ^ 2 • K)⁻¹ *ᵥ y.ofLp) 0))
      ∂multivariateGaussian 0 (σ ^ 2 • K) = ∫ z, ψ z * (z / (σ ^ 2 * P) * (z / (σ ^ 2 * P))) ∂ν := by
    simp_rw [hinv]
    exact hint (fun z => ψ z * (z / (σ ^ 2 * P) * (z / (σ ^ 2 * P)))) (by fun_prop)
  have hB : ∫ y, (((σ ^ 2 • K)⁻¹ *ᵥ y.ofLp) 0) * (((σ ^ 2 • K)⁻¹ *ᵥ y.ofLp) 0)
      ∂multivariateGaussian 0 (σ ^ 2 • K) = (σ ^ 2 * P)⁻¹ := by
    simp_rw [hinv]
    rw [hint (fun z => z / (σ ^ 2 * P) * (z / (σ ^ 2 * P))) (by fun_prop)]
    have : (fun z : ℝ => z / (σ ^ 2 * P) * (z / (σ ^ 2 * P))) = fun z => (σ ^ 2 * P)⁻¹ ^ 2 * z ^ 2 := by
      funext z
      ring
    rw [this, integral_const_mul, hν, integral_sq_gaussianReal, Real.coe_toNNReal _ hs.le]
    field_simp
  have hg : gaussCovGrad (fun u : Fin 1 → ℝ => ψ (u 0)) (σ ^ 2 • K) (0, 0) =
      ((∫ z, ψ z * (z / (σ ^ 2 * P) * (z / (σ ^ 2 * P))) ∂ν) -
        (∫ z, ψ z ∂ν) * (σ ^ 2 * P)⁻¹) / 2 := by
    rw [gaussCovGrad]
    dsimp only
    rw [hA, hB, hmean]
  have hmap := integral_map (μ := gaussianReal 0 P.toNNReal) (φ := fun x => σ * x)
    (f := fun y => ψ y * (y ^ 2 / σ ^ 2 - P) / (2 * P ^ 2)) (by fun_prop) (by fun_prop)
  rw [gaussianReal_map_mul, Real.coe_toNNReal _ hK.le] at hmap
  have hx : ∀ x : ℝ, ψ (σ * x) * ((σ * x) ^ 2 / σ ^ 2 - P) / (2 * P ^ 2) =
      ψ (σ * x) * (x ^ 2 - P) / (2 * P ^ 2) := fun x => by
    field_simp
  simp_rw [hx] at hmap
  have h2 : MemLp ψ 2 ν := memLp_two_of_growth hm hψ _
  have hsq : MemLp (fun z : ℝ => z ^ 2) 2 ν := by
    apply memLp_two_of_growth (by fun_prop) (C := 1) (p := 2) _
    intro x
    rw [abs_pow, one_mul]
    linarith
  have hi1 : Integrable (fun z => ψ z * z ^ 2) ν := h2.integrable_mul hsq
  have hi2 : Integrable ψ ν := h2.integrable one_le_two
  have hexp : (fun y => ψ y * (y ^ 2 / σ ^ 2 - P) / (2 * P ^ 2)) =
      fun y => (1 / (2 * σ ^ 2 * P ^ 2)) * (ψ y * y ^ 2) - (1 / (2 * P)) * ψ y := by
    funext y
    field_simp
  have hexp2 : (fun z => ψ z * (z / (σ ^ 2 * P) * (z / (σ ^ 2 * P)))) =
      fun z => (1 / (σ ^ 2 * P) ^ 2) * (ψ z * z ^ 2) := by
    funext z
    field_simp
  rw [hexp, integral_sub (hi1.const_mul _) (hi2.const_mul _), integral_const_mul, integral_const_mul] at hmap
  unfold scaledGaussianSlope
  rw [← hmap, hg, hexp2, integral_const_mul]
  field_simp

/-- The standard Gaussian scaled by σ √q is N(0, σ² q). -/
lemma gaussianReal_map_scale (σ : ℝ) {q : ℝ} (hq : 0 ≤ q) :
    (gaussianReal 0 1).map (fun z => σ * Real.sqrt q * z) = gaussianReal 0 (σ ^ 2 * q).toNNReal := by
  rw [gaussianReal_map_mul, mul_pow, Real.sq_sqrt hq, NNReal.coe_one, mul_one]

/-- The covariance of two single-coordinate tests under the 1 x 1 limiting row law. -/
lemma covariance_single {σ : ℝ} {ψ₁ ψ₂ : ℝ → ℝ} (h₁ : Measurable ψ₁) (h₂ : Measurable ψ₂)
    {K : Matrix (Fin 1) (Fin 1) ℝ} (hK : 0 ≤ K 0 0) :
    cov[fun y : EuclideanSpace ℝ (Fin 1) => ψ₁ (y.ofLp 0), fun y => ψ₂ (y.ofLp 0);
        multivariateGaussian 0 (σ ^ 2 • K)] =
      cov[fun z => ψ₁ (σ * Real.sqrt (K 0 0) * z), fun z => ψ₂ (σ * Real.sqrt (K 0 0) * z);
        gaussianReal 0 1] := by
  have hS : (σ ^ 2 • K).PosSemidef :=
    posSemidef_fin_one.2 (mul_nonneg (sq_nonneg σ) hK)
  have hZ : Measurable (fun y : EuclideanSpace ℝ (Fin 1) => y.ofLp 0) := by fun_prop
  have hc : Measurable (fun z : ℝ => σ * Real.sqrt (K 0 0) * z) := by fun_prop
  have e1 := map_eval_multivariateGaussian hS
  have e2 := gaussianReal_map_scale σ hK
  have h := covariance_map (X := ψ₁) (Y := ψ₂) (μ := multivariateGaussian 0 (σ ^ 2 • K))
    (Z := fun y : EuclideanSpace ℝ (Fin 1) => y.ofLp 0)
    (by rw [e1]; exact h₁.aestronglyMeasurable) (by rw [e1]; exact h₂.aestronglyMeasurable)
    hZ.aemeasurable
  have h00 : (σ ^ 2 • K) 0 0 = σ ^ 2 * K 0 0 := rfl
  rw [e1, h00] at h
  have h' := covariance_map (X := ψ₁) (Y := ψ₂) (μ := gaussianReal 0 1)
    (Z := fun z : ℝ => σ * Real.sqrt (K 0 0) * z)
    (by rw [e2]; exact h₁.aestronglyMeasurable) (by rw [e2]; exact h₂.aestronglyMeasurable)
    hc.aemeasurable
  rw [e2] at h'
  exact h.symm.trans h'

/-- Selecting an injective family of coordinates of a centred Gaussian gives the submatrix Gaussian. -/
lemma map_select_multivariateGaussian {I J : Type*} [Fintype I] [Fintype J] [DecidableEq I]
    [DecidableEq J] {S : Matrix I I ℝ} (hS : S.PosSemidef) {f : J → I} (hf : Function.Injective f) :
    (multivariateGaussian 0 S).map
        (fun z : EuclideanSpace ℝ I => (WithLp.toLp 2 fun j => z (f j) : EuclideanSpace ℝ J)) =
      multivariateGaussian 0 (S.submatrix f f) := by
  refine Measure.ext_of_charFun (funext fun t => ?_)
  rw [charFun_multivariateGaussian (hS.submatrix f), charFun_apply,
    integral_map (by fun_prop) (by fun_prop)]
  let e : EuclideanSpace ℝ I := WithLp.toLp 2 (Function.extend f t.ofLp 0)
  have he (i : I) (hi : i ∉ Set.range f) : Function.extend f t.ofLp 0 i = 0 := by
    simp [Function.extend_apply' _ _ _ (by simpa using hi)]
  have hef (j : J) : Function.extend f t.ofLp 0 (f j) = t j := hf.extend_apply _ _ j
  have hinner (z : EuclideanSpace ℝ I) :
      inner ℝ (WithLp.toLp 2 fun j => z (f j) : EuclideanSpace ℝ J) t = inner ℝ z e := by
    simp only [PiLp.inner_apply, e, RCLike.inner_apply, conj_trivial]
    refine (Fintype.sum_of_injective f hf (fun j => t.ofLp j * z.ofLp (f j))
      (fun i => Function.extend f t.ofLp 0 i * z.ofLp i) (fun i hi => ?_) (fun j => ?_))
    · simp [he i hi]
    · simp [hef]
  simp_rw [hinner]
  rw [← charFun_apply, charFun_multivariateGaussian hS]
  have hq : e.ofLp ⬝ᵥ S *ᵥ e.ofLp = t.ofLp ⬝ᵥ (S.submatrix f f *ᵥ t.ofLp) := by
    have hrow (i : I) : (S *ᵥ e.ofLp) i = ∑ j, S i (f j) * t.ofLp j := by
      simp only [mulVec, dotProduct, e]
      refine (Fintype.sum_of_injective f hf (fun j => S i (f j) * t.ofLp j)
        (fun i' => S i i' * Function.extend f t.ofLp 0 i') (fun i' hi' => ?_) (fun j => ?_)).symm
      · simp [he i' hi']
      · simp [hef]
    calc e.ofLp ⬝ᵥ S *ᵥ e.ofLp
        = ∑ i, Function.extend f t.ofLp 0 i * ∑ j, S i (f j) * t.ofLp j := by
          simp only [dotProduct, hrow, e]
      _ = ∑ j, t.ofLp j * ∑ j', S (f j) (f j') * t.ofLp j' :=
          Fintype.sum_of_injective f hf (fun j => t.ofLp j * ∑ j', S (f j) (f j') * t.ofLp j')
            (fun i => Function.extend f t.ofLp 0 i * ∑ j, S i (f j) * t.ofLp j)
            (fun i hi => by simp [he i hi]) (fun j => by simp [hef]) |>.symm
      _ = t.ofLp ⬝ᵥ (S.submatrix f f *ᵥ t.ofLp) := by
          simp [dotProduct, mulVec]
  simp [hq, e]

/-- A coordinate of a jointly Gaussian limit converges to the Gaussian with that variance. -/
lemma tendstoInDistribution_eval {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {I : Type*} [Fintype I] [DecidableEq I]
    {X : ∀ n, Ω n → EuclideanSpace ℝ I} {S : Matrix I I ℝ} (hS : S.PosSemidef)
    (h : TendstoInDistribution X atTop id μ (multivariateGaussian 0 S)) (i : I) :
    TendstoInDistribution (fun n ω => X n ω i) atTop id μ (gaussianReal 0 (S i i).toNNReal) := by
  have hc := h.continuous_comp (g := fun z : EuclideanSpace ℝ I => z i) (by fun_prop)
  have hlimit := (measurePreserving_eval_multivariateGaussian
    (μ := (0 : EuclideanSpace ℝ I)) hS (i := i)).map_eq
  refine ⟨hc.forall_aemeasurable, aemeasurable_id, ?_⟩
  have ht := hc.tendsto
  simp only [Function.comp_def, id_eq, hlimit, WithLp.ofLp_zero, Pi.zero_apply] at ht
  simpa only [Measure.map_id] using ht

/-- Selecting an injective family of coordinates of a jointly Gaussian limit. -/
lemma tendstoInDistribution_select {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] {I J : Type*} [Fintype I] [Fintype J]
    [DecidableEq I] [DecidableEq J] {X : ∀ n, Ω n → EuclideanSpace ℝ I} {S : Matrix I I ℝ}
    (hS : S.PosSemidef) (h : TendstoInDistribution X atTop id μ (multivariateGaussian 0 S))
    {f : J → I} (hf : Function.Injective f) :
    TendstoInDistribution (fun n ω => (WithLp.toLp 2 fun j => X n ω (f j) : EuclideanSpace ℝ J))
      atTop id μ (multivariateGaussian 0 (S.submatrix f f)) := by
  have hc := h.continuous_comp
    (g := fun z : EuclideanSpace ℝ I => (WithLp.toLp 2 fun j => z (f j) : EuclideanSpace ℝ J))
    (by fun_prop)
  refine ⟨hc.forall_aemeasurable, aemeasurable_id, ?_⟩
  have ht := hc.tendsto
  simp only [Function.comp_def, id_eq, map_select_multivariateGaussian hS hf] at ht
  simpa only [Measure.map_id] using ht

/-- The Gaussian mean of a single-coordinate test under a 1 x 1 covariance is its scalar mean. -/
lemma gaussMean_single {ψ : ℝ → ℝ} (hψ : Measurable ψ) {σ : ℝ} {K : Matrix (Fin 1) (Fin 1) ℝ}
    (hK : 0 ≤ K 0 0) :
    gaussMean (fun u : Fin 1 → ℝ => ψ (u 0)) (σ ^ 2 • K) = gaussAvg ψ (σ ^ 2 * K 0 0).toNNReal := by
  have hS : (σ ^ 2 • K).PosSemidef := posSemidef_fin_one.2 (mul_nonneg (sq_nonneg σ) hK)
  exact integral_eval_multivariateGaussian hS hψ

/-- The Gram matrix of one input is its mean square. -/
lemma gram_single {d : ℕ} (v : Fin d → ℝ) (a b : Fin 1) :
    gram d (fun _ : Fin 1 => v) a b = Ops.meanSquare d v := by
  simp [gram, Ops.meanSquare_eq, sq]

/-- The kernel recursion stays nonnegative. -/
private lemma postKernel_nonneg' (σ : ℝ) (φ : ℝ → ℝ) {q0 : ℝ} (hq0 : 0 ≤ q0) :
    ∀ l, 0 ≤ postKernel σ φ q0 l
  | 0 => hq0
  | l + 1 => by
      rw [postKernel_succ]
      exact integral_nonneg fun _ => sq_nonneg _

/-- For one input the product tests are the squared activation of the coordinate. -/
lemma productTests_mlpLayers (φ : ℝ → ℝ) (l : ℕ) :
    productTests (mlpLayers φ l) = fun (_ : Fin 1 × Fin 1) u => (fun z => φ z ^ 2) (u 0) := by
  funext ab u
  simp [productTests, mlpLayers, Subsingleton.elim ab.1 0, Subsingleton.elim ab.2 0, sq]

/-- The k = 1 Gram kernel is the scalar kernel `postKernel`. -/
lemma gramKernel_single (σ : ℝ) {φ : ℝ → ℝ} (hφ : Measurable φ) {d0 : ℕ} (x : Fin d0 → ℝ) (l : ℕ)
    (a b : Fin 1) :
    gramKernel σ (mlpLayers φ) (gram d0 fun _ : Fin 1 => x) l a b =
      postKernel σ φ (Ops.meanSquare d0 x) l := by
  induction l generalizing a b with
  | zero => exact gram_single x a b
  | succ l ih =>
      have hK : 0 ≤ gramKernel σ (mlpLayers φ) (gram d0 fun _ : Fin 1 => x) l 0 0 := by
        rw [ih]
        exact postKernel_nonneg' σ φ (Ops.meanSquare_nonneg _ _) l
      rw [postKernel_succ, gramKernel, Matrix.of_apply, productTests_mlpLayers]
      exact (gaussMean_single (ψ := fun z => φ z ^ 2) (hφ.pow_const 2) hK).trans (by rw [ih])

/-- Fresh sampling variance plus the propagated fluctuation of the previous feature energy. -/
def layerStatisticVariance (σ : ℝ) (ψ : ℝ → ℝ) (q v : ℝ) : ℝ :=
  Var[fun z => ψ (σ * Real.sqrt q * z); gaussianReal 0 1] + scaledGaussianSlope ψ σ q ^ 2 * v

/-- The energy fluctuation variance propagated through the actual Gaussian MLP kernel recursion. -/
def layerEnergyVariance (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) : ℕ → ℝ
  | 0 => 0
  | l + 1 => layerStatisticVariance σ (fun z => φ z ^ 2) (postKernel σ φ q0 l)
      (layerEnergyVariance σ φ q0 l)

/-- The 1 x 1 test covariance is the covariance under the standard Gaussian. -/
lemma gramTestCov_single {σ : ℝ} {T : Type*} {ψ : T → ℝ → ℝ} (hψ : ∀ t, Measurable (ψ t))
    {K : Matrix (Fin 1) (Fin 1) ℝ} (hK : 0 ≤ K 0 0) (s t : T) :
    gramTestCov σ (fun t u => ψ t (u 0)) K s t =
      testCov (gaussianReal 0 1) (fun t z => ψ t (σ * Real.sqrt (K 0 0) * z)) s t :=
  covariance_single (hψ s) (hψ t) hK

/-- The 1 x 1 covariance gradient of a test is its scalar slope. -/
lemma gramSlope_single {σ : ℝ} (hσ : σ ≠ 0) {T : Type*} {ψ : T → ℝ → ℝ}
    (hψm : ∀ t, Measurable (ψ t)) {C : ℝ} {p : ℕ} (hψ : ∀ t z, |ψ t z| ≤ C * (1 + |z| ^ p))
    {K : Matrix (Fin 1) (Fin 1) ℝ} (hK : 0 < K 0 0) (t : T) (ab : Fin 1 × Fin 1) :
    gramSlope σ (fun t u => ψ t (u 0)) K t ab = scaledGaussianSlope (ψ t) σ (K 0 0) := by
  obtain rfl : ab = (0, 0) := Subsingleton.elim _ _
  exact gaussCovGrad_single hσ (hψm t) (hψ t) hK

/-- The k = 1 Gram fluctuation variance is the scalar energy variance `layerEnergyVariance`. -/
lemma gramVariance_single {σ : ℝ} (hσ : σ ≠ 0) {φ : ℝ → ℝ} (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ}
    (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) {d0 : ℕ} (x : Fin d0 → ℝ) :
    ∀ l, (∀ m < l, 0 < postKernel σ φ (Ops.meanSquare d0 x) m) → ∀ p q,
      gramVariance σ (mlpLayers φ) (gram d0 fun _ : Fin 1 => x) l p q =
        layerEnergyVariance σ φ (Ops.meanSquare d0 x) l
  | 0, _, _, _ => rfl
  | l + 1, hpos, p, q => by
      obtain rfl : p = (0, 0) := Subsingleton.elim _ _
      obtain rfl : q = (0, 0) := Subsingleton.elim _ _
      have hK : 0 < gramKernel σ (mlpLayers φ) (gram d0 fun _ : Fin 1 => x) l 0 0 := by
        rw [gramKernel_single σ hφc.measurable]
        exact hpos l (Nat.lt_succ_self l)
      have ih := gramVariance_single hσ hφc hφ x l fun m hm => hpos m (Nat.lt_succ_of_lt hm)
      have hm : ∀ _ : Fin 1 × Fin 1, Measurable fun z : ℝ => φ z ^ 2 := fun _ => hφc.measurable.pow_const 2
      have hg : ∀ (_ : Fin 1 × Fin 1) z, |φ z ^ 2| ≤ 2 * Cφ ^ 2 * (1 + |z| ^ (2 * pφ)) :=
        fun _ => growth_sq hφ
      rw [gramVariance_succ, productTests_mlpLayers, Matrix.add_apply, gramTestCov_single hm hK.le,
        layerEnergyVariance, layerStatisticVariance, gramKernel_single σ hφc.measurable]
      simp only [Matrix.mul_apply, Matrix.transpose_apply, Fintype.sum_prod_type, Fin.sum_univ_one, ih,
        gramSlope_single hσ hm hg hK]
      simp only [gramKernel_single σ hφc.measurable, testCov]
      rw [covariance_self (by fun_prop : Measurable fun z : ℝ =>
        φ (σ * Real.sqrt (postKernel σ φ (Ops.meanSquare d0 x) l) * z) ^ 2).aemeasurable]
      ring

/-- The single-input layered program executes `post`. -/
private lemma progPost_single {σ : ℝ} {φ : ℝ → ℝ} {d0 : ℕ} (x : Fin d0 → ℝ) (l n : ℕ)
    (ω : Space d0 n l) :
    progPost d0 n σ (mlpLayers φ) (fun _ : Fin 1 => x) l ω = fun _ => post d0 n σ φ x l ω :=
  funext (progPost_mlpLayers d0 n σ φ (fun _ : Fin 1 => x) l ω)

/-- The Gram coordinate of the joint statistic is the centred energy. -/
lemma layeredGramStatistic_inl {σ : ℝ} {φ : ℝ → ℝ} (hφ : Measurable φ) {d0 : ℕ} {ι : Type*}
    {ψ : ι → ℝ → ℝ} (x : Fin d0 → ℝ) (l n : ℕ) (ω : Space d0 n (l + 1)) (ab : Fin 1 × Fin 1) :
    layeredGramStatistic σ (mlpLayers φ) (fun i u => ψ i (u 0)) (fun _ : Fin 1 => x) l n ω (Sum.inl ab) =
      Real.sqrt n * (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω.1) -
        postKernel σ φ (Ops.meanSquare d0 x) l) := by
  simp only [layeredGramStatistic, gramStepStatistic, progPost_single, gramKernel_single σ hφ,
    gram_single, Sum.elim_inl]

/-- The statistic coordinates of the joint statistic are the centred hidden statistics. -/
lemma layeredGramStatistic_inr {σ : ℝ} {φ : ℝ → ℝ} (hφ : Measurable φ) {d0 : ℕ} {ι : Type*}
    {ψ : ι → ℝ → ℝ} (hψ : ∀ i, Measurable (ψ i)) (x : Fin d0 → ℝ) (l n : ℕ)
    (ω : Space d0 n (l + 1)) (hP : 0 ≤ postKernel σ φ (Ops.meanSquare d0 x) l) (i : ι) :
    layeredGramStatistic σ (mlpLayers φ) (fun i u => ψ i (u 0)) (fun _ : Fin 1 => x) l n ω (Sum.inr i) =
      Real.sqrt n * ((∑ j, ψ i (pre d0 n σ φ x l ω j)) / n -
        gaussAvg (ψ i) (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal) := by
  have hK := gramKernel_single σ hφ x l 0 0
  simp only [layeredGramStatistic, gramStepStatistic, progPost_single, Sum.elim_inr]
  rw [gaussMean_single (hψ i) (by rw [hK]; exact hP), hK, kernel_eq_postKernel]
  rfl

section limit

variable {σ : ℝ} {φ : ℝ → ℝ} {d0 : ℕ} {x : Fin d0 → ℝ} {l : ℕ}

private lemma mlp_growth (hφ : ∃ C p, ∀ z, |φ z| ≤ C * (1 + |z| ^ p)) (l : ℕ) (a : Fin 1) :
    ∃ C p, ∀ u, |mlpLayers φ l a u| ≤ C * (1 + ‖u‖ ^ p) :=
  hφ.elim fun C hC => hC.elim fun p h => ⟨C, p, mlpLayers_growth h l a⟩

private lemma posDef_gramKernel_single (hφ : Measurable φ) {m : ℕ}
    (hpos : 0 < postKernel σ φ (Ops.meanSquare d0 x) m) :
    (gramKernel σ (mlpLayers φ) (gram d0 fun _ : Fin 1 => x) m).PosDef :=
  posDef_fin_one.2 (by rw [gramKernel_single σ hφ]; exact hpos)

/-- The k = 1 Gram CLT at every fixed depth: the energy entering layer l. -/
theorem single_energy_clt (hσ : σ ≠ 0) (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ}
    (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    (hpos : ∀ k < l, 0 < postKernel σ φ (Ops.meanSquare d0 x) k) :
    TendstoInDistribution
      (fun n (ω : Space d0 n l) => Real.sqrt n *
        (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) - postKernel σ φ (Ops.meanSquare d0 x) l))
      atTop id (fun n => law d0 n l)
      (gaussianReal 0 (layerEnergyVariance σ φ (Ops.meanSquare d0 x) l).toNNReal) := by
  have hφc' : ∀ l (a : Fin 1), Continuous (mlpLayers φ l a) := fun _ a => hφc.comp (continuous_apply a)
  have h := layered_gram_clt (φ := mlpLayers φ) hσ hφc' (mlp_growth ⟨Cφ, pφ, hφ⟩) d0 (fun _ : Fin 1 => x) l
    fun m hm => posDef_gramKernel_single hφc.measurable (hpos m hm)
  have hc := tendstoInDistribution_eval (gramVariance_posSemidef σ (mlpLayers φ)
    (gram d0 fun _ : Fin 1 => x) l hφc' (mlp_growth ⟨Cφ, pφ, hφ⟩)) h (0, 0)
  simpa only [progPost_single, gram_single, gramKernel_single σ hφc.measurable,
    gramVariance_single hσ hφc hφ x l hpos] using hc

/-- The limit covariance of the energy entering layer l + 1 and statistics of its preactivations:
    energy variance κ, cross covariance κ d, and the fresh test covariance plus d κ dᵀ. -/
def singleLimit {ι : Type*} [Fintype ι] (σ : ℝ) (φ : ℝ → ℝ) (ψ : ι → ℝ → ℝ) (x : Fin d0 → ℝ)
    (l : ℕ) :
    Matrix ((Fin 1 × Fin 1) ⊕ ι) ((Fin 1 × Fin 1) ⊕ ι) ℝ :=
  let q := postKernel σ φ (Ops.meanSquare d0 x) l
  let κ := layerEnergyVariance σ φ (Ops.meanSquare d0 x) l
  let d := fun i => scaledGaussianSlope (ψ i) σ q
  fromBlocks (Matrix.of fun _ _ => κ) (Matrix.of fun _ i => κ * d i) (Matrix.of fun i _ => d i * κ)
    (layerTestCovariance (gaussianReal 0 1) (fun i z => ψ i (σ * Real.sqrt q * z)) κ d)

private lemma gramStepCovariance_single {T : Type*} [Fintype T] {κ : ℝ} {d : T → ℝ} {C : Matrix T T ℝ}
    {V : Matrix (Fin 1 × Fin 1) (Fin 1 × Fin 1) ℝ} {J : Matrix T (Fin 1 × Fin 1) ℝ}
    (hV : ∀ p q, V p q = κ) (hJ : ∀ i p, J i p = d i) :
    (∀ p q, gramStepCovariance V C J (Sum.inl p) (Sum.inl q) = κ) ∧
    (∀ p i, gramStepCovariance V C J (Sum.inl p) (Sum.inr i) = κ * d i) ∧
    (∀ i p, gramStepCovariance V C J (Sum.inr i) (Sum.inl p) = d i * κ) ∧
    (∀ i j, gramStepCovariance V C J (Sum.inr i) (Sum.inr j) = C i j + d i * κ * d j) := by
  refine ⟨fun p q => ?_, fun p i => ?_, fun i p => ?_, fun i j => ?_⟩ <;>
    simp [gramStepCovariance, Matrix.mul_apply, hV, hJ]

/-- The Gram-step covariance of the single-input program is `singleLimit`. -/
lemma gramStepCovariance_eq_singleLimit {ι : Type*} [Fintype ι] (hσ : σ ≠ 0) (hφc : Continuous φ)
    {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) {ψ : ι → ℝ → ℝ}
    (hψc : ∀ i, Continuous (ψ i)) {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ i z, |ψ i z| ≤ Cψ * (1 + |z| ^ pψ))
    (hpos : ∀ m ≤ l, 0 < postKernel σ φ (Ops.meanSquare d0 x) m) :
    gramStepCovariance (gramVariance σ (mlpLayers φ) (gram d0 fun _ : Fin 1 => x) l)
      (gramTestCov σ (fun i u => ψ i (u 0)) (gramKernel σ (mlpLayers φ) (gram d0 fun _ : Fin 1 => x) l))
      (gramSlope σ (fun i u => ψ i (u 0)) (gramKernel σ (mlpLayers φ) (gram d0 fun _ : Fin 1 => x) l)) =
      singleLimit σ φ ψ x l := by
  have hK : 0 < gramKernel σ (mlpLayers φ) (gram d0 fun _ : Fin 1 => x) l 0 0 := by
    rw [gramKernel_single σ hφc.measurable]
    exact hpos l le_rfl
  have hψm : ∀ i, Measurable (ψ i) := fun i => (hψc i).measurable
  obtain ⟨h1, h2, h3, h4⟩ := gramStepCovariance_single (T := ι)
    (d := fun i => scaledGaussianSlope (ψ i) σ (postKernel σ φ (Ops.meanSquare d0 x) l))
    (J := gramSlope σ (fun i u => ψ i (u 0)) (gramKernel σ (mlpLayers φ) (gram d0 fun _ : Fin 1 => x) l))
    (gramVariance_single hσ hφc hφ x l fun m hm => hpos m hm.le)
    (fun i p => by rw [gramSlope_single hσ hψm hψ hK, gramKernel_single σ hφc.measurable])
  ext (p | i) (q | j)
  · simpa [singleLimit] using h1 p q
  · simpa [singleLimit] using h2 p j
  · simpa [singleLimit] using h3 i q
  · rw [h4, singleLimit, fromBlocks_apply₂₂, layerTestCovariance, gramTestCov_single hψm hK.le,
      gramKernel_single σ hφc.measurable]
    ring

/-- The k = 1 joint Gram-statistic CLT at every fixed depth. -/
theorem single_statistic_joint_clt {ι : Type*} [Fintype ι] [DecidableEq ι] (hσ : σ ≠ 0)
    (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    {ψ : ι → ℝ → ℝ} (hψc : ∀ i, Continuous (ψ i)) {Cψ : ℝ} {pψ : ℕ}
    (hψ : ∀ i z, |ψ i z| ≤ Cψ * (1 + |z| ^ pψ))
    (hpos : ∀ m ≤ l, 0 < postKernel σ φ (Ops.meanSquare d0 x) m) :
    TendstoInDistribution
      (layeredGramStatistic σ (mlpLayers φ) (fun i u => ψ i (u 0)) (fun _ : Fin 1 => x) l)
      atTop id (fun n => law d0 n (l + 1)) (multivariateGaussian 0 (singleLimit σ φ ψ x l)) := by
  have h := layered_gram_statistic_joint_clt (φ := mlpLayers φ)
    (ψ := fun i (u : Fin 1 → ℝ) => ψ i (u 0)) hσ (fun _ a => hφc.comp (continuous_apply a))
    (mlp_growth ⟨Cφ, pφ, hφ⟩) (fun i => (hψc i).comp (continuous_apply 0))
    (fun i u => mlpLayers_growth (hψ i) 0 0 u) d0 (fun _ : Fin 1 => x) l
    fun m hm => posDef_gramKernel_single hφc.measurable (hpos m hm)
  rwa [gramStepCovariance_eq_singleLimit hσ hφc hφ hψc hψ hpos] at h

/-- Without weights the energy does not fluctuate. -/
lemma layerEnergyVariance_zero (φ : ℝ → ℝ) (q0 : ℝ) (l : ℕ) : layerEnergyVariance 0 φ q0 l = 0 := by
  induction l with
  | zero => rfl
  | succ l ih =>
      have hv : Var[fun _ : ℝ => φ 0 ^ 2; gaussianReal 0 1] = 0 := by
        rw [← covariance_self measurable_const.aemeasurable]
        exact covariance_const_left _
      simp [layerEnergyVariance, layerStatisticVariance, ih, hv]

/-- Without weights every preactivation is 0, so the limit covariance vanishes. -/
lemma singleLimit_zero {ι : Type*} [Fintype ι] (φ : ℝ → ℝ) (ψ : ι → ℝ → ℝ) (x : Fin d0 → ℝ)
    (l : ℕ) :
    singleLimit 0 φ ψ x l = 0 := by
  ext (p | i) (q | j) <;> simp [singleLimit, layerEnergyVariance_zero, layerTestCovariance, testCov]

/-- The limit covariance `singleLimit` is positive semidefinite. -/
lemma singleLimit_posSemidef {ι : Type*} [Fintype ι] (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ}
    (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) {ψ : ι → ℝ → ℝ}
    (hψc : ∀ i, Continuous (ψ i)) {Cψ : ℝ} {pψ : ℕ} (hψ : ∀ i z, |ψ i z| ≤ Cψ * (1 + |z| ^ pψ))
    (hpos : ∀ m ≤ l, 0 < postKernel σ φ (Ops.meanSquare d0 x) m) :
    (singleLimit σ φ ψ x l).PosSemidef := by
  by_cases hσ : σ = 0
  · subst hσ
    rw [singleLimit_zero]
    exact Matrix.PosSemidef.zero
  rw [← gramStepCovariance_eq_singleLimit hσ hφc hφ hψc hψ hpos]
  refine gramStepCovariance_posSemidef
    (gramVariance_posSemidef σ (mlpLayers φ) _ l (fun _ a => hφc.comp (continuous_apply a))
      (mlp_growth ⟨Cφ, pφ, hφ⟩)) (testCov_posSemidef _ fun i => ?_) _
  exact memLp_gaussian_test (ψ := fun u : Fin 1 → ℝ => ψ i (u 0))
    ((hψc i).comp (continuous_apply 0)).measurable (fun u => mlpLayers_growth (hψ i) 0 0 u) _

end limit

#print axioms gaussCovGrad_single
#print axioms map_select_multivariateGaussian
#print axioms gramVariance_single
#print axioms single_energy_clt
#print axioms single_statistic_joint_clt
#print axioms singleLimit_posSemidef

end TensorEngine.CLT
