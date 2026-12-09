/- Gaussian concentration for Euclidean-Lipschitz functions (Maurey–Pisier). For smooth `G` and independent standard
   `X, Y`, `G X - G Y = ∫₀^{π/2} ⟨∇G (X sin θ + Y cos θ), X cos θ - Y sin θ⟩ dθ`; Jensen in `θ`, rotation invariance
   and the Gaussian MGF of the linear form give `E exp (t (G - E G)) ≤ exp (π² K² t² / 8)`; mollification passes to
   Lipschitz `F`. Mathlib has the sub-Gaussian calculus (`HasSubgaussianMGF`) but not this inequality. -/
import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Probability.Moments.SubGaussian
import TensorEngine.Proofs.Poincare.StdGaussian

open MeasureTheory ProbabilityTheory
open scoped NNReal ContDiff

noncomputable section

namespace TensorEngine.Poincare

open Programs (stdPi)

variable {n : ℕ} {K : ℝ}

/-- Subtracting a constant preserves the Euclidean Lipschitz constant. -/
private lemma EuclLip.sub_const {F : (Fin n → ℝ) → ℝ} (hF : EuclLip K F) (c : ℝ) :
    EuclLip K (fun x => F x - c) := by
  intro x y
  simpa only [sub_sub_sub_cancel_right] using hF x y

/-- Exponential of a multiple of `|x|` is integrable under the standard real Gaussian. -/
private lemma integrable_exp_mul_abs_gaussianReal (a : ℝ) :
    Integrable (fun x : ℝ => Real.exp (a * |x|)) (gaussianReal 0 1) := by
  have h1 : Integrable (fun x : ℝ => Real.exp (a * x)) (gaussianReal 0 1) :=
    integrable_exp_mul_gaussianReal a
  have h2 : Integrable (fun x : ℝ => Real.exp ((-a) * x)) (gaussianReal 0 1) :=
    integrable_exp_mul_gaussianReal (-a)
  refine (h1.add h2).mono'
    (Real.continuous_exp.comp (continuous_const.mul continuous_abs)).aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (Real.exp_nonneg _)]
  change Real.exp (a * |x|) ≤ Real.exp (a * x) + Real.exp ((-a) * x)
  rcases le_total 0 x with hx | hx
  · rw [abs_of_nonneg hx]
    exact le_add_of_nonneg_right (Real.exp_nonneg _)
  · rw [abs_of_nonpos hx, mul_neg, ← neg_mul]
    exact le_add_of_nonneg_left (Real.exp_nonneg _)

/-- Exponential moments of any Euclidean-Lipschitz function are finite under `stdPi n`. -/
private lemma integrable_exp_mul_of_euclLip {F : (Fin n → ℝ) → ℝ} (hF : EuclLip K F) (t : ℝ) :
    Integrable (fun x => Real.exp (t * F x)) (stdPi n) := by
  have hprod : Integrable (fun x : Fin n → ℝ => ∏ i, Real.exp ((|t| * |K|) * |x i|)) (stdPi n) :=
    Integrable.fintype_prod fun _ => integrable_exp_mul_abs_gaussianReal (|t| * |K|)
  refine (hprod.const_mul (Real.exp (|t| * |F 0|))).mono'
    (Real.continuous_exp.comp (continuous_const.mul hF.continuous)).aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (Real.exp_nonneg _)]
  -- Bound the ℓ² distance from `0` by the ℓ¹ norm so the exponential dominates as a product.
  have hsq : Real.sqrt (∑ i, (x i - (0 : Fin n → ℝ) i) ^ 2) ≤ ∑ i, |x i| := by
    rw [Real.sqrt_le_left (Finset.sum_nonneg fun i _ => abs_nonneg _)]
    simpa [sq_abs] using Finset.sum_sq_le_sq_sum_of_nonneg (s := Finset.univ)
      (f := fun i => |x i|) fun i _ => abs_nonneg _
  have hFx : |F x| ≤ |F 0| + |K| * ∑ i, |x i| := by
    calc |F x| = |(F x - F 0) + F 0| := by ring_nf
      _ ≤ |F x - F 0| + |F 0| := abs_add_le _ _
      _ ≤ |K| * Real.sqrt (∑ i, (x i - (0 : Fin n → ℝ) i) ^ 2) + |F 0| := by
          gcongr
          exact (hF x 0).trans (mul_le_mul_of_nonneg_right (le_abs_self K) (Real.sqrt_nonneg _))
      _ ≤ |K| * (∑ i, |x i|) + |F 0| := by gcongr
      _ = |F 0| + |K| * ∑ i, |x i| := add_comm _ _
  have hlin : t * F x ≤ |t| * |F 0| + ∑ i, (|t| * |K|) * |x i| := by
    calc t * F x ≤ |t * F x| := le_abs_self _
      _ = |t| * |F x| := abs_mul _ _
      _ ≤ |t| * (|F 0| + |K| * ∑ i, |x i|) := mul_le_mul_of_nonneg_left hFx (abs_nonneg t)
      _ = |t| * |F 0| + (|t| * |K|) * ∑ i, |x i| := by ring
      _ = |t| * |F 0| + ∑ i, (|t| * |K|) * |x i| := by rw [Finset.mul_sum]
  calc Real.exp (t * F x) ≤ Real.exp (|t| * |F 0| + ∑ i, (|t| * |K|) * |x i|) :=
        Real.exp_le_exp.2 hlin
    _ = Real.exp (|t| * |F 0|) * ∏ i, Real.exp ((|t| * |K|) * |x i|) := by
        rw [Real.exp_add, Real.exp_sum]

/-- Plane rotation sending `(x, y)` to `(sin θ * x + cos θ * y, cos θ * x - sin θ * y)`. -/
private def rot2 (θ : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  (Real.sin θ * p.1 + Real.cos θ * p.2, Real.cos θ * p.1 - Real.sin θ * p.2)

private lemma continuous_rot2 (θ : ℝ) : Continuous (rot2 θ) := by
  unfold rot2
  exact ((continuous_const.mul continuous_fst).add (continuous_const.mul continuous_snd)).prodMk
    ((continuous_const.mul continuous_fst).sub (continuous_const.mul continuous_snd))

/-- Dual characteristic function of the standard real Gaussian. -/
private lemma charFunDual_stdReal (L : StrongDual ℝ ℝ) :
    charFunDual (gaussianReal 0 1) L = Complex.exp (-((L 1 : ℂ) ^ 2 / 2)) := by
  rw [charFunDual_apply]
  have hL : ∀ x : ℝ, L x = L 1 * x := fun x => by
    have h := L.map_smul x (1 : ℝ)
    simp only [smul_eq_mul, mul_one] at h
    exact h.trans (mul_comm _ _)
  have h : ∫ x, Complex.exp (↑(L x) * Complex.I) ∂gaussianReal 0 1 =
      charFun (gaussianReal 0 1) (L 1) := by
    rw [charFun_apply_real]
    refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
    rw [hL x, Complex.ofReal_mul]
  rw [h, charFun_gaussianReal]
  congr 1
  push_cast
  ring

/-- Rotating two independent standard real Gaussians preserves their joint law. -/
private lemma rot2_measurePreserving (θ : ℝ) :
    MeasurePreserving (rot2 θ)
      ((gaussianReal 0 1).prod (gaussianReal 0 1))
      ((gaussianReal 0 1).prod (gaussianReal 0 1)) := by
  refine ⟨(continuous_rot2 θ).measurable, ?_⟩
  refine charFunDual_eq_prod_iff.1 fun L => ?_
  have ha : L (1, 0) = L.comp (.inl ℝ ℝ ℝ) 1 := rfl
  have hb : L (0, 1) = L.comp (.inr ℝ ℝ ℝ) 1 := rfl
  set u : ℝ := L (1, 0) * Real.sin θ + L (0, 1) * Real.cos θ
  set v : ℝ := L (1, 0) * Real.cos θ - L (0, 1) * Real.sin θ
  -- Expand `L (rot2 θ p)` in terms of the rotated dual coordinates `(u, v)`.
  have hLrot : ∀ p : ℝ × ℝ, L (rot2 θ p) = u * p.1 + v * p.2 := by
    intro p
    have hdec : rot2 θ p = (Real.sin θ * p.1 + Real.cos θ * p.2) • ((1 : ℝ), (0 : ℝ)) +
        (Real.cos θ * p.1 - Real.sin θ * p.2) • ((0 : ℝ), (1 : ℝ)) :=
      Prod.ext (by simp [rot2]) (by simp [rot2])
    rw [hdec, map_add, L.map_smul, L.map_smul]
    simp only [smul_eq_mul]
    dsimp only [u, v]
    ring
  have hmeas : AEStronglyMeasurable (fun q : ℝ × ℝ => Complex.exp (↑(L q) * Complex.I))
      (((gaussianReal 0 1).prod (gaussianReal 0 1)).map (rot2 θ)) :=
    (Complex.continuous_exp.comp
      ((Complex.continuous_ofReal.comp L.continuous).mul continuous_const)).aestronglyMeasurable
  rw [charFunDual_apply, integral_map (continuous_rot2 θ).measurable.aemeasurable hmeas]
  have hfact : ∀ p : ℝ × ℝ, Complex.exp (↑(L (rot2 θ p)) * Complex.I) =
      Complex.exp (↑u * ↑p.1 * Complex.I) * Complex.exp (↑v * ↑p.2 * Complex.I) := by
    intro p
    rw [hLrot p, ← Complex.exp_add]
    congr 1
    simp only [Complex.ofReal_add, Complex.ofReal_mul]
    ring
  simp_rw [hfact]
  rw [integral_prod_mul (fun x : ℝ => Complex.exp (↑u * ↑x * Complex.I))
    (fun y : ℝ => Complex.exp (↑v * ↑y * Complex.I))]
  rw [← charFun_apply_real u, ← charFun_apply_real v,
    charFun_gaussianReal u, charFun_gaussianReal v,
    charFunDual_stdReal, charFunDual_stdReal,
    ← Complex.exp_add, ← Complex.exp_add]
  congr 1
  rw [← ha, ← hb]
  have htrig : u ^ 2 + v ^ 2 = L (1, 0) ^ 2 + L (0, 1) ^ 2 := by
    calc u ^ 2 + v ^ 2
        = (L (1, 0) ^ 2 + L (0, 1) ^ 2) * (Real.sin θ ^ 2 + Real.cos θ ^ 2) := by
            dsimp only [u, v]
            ring
      _ = L (1, 0) ^ 2 + L (0, 1) ^ 2 := by
            rw [Real.sin_sq_add_cos_sq, mul_one]
  have htrigC : (u : ℂ) ^ 2 + (v : ℂ) ^ 2 = (L (1, 0) : ℂ) ^ 2 + (L (0, 1) : ℂ) ^ 2 := by
    exact_mod_cast htrig
  calc _ = -(((u : ℂ) ^ 2 + (v : ℂ) ^ 2) / 2) := by
        push_cast
        ring
    _ = -(((L (1, 0) : ℂ) ^ 2 + (L (0, 1) : ℂ) ^ 2) / 2) := by rw [htrigC]
    _ = _ := by ring

/-- Coordinatewise rotation of a pair of vectors in `ℝⁿ × ℝⁿ`. -/
private def rot (θ : ℝ) (p : (Fin n → ℝ) × (Fin n → ℝ)) : (Fin n → ℝ) × (Fin n → ℝ) :=
  (Real.sin θ • p.1 + Real.cos θ • p.2, Real.cos θ • p.1 - Real.sin θ • p.2)

/-- Coordinatewise rotation preserves the product of two independent `stdPi n` laws. -/
private lemma rot_measurePreserving (θ : ℝ) :
    MeasurePreserving (rot (n := n) θ) ((stdPi n).prod (stdPi n)) ((stdPi n).prod (stdPi n)) := by
  let e := MeasurableEquiv.arrowProdEquivProdArrow ℝ ℝ (Fin n)
  have h1 : MeasurePreserving e
      (Measure.pi fun _ : Fin n => (gaussianReal 0 1).prod (gaussianReal 0 1))
      ((stdPi n).prod (stdPi n)) :=
    measurePreserving_arrowProdEquivProdArrow ℝ ℝ (Fin n)
      (fun _ => gaussianReal 0 1) (fun _ => gaussianReal 0 1)
  have h2 : MeasurePreserving (fun (a : Fin n → ℝ × ℝ) (i : Fin n) => rot2 θ (a i))
      (Measure.pi fun _ : Fin n => (gaussianReal 0 1).prod (gaussianReal 0 1))
      (Measure.pi fun _ : Fin n => (gaussianReal 0 1).prod (gaussianReal 0 1)) :=
    measurePreserving_pi (fun _ => (gaussianReal 0 1).prod (gaussianReal 0 1))
      (fun _ => (gaussianReal 0 1).prod (gaussianReal 0 1))
      (fun _ => rot2_measurePreserving θ)
  have hcomp := h1.comp (h2.comp (h1.symm e))
  have heq : (e ∘ (fun (a : Fin n → ℝ × ℝ) (i : Fin n) => rot2 θ (a i)) ∘ e.symm) =
      rot (n := n) θ := by
    funext p
    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
    · simp only [Function.comp_apply, e, MeasurableEquiv.arrowProdEquivProdArrow,
        MeasurableEquiv.symm_mk, MeasurableEquiv.coe_mk, Equiv.arrowProdEquivProdArrow,
        Equiv.coe_fn_mk, Equiv.coe_fn_symm_mk, rot, rot2, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    · simp only [Function.comp_apply, e, MeasurableEquiv.arrowProdEquivProdArrow,
        MeasurableEquiv.symm_mk, MeasurableEquiv.coe_mk, Equiv.arrowProdEquivProdArrow,
        Equiv.coe_fn_mk, Equiv.coe_fn_symm_mk, rot, rot2, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [heq] at hcomp
  exact hcomp

/-- Trigonometric interpolation path from `y` (at `0`) to `x` (at `π / 2`). -/
private def pathX (x y : Fin n → ℝ) (θ : ℝ) : Fin n → ℝ :=
  Real.sin θ • x + Real.cos θ • y

/-- Derivative of `pathX x y` with respect to `θ`. -/
private def pathV (x y : Fin n → ℝ) (θ : ℝ) : Fin n → ℝ :=
  Real.cos θ • x - Real.sin θ • y

private lemma hasDerivAt_pathX (x y : Fin n → ℝ) (θ : ℝ) :
    HasDerivAt (pathX x y) (pathV x y θ) θ := by
  have h1 : HasDerivAt (fun s : ℝ => Real.sin s • x) (Real.cos θ • x) θ :=
    (Real.hasDerivAt_sin θ).smul_const x
  have h2 : HasDerivAt (fun s : ℝ => Real.cos s • y) ((-Real.sin θ) • y) θ :=
    (Real.hasDerivAt_cos θ).smul_const y
  refine (h1.add h2).congr_deriv ?_
  rw [neg_smul, ← sub_eq_add_neg]
  rfl

/-- Expanding the Fréchet derivative of `G` in the standard coordinate basis. -/
private lemma fderiv_apply_eq_sum (G : (Fin n → ℝ) → ℝ) (x v : Fin n → ℝ) :
    fderiv ℝ G x v = ∑ i, coordPartial G i x * v i := by
  have hv : v = ∑ i, v i • (Pi.single i 1 : Fin n → ℝ) := by
    ext j
    simp [Finset.sum_apply, Pi.single_apply]
  conv_lhs => rw [hv]
  rw [map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [(fderiv ℝ G x).map_smul, smul_eq_mul, mul_comm, coordPartial]

/-- Fundamental theorem of calculus along the trigonometric path from `y` to `x`. -/
private lemma path_ftc {G : (Fin n → ℝ) → ℝ} (hG : ContDiff ℝ 1 G) (x y : Fin n → ℝ) :
    ∫ θ in (0 : ℝ)..(Real.pi / 2), ∑ i, coordPartial G i (pathX x y θ) * pathV x y θ i =
      G x - G y := by
  have hderiv : ∀ θ ∈ Set.uIcc (0 : ℝ) (Real.pi / 2),
      HasDerivAt (fun s => G (pathX x y s))
        (∑ i, coordPartial G i (pathX x y θ) * pathV x y θ i) θ := by
    intro θ _
    have hcomp : HasDerivAt (G ∘ pathX x y) (fderiv ℝ G (pathX x y θ) (pathV x y θ)) θ :=
      (hG.differentiable one_ne_zero (pathX x y θ)).hasFDerivAt.comp_hasDerivAt θ
        (hasDerivAt_pathX x y θ)
    exact hcomp.congr_deriv (fderiv_apply_eq_sum G (pathX x y θ) (pathV x y θ))
  have hcontX : Continuous (pathX x y) :=
    (Real.continuous_sin.smul continuous_const).add (Real.continuous_cos.smul continuous_const)
  have hcontV : Continuous (pathV x y) :=
    (Real.continuous_cos.smul continuous_const).sub (Real.continuous_sin.smul continuous_const)
  have hcont : Continuous (fun θ => ∑ i, coordPartial G i (pathX x y θ) * pathV x y θ i) :=
    continuous_finsetSum _ fun i _ =>
      ((continuous_coordPartial hG i).comp hcontX).mul ((continuous_apply i).comp hcontV)
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv (hcont.intervalIntegrable _ _)
  have hpi : pathX x y (Real.pi / 2) = x := by
    simp [pathX, Real.sin_pi_div_two, Real.cos_pi_div_two]
  have h0 : pathX x y 0 = y := by
    simp [pathX, Real.sin_zero, Real.cos_zero]
  rw [hpi, h0] at hftc
  exact hftc

/-- Maurey–Pisier exponential bound on `G X - G Y` for independent `X, Y ~ stdPi n`. -/
private lemma integral_exp_sub_le_of_smooth {G : (Fin n → ℝ) → ℝ} (hG : ContDiff ℝ ∞ G)
    (hL : EuclLip K G) (t : ℝ) :
    ∫ p : (Fin n → ℝ) × (Fin n → ℝ), Real.exp (t * (G p.1 - G p.2)) ∂(stdPi n).prod (stdPi n) ≤
      Real.exp (Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8) := by
  have hG1 : ContDiff ℝ 1 G := hG.of_le (by exact_mod_cast le_top)
  have hpi : (0 : ℝ) < Real.pi / 2 := Real.pi_div_two_pos
  set s : ℝ := t * (Real.pi / 2)
  let φ : ℝ → (Fin n → ℝ) × (Fin n → ℝ) → ℝ := fun θ p =>
    ∑ i, coordPartial G i (pathX p.1 p.2 θ) * pathV p.1 p.2 θ i
  -- Joint continuity of `(θ, (x, y)) ↦ φ θ (x, y)` for measurability and interval integrability.
  have hcont_φ : Continuous (fun q : ℝ × ((Fin n → ℝ) × (Fin n → ℝ)) => φ q.1 q.2) := by
    have hX : Continuous (fun q : ℝ × ((Fin n → ℝ) × (Fin n → ℝ)) => pathX q.2.1 q.2.2 q.1) :=
      ((Real.continuous_sin.comp continuous_fst).smul (continuous_fst.comp continuous_snd)).add
        ((Real.continuous_cos.comp continuous_fst).smul (continuous_snd.comp continuous_snd))
    have hV : Continuous (fun q : ℝ × ((Fin n → ℝ) × (Fin n → ℝ)) => pathV q.2.1 q.2.2 q.1) :=
      ((Real.continuous_cos.comp continuous_fst).smul (continuous_fst.comp continuous_snd)).sub
        ((Real.continuous_sin.comp continuous_fst).smul (continuous_snd.comp continuous_snd))
    exact continuous_finsetSum _ fun i _ =>
      ((continuous_coordPartial hG1 i).comp hX).mul ((continuous_apply i).comp hV)
  -- Pointwise Jensen on `(0, π / 2]` along the trigonometric path.
  have hpt : ∀ p : (Fin n → ℝ) × (Fin n → ℝ),
      Real.exp (t * (G p.1 - G p.2)) ≤
        (Real.pi / 2)⁻¹ * ∫ θ in Set.Ioc (0 : ℝ) (Real.pi / 2), Real.exp (s * φ θ p) := by
    intro p
    have hcont_p : Continuous (fun θ : ℝ => s * φ θ p) :=
      continuous_const.mul (hcont_φ.comp (continuous_id.prodMk continuous_const))
    have hvol0 : volume (Set.Ioc (0 : ℝ) (Real.pi / 2)) ≠ 0 := by
      rw [Real.volume_Ioc, sub_zero]
      exact (ENNReal.ofReal_pos.2 hpi).ne'
    have hvoltop : volume (Set.Ioc (0 : ℝ) (Real.pi / 2)) ≠ ⊤ := by
      rw [Real.volume_Ioc]
      exact ENNReal.ofReal_ne_top
    have hj := convexOn_exp.map_set_average_le Real.continuous_exp.continuousOn isClosed_univ
      hvol0 hvoltop (Filter.Eventually.of_forall fun _ => Set.mem_univ _)
      hcont_p.integrableOn_Ioc (Real.continuous_exp.comp hcont_p).integrableOn_Ioc
    simp only [setAverage_eq, Real.volume_real_Ioc_of_le hpi.le, sub_zero, smul_eq_mul] at hj
    have havg : (Real.pi / 2)⁻¹ * ∫ θ in Set.Ioc (0 : ℝ) (Real.pi / 2), s * φ θ p =
        t * (G p.1 - G p.2) := by
      rw [integral_const_mul, ← intervalIntegral.integral_of_le hpi.le]
      dsimp only [φ, s]
      rw [path_ftc hG1 p.1 p.2]
      rw [show (Real.pi / 2)⁻¹ * (t * (Real.pi / 2) * (G p.1 - G p.2)) =
            ((Real.pi / 2)⁻¹ * (Real.pi / 2)) * (t * (G p.1 - G p.2)) by ring,
        inv_mul_cancel₀ hpi.ne', one_mul]
    rw [havg] at hj
    exact hj
  -- For fixed `θ`, rotation invariance and 1-d Gaussian MGFs bound the expectation by `exp (π² K² t² / 8)`.
  have hrot_le : ∀ θ : ℝ,
      ∫⁻ p, ENNReal.ofReal (Real.exp (s * φ θ p)) ∂(stdPi n).prod (stdPi n) ≤
        ENNReal.ofReal (Real.exp (Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8)) := by
    intro θ
    let ψ : (Fin n → ℝ) × (Fin n → ℝ) → ℝ := fun q =>
      Real.exp (s * ∑ i, coordPartial G i q.1 * q.2 i)
    have hcont_ψ : Continuous ψ :=
      Real.continuous_exp.comp (continuous_const.mul (continuous_finsetSum _ fun i _ =>
        ((continuous_coordPartial hG1 i).comp continuous_fst).mul
          ((continuous_apply i).comp continuous_snd)))
    have hmeas_ψ : Measurable (fun q => ENNReal.ofReal (ψ q)) :=
      ENNReal.continuous_ofReal.measurable.comp hcont_ψ.measurable
    have hcomp_eq : (fun p => ENNReal.ofReal (Real.exp (s * φ θ p))) =
        (fun p => ENNReal.ofReal (ψ (rot θ p))) := by
      funext p
      rfl
    have hswap : ∫⁻ p, ENNReal.ofReal (Real.exp (s * φ θ p)) ∂(stdPi n).prod (stdPi n) =
        ∫⁻ u, ∫⁻ v, ENNReal.ofReal (ψ (u, v)) ∂stdPi n ∂stdPi n := by
      rw [hcomp_eq, (rot_measurePreserving θ).lintegral_comp hmeas_ψ,
        lintegral_prod _ hmeas_ψ.aemeasurable]
    rw [hswap]
    -- Given `u`, `v ↦ exp (s ⟨∇G u, v⟩)` factorizes as a product of 1-d Gaussian MGFs.
    have hinner : ∀ u : Fin n → ℝ,
        ∫⁻ v, ENNReal.ofReal (ψ (u, v)) ∂stdPi n ≤
          ENNReal.ofReal (Real.exp (Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8)) := by
      intro u
      have hfac : ∀ v : Fin n → ℝ, ψ (u, v) = ∏ i, Real.exp ((s * coordPartial G i u) * v i) := by
        intro v
        dsimp only [ψ]
        rw [Finset.mul_sum, Real.exp_sum]
        refine Finset.prod_congr rfl fun i _ => ?_
        rw [mul_assoc]
      have hint_v : Integrable (fun v => ψ (u, v)) (stdPi n) := by
        simp_rw [hfac]
        exact Integrable.fintype_prod fun i => integrable_exp_mul_gaussianReal (s * coordPartial G i u)
      have heval : ∫ v, ψ (u, v) ∂stdPi n =
          Real.exp (s ^ 2 * (∑ i, coordPartial G i u ^ 2) / 2) := by
        simp_rw [hfac]
        change ∫ v, ∏ i, Real.exp ((s * coordPartial G i u) * v i)
          ∂(Measure.pi fun _ : Fin n => gaussianReal 0 1) = _
        rw [integral_fintype_prod_eq_prod
          (fun i (x : ℝ) => Real.exp ((s * coordPartial G i u) * x))]
        have h1d : ∀ i : Fin n,
            ∫ x, Real.exp ((s * coordPartial G i u) * x) ∂gaussianReal 0 1 =
              Real.exp ((s * coordPartial G i u) ^ 2 / 2) := by
          intro i
          have hm := congr_fun (mgf_fun_id_gaussianReal (μ := 0) (v := 1)) (s * coordPartial G i u)
          simpa only [mgf, zero_mul, zero_add, NNReal.coe_one, one_mul] using hm
        simp_rw [h1d, ← Real.exp_sum]
        congr 1
        rw [← Finset.sum_div, Finset.mul_sum]
        congr 1
        refine Finset.sum_congr rfl fun i _ => ?_
        ring
      rw [← ofReal_integral_eq_lintegral_ofReal hint_v
          (Filter.Eventually.of_forall fun _ => Real.exp_nonneg _), heval]
      refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
      have hgrad : ∑ i, coordPartial G i u ^ 2 ≤ K ^ 2 :=
        euclLip_gradient_bound hL (hG1.differentiable one_ne_zero u)
      calc s ^ 2 * (∑ i, coordPartial G i u ^ 2) / 2
          ≤ s ^ 2 * K ^ 2 / 2 := by gcongr
        _ = Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8 := by
            dsimp only [s]
            ring
    calc ∫⁻ u, ∫⁻ v, ENNReal.ofReal (ψ (u, v)) ∂stdPi n ∂stdPi n
        ≤ ∫⁻ _, ENNReal.ofReal (Real.exp (Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8)) ∂stdPi n :=
          lintegral_mono hinner
      _ = ENNReal.ofReal (Real.exp (Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8)) := by
          rw [lintegral_const, measure_univ, mul_one]
  -- Integrate the pointwise Jensen bound over `(X, Y)` and swap the integrals by Tonelli.
  have hint_lhs : Integrable (fun p : (Fin n → ℝ) × (Fin n → ℝ) => Real.exp (t * (G p.1 - G p.2)))
      ((stdPi n).prod (stdPi n)) := by
    have hprod : Integrable
        (fun p : (Fin n → ℝ) × (Fin n → ℝ) => Real.exp (t * G p.1) * Real.exp ((-t) * G p.2))
        ((stdPi n).prod (stdPi n)) :=
      (integrable_exp_mul_of_euclLip hL t).mul_prod (integrable_exp_mul_of_euclLip hL (-t))
    refine hprod.congr (Filter.Eventually.of_forall fun p => ?_)
    rw [← Real.exp_add]
    congr 1
    ring
  have hmeas_int : AEMeasurable
      (Function.uncurry fun (p : (Fin n → ℝ) × (Fin n → ℝ)) (θ : ℝ) =>
        ENNReal.ofReal (Real.exp (s * φ θ p)))
      (((stdPi n).prod (stdPi n)).prod (volume.restrict (Set.Ioc (0 : ℝ) (Real.pi / 2)))) :=
    (ENNReal.continuous_ofReal.comp (Real.continuous_exp.comp
      (continuous_const.mul (hcont_φ.comp continuous_swap)))).measurable.aemeasurable
  have htonelli :
      ENNReal.ofReal (∫ p, Real.exp (t * (G p.1 - G p.2)) ∂(stdPi n).prod (stdPi n)) ≤
        ENNReal.ofReal (Real.exp (Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8)) := by
    rw [ofReal_integral_eq_lintegral_ofReal hint_lhs
      (Filter.Eventually.of_forall fun _ => Real.exp_nonneg _)]
    calc ∫⁻ p, ENNReal.ofReal (Real.exp (t * (G p.1 - G p.2))) ∂(stdPi n).prod (stdPi n)
        ≤ ∫⁻ p, ENNReal.ofReal ((Real.pi / 2)⁻¹ *
            ∫ θ in Set.Ioc (0 : ℝ) (Real.pi / 2), Real.exp (s * φ θ p))
            ∂(stdPi n).prod (stdPi n) :=
          lintegral_mono fun p => ENNReal.ofReal_le_ofReal (hpt p)
      _ = ∫⁻ p, ENNReal.ofReal (Real.pi / 2)⁻¹ *
            ∫⁻ θ in Set.Ioc (0 : ℝ) (Real.pi / 2), ENNReal.ofReal (Real.exp (s * φ θ p))
            ∂(stdPi n).prod (stdPi n) := by
          refine lintegral_congr fun p => ?_
          have hcont_p : Continuous (fun θ : ℝ => Real.exp (s * φ θ p)) :=
            Real.continuous_exp.comp (continuous_const.mul
              (hcont_φ.comp (continuous_id.prodMk continuous_const)))
          rw [ENNReal.ofReal_mul (inv_nonneg.2 hpi.le),
            ofReal_integral_eq_lintegral_ofReal hcont_p.integrableOn_Ioc
              (Filter.Eventually.of_forall fun _ => Real.exp_nonneg _)]
      _ = ENNReal.ofReal (Real.pi / 2)⁻¹ *
            ∫⁻ p, ∫⁻ θ in Set.Ioc (0 : ℝ) (Real.pi / 2), ENNReal.ofReal (Real.exp (s * φ θ p))
            ∂(stdPi n).prod (stdPi n) :=
          lintegral_const_mul' _ _ ENNReal.ofReal_ne_top
      _ = ENNReal.ofReal (Real.pi / 2)⁻¹ *
            ∫⁻ θ in Set.Ioc (0 : ℝ) (Real.pi / 2),
              ∫⁻ p, ENNReal.ofReal (Real.exp (s * φ θ p)) ∂(stdPi n).prod (stdPi n) := by
          rw [lintegral_lintegral_swap hmeas_int]
      _ ≤ ENNReal.ofReal (Real.pi / 2)⁻¹ *
            ∫⁻ _ in Set.Ioc (0 : ℝ) (Real.pi / 2),
              ENNReal.ofReal (Real.exp (Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8)) := by
          gcongr
          exact hrot_le _
      _ = ENNReal.ofReal (Real.pi / 2)⁻¹ *
            (ENNReal.ofReal (Real.exp (Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8)) *
              ENNReal.ofReal (Real.pi / 2)) := by
          rw [setLIntegral_const, Real.volume_Ioc, sub_zero]
      _ = ENNReal.ofReal (Real.exp (Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8)) := by
          rw [mul_comm (ENNReal.ofReal (Real.exp _)), ← mul_assoc,
            ← ENNReal.ofReal_mul (inv_nonneg.2 hpi.le), inv_mul_cancel₀ hpi.ne',
            ENNReal.ofReal_one, one_mul]
  exact (ENNReal.ofReal_le_ofReal_iff (Real.exp_nonneg _)).1 htonelli

/-- Maurey–Pisier for smooth Euclidean `K`-Lipschitz `G`. -/
theorem integral_exp_centered_le_of_smooth {G : (Fin n → ℝ) → ℝ} (hG : ContDiff ℝ ∞ G) (hL : EuclLip K G) (t : ℝ) :
    ∫ x, Real.exp (t * (G x - ∫ y, G y ∂stdPi n)) ∂stdPi n ≤ Real.exp (Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8) := by
  set m : ℝ := ∫ y, G y ∂stdPi n
  have hGint : Integrable G (stdPi n) := (hL.memLp 1 (by simp)).integrable le_rfl
  -- Jensen in `Y` gives `exp (-t * E G) ≤ E exp (-t * G)`.
  have hY : Real.exp ((-t) * m) ≤ ∫ y, Real.exp ((-t) * G y) ∂stdPi n := by
    have hj := convexOn_exp.map_integral_le Real.continuous_exp.continuousOn isClosed_univ
      (Filter.Eventually.of_forall fun _ => Set.mem_univ _) (hGint.const_mul (-t))
      (integrable_exp_mul_of_euclLip hL (-t))
    rwa [integral_const_mul] at hj
  have hfactor : ∫ x, Real.exp (t * (G x - m)) ∂stdPi n =
      (∫ x, Real.exp (t * G x) ∂stdPi n) * Real.exp ((-t) * m) := by
    rw [← integral_mul_const]
    refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
    rw [← Real.exp_add]
    congr 1
    ring
  have hprod : (∫ x, Real.exp (t * G x) ∂stdPi n) * (∫ y, Real.exp ((-t) * G y) ∂stdPi n) =
      ∫ p : (Fin n → ℝ) × (Fin n → ℝ), Real.exp (t * (G p.1 - G p.2)) ∂(stdPi n).prod (stdPi n) := by
    rw [← integral_prod_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun p => ?_)
    rw [← Real.exp_add]
    congr 1
    ring
  calc ∫ x, Real.exp (t * (G x - m)) ∂stdPi n
      = (∫ x, Real.exp (t * G x) ∂stdPi n) * Real.exp ((-t) * m) := hfactor
    _ ≤ (∫ x, Real.exp (t * G x) ∂stdPi n) * (∫ y, Real.exp ((-t) * G y) ∂stdPi n) :=
        mul_le_mul_of_nonneg_left hY (integral_nonneg fun _ => Real.exp_nonneg _)
    _ = ∫ p : (Fin n → ℝ) × (Fin n → ℝ), Real.exp (t * (G p.1 - G p.2)) ∂(stdPi n).prod (stdPi n) := hprod
    _ ≤ Real.exp (Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8) := integral_exp_sub_le_of_smooth hG hL t

private lemma exists_pos_lt {f : ℝ → ℝ} (hf : Continuous f) {b : ℝ} (h : f 0 < b) :
    ∃ η > 0, f η < b :=
  ((hf.tendsto 0).eventually (gt_mem_nhds h)).exists_gt

/-- **Gaussian concentration**: a Euclidean `K`-Lipschitz `F` is sub-Gaussian around its mean with variance proxy
    `π² K² / 4`, independent of dimension. -/
theorem hasSubgaussianMGF_of_euclLip {F : (Fin n → ℝ) → ℝ} (hF : EuclLip K F) :
    HasSubgaussianMGF (fun x => F x - ∫ y, F y ∂stdPi n) (Real.pi ^ 2 * K ^ 2 / 4).toNNReal (stdPi n) := by
  set mF : ℝ := ∫ y, F y ∂stdPi n
  have hFint : Integrable F (stdPi n) := (hF.memLp 1 (by simp)).integrable le_rfl
  refine ⟨fun t => integrable_exp_mul_of_euclLip (hF.sub_const mF) t, fun t => ?_⟩
  have hc : (((Real.pi ^ 2 * K ^ 2 / 4).toNNReal : ℝ) * t ^ 2 / 2) =
      Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8 := by
    rw [Real.coe_toNNReal _ (by positivity)]
    ring
  rw [mgf, hc]
  -- Pass from smooth mollifications `G` to `F` by letting the uniform error `ε → 0`.
  set M : ℝ := Real.exp (Real.pi ^ 2 * K ^ 2 * t ^ 2 / 8)
  refine le_of_forall_pos_le_add fun δ hδ => ?_
  have hcont_ε : Continuous (fun ε : ℝ => Real.exp (2 * |t| * ε) * M) :=
    (Real.continuous_exp.comp (continuous_const.mul continuous_id)).mul continuous_const
  have h0 : Real.exp (2 * |t| * 0) * M < M + δ := by
    rw [mul_zero, Real.exp_zero, one_mul]
    linarith
  obtain ⟨ε, hε, hεlt⟩ := exists_pos_lt hcont_ε h0
  obtain ⟨G, hG, hL, hGF⟩ := exists_smooth_euclLip hF hε
  set mG : ℝ := ∫ y, G y ∂stdPi n
  have hGint : Integrable G (stdPi n) := (hL.memLp 1 (by simp)).integrable le_rfl
  have hm : |mF - mG| ≤ ε := by
    have h := norm_integral_le_of_norm_le_const (μ := stdPi n) (f := fun x => F x - G x) (C := ε)
      (Filter.Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_sub_comm]
        exact hGF x)
    rw [integral_sub hFint hGint, Real.norm_eq_abs, probReal_univ, mul_one] at h
    exact h
  have hpt : ∀ x, Real.exp (t * (F x - mF)) ≤
      Real.exp (2 * |t| * ε) * Real.exp (t * (G x - mG)) := by
    intro x
    rw [← Real.exp_add]
    refine Real.exp_le_exp.2 ?_
    have hdiff : |(F x - mF) - (G x - mG)| ≤ 2 * ε := by
      have h1 : (F x - mF) - (G x - mG) = (F x - G x) + (mG - mF) := by ring
      rw [h1]
      have h2 := hGF x
      rw [abs_sub_comm] at h2
      have h3 : |mG - mF| ≤ ε := by
        rw [abs_sub_comm]
        exact hm
      calc |(F x - G x) + (mG - mF)| ≤ |F x - G x| + |mG - mF| := abs_add_le _ _
        _ ≤ ε + ε := add_le_add h2 h3
        _ = 2 * ε := by ring
    have hmul : t * ((F x - mF) - (G x - mG)) ≤ 2 * |t| * ε := by
      calc t * ((F x - mF) - (G x - mG))
          ≤ |t * ((F x - mF) - (G x - mG))| := le_abs_self _
        _ = |t| * |(F x - mF) - (G x - mG)| := abs_mul _ _
        _ ≤ |t| * (2 * ε) := mul_le_mul_of_nonneg_left hdiff (abs_nonneg t)
        _ = 2 * |t| * ε := by ring
    rw [mul_sub] at hmul
    linarith
  have hGm : ∫ x, Real.exp (t * (G x - mG)) ∂stdPi n ≤ M :=
    integral_exp_centered_le_of_smooth hG hL t
  calc ∫ x, Real.exp (t * (F x - mF)) ∂stdPi n
      ≤ ∫ x, Real.exp (2 * |t| * ε) * Real.exp (t * (G x - mG)) ∂stdPi n :=
        integral_mono (integrable_exp_mul_of_euclLip (hF.sub_const mF) t)
          ((integrable_exp_mul_of_euclLip (hL.sub_const mG) t).const_mul _) hpt
    _ = Real.exp (2 * |t| * ε) * ∫ x, Real.exp (t * (G x - mG)) ∂stdPi n :=
        integral_const_mul _ _
    _ ≤ Real.exp (2 * |t| * ε) * M :=
        mul_le_mul_of_nonneg_left hGm (Real.exp_nonneg _)
    _ ≤ M + δ := hεlt.le

/-- Two-sided Gaussian tail of a Euclidean `K`-Lipschitz function, `K > 0`. -/
theorem euclLip_tail {F : (Fin n → ℝ) → ℝ} (hF : EuclLip K F) (hK : 0 < K) {u : ℝ} (hu : 0 ≤ u) :
    stdPi n {x | u ≤ |F x - ∫ y, F y ∂stdPi n|} ≤
      ENNReal.ofReal (2 * Real.exp (-(2 * u ^ 2 / (Real.pi ^ 2 * K ^ 2)))) := by
  set X : (Fin n → ℝ) → ℝ := fun x => F x - ∫ y, F y ∂stdPi n
  set c : ℝ≥0 := (Real.pi ^ 2 * K ^ 2 / 4).toNNReal
  have hsg : HasSubgaussianMGF X c (stdPi n) := hasSubgaussianMGF_of_euclLip hF
  -- Combine right-tail Chernoff bounds for `X` and `-X`.
  have hsub : {x | u ≤ |X x|} ⊆ {x | u ≤ X x} ∪ {x | u ≤ (-X) x} := by
    intro x hx
    simp only [Set.mem_setOf_eq, Set.mem_union, Pi.neg_apply] at hx ⊢
    rcases le_total 0 (X x) with h0 | h0
    · left
      rwa [abs_of_nonneg h0] at hx
    · right
      rwa [abs_of_nonpos h0] at hx
  have hpos : (stdPi n).real {x | u ≤ X x} ≤ Real.exp (-u ^ 2 / (2 * (c : ℝ))) :=
    hsg.measure_ge_le hu
  have hneg : (stdPi n).real {x | u ≤ (-X) x} ≤ Real.exp (-u ^ 2 / (2 * (c : ℝ))) :=
    hsg.neg.measure_ge_le hu
  have hreal : (stdPi n).real {x | u ≤ |X x|} ≤ 2 * Real.exp (-u ^ 2 / (2 * (c : ℝ))) := by
    calc (stdPi n).real {x | u ≤ |X x|}
        ≤ (stdPi n).real ({x | u ≤ X x} ∪ {x | u ≤ (-X) x}) :=
          measureReal_mono hsub (measure_ne_top _ _)
      _ ≤ (stdPi n).real {x | u ≤ X x} + (stdPi n).real {x | u ≤ (-X) x} :=
          measureReal_union_le _ _
      _ ≤ Real.exp (-u ^ 2 / (2 * (c : ℝ))) + Real.exp (-u ^ 2 / (2 * (c : ℝ))) :=
          add_le_add hpos hneg
      _ = 2 * Real.exp (-u ^ 2 / (2 * (c : ℝ))) := by ring
  have hc : (c : ℝ) = Real.pi ^ 2 * K ^ 2 / 4 := Real.coe_toNNReal _ (by positivity)
  have hexp : -u ^ 2 / (2 * (c : ℝ)) = -(2 * u ^ 2 / (Real.pi ^ 2 * K ^ 2)) := by
    rw [hc, neg_div]
    congr 1
    rw [div_eq_div_iff (by positivity) (by positivity)]
    ring
  rw [hexp] at hreal
  rw [← ofReal_measureReal (measure_ne_top (stdPi n) {x | u ≤ |X x|})]
  exact ENNReal.ofReal_le_ofReal hreal

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {f : E → ℝ}

/-- The point of `E` with coordinates `x` in the standard orthonormal basis; `stdGaussian E` is `stdPi` mapped
by it. -/
private def coords (x : Fin (Module.finrank ℝ E) → ℝ) : E :=
  ∑ i, x i • stdOrthonormalBasis ℝ E i

private lemma measurable_coords : Measurable (coords (E := E)) := by
  unfold coords
  fun_prop

private lemma integral_stdGaussian {g : E → ℝ} (hg : Continuous g) :
    ∫ x, g x ∂stdGaussian E = ∫ x, g (coords x) ∂stdPi (Module.finrank ℝ E) :=
  integral_map measurable_coords.aemeasurable hg.aestronglyMeasurable

omit [MeasurableSpace E] [BorelSpace E] in
/-- A `K`-Lipschitz function of `E` is Euclidean `K`-Lipschitz in orthonormal coordinates. -/
private lemma euclLip_comp {K : ℝ≥0} (hf : LipschitzWith K f) : EuclLip (K : ℝ) (f ∘ coords) := by
  intro x y
  have hn : ‖coords x - coords y‖ ^ 2 = ∑ i, (x i - y i) ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, coords, coords, ← Finset.sum_sub_distrib]
    simp_rw [← sub_smul]
    rw [(stdOrthonormalBasis ℝ E).orthonormal.inner_sum]
    simp [sq]
  rw [← Real.dist_eq, ← hn, Real.sqrt_sq (norm_nonneg _), ← dist_eq_norm]
  exact hf.dist_le_mul _ _

/-- The Gaussian tail of a `K`-Lipschitz function under `stdGaussian E`, `K > 0`. -/
theorem lipschitzWith_tail {K : ℝ≥0} (hf : LipschitzWith K f) (hK : 0 < K) {u : ℝ} (hu : 0 ≤ u) :
    stdGaussian E {x | u ≤ |f x - ∫ y, f y ∂stdGaussian E|} ≤
      ENNReal.ofReal (2 * Real.exp (-(2 * u ^ 2 / (Real.pi ^ 2 * (K : ℝ) ^ 2)))) := by
  have hm : ∫ y, f y ∂stdGaussian E = ∫ y, (f ∘ coords) y ∂stdPi (Module.finrank ℝ E) :=
    integral_stdGaussian hf.continuous
  rw [hm]
  have hset : MeasurableSet
      {x : E | u ≤ |f x - ∫ y, (f ∘ coords) y ∂stdPi (Module.finrank ℝ E)|} :=
    measurableSet_le measurable_const
      ((hf.continuous.sub continuous_const).abs.measurable)
  -- Pull the tail event back along `coords` to apply `euclLip_tail`.
  have hmeas : stdGaussian E {x | u ≤ |f x - ∫ y, (f ∘ coords) y ∂stdPi (Module.finrank ℝ E)|} =
      stdPi (Module.finrank ℝ E)
        {x | u ≤ |(f ∘ coords) x - ∫ y, (f ∘ coords) y ∂stdPi (Module.finrank ℝ E)|} := by
    rw [show stdGaussian E = (stdPi (Module.finrank ℝ E)).map coords from rfl,
      Measure.map_apply measurable_coords hset]
    rfl
  rw [hmeas]
  exact euclLip_tail (euclLip_comp hf) (NNReal.coe_pos.2 hK) hu

end TensorEngine.Poincare
