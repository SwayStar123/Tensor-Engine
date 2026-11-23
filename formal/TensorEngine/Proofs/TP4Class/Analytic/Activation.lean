import TensorEngine.Proofs.TP4Class.Analytic.Observables
import TensorEngine.Proofs.ActLower.Gaussian
import TensorEngine.Proofs.Gelu.Cdf
import TensorEngine.Proofs.Programs.General.X.MlpTanh
import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Analysis.Calculus.IteratedDeriv.Defs
import Mathlib.MeasureTheory.Integral.DominatedConvergence

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory ProbabilityTheory
open Programs.GenX (Lip)
open scoped Topology

/-- Gaussian-smoothed ReLU from defn:gelu [MP:13–15]. -/
def sigmaGelu (σ x : ℝ) : ℝ :=
  x * Ops.normCdf (Real.sqrt 2 * x / σ) +
    σ * Real.exp (-(x / σ) ^ 2) / (2 * Real.sqrt Real.pi)

/-- Eventual membership means tanh and every sufficiently small positive σ [TP4:610–616]. -/
def paperActivations : Filter (ℝ → ℝ) :=
  pure Real.tanh ⊔ Filter.map sigmaGelu (𝓝[>] (0 : ℝ))

/-- The Gaussian CDF in the derivative of the smoothed ReLU. -/
private def geluSlope (σ x : ℝ) : ℝ := Ops.normCdf (Real.sqrt 2 * x / σ)

/-- The density in the derivative of the Gaussian CDF at smoothing scale σ. -/
private def geluDensity (σ x : ℝ) : ℝ :=
  Real.exp (-(x / σ) ^ 2) / (σ * Real.sqrt Real.pi)

/-- The derivative of the rescaled CDF includes the scale factor of its density. -/
private lemma hasDerivAt_geluSlope {σ : ℝ} (hσ : 0 < σ) (x : ℝ) :
    HasDerivAt (geluSlope σ) (geluDensity σ x) x := by
  have harg : HasDerivAt (fun y : ℝ => Real.sqrt 2 * y / σ) (Real.sqrt 2 / σ) x := by
    simpa only [mul_one] using ((hasDerivAt_id' x).const_mul (Real.sqrt 2)).div_const σ
  have h := (Gelu.hasDerivAt_normCdf (Real.sqrt 2 * x / σ)).comp x harg
  change HasDerivAt (Ops.normCdf ∘ (fun y : ℝ => Real.sqrt 2 * y / σ)) _ x
  refine h.congr_deriv ?_
  have h₂ : 0 < Real.sqrt 2 := by positivity
  have hπ : 0 < Real.sqrt Real.pi := Real.sqrt_pos.mpr Real.pi_pos
  have hpow : -(Real.sqrt 2 * x / σ) ^ 2 / 2 = -(x / σ) ^ 2 := by
    rw [mul_div_assoc, mul_pow, Real.sq_sqrt (by norm_num : 0 ≤ (2 : ℝ))]
    ring
  rw [Ops.normPdf, hpow, Real.sqrt_mul (by norm_num : 0 ≤ (2 : ℝ)), geluDensity]
  field_simp [hσ.ne', h₂.ne', hπ.ne'] <;> ring

/-- The product-rule terms from differentiating the Gaussian correction cancel. -/
private lemma hasDerivAt_sigmaGelu {σ : ℝ} (hσ : 0 < σ) (x : ℝ) :
    HasDerivAt (sigmaGelu σ) (geluSlope σ x) x := by
  have hExp := ((((hasDerivAt_id' x).div_const σ).pow 2).neg.exp)
  have h := ((hasDerivAt_id' x).mul (hasDerivAt_geluSlope hσ x)).add
    ((hExp.const_mul σ).div_const (2 * Real.sqrt Real.pi))
  refine h.congr_deriv ?_
  have hπ : 0 < Real.sqrt Real.pi := Real.sqrt_pos.mpr Real.pi_pos
  simp only [one_mul, id, Pi.neg_apply, Pi.pow_apply, geluDensity]
  norm_num only [pow_one, Nat.cast_ofNat]
  field_simp [hσ.ne', hπ.ne']
  ring

/-- The rescaled density is largest at the origin. -/
private lemma geluDensity_le {σ : ℝ} (hσ : 0 < σ) (x : ℝ) :
    |geluDensity σ x| ≤ 1 / (σ * Real.sqrt Real.pi) := by
  have hden : 0 < σ * Real.sqrt Real.pi := by positivity
  rw [geluDensity, abs_of_nonneg (div_nonneg (Real.exp_pos _).le hden.le)]
  apply div_le_div_of_nonneg_right _ hden.le
  rw [← Real.exp_zero]
  exact Real.exp_le_exp.mpr (neg_nonpos.mpr (sq_nonneg _))

/-- Lipschitz bounds for the two maps supply the pseudo-Lipschitz hypotheses. -/
private lemma smooth_of_lip {f : ℝ → ℝ} (hf : Differentiable ℝ f)
    (h : Lip f) (h' : Lip (deriv f)) : Smooth f := by
  refine ⟨hf, fun g hg => ?_⟩
  rcases (show g = f ∨ g = deriv f by simpa only [Set.mem_insert_iff, Set.mem_singleton_iff] using hg)
    with rfl | rfl
  · exact ((Programs.GenX.plx_coord (0 : Fin 1)).comp h).pl
  · exact ((Programs.GenX.plx_coord (0 : Fin 1)).comp h').pl

theorem smooth_paper : ∀ᶠ φ in paperActivations, Smooth φ := by
  rw [paperActivations, Filter.eventually_sup, Filter.eventually_pure]
  constructor
  · refine smooth_of_lip (fun x => (Programs.GenX.hasDerivAt_tanh x).differentiableAt)
      Programs.GenX.lip_tanh ?_
    rw [funext fun x => (Programs.GenX.hasDerivAt_tanh x).deriv]
    exact Programs.GenX.lip_dtanh
  · change ∀ᶠ σ in 𝓝[>] (0 : ℝ), Smooth (sigmaGelu σ)
    filter_upwards [eventually_mem_nhdsWithin (a := (0 : ℝ)) (s := Set.Ioi 0)] with σ hσ
    change 0 < σ at hσ
    refine smooth_of_lip (fun x => (hasDerivAt_sigmaGelu hσ x).differentiableAt) ?_ ?_
    · exact Programs.GenX.lip_of_deriv (hasDerivAt_sigmaGelu hσ) zero_le_one fun x => by
        change |Ops.normCdf _| ≤ 1
        rw [abs_of_nonneg (Gelu.normCdf_nonneg _)]
        exact Gelu.normCdf_le_one _
    · rw [funext fun x => (hasDerivAt_sigmaGelu hσ x).deriv]
      exact Programs.GenX.lip_of_deriv (hasDerivAt_geluSlope hσ)
        (by positivity) (geluDensity_le hσ)

/-- A2 and A4 for the two source activations [MP:251–253, 299–301]. -/
theorem activation_witnesses : ∀ᶠ φ in paperActivations, (∃ x, φ x ≠ 0) ∧ ∃ x, deriv φ x ≠ 0 := by
  rw [paperActivations, Filter.eventually_sup, Filter.eventually_pure]
  constructor
  · exact ⟨Programs.GenX.tanh_ne_zero_somewhere, by
      rw [funext fun x => (Programs.GenX.hasDerivAt_tanh x).deriv]
      exact Programs.GenX.dtanh_ne_zero_somewhere⟩
  · change ∀ᶠ σ in 𝓝[>] (0 : ℝ), (∃ x, sigmaGelu σ x ≠ 0) ∧ ∃ x, deriv (sigmaGelu σ) x ≠ 0
    filter_upwards [eventually_mem_nhdsWithin (a := (0 : ℝ)) (s := Set.Ioi 0)] with σ hσ
    have hσ' : 0 < σ := hσ
    refine ⟨⟨1, ?_⟩, ⟨1, ?_⟩⟩
    · unfold sigmaGelu
      rw [one_mul]
      exact (add_pos_of_pos_of_nonneg (Gelu.normCdf_pos _) (by positivity)).ne'
    · rw [(hasDerivAt_sigmaGelu hσ' 1).deriv]
      exact (Gelu.normCdf_pos _).ne'

/-- The slope inherits continuity from the Gaussian CDF. -/
private lemma continuous_geluSlope (σ : ℝ) : Continuous (geluSlope σ) :=
  Gelu.continuous_normCdf.comp (by fun_prop : Continuous (fun x : ℝ => Real.sqrt 2 * x / σ))

/-- Powers of the Gaussian CDF are bounded by one. -/
private lemma geluSlope_pow_norm_le (σ x : ℝ) (k : ℕ) : ‖geluSlope σ x ^ k‖ ≤ 1 := by
  have h : 0 ≤ geluSlope σ x := Gelu.normCdf_nonneg _
  rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg h _)]
  exact pow_le_one₀ h (Gelu.normCdf_le_one _)

/-- Any positive power converges to the same ReLU gate off the origin. -/
private lemma geluSlope_pow_limit {x : ℝ} (hx : x ≠ 0) {k : ℕ} (hk : k ≠ 0) :
    Tendsto (fun σ => geluSlope σ x ^ k) (𝓝[>] 0) (𝓝 (Ops.reluVjp 1 x ^ 2)) := by
  rw [ActLower.reluVjp_one_sq]
  by_cases hx' : 0 < x
  · have hpos : 0 < Real.sqrt 2 * x := mul_pos (by positivity) hx'
    have harg : Tendsto (fun σ : ℝ => Real.sqrt 2 * x / σ) (𝓝[>] 0) atTop := by
      simpa only [div_eq_mul_inv] using
        (tendsto_const_mul_atTop_of_pos hpos).2 (tendsto_inv_nhdsGT_zero (𝕜 := ℝ))
    have hslope : Tendsto (fun σ => geluSlope σ x) (𝓝[>] 0) (𝓝 1) :=
      Gelu.tendsto_normCdf_atTop.comp harg
    simpa only [if_pos hx', one_pow] using hslope.pow k
  · have hneg : Real.sqrt 2 * x < 0 := mul_neg_of_pos_of_neg (by positivity)
      (lt_of_le_of_ne (le_of_not_gt hx') hx)
    have harg : Tendsto (fun σ : ℝ => Real.sqrt 2 * x / σ) (𝓝[>] 0) atBot := by
      simpa only [div_eq_mul_inv] using
        (tendsto_const_mul_atBot_of_neg hneg).2 (tendsto_inv_nhdsGT_zero (𝕜 := ℝ))
    have hslope : Tendsto (fun σ => geluSlope σ x) (𝓝[>] 0) (𝓝 0) :=
      Gelu.tendsto_normCdf_atBot.comp harg
    simpa only [if_neg hx', zero_pow hk] using hslope.pow k

/-- Positive Gaussian variance makes the origin null. -/
private lemma gaussian_ae_ne_zero (v : NNReal) (hv : 0 < v) :
    ∀ᵐ x ∂(gaussianReal 0 v), x ≠ (0 : ℝ) := by
  haveI := nullSingletonClass_gaussianReal (μ := 0) hv.ne'
  have h0 : gaussianReal 0 v {0} = 0 := measure_singleton 0
  filter_upwards [measure_eq_zero_iff_ae_notMem.mp h0] with x hx
  simpa only [Set.mem_singleton_iff] using hx

/-- The Gaussian average of the limiting gate is its half-space probability. -/
private lemma tendsto_gaussAvg_geluSlope_pow (v : NNReal) (hv : 0 < v) {k : ℕ} (hk : k ≠ 0) :
    Tendsto (fun σ => Limits.gaussAvg (fun x => geluSlope σ x ^ k) v) (𝓝[>] 0) (𝓝 (1 / 2)) := by
  have h := tendsto_integral_filter_of_dominated_convergence (μ := gaussianReal 0 v)
    (F := fun σ x => geluSlope σ x ^ k) (f := fun x => Ops.reluVjp 1 x ^ 2)
    (fun _ => (1 : ℝ))
    (Eventually.of_forall fun σ => ((continuous_geluSlope σ).pow k).aestronglyMeasurable)
    (Eventually.of_forall fun σ => ae_of_all _ fun x => geluSlope_pow_norm_le σ x k)
    (integrable_const _) ((gaussian_ae_ne_zero v hv).mono fun _ hx => geluSlope_pow_limit hx hk)
  simpa only [Limits.gaussAvg, ActLower.gauss_reluVjp_sq v hv.ne'] using h

/-- The mixed second-derivative term, optionally multiplied by a slope power. -/
private def geluCross (σ : ℝ) (k : ℕ) (x : ℝ) : ℝ :=
  sigmaGelu σ x * geluDensity σ x * geluSlope σ x ^ k

/-- The residual exponential factor never exceeds one. -/
private lemma geluTail_le_one (y : ℝ) : Real.exp (-y ^ 2 / 2) ≤ 1 := by
  rw [← Real.exp_zero]
  exact Real.exp_le_exp.mpr (by nlinarith [sq_nonneg y])

/-- The mixed term is uniformly bounded by a Gaussian tail in the rescaled coordinate. -/
private lemma geluCross_tail_bound {σ : ℝ} (hσ : 0 < σ) (k : ℕ) (x : ℝ) :
    ‖geluCross σ k x‖ ≤
      (1 / Real.sqrt Real.pi + 1 / (2 * Real.pi)) * Real.exp (-(x / σ) ^ 2 / 2) := by
  let y := x / σ
  let q := Real.exp (-y ^ 2 / 2)
  let p := Real.sqrt Real.pi
  have hq : 0 < q := Real.exp_pos _
  have hq₁ : q ≤ 1 := geluTail_le_one y
  have hp : 0 < p := Real.sqrt_pos.mpr Real.pi_pos
  have hp_sq : p ^ 2 = Real.pi := Real.sq_sqrt Real.pi_pos.le
  have hF : 0 ≤ geluSlope σ x := Gelu.normCdf_nonneg _
  have hF₁ : geluSlope σ x ≤ 1 := Gelu.normCdf_le_one _
  have hyq : |y| * q ≤ 1 := by
    calc
      |y| * q ≤ Real.exp (-1 / 2) := by
        simpa only [q, sq_abs] using Gelu.mul_exp_neg_sq_le |y|
      _ ≤ 1 := by
        simpa only [Real.exp_zero] using
          Real.exp_le_exp.mpr (by norm_num : (-1 / 2 : ℝ) ≤ 0)
  have hExp : Real.exp (-(x / σ) ^ 2) = q * q := by
    change Real.exp (-y ^ 2) = Real.exp (-y ^ 2 / 2) * Real.exp (-y ^ 2 / 2)
    rw [← Real.exp_add]
    congr 1 <;> ring
  have hprod : sigmaGelu σ x * geluDensity σ x =
      q * ((y * q) * geluSlope σ x / p + q ^ 3 / (2 * p ^ 2)) := by
    change (x * geluSlope σ x + σ * Real.exp (-(x / σ) ^ 2) / (2 * p)) *
      (Real.exp (-(x / σ) ^ 2) / (σ * p)) = _
    rw [hExp]
    dsimp only [y]
    field_simp [hσ.ne', hp.ne'] <;> ring
  have hleft : |(y * q) * geluSlope σ x / p| ≤ 1 / p := by
    simp only [abs_div, abs_mul, abs_of_pos hp, abs_of_pos hq, abs_of_nonneg hF]
    apply div_le_div_of_nonneg_right _ hp.le
    exact (mul_le_of_le_one_right (mul_nonneg (abs_nonneg y) hq.le) hF₁).trans hyq
  have hright : |q ^ 3 / (2 * p ^ 2)| ≤ 1 / (2 * Real.pi) := by
    rw [abs_of_nonneg (div_nonneg (pow_nonneg hq.le _) (by positivity)), hp_sq]
    exact div_le_div_of_nonneg_right (pow_le_one₀ hq.le hq₁) (by positivity)
  have hsum : |(y * q) * geluSlope σ x / p + q ^ 3 / (2 * p ^ 2)| ≤
      1 / p + 1 / (2 * Real.pi) := (abs_add_le _ _).trans (add_le_add hleft hright)
  rw [geluCross, hprod, Real.norm_eq_abs]
  simp only [abs_mul, abs_of_pos hq, abs_of_nonneg (pow_nonneg hF k)]
  calc
    _ ≤ q * |(y * q) * geluSlope σ x / p + q ^ 3 / (2 * p ^ 2)| :=
      mul_le_of_le_one_right (mul_nonneg hq.le (abs_nonneg _)) (pow_le_one₀ hF hF₁)
    _ ≤ (1 / p + 1 / (2 * Real.pi)) * q :=
      (mul_le_mul_of_nonneg_left hsum hq.le).trans_eq (mul_comm q _)

/-- For each positive scale the mixed integrand is continuous. -/
private lemma continuous_geluCross {σ : ℝ} (hσ : 0 < σ) (k : ℕ) :
    Continuous (geluCross σ k) := by
  have hφ : Continuous (sigmaGelu σ) :=
    continuous_iff_continuousAt.mpr fun x => (hasDerivAt_sigmaGelu hσ x).continuousAt
  have hd : Continuous (geluDensity σ) := by
    unfold geluDensity
    fun_prop
  exact (hφ.mul hd).mul ((continuous_geluSlope σ).pow k)

/-- Domination by a constant works under every centered Gaussian law. -/
private lemma geluCross_norm_le {σ : ℝ} (hσ : 0 < σ) (k : ℕ) (x : ℝ) :
    ‖geluCross σ k x‖ ≤ 1 / Real.sqrt Real.pi + 1 / (2 * Real.pi) :=
  (geluCross_tail_bound hσ k x).trans
    (mul_le_of_le_one_right (by positivity) (geluTail_le_one (x / σ)))

/-- The mixed term vanishes in Gaussian mean as its boundary layer shrinks. -/
private lemma tendsto_gaussAvg_geluCross (v : NNReal) (hv : 0 < v) (k : ℕ) :
    Tendsto (fun σ => Limits.gaussAvg (geluCross σ k) v) (𝓝[>] 0) (𝓝 0) := by
  let C : ℝ := 1 / Real.sqrt Real.pi + 1 / (2 * Real.pi)
  have hσ : ∀ᶠ σ : ℝ in 𝓝[>] 0, 0 < σ := eventually_mem_nhdsWithin
  have hpt : ∀ᵐ x ∂(gaussianReal 0 v),
      Tendsto (fun σ => geluCross σ k x) (𝓝[>] 0) (𝓝 0) := by
    filter_upwards [gaussian_ae_ne_zero v hv] with x hx
    have hb : -(x ^ 2 / 2) < 0 := by nlinarith [sq_pos_of_ne_zero hx]
    have hsq : Tendsto (fun σ : ℝ => (σ⁻¹) ^ 2) (𝓝[>] 0) atTop :=
      (tendsto_pow_atTop (α := ℝ) (by norm_num : (2 : ℕ) ≠ 0)).comp tendsto_inv_nhdsGT_zero
    have hexp : Tendsto (fun σ : ℝ => -(x / σ) ^ 2 / 2) (𝓝[>] 0) atBot := by
      refine ((tendsto_const_mul_atBot_of_neg hb).2 hsq).congr fun σ => ?_
      change -(x ^ 2 / 2) * (σ⁻¹) ^ 2 = -(x / σ) ^ 2 / 2
      rw [div_eq_mul_inv x σ, mul_pow]
      ring
    have htail : Tendsto (fun σ : ℝ => C * Real.exp (-(x / σ) ^ 2 / 2)) (𝓝[>] 0) (𝓝 0) := by
      simpa only [mul_zero, Function.comp_def] using
        (Real.tendsto_exp_atBot.comp hexp).const_mul C
    exact squeeze_zero_norm' (hσ.mono fun _ hs => geluCross_tail_bound hs k x) htail
  have h := tendsto_integral_filter_of_dominated_convergence (μ := gaussianReal 0 v)
    (F := fun σ => geluCross σ k) (f := fun _ => (0 : ℝ)) (fun _ => C)
    (hσ.mono fun _ hs => (continuous_geluCross hs k).aestronglyMeasurable)
    (hσ.mono fun _ hs => ae_of_all _ (geluCross_norm_le hs k))
    (integrable_const _) hpt
  simpa only [Limits.gaussAvg, integral_zero] using h

/-- The smoothed activation's second derivative is the rescaled Gaussian density. -/
private lemma iteratedDeriv_two_sigmaGelu {σ : ℝ} (hσ : 0 < σ) :
    iteratedDeriv 2 (sigmaGelu σ) = geluDensity σ := by
  change iteratedDeriv (1 + 1) (sigmaGelu σ) = geluDensity σ
  rw [iteratedDeriv_succ, iteratedDeriv_one, funext fun x => (hasDerivAt_sigmaGelu hσ x).deriv]
  exact funext fun x => (hasDerivAt_geluSlope hσ x).deriv

/-- The square has the slope-square term and the activation-density term. -/
private lemma iteratedDeriv_two_sigmaGelu_sq {σ : ℝ} (hσ : 0 < σ) :
    iteratedDeriv 2 (fun x => sigmaGelu σ x ^ 2) =
      fun x => 2 * geluSlope σ x ^ 2 + 2 * (sigmaGelu σ x * geluDensity σ x) := by
  have hfirst : deriv (fun x => sigmaGelu σ x ^ 2) =
      fun x => 2 * sigmaGelu σ x * geluSlope σ x := by
    funext x
    convert ((hasDerivAt_sigmaGelu hσ x).pow 2).deriv using 1 <;> norm_num <;> ring
  change iteratedDeriv (1 + 1) (fun x => sigmaGelu σ x ^ 2) = _
  rw [iteratedDeriv_succ, iteratedDeriv_one, hfirst]
  funext x
  calc
    _ = (2 * geluSlope σ x) * geluSlope σ x + (2 * sigmaGelu σ x) * geluDensity σ x :=
      (((hasDerivAt_sigmaGelu hσ x).const_mul 2).mul (hasDerivAt_geluSlope hσ x)).deriv
    _ = _ := by ring

/-- Squaring the Gaussian density doubles its exponent. -/
private lemma gaussAvg_geluDensity_sq (v : NNReal) {σ : ℝ} (hσ : 0 < σ) :
    Limits.gaussAvg (fun x => geluDensity σ x ^ 2) v =
      1 / (Real.pi * σ * Real.sqrt (σ ^ 2 + 4 * v)) := by
  have hexp (x : ℝ) :
      Real.exp (-(x / σ) ^ 2) ^ 2 = Real.exp (-(2 / σ ^ 2 * x ^ 2)) := by
    rw [pow_two (Real.exp (-(x / σ) ^ 2)), ← Real.exp_add]
    congr 1
    rw [div_pow]
    ring
  have hsq (x : ℝ) : geluDensity σ x ^ 2 =
      (1 / (σ ^ 2 * Real.pi)) * Real.exp (-(2 / σ ^ 2 * x ^ 2)) := by
    rw [geluDensity, div_pow, mul_pow, Real.sq_sqrt Real.pi_pos.le, hexp]
    ring
  have hscale : 1 + 2 * (2 / σ ^ 2) * (v : ℝ) = (σ ^ 2 + 4 * v) / σ ^ 2 := by
    field_simp [hσ.ne'] <;> ring
  have hsqrt : 0 < Real.sqrt (σ ^ 2 + 4 * (v : ℝ)) :=
    Real.sqrt_pos.mpr (add_pos_of_pos_of_nonneg (sq_pos_of_ne_zero hσ.ne') (by positivity))
  simp only [Limits.gaussAvg, hsq]
  rw [integral_const_mul, ActLower.integral_exp_neg_mul_sq v (by positivity : 0 ≤ 2 / σ ^ 2),
    hscale, Real.sqrt_div' _ (sq_nonneg σ), Real.sqrt_sq hσ.le]
  field_simp [Real.pi_pos.ne', hσ.ne', hsqrt.ne'] <;> ring

-- [MP:979–983] “For any centered Gaussian $Z\in\R$ with nonzero variance,” ...
-- “and they converge to $0$ as $\sigma\to0$.” Here gaussianReal 0 v has exactly that law for hv.
/-- Corrected Gaussian limits in prop:geluprop [MP:978–990], TP4 §9a-3. -/
theorem gelu_square_limits (v : NNReal) (hv : 0 < v) :
    let E := fun (g : ℝ → ℝ) => Limits.gaussAvg g v
    let D := fun σ => iteratedDeriv 2 (fun x => sigmaGelu σ x ^ 2)
    Tendsto (fun σ => E (D σ)) (𝓝[>] 0) (𝓝 1) ∧
    Tendsto (fun σ => E (fun x => D σ x * deriv (sigmaGelu σ) x ^ 2)) (𝓝[>] 0) (𝓝 1) ∧
    Tendsto (fun σ => E (fun x => sigmaGelu σ x * iteratedDeriv 2 (sigmaGelu σ) x *
      deriv (sigmaGelu σ) x ^ 2)) (𝓝[>] 0) (𝓝 0) ∧
    Tendsto (fun σ => E (fun x => sigmaGelu σ x * iteratedDeriv 2 (sigmaGelu σ) x)) (𝓝[>] 0) (𝓝 0) ∧
    Tendsto (fun σ => E (fun x => iteratedDeriv 2 (sigmaGelu σ) x ^ 2)) (𝓝[>] 0) atTop ∧
    ∀ σ : ℝ, 0 < σ → E (fun x => iteratedDeriv 2 (sigmaGelu σ) x ^ 2) =
      1 / (Real.pi * σ * Real.sqrt (σ ^ 2 + 4 * v)) := by
  dsimp only
  have hσpos : ∀ᶠ σ : ℝ in 𝓝[>] 0, 0 < σ := eventually_mem_nhdsWithin
  have hSlope {σ : ℝ} (hσ : 0 < σ) : deriv (sigmaGelu σ) = geluSlope σ :=
    funext fun x => (hasDerivAt_sigmaGelu hσ x).deriv
  have hWeighted (k : ℕ) :
      Tendsto (fun σ => Limits.gaussAvg (fun x =>
        iteratedDeriv 2 (fun y => sigmaGelu σ y ^ 2) x * geluSlope σ x ^ k) v)
        (𝓝[>] 0) (𝓝 1) := by
    have hsum : Tendsto (fun σ =>
        2 * Limits.gaussAvg (fun x => geluSlope σ x ^ (k + 2)) v +
          2 * Limits.gaussAvg (geluCross σ k) v) (𝓝[>] 0) (𝓝 1) := by
      have hk : k + 2 ≠ 0 := Nat.succ_ne_zero (k + 1)
      simpa only [mul_zero, add_zero, show (2 : ℝ) * (1 / 2) = 1 by norm_num] using
        ((tendsto_gaussAvg_geluSlope_pow v hv hk).const_mul (2 : ℝ)).add
          ((tendsto_gaussAvg_geluCross v hv k).const_mul (2 : ℝ))
    refine hsum.congr' ?_
    filter_upwards [hσpos] with σ hσ
    have hi : Integrable (fun x => geluSlope σ x ^ (k + 2)) (gaussianReal 0 v) :=
      (integrable_const (1 : ℝ)).mono' ((continuous_geluSlope σ).pow _).aestronglyMeasurable
        (ae_of_all _ fun x => geluSlope_pow_norm_le σ x (k + 2))
    have hj : Integrable (geluCross σ k) (gaussianReal 0 v) :=
      (integrable_const (1 / Real.sqrt Real.pi + 1 / (2 * Real.pi))).mono'
        (continuous_geluCross hσ k).aestronglyMeasurable (ae_of_all _ (geluCross_norm_le hσ k))
    have hfun : (fun x => iteratedDeriv 2 (fun y => sigmaGelu σ y ^ 2) x * geluSlope σ x ^ k) =
        fun x => 2 * geluSlope σ x ^ (k + 2) + 2 * geluCross σ k x := by
      rw [iteratedDeriv_two_sigmaGelu_sq hσ]
      funext x
      simp only [geluCross, pow_add]
      ring
    simp only [Limits.gaussAvg, hfun]
    rw [integral_add (hi.const_mul 2) (hj.const_mul 2), integral_const_mul, integral_const_mul]
  have hExact (σ : ℝ) (hσ : 0 < σ) :
      Limits.gaussAvg (fun x => iteratedDeriv 2 (sigmaGelu σ) x ^ 2) v =
        1 / (Real.pi * σ * Real.sqrt (σ ^ 2 + 4 * v)) := by
    rw [iteratedDeriv_two_sigmaGelu hσ]
    exact gaussAvg_geluDensity_sq v hσ
  refine ⟨?_, ?_, ?_, ?_, ?_, hExact⟩
  · simpa only [pow_zero, mul_one] using hWeighted 0
  · refine (hWeighted 2).congr' ?_
    filter_upwards [hσpos] with σ hσ
    rw [hSlope hσ]
  · refine (tendsto_gaussAvg_geluCross v hv 2).congr' ?_
    filter_upwards [hσpos] with σ hσ
    change Limits.gaussAvg (fun x => geluCross σ 2 x) v = _
    simp only [geluCross, iteratedDeriv_two_sigmaGelu hσ, hSlope hσ]
  · refine (tendsto_gaussAvg_geluCross v hv 0).congr' ?_
    filter_upwards [hσpos] with σ hσ
    change Limits.gaussAvg (fun x => geluCross σ 0 x) v = _
    simp only [geluCross, iteratedDeriv_two_sigmaGelu hσ, pow_zero, mul_one]
  · let den : ℝ → ℝ := fun σ => Real.pi * σ * Real.sqrt (σ ^ 2 + 4 * v)
    have hcont : Continuous den := by
      unfold den
      fun_prop
    have hzero : Tendsto den (𝓝[>] 0) (𝓝 0) := by
      have hz : den 0 = 0 := by simp [den]
      have h : Tendsto den (𝓝[>] 0) (𝓝 (den 0)) := hcont.continuousAt.continuousWithinAt
      simpa only [hz] using h
    have hright : Tendsto den (𝓝[>] 0) (𝓝[>] 0) := by
      refine tendsto_nhdsWithin_iff.mpr ⟨hzero, ?_⟩
      filter_upwards [hσpos] with σ hσ
      change 0 < Real.pi * σ * Real.sqrt (σ ^ 2 + 4 * (v : ℝ))
      exact mul_pos (mul_pos Real.pi_pos hσ)
        (Real.sqrt_pos.mpr (add_pos_of_pos_of_nonneg (sq_pos_of_ne_zero hσ.ne') (by positivity)))
    refine (tendsto_inv_nhdsGT_zero.comp hright).congr' ?_
    filter_upwards [hσpos] with σ hσ
    simp only [hExact σ hσ, den, Function.comp_apply, one_div]

end TensorEngine.TP4Class.Analytic
