import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.MeasureTheory.Function.JacobianOneDim
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import TensorEngine.Proofs.ProgramsModes.VarDim
import TensorEngine.Proofs.TPCor.RMT.Semicircle

open Filter MeasureTheory
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

def marchenkoPastur (ρ : ℝ) : Measure ℝ :=
  let a := (1 - Real.sqrt ρ) ^ 2
  let b := (1 + Real.sqrt ρ) ^ 2
  ENNReal.ofReal (1 - ρ⁻¹) • Measure.dirac 0 +
    volume.withDensity (fun x : ℝ =>
      ENNReal.ofReal (Real.sqrt ((b - x) * (x - a)) / (2 * Real.pi * ρ * x)))

def narayanaMoment (ρ : ℝ) (k : ℕ) : ℝ :=
  if k = 0 then 1 else
    ∑ j : Fin k, ((k.choose (j.val + 1) : ℝ) * (k.choose j.val : ℝ) / k) * ρ ^ j.val

/-- The first matmul samples the row-class probe and later uses alternate Aᵀ and A [MP:33–37]. -/
def wishartProgram : VardimReal.Spec Bool where
  M := 2
  source w := decide (w = 0)
  target _ := true
  mat k := if k = 0 then 0 else 1
  tr k := decide (k % 2 = 1)
  σ _ := 1
  φ k := match k with
    | 0 => fun _ _ => 1
    | j + 1 => fun _ u => u (Fin.last j)
  ψ _ _ _ := 0
  momentClass _ := true

def wishartLimit (ρ : ℝ) (k : ℕ) : ℝ :=
  wishartProgram.realLimit (fun c => if c then ρ else 1) true
    (fun u : Fin (2 * k + 1) → ℝ => u 0 * u (Fin.last (2 * k)))

def wishart {m n : ℕ} (G : Fin m → Fin n → ℝ) : Square m :=
  let A : Matrix (Fin m) (Fin n) ℝ := (Real.sqrt n)⁻¹ • Matrix.of G
  A * A.conjTranspose

theorem wishart_hermitian {m n : ℕ} (G : Fin m → Fin n → ℝ) : (wishart G).IsHermitian :=
  Matrix.isHermitian_mul_conjTranspose_self _

/-- Each row-class endpoint is the corresponding Gram power on the original probe [MP:33–39]. -/
theorem wishart_program_power (k : ℕ) (N : Bool → ℕ)
    (W : VardimReal.WIdx wishartProgram N → ℝ) (i : Fin (N true)) :
    let G := VardimReal.matrix wishartProgram (n := N) W (1 : Fin 2)
    let run := VardimReal.execute wishartProgram N W
    run (2 * k + 1) (Fin.last (2 * k)) i =
      ((wishart G ^ k).mulVec (fun j => run 1 0 j)) i := by
  sorry

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {m : ℕ → ℕ}

structure RectDraw (P : Measure Ω) (m : ℕ → ℕ) where
  raw : (n : ℕ) → Ω → Fin (m n) → Fin (n + 1) → ℝ
  law : ∀ n, MeasurePreserving (raw n) P (Limits.weightLaw (m n) (n + 1))

def Aspect (m : ℕ → ℕ) (ρ : ℝ) : Prop :=
  (∀ n, 0 < m n) ∧ 0 < ρ ∧ Tendsto (fun n => (m n : ℝ) / (n + 1 : ℕ)) atTop (𝓝 ρ)

/-- The row-class conditional mean in the proportional VarDim master theorem [MP:37–51]. -/
theorem wishart_trace_to_program (X : RectDraw P m) {ρ : ℝ} (h : Aspect m ρ) (k : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (wishart (X.raw n ω) ^ k)) (wishartLimit ρ k) := by
  sorry

/-- The two hat expansions have different reverse-use coefficients [MP:98–137]. -/
def WishartRecurrence (ρ : ℝ) (a b : ℕ → ℕ → ℝ) : Prop :=
  (∀ i, a i i = 1 ∧ (0 < i → b i i = 1)) ∧
  (∀ i l, l < i → a i l =
    ∑ j : Fin i, if l ≤ j.val then a j.val l * b i (j.val + 1) else 0) ∧
  (∀ i l, 0 < l → l < i → b i l =
    ρ * ∑ j : Fin i, if l ≤ j.val then b j.val l * a (i - 1) j.val else 0)

theorem wishart_limit_coefficients {ρ : ℝ} (hρ : 0 < ρ) :
    ∃ a b, WishartRecurrence ρ a b ∧ ∀ k, wishartLimit ρ k = a k 0 := by
  sorry

/-- The Narayana coefficient formula satisfies the convolution in [MP:145], including M₁ = 1. -/
theorem narayana_convolution (ρ : ℝ) (k : ℕ) :
    narayanaMoment ρ (k + 1) = ∑ j : Fin (k + 1), narayanaMoment ρ j.val *
      (if k = j.val then 1 else ρ * narayanaMoment ρ (k - j.val)) := by
  sorry

/-- Both triangular arrays are determined on the indices in the hat expansions [MP:101–105,141]. -/
theorem wishart_coefficients_narayana {ρ : ℝ} {a b} (h : WishartRecurrence ρ a b)
    (i j : ℕ) (hj : j ≤ i) :
    a i j = narayanaMoment ρ (i - j) ∧
      (0 < j → b i j = if j = i then 1 else ρ * narayanaMoment ρ (i - j)) := by
  sorry

/-- The row-normalized Gaussian Gram traces converge almost surely [MP:25–39, eq:MPMomentConverge corrected]. -/
theorem marchenkoPastur_trace_moments (X : RectDraw P m) {ρ : ℝ} (h : Aspect m ρ) (k : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (wishart (X.raw n ω) ^ k)) (narayanaMoment ρ k) := by
  obtain ⟨a, b, hab, he⟩ := wishart_limit_coefficients h.2.1
  simpa only [he k, (wishart_coefficients_narayana hab k 0 (Nat.zero_le k)).1, Nat.sub_zero] using
    wishart_trace_to_program X h k

open Set

/-- The continuous density after the substitution x = 1 + s² − 2s cos θ. -/
private def angularDensity (s t : ℝ) : ℝ :=
  2 / Real.pi * Real.sin t ^ 2 / (1 + s ^ 2 - 2 * s * Real.cos t)

/-- The arctangent primitive has a removable endpoint singularity at unit aspect. -/
private lemma angular_mass {s : ℝ} (hs : 0 < s) (hs₁ : s ≤ 1) :
    ∫⁻ t in Ioo 0 Real.pi, ENNReal.ofReal (angularDensity s t) = 1 := by
  have hpos (t : ℝ) (ht : t ∈ Ioo 0 Real.pi) : 0 < 1 + s ^ 2 - 2 * s * Real.cos t := by
    have hc := Real.strictAntiOn_cos (show (0 : ℝ) ∈ Icc 0 Real.pi from
      ⟨le_rfl, Real.pi_pos.le⟩) (Ioo_subset_Icc_self ht) ht.1
    rw [Real.cos_zero] at hc
    nlinarith [sq_nonneg (1 - s), mul_pos hs (sub_pos.mpr hc)]
  suffices ∃ F : ℝ → ℝ, Continuous F ∧ F Real.pi - F 0 = 1 ∧
      ∀ t ∈ Ioo 0 Real.pi, HasDerivAt F (angularDensity s t) t by
    obtain ⟨F, hF, hends, hD⟩ := this
    have hn (t : ℝ) (ht : t ∈ Ioo 0 Real.pi) : 0 ≤ angularDensity s t :=
      div_nonneg (by positivity) (hpos t ht).le
    have hi := intervalIntegral.integrableOn_deriv_of_nonneg hF.continuousOn hD hn
    have hi' : IntervalIntegrable (angularDensity s) volume 0 Real.pi :=
      (intervalIntegrable_iff_integrableOn_Ioc_of_le Real.pi_pos.le).2 hi
    have he := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le Real.pi_pos.le
      hF.continuousOn hD hi'
    rw [intervalIntegral.integral_of_le Real.pi_pos.le, integral_Ioc_eq_integral_Ioo, hends] at he
    have hio : IntegrableOn (angularDensity s) (Ioo 0 Real.pi) := hi.mono_set Ioo_subset_Ioc_self
    rw [← ofReal_integral_eq_lintegral_ofReal hio
      ((ae_restrict_mem measurableSet_Ioo).mono hn), he, ENNReal.ofReal_one]
  rcases lt_or_eq_of_le hs₁ with hlt | rfl
  · have hd (t : ℝ) : 0 < 1 - s * Real.cos t := by
      nlinarith [mul_nonneg hs.le (sub_nonneg.mpr (Real.cos_le_one t))]
    let u := fun t => s * Real.sin t / (1 - s * Real.cos t)
    have hu : Continuous u :=
      (continuous_const.mul Real.continuous_sin).div
        (continuous_const.sub (continuous_const.mul Real.continuous_cos)) (fun t => (hd t).ne')
    refine ⟨fun t => 2 / Real.pi * (Real.sin t / (2 * s) + t / 2 -
      ((1 - s ^ 2) / (2 * s ^ 2)) * Real.arctan (u t)), ?_, ?_, ?_⟩
    · fun_prop
    · simp [u, Real.pi_ne_zero] <;> field_simp [Real.pi_ne_zero] <;> ring
    · intro t ht
      let D := 1 + s ^ 2 - 2 * s * Real.cos t
      have hD : 0 < D := hpos t ht
      have hsin₂ : Real.sin t ^ 2 = 1 - Real.cos t ^ 2 := by
        linarith [Real.sin_sq_add_cos_sq t]
      have hrat : 1 + u t ^ 2 = D / (1 - s * Real.cos t) ^ 2 := by
        dsimp [u, D]
        field_simp [(hd t).ne'] <;> ring_nf <;> simp only [hsin₂] <;> ring
      have du : HasDerivAt u ((s * Real.cos t - s ^ 2) / (1 - s * Real.cos t) ^ 2) t := by
        convert ((Real.hasDerivAt_sin t).const_mul s).div
          (((Real.hasDerivAt_cos t).const_mul s).const_sub 1) (hd t).ne' using 1
        field_simp [(hd t).ne'] <;> ring_nf <;> simp only [hsin₂] <;> ring
      have dat : HasDerivAt (fun x => Real.arctan (u x)) ((s * Real.cos t - s ^ 2) / D) t := by
        convert (Real.hasDerivAt_arctan (u t)).comp t du using 1
        rw [hrat]
        field_simp [hD.ne', (hd t).ne'] <;> ring
      have hv : angularDensity s t = 2 / Real.pi * (Real.cos t / (2 * s) + 1 / 2 -
          (1 - s ^ 2) / (2 * s ^ 2) * ((s * Real.cos t - s ^ 2) / D)) := by
        change 2 / Real.pi * Real.sin t ^ 2 / D = _
        field_simp [hs.ne', Real.pi_ne_zero, hD.ne'] <;> simp only [D, hsin₂] <;> ring
      rw [hv]
      exact ((((Real.hasDerivAt_sin t).div_const (2 * s)).add
        ((hasDerivAt_id t).div_const 2)).sub
        (dat.const_mul ((1 - s ^ 2) / (2 * s ^ 2)))).const_mul (2 / Real.pi)
  · refine ⟨fun t => (t + Real.sin t) / Real.pi, by fun_prop, ?_, ?_⟩
    · simp [Real.pi_ne_zero]
    · intro t ht
      convert ((hasDerivAt_id t).add (Real.hasDerivAt_sin t)).div_const Real.pi using 1
      unfold angularDensity
      field_simp [Real.pi_ne_zero, (hpos t ht).ne'] <;> nlinarith [Real.sin_sq_add_cos_sq t]

/-- The continuous mass for s > 1 follows by factoring s² out of the angular denominator. -/
private lemma angular_mass_all {s : ℝ} (hs : 0 < s) :
    ∫⁻ t in Ioo 0 Real.pi, ENNReal.ofReal (angularDensity s t) =
      if s ≤ 1 then 1 else ENNReal.ofReal ((s ^ 2)⁻¹) := by
  split_ifs with h
  · exact angular_mass hs h
  · have hs' : s⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (le_of_not_ge h)
    have he (t : ℝ) : angularDensity s t = (s ^ 2)⁻¹ * angularDensity s⁻¹ t := by
      have hd : 1 + s⁻¹ ^ 2 - 2 * s⁻¹ * Real.cos t =
          (1 + s ^ 2 - 2 * s * Real.cos t) / s ^ 2 := by
        field_simp [hs.ne'] <;> ring
      have hden : 0 < 1 + s ^ 2 - 2 * s * Real.cos t := by
        nlinarith [sq_pos_of_pos (sub_pos.mpr (lt_of_not_ge h)),
          mul_nonneg hs.le (sub_nonneg.mpr (Real.cos_le_one t))]
      unfold angularDensity
      rw [hd, div_div_eq_mul_div]
      field_simp [hs.ne', Real.pi_ne_zero, hden.ne'] <;> ring
    simp_rw [he, ENNReal.ofReal_mul (inv_nonneg.mpr (sq_nonneg s))]
    rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, angular_mass (inv_pos.mpr hs) hs', mul_one]

/-- Outside the open spectral interval the square-root numerator vanishes, endpoints included. -/
private lemma edge_sqrt_zero {a b x : ℝ} (hab : a ≤ b) (hx : x ∉ Ioo a b) :
    Real.sqrt ((b - x) * (x - a)) = 0 := by
  apply Real.sqrt_eq_zero_of_nonpos
  by_cases hxa : a < x
  · have hb : b ≤ x := le_of_not_gt fun h => hx ⟨hxa, h⟩
    exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hb) (sub_nonneg.mpr hxa.le)
  · have ha := le_of_not_gt hxa
    exact mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr (ha.trans hab)) (sub_nonpos.mpr ha)

/-- Normalization of the atom and density includes the integrable edge at ρ = 1 [MP:18–21]. -/
theorem marchenkoPastur_compact {ρ : ℝ} (h : 0 < ρ) : CompactLaw (marchenkoPastur ρ) := by
  let s := Real.sqrt ρ
  let a := (1 - s) ^ 2
  let b := (1 + s) ^ 2
  let g := fun x : ℝ => ENNReal.ofReal (Real.sqrt ((b - x) * (x - a)) / (2 * Real.pi * ρ * x))
  have hs : 0 < s := Real.sqrt_pos.2 h
  have hsρ : s ^ 2 = ρ := Real.sq_sqrt h.le
  have hab : a ≤ b := by
    dsimp only [a, b]
    nlinarith
  have hg : Measurable g := by
    dsimp only [g]
    fun_prop
  have hoff (x : ℝ) (hx : x ∉ Ioo a b) : g x = 0 := by simp [g, edge_sqrt_zero hab hx]
  change IsProbabilityMeasure (ENNReal.ofReal (1 - ρ⁻¹) • Measure.dirac 0 + volume.withDensity g) ∧ _
  constructor
  · let u := fun t => 1 + s ^ 2 - 2 * s * Real.cos t
    have hu : Continuous u := by
      dsimp only [u]
      fun_prop
    have hm : StrictMonoOn u (Icc 0 Real.pi) := by
      intro t ht v hv htv
      dsimp [u]
      nlinarith [mul_pos hs (sub_pos.mpr (Real.strictAntiOn_cos ht hv htv))]
    have him : u '' Ioo 0 Real.pi = Ioo a b := by
      rw [hu.continuousOn.image_Ioo_of_strictMonoOn Real.pi_pos.le hm]
      congr 1 <;> simp [u, a, b] <;> ring
    have hd (t : ℝ) : HasDerivAt u (2 * s * Real.sin t) t := by
      convert ((Real.hasDerivAt_cos t).const_mul (2 * s)).const_sub (1 + s ^ 2) using 1 <;> ring
    have mass : ∫⁻ x, g x = ∫⁻ t in Ioo 0 Real.pi, ENNReal.ofReal (angularDensity s t) := by
      calc
        ∫⁻ x, g x = ∫⁻ x in Ioo a b, g x := by
          apply Eq.symm
          apply setLIntegral_eq_of_support_subset
          exact fun x hx => by_contra fun hn => hx (hoff x hn)
        _ = _ := by
          rw [← him, lintegral_image_eq_lintegral_abs_deriv_mul measurableSet_Ioo
            (fun t _ => (hd t).hasDerivWithinAt) (hm.injOn.mono Ioo_subset_Icc_self)]
          apply lintegral_congr_ae
          filter_upwards [ae_restrict_mem measurableSet_Ioo] with t ht
          have hsin := Real.sin_pos_of_pos_of_lt_pi ht.1 ht.2
          have hr : Real.sqrt ((b - u t) * (u t - a)) = 2 * s * Real.sin t := by
            rw [show (b - u t) * (u t - a) = (2 * s * Real.sin t) ^ 2 by
              dsimp [u, a, b]
              linear_combination -4 * s ^ 2 * Real.sin_sq_add_cos_sq t]
            exact Real.sqrt_sq (by positivity)
          change ENNReal.ofReal |2 * s * Real.sin t| *
            ENNReal.ofReal (Real.sqrt ((b - u t) * (u t - a)) / (2 * Real.pi * ρ * u t)) = _
          rw [abs_of_pos (by positivity), ← ENNReal.ofReal_mul (by positivity), hr]
          congr 1
          have hx : u t ∈ Ioo a b := him ▸ mem_image_of_mem u ht
          have hu₀ : u t ≠ 0 := ((sq_nonneg (1 - s)).trans_lt hx.1).ne'
          change (2 * s * Real.sin t) * (2 * s * Real.sin t / (2 * Real.pi * ρ * u t)) =
            2 / Real.pi * Real.sin t ^ 2 / u t
          rw [← hsρ]
          field_simp [hs.ne', Real.pi_ne_zero, hu₀] <;> ring
    refine ⟨?_⟩
    simp only [Measure.add_apply, Measure.smul_apply, smul_eq_mul, measure_univ, mul_one,
      withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]
    rw [mass, angular_mass_all hs]
    split_ifs with hs₁
    · have hρ : ρ ≤ 1 := by nlinarith [mul_nonneg (sub_nonneg.mpr hs₁) (show 0 ≤ 1 + s by linarith)]
      rw [ENNReal.ofReal_of_nonpos (sub_nonpos.mpr ((one_le_inv₀ h).2 hρ)), zero_add]
    · have hρ : 1 ≤ ρ := by nlinarith [sq_nonneg (s - 1), lt_of_not_ge hs₁]
      rw [hsρ, ← ENNReal.ofReal_add (sub_nonneg.mpr (inv_le_one_of_one_le₀ hρ))
        (inv_nonneg.mpr h.le)]
      simp
  · refine ⟨b, ?_⟩
    change ∀ᵐ x ∂(ENNReal.ofReal (1 - ρ⁻¹) • Measure.dirac 0 + volume.withDensity g), |x| ≤ b
    refine ae_add_measure_iff.2 ⟨?_, ?_⟩
    · apply ae_smul_measure
      rw [ae_dirac_eq]
      change |(0 : ℝ)| ≤ b
      simpa only [abs_zero] using sq_nonneg (1 + s)
    · apply (ae_withDensity_iff hg).2
      exact .of_forall fun x hx => by
        have hmem : x ∈ Ioo a b := by_contra fun hn => hx (hoff x hn)
        rw [abs_of_nonneg (le_trans (sq_nonneg _) hmem.1.le)]
        exact hmem.2.le

/-- A continuous test is integrable on the compact interval carrying the law. -/
private lemma compactLaw_integrable {μ : Measure ℝ} (hμ : CompactLaw μ)
    {f : ℝ → ℝ} (hf : Continuous f) : Integrable f μ := by
  obtain ⟨hp, R, hR⟩ := hμ
  letI := hp
  have hm : ∀ᵐ x ∂μ, x ∈ Icc (-R) R := hR.mono fun _ hx => abs_le.mp hx
  have hi := hf.continuousOn.integrableOn_compact (μ := μ) (isCompact_Icc (a := -R) (b := R))
  rwa [IntegrableOn, Measure.restrict_eq_self_of_ae_mem hm] at hi

/-- Multiplying the MP density by x gives a translated, scaled semicircle probability [MP:149]. -/
theorem marchenkoPastur_tilt {ρ : ℝ} (h : 0 < ρ) (k : ℕ) :
    moment (marchenkoPastur ρ) (k + 1) =
      ∫ x, (1 + ρ + Real.sqrt ρ * x) ^ k ∂semicircleLaw := by
  let s := Real.sqrt ρ
  let a := (1 - s) ^ 2
  let b := (1 + s) ^ 2
  let r := fun x : ℝ => Real.sqrt ((b - x) * (x - a))
  let d := fun x : ℝ => r x / (2 * Real.pi * ρ * x)
  have hs : 0 < s := Real.sqrt_pos.2 h
  have hsρ : s ^ 2 = ρ := Real.sq_sqrt h.le
  have hab : a ≤ b := by
    dsimp only [a, b]
    nlinarith
  have hd (x : ℝ) : 0 ≤ d x := by
    by_cases hx : 0 ≤ x
    · exact div_nonneg (Real.sqrt_nonneg _) (by positivity)
    · have ho : x ∉ Ioo a b := fun hx' => hx ((sq_nonneg _).trans hx'.1.le)
      simp [d, r, edge_sqrt_zero hab ho]
  have hi := compactLaw_integrable (marchenkoPastur_compact h)
    (show Continuous (fun x : ℝ => x ^ (k + 1)) by fun_prop)
  change Integrable _ (ENNReal.ofReal (1 - ρ⁻¹) • Measure.dirac 0 +
    volume.withDensity (fun x => ENNReal.ofReal (d x))) at hi
  obtain ⟨hi₀, hi₁⟩ := integrable_add_measure.mp hi
  change (∫ x, x ^ (k + 1) ∂(ENNReal.ofReal (1 - ρ⁻¹) • Measure.dirac 0 +
    volume.withDensity (fun x => ENNReal.ofReal (d x)))) = _
  rw [integral_add_measure hi₀ hi₁, integral_smul_measure, integral_dirac]
  simp only [zero_pow (Nat.succ_ne_zero k), smul_zero, zero_add]
  have hdm : Measurable (fun x => ENNReal.ofReal (d x)) := by
    dsimp only [d, r]
    fun_prop
  rw [integral_withDensity_eq_integral_toReal_smul hdm
    (.of_forall fun _ => ENNReal.ofReal_lt_top)]
  simp_rw [ENNReal.toReal_ofReal (hd _), smul_eq_mul]
  let f := fun x : ℝ => r x / (2 * Real.pi * ρ) * x ^ k
  have hcancel : (∫ x, d x * x ^ (k + 1)) = ∫ x, f x := by
    apply integral_congr_ae
    refine Eventually.of_forall fun x => ?_
    by_cases hx : x = 0
    · subst x
      have h₀ : (0 : ℝ) ∉ Ioo a b := fun hx => (sq_nonneg (1 - s)).not_gt hx.1
      simp [d, f, r, edge_sqrt_zero hab h₀]
    · dsimp only [d, f]
      rw [pow_succ]
      field_simp [Real.pi_ne_zero, h.ne', hx] <;> ring
  rw [hcancel]
  let u := fun y : ℝ => 1 + ρ + s * y
  have hu : Function.Surjective u := fun x => ⟨(x - (1 + ρ)) / s, by
    dsimp only [u]
    field_simp [hs.ne'] <;> ring⟩
  have hud (y : ℝ) : HasDerivAt u s y := by
    simpa [u] using ((hasDerivAt_id y).const_mul s).const_add (1 + ρ)
  have hsubst := integral_image_eq_integral_abs_deriv_smul (s := (univ : Set ℝ)) (f' := fun _ => s)
    measurableSet_univ (fun y _ => (hud y).hasDerivWithinAt)
    (show InjOn u univ from fun x _ y _ he => by
      have he' : 1 + ρ + s * x = 1 + ρ + s * y := he
      exact mul_left_cancel₀ hs.ne' (add_left_cancel he')) f
  simp only [image_univ, hu.range_eq, Measure.restrict_univ] at hsubst
  have hsc : Measurable (fun y : ℝ => ENNReal.ofReal (Real.sqrt (4 - y ^ 2) / (2 * Real.pi))) := by
    fun_prop
  rw [hsubst, semicircleLaw, integral_withDensity_eq_integral_toReal_smul hsc
    (.of_forall fun _ => ENNReal.ofReal_lt_top)]
  apply integral_congr_ae
  apply Eventually.of_forall
  intro y
  have hr : r (u y) = s * Real.sqrt (4 - y ^ 2) := by
    dsimp [r, u, a, b]
    rw [← hsρ, show ((1 + s) ^ 2 - (1 + s ^ 2 + s * y)) *
      (1 + s ^ 2 + s * y - (1 - s) ^ 2) = s ^ 2 * (4 - y ^ 2) by ring,
      Real.sqrt_mul (sq_nonneg s), Real.sqrt_sq hs.le]
  simp only [f, hr, abs_of_pos hs, smul_eq_mul, ENNReal.toReal_ofReal (by positivity :
    0 ≤ Real.sqrt (4 - y ^ 2) / (2 * Real.pi))]
  change s * (s * Real.sqrt (4 - y ^ 2) / (2 * Real.pi * ρ) * u y ^ k) =
    Real.sqrt (4 - y ^ 2) / (2 * Real.pi) * u y ^ k
  rw [← hsρ]
  field_simp [Real.pi_ne_zero, hs.ne'] <;> ring

/-- Inserting the zero odd moments into Catalan convolution gives the semicircle recursion. -/
private lemma semicircle_convolution (p : ℕ) :
    semicircleMoment (p + 1) = ∑ i ∈ Finset.range p,
      semicircleMoment i * semicircleMoment (p - 1 - i) := by
  have ev (n : ℕ) : semicircleMoment (2 * n) = (catalan n : ℝ) := by
    rw [semicircleMoment, if_pos (by omega : (2 * n) % 2 = 0), show 2 * n / 2 = n by omega]
  have od (n : ℕ) : semicircleMoment (2 * n + 1) = 0 := by
    rw [semicircleMoment, if_neg (by omega : (2 * n + 1) % 2 ≠ 0)]
  by_cases hp : p % 2 = 0
  · rw [show semicircleMoment (p + 1) = 0 by rw [semicircleMoment, if_neg (by omega)]]
    symm
    apply Finset.sum_eq_zero
    intro i hi
    have hip := Finset.mem_range.mp hi
    by_cases he : i % 2 = 0
    · rw [show semicircleMoment (p - 1 - i) = 0 by rw [semicircleMoment, if_neg (by omega)], mul_zero]
    · rw [show semicircleMoment i = 0 by rw [semicircleMoment, if_neg he], zero_mul]
  · obtain ⟨n, rfl⟩ : ∃ n, p = 2 * n + 1 := ⟨p / 2, by omega⟩
    let f := fun i => semicircleMoment i * semicircleMoment (2 * n - i)
    have pairs (m : ℕ) : ∑ i ∈ Finset.range (2 * m + 1), f i =
        ∑ j ∈ Finset.range (m + 1), f (2 * j) := by
      induction m with
      | zero => simp
      | succ m ih =>
        rw [show 2 * (m + 1) + 1 = (2 * m + 1) + 1 + 1 by omega,
          Finset.sum_range_succ, Finset.sum_range_succ _ (2 * m + 1), ih,
          Finset.sum_range_succ _ (m + 1)]
        simp [f, od, show 2 * m + 1 + 1 = 2 * (m + 1) by omega]
    rw [show 2 * n + 1 + 1 = 2 * (n + 1) by omega, ev]
    change (catalan (n + 1) : ℝ) = ∑ i ∈ Finset.range (2 * n + 1), f i
    rw [pairs, catalan_succ, Nat.cast_sum,
      Fin.sum_univ_eq_sum_range (fun j => ((catalan j * catalan (n - j) : ℕ) : ℝ))]
    apply Finset.sum_congr rfl
    intro j hj
    simp [f, show 2 * n - 2 * j = 2 * (n - j) by omega, ev]

/-- The two terms of the divided difference of xᵖ(c+sx)ᵏ give two finite convolutions. -/
private lemma mixed_semicircle_convolution (c s : ℝ) (H : ℕ → ℕ → ℝ)
    (base : ∀ p, H p 0 = semicircleMoment p)
    (step : ∀ p k, H p (k + 1) = c * H p k + s * H (p + 1) k) (k p : ℕ) :
    H (p + 1) k =
      (∑ i ∈ Finset.range p, H i 0 * H (p - 1 - i) k) +
      s * ∑ j ∈ Finset.range k, H p j * H 0 (k - 1 - j) := by
  induction k generalizing p with
  | zero => simpa only [base, Finset.sum_range_zero, mul_zero, add_zero] using semicircle_convolution p
  | succ k ih =>
    have row :
        (∑ i ∈ Finset.range p, H i 0 * H (p - 1 - i) (k + 1)) =
          c * (∑ i ∈ Finset.range p, H i 0 * H (p - 1 - i) k) +
          s * ∑ i ∈ Finset.range p, H i 0 * H (p - i) k := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro i hi
      have hip := Finset.mem_range.mp hi
      rw [step, show p - 1 - i + 1 = p - i by omega]
      ring
    have col :
        (∑ j ∈ Finset.range (k + 1), H p j * H 0 (k - j)) =
          c * (∑ j ∈ Finset.range k, H p j * H 0 (k - 1 - j)) +
          s * (∑ j ∈ Finset.range k, H (p + 1) j * H 0 (k - 1 - j)) + H p 0 * H 0 k := by
      rw [Finset.sum_range_succ', Nat.sub_zero, Finset.mul_sum, Finset.mul_sum,
        ← Finset.sum_add_distrib]
      congr 1
      apply Finset.sum_congr rfl
      intro j _
      rw [step, show k - (j + 1) = k - 1 - j by omega]
      ring
    rw [step (p + 1) k, ih p, ih (p + 1), row]
    simp only [Nat.add_sub_cancel, col, Finset.sum_range_succ (fun i => H i 0 * H (p - i) k),
      Nat.sub_self]
    ring

/-- Removing the two endpoint terms puts the Narayana recursion in translated semicircle form. -/
private lemma narayana_shift_rec (ρ : ℝ) (k : ℕ) :
    narayanaMoment ρ (k + 2) = (1 + ρ) * narayanaMoment ρ (k + 1) +
      ρ * ∑ j ∈ Finset.range k, narayanaMoment ρ (j + 1) * narayanaMoment ρ (k - 1 - j + 1) := by
  let M := narayanaMoment ρ
  have hzero : M 0 = 1 := by simp [M, narayanaMoment]
  have hn := narayana_convolution ρ (k + 1)
  change M (k + 2) = ∑ j : Fin (k + 2), M j.val *
    (if k + 1 = j.val then 1 else ρ * M (k + 1 - j.val)) at hn
  rw [Fin.sum_univ_eq_sum_range (fun i => M i * (if k + 1 = i then 1 else ρ * M (k + 1 - i))),
    Finset.sum_range_succ] at hn
  rw [if_pos (rfl : k + 1 = k + 1), mul_one] at hn
  have hmid : (∑ i ∈ Finset.range (k + 1),
      M i * (if k + 1 = i then 1 else ρ * M (k + 1 - i))) =
      ρ * M (k + 1) + ρ * ∑ j ∈ Finset.range k, M (j + 1) * M (k - 1 - j + 1) := by
    rw [Finset.sum_range_succ', if_neg (Nat.succ_ne_zero k), hzero, one_mul, Nat.sub_zero,
      add_comm (ρ * M (k + 1)), Finset.mul_sum]
    congr 1
    apply Finset.sum_congr rfl
    intro j hj
    have hjk := Finset.mem_range.mp hj
    rw [if_neg (by omega : k + 1 ≠ j + 1), show k + 1 - (j + 1) = k - 1 - j + 1 by omega]
    ring
  rw [hmid] at hn
  change M (k + 2) = (1 + ρ) * M (k + 1) + _
  linear_combination hn

/-- The atom and the continuous part together realize every Narayana moment [MP:18–21, MP:149–153]. -/
theorem marchenkoPastur_density_moments {ρ : ℝ} (h : 0 < ρ) :
    CompactLaw (marchenkoPastur ρ) ∧ ∀ k, moment (marchenkoPastur ρ) k = narayanaMoment ρ k := by
  have hp := marchenkoPastur_compact h
  letI : IsProbabilityMeasure (marchenkoPastur ρ) := hp.1
  let c := 1 + ρ
  let s := Real.sqrt ρ
  let H := fun p k : ℕ => ∫ x, x ^ p * (c + s * x) ^ k ∂semicircleLaw
  have base (p : ℕ) : H p 0 = semicircleMoment p := by
    simpa only [H, pow_zero, mul_one] using
      (show (∫ x : ℝ, x ^ p ∂semicircleLaw) = _ from semicircle_density_moments.2 p)
  have step (p k : ℕ) : H p (k + 1) = c * H p k + s * H (p + 1) k := by
    have hi (p : ℕ) : Integrable (fun x : ℝ => x ^ p * (c + s * x) ^ k) semicircleLaw :=
      compactLaw_integrable semicircle_density_moments.1 (by fun_prop)
    dsimp only [H]
    rw [← integral_const_mul, ← integral_const_mul, ← integral_add ((hi p).const_mul c)
      ((hi (p + 1)).const_mul s)]
    apply integral_congr_ae
    exact .of_forall fun x => by
      simp only [pow_succ]
      ring
  -- The α in [MP:153] is the square of the semicircle scale, hence ρ.
  have hsρ : s ^ 2 = ρ := Real.sq_sqrt h.le
  have shifted (k : ℕ) : H 0 k = narayanaMoment ρ (k + 1) := by
    induction k using Nat.strong_induction_on with
    | _ n ih =>
      cases n with
      | zero => norm_num [base, semicircleMoment, narayanaMoment, Fin.sum_univ_one]
      | succ k =>
        have hm := mixed_semicircle_convolution c s H base step k 0
        simp only [zero_add, Finset.sum_range_zero] at hm
        have hsum : (∑ j ∈ Finset.range k, H 0 j * H 0 (k - 1 - j)) =
            ∑ j ∈ Finset.range k, narayanaMoment ρ (j + 1) * narayanaMoment ρ (k - 1 - j + 1) := by
          apply Finset.sum_congr rfl
          intro j hj
          have hjk := Finset.mem_range.mp hj
          rw [ih j (by omega), ih (k - 1 - j) (by omega)]
        calc
          H 0 (k + 1) = c * H 0 k + s * (s * ∑ j ∈ Finset.range k,
              H 0 j * H 0 (k - 1 - j)) := by rw [step 0 k, hm]
          _ = _ := by
            rw [hsum, ih k (Nat.lt_succ_self k), ← mul_assoc s, ← sq, hsρ, narayana_shift_rec ρ k]
  refine ⟨hp, fun k => ?_⟩
  cases k with
  | zero =>
    change (∫ x : ℝ, x ^ 0 ∂marchenkoPastur ρ) = _
    simp [narayanaMoment]
  | succ k =>
    rw [marchenkoPastur_tilt h k]
    simpa only [H, pow_zero, one_mul] using shifted k

/-- Almost-sure weak convergence of the Gaussian Gram ESD [MP:11–21, eqn:MPdefn]. -/
theorem marchenkoPastur_esd (X : RectDraw P m) {ρ : ℝ} (h : Aspect m ρ) :
    WeakAS P (fun n ω => esd (wishart_hermitian (X.raw n ω))) (marchenkoPastur ρ) := by
  obtain ⟨hp, hm⟩ := marchenkoPastur_density_moments h.2.1
  apply weakAS_of_trace_moments h.1 (fun n ω => wishart (X.raw n ω))
    (fun n ω => wishart_hermitian (X.raw n ω)) hp
  intro k
  rw [hm k]
  exact marchenkoPastur_trace_moments X h k

/- [MP:27] “\frac{1}{n}\tr\left(AA^{\trsp}\right)^{k}\to\EV_{\lambda\sim\mump}\lambda^{k}”.
   Here m = 2n and the entries of A are iid N(0,1/n), exactly [MP:14]; M₁ = 1. -/
theorem wishart_column_normalization (X : RectDraw P (fun n => 2 * (n + 1))) :
    let T := fun n ω => (wishart (X.raw n ω)).trace / (n + 1 : ℕ)
    ASLimit P T 2 ∧ ¬ ASLimit P T (moment (marchenkoPastur 2) 1) := by
  sorry

end TensorEngine.TPCor.RMT
