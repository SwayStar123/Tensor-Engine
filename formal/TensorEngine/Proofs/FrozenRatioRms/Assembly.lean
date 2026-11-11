/- The Gaussian ingredients of `frozen_ratio_rms`: the first moment's fourth-moment ratio, the second moment's
   concentration, and the assembly of the constants (see `Proofs/FrozenRatioRms.lean`). -/
import TensorEngine.Proofs.FilterKernels
import TensorEngine.Proofs.FrozenRatioRms.GaussMoments
import TensorEngine.Proofs.FrozenRatioRms.Sandwich
import TensorEngine.Proofs.FrozenRatioRms.Weights
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence

open MeasureTheory ProbabilityTheory NNReal

namespace TensorEngine

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

lemma integrable_pow_of_memLp {Y : Ω → ℝ} (hY : MemLp Y 4) {k : ℕ} (hk : k ≤ 4) :
    Integrable (fun ω => Y ω ^ k) := by
  have h : MemLp Y (k : ℕ) := hY.mono_exponent (by exact_mod_cast hk)
  rcases Nat.eq_zero_or_pos k with rfl | hk0
  · simp
  have := h.integrable_norm_pow hk0.ne'
  refine this.mono' (hY.aestronglyMeasurable.pow k) (Filter.Eventually.of_forall fun ω => ?_)
  simp

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- Moments of a centred Gaussian variable. -/
lemma gaussian_law_moments {Z : Ω → ℝ} {v : ℝ≥0} (h : HasLaw Z (gaussianReal 0 v) volume) :
    MemLp Z 4 ∧ ∫ ω, Z ω = 0 ∧ ∫ ω, Z ω ^ 2 = v ∧ ∫ ω, Z ω ^ 3 = 0 ∧ ∫ ω, Z ω ^ 4 = 3 * (v : ℝ) ^ 2 := by
  have hm : MemLp Z 4 := h.memLp (memLp_id_gaussianReal' (μ := 0) (v := v) 4 (by simp))
  have h1 : ∫ ω, Z ω = 0 := by
    have := h.integral_comp (f := fun x : ℝ => x) (by fun_prop)
    simpa [integral_id_gaussianReal] using this
  have h2 : ∫ ω, Z ω ^ 2 = v := by
    have := h.integral_comp (f := fun x : ℝ => x ^ 2) (by fun_prop)
    simp only [Function.comp_def] at this
    rw [this]
    have hv := variance_fun_id_gaussianReal (μ := 0) (v := v)
    have h2' : MemLp (fun x : ℝ => x) 2 (gaussianReal 0 v) := by
      exact memLp_id_gaussianReal' (μ := 0) (v := v) 2 (by simp)
    rw [variance_eq_sub h2'] at hv
    simpa [integral_id_gaussianReal] using hv
  have h3 := (gaussian_moments v).2
  have h4 := (gaussian_moments v).1
  refine ⟨hm, h1, h2, ?_, ?_⟩
  · have := h.integral_comp (f := fun x : ℝ => x ^ 3) (by fun_prop)
    simp only [Function.comp_def] at this
    rw [this, h3]
  · have := h.integral_comp (f := fun x : ℝ => x ^ 4) (by fun_prop)
    simp only [Function.comp_def] at this
    rw [this, h4]


/-- Cauchy–Schwarz for positive weights: (Σ a x)² ≤ (Σ a²/c)(Σ c x²). -/
lemma weighted_cauchy {n : ℕ} (a c : Fin n → ℝ) (hc : ∀ k, 0 < c k) (x : Fin n → ℝ) :
    (∑ k, a k * x k) ^ 2 ≤ (∑ k, a k ^ 2 / c k) * ∑ k, c k * x k ^ 2 := by
  have := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun k => a k / Real.sqrt (c k))
    (fun k => Real.sqrt (c k) * x k)
  have e1 : ∀ k, a k / Real.sqrt (c k) * (Real.sqrt (c k) * x k) = a k * x k := fun k => by
    have : Real.sqrt (c k) ≠ 0 := (Real.sqrt_pos.2 (hc k)).ne'
    field_simp
  have e2 : ∀ k, (a k / Real.sqrt (c k)) ^ 2 = a k ^ 2 / c k := fun k => by
    rw [div_pow, Real.sq_sqrt (hc k).le]
  have e3 : ∀ k, (Real.sqrt (c k) * x k) ^ 2 = c k * x k ^ 2 := fun k => by
    rw [mul_pow, Real.sq_sqrt (hc k).le]
  simpa only [e1, e2, e3] using this

/-- Linearity of the integral on quartic polynomials of one variable. -/
lemma integral_quartic {Z : Ω → ℝ} (h1 : Integrable Z) (h2 : Integrable (fun ω => Z ω ^ 2))
    (h3 : Integrable (fun ω => Z ω ^ 3)) (h4 : Integrable (fun ω => Z ω ^ 4)) (c0 c1 c2 c3 c4 : ℝ) :
    ∫ ω, (c0 + c1 * Z ω + c2 * Z ω ^ 2 + c3 * Z ω ^ 3 + c4 * Z ω ^ 4) =
      c0 + c1 * (∫ ω, Z ω) + c2 * (∫ ω, Z ω ^ 2) + c3 * (∫ ω, Z ω ^ 3) + c4 * (∫ ω, Z ω ^ 4) := by
  have i0 : Integrable (fun _ : Ω => c0) := integrable_const _
  have A1 : Integrable (fun ω => c0 + c1 * Z ω) := i0.add (h1.const_mul c1)
  have A2 : Integrable (fun ω => c0 + c1 * Z ω + c2 * Z ω ^ 2) := A1.add (h2.const_mul c2)
  have A3 : Integrable (fun ω => c0 + c1 * Z ω + c2 * Z ω ^ 2 + c3 * Z ω ^ 3) := A2.add (h3.const_mul c3)
  rw [integral_add A3 (h4.const_mul c4), integral_add A2 (h3.const_mul c3), integral_add A1 (h2.const_mul c2),
    integral_add i0 (h1.const_mul c1)]
  simp only [integral_const_mul, integral_const, probReal_univ, smul_eq_mul, one_mul]

/-- The first moment of iid Gaussian gradients g_k = r + σ ξ_k read through weights a (Σ a = 1): m = r + σ Z with Z
    centred Gaussian, E m² = r² + σ² Σ a² and E m⁴ ≤ 3 (E m²)². -/
lemma gaussian_first_moment {n : ℕ} (ξ : Fin n → Ω → ℝ) (hind : iIndepFun ξ)
    (hlaw : ∀ k, HasLaw (ξ k) (gaussianReal 0 1) volume) (a : Fin n → ℝ) (ha : ∑ k, a k = 1) (r σ : ℝ) :
    Integrable (fun ω => (∑ k, a k * (r + σ * ξ k ω)) ^ 2) ∧
    Integrable (fun ω => (∑ k, a k * (r + σ * ξ k ω)) ^ 4) ∧
    ∫ ω, (∑ k, a k * (r + σ * ξ k ω)) ^ 2 = r ^ 2 + σ ^ 2 * ∑ k, a k ^ 2 ∧
    ∫ ω, (∑ k, a k * (r + σ * ξ k ω)) ^ 4 ≤ 3 * (r ^ 2 + σ ^ 2 * ∑ k, a k ^ 2) ^ 2 := by
  have hmom := fun k => gaussian_law_moments (hlaw k)
  obtain ⟨Z, hZ⟩ : ∃ Z : Ω → ℝ, Z = fun ω => ∑ k, a k * ξ k ω := ⟨_, rfl⟩
  have hmZ : ∀ ω, ∑ k, a k * (r + σ * ξ k ω) = r + σ * Z ω := fun ω => by
    have : ∀ k, a k * (r + σ * ξ k ω) = a k * r + σ * (a k * ξ k ω) := fun k => by ring
    simp only [this, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, ha, hZ]
    ring
  have hZg : HasGaussianLaw Z volume := by
    rw [hZ]
    refine iIndepFun.hasGaussianLaw_fun_sum (X := fun k ω => a k * ξ k ω) (fun k => ?_)
      (hind.comp (fun k x => a k * x) (fun k => measurable_const_mul _))
    simpa [smul_eq_mul] using ((hlaw k).hasGaussianLaw).fun_smul (a k)
  have hint1 : ∀ k, Integrable (ξ k) := fun k => by
    simpa using integrable_pow_of_memLp (hmom k).1 (k := 1) (by norm_num)
  have hEZ : ∫ ω, Z ω = 0 := by
    simp only [hZ]
    rw [integral_finsetSum _ fun k _ => (hint1 k).const_mul _]
    simp [integral_const_mul, (hmom _).2.1]
  have hEZ2 : ∫ ω, Z ω ^ 2 = ∑ k, a k ^ 2 := by
    have := frozen_filter_second_moment ξ (fun k => (hmom k).1.mono_exponent (by norm_num))
      (fun k => (hmom k).2.1) (fun k => by simpa using (hmom k).2.2.1) (fun i j hij => hind.indepFun hij) a 0 1
    simpa [hZ] using this
  have hlawZ : HasLaw Z (gaussianReal 0 (Var[Z; volume]).toNNReal) volume := by
    refine ⟨hZg.aemeasurable, ?_⟩
    rw [hZg.map_eq_gaussianReal, hEZ]
  obtain ⟨hZ4, -, hZ2', hZ3, hZ4'⟩ := gaussian_law_moments hlawZ
  have hv : (((Var[Z; volume]).toNNReal : ℝ≥0) : ℝ) = ∑ k, a k ^ 2 := by rw [← hEZ2, hZ2']
  obtain ⟨m, hm⟩ : ∃ m : Ω → ℝ, m = fun ω => r + σ * Z ω := ⟨_, rfl⟩
  have hm4 : MemLp m 4 := by rw [hm]; exact (memLp_const r).add (hZ4.const_mul σ)
  have hi2 : Integrable (fun ω => m ω ^ 2) := integrable_pow_of_memLp hm4 (by norm_num)
  have hi4 : Integrable (fun ω => m ω ^ 4) := integrable_pow_of_memLp hm4 (by norm_num)
  have hiZ : ∀ {k : ℕ}, k ≤ 4 → Integrable (fun ω => Z ω ^ k) := fun hk => integrable_pow_of_memLp hZ4 hk
  have hZ1 : Integrable Z := by simpa using hiZ (k := 1) (by norm_num)
  have hq := integral_quartic hZ1 (hiZ (k := 2) (by norm_num)) (hiZ (k := 3) (by norm_num))
    (hiZ (k := 4) (by norm_num))
  have hE2 : ∫ ω, m ω ^ 2 = r ^ 2 + σ ^ 2 * ∑ k, a k ^ 2 := by
    have := hq (r ^ 2) (2 * r * σ) (σ ^ 2) 0 0
    have e : ∀ ω, m ω ^ 2 = r ^ 2 + 2 * r * σ * Z ω + σ ^ 2 * Z ω ^ 2 + 0 * Z ω ^ 3 + 0 * Z ω ^ 4 :=
      fun ω => by simp only [hm]; ring
    simp_rw [e]
    rw [this, hEZ, hEZ2]; ring
  have hE4 : ∫ ω, m ω ^ 4 = r ^ 4 + 6 * r ^ 2 * σ ^ 2 * ∑ k, a k ^ 2 + 3 * σ ^ 4 * (∑ k, a k ^ 2) ^ 2 := by
    have := hq (r ^ 4) (4 * r ^ 3 * σ) (6 * r ^ 2 * σ ^ 2) (4 * r * σ ^ 3) (σ ^ 4)
    have e : ∀ ω, m ω ^ 4 = r ^ 4 + 4 * r ^ 3 * σ * Z ω + 6 * r ^ 2 * σ ^ 2 * Z ω ^ 2 +
        4 * r * σ ^ 3 * Z ω ^ 3 + σ ^ 4 * Z ω ^ 4 := fun ω => by simp only [hm]; ring
    simp_rw [e]
    rw [this, hEZ, hEZ2, hZ3, hZ4', hv]; ring
  simp_rw [hmZ]
  refine ⟨by simpa [hm] using hi2, by simpa [hm] using hi4, by simpa [hm] using hE2, ?_⟩
  have hE4' : ∫ ω, (r + σ * Z ω) ^ 4 = r ^ 4 + 6 * r ^ 2 * σ ^ 2 * ∑ k, a k ^ 2 + 3 * σ ^ 4 * (∑ k, a k ^ 2) ^ 2 := by
    simpa [hm] using hE4
  rw [hE4']
  have hT : 0 ≤ ∑ k, a k ^ 2 := Finset.sum_nonneg fun k _ => sq_nonneg (a k)
  nlinarith [pow_nonneg (sq_nonneg r) 2]


/-- The second moment of iid Gaussian gradients read through weights c (Σ c = 1) concentrates:
    P(|Σ c g² - s²| > 3/4 s²) ≤ 32/9 Σ c², s² = r² + σ². -/
lemma gaussian_second_moment_tail {n : ℕ} (ξ : Fin n → Ω → ℝ) (hind : iIndepFun ξ)
    (hlaw : ∀ k, HasLaw (ξ k) (gaussianReal 0 1) volume) (c : Fin n → ℝ) (hc : ∑ k, c k = 1)
    (r σ : ℝ) (hs : 0 < r ^ 2 + σ ^ 2) :
    volume {ω | 3 / 4 * (r ^ 2 + σ ^ 2) < |∑ k, c k * (r + σ * ξ k ω) ^ 2 - (r ^ 2 + σ ^ 2)|} ≤
      ENNReal.ofReal (32 / 9 * ∑ k, c k ^ 2) := by
  have hmom := fun k => gaussian_law_moments (hlaw k)
  have hiξ : ∀ k, ∀ {j : ℕ}, j ≤ 4 → Integrable (fun ω => ξ k ω ^ j) :=
    fun k j hj => integrable_pow_of_memLp (hmom k).1 hj
  have hq := fun k => integral_quartic (by simpa using hiξ k (j := 1) (by norm_num)) (hiξ k (j := 2) (by norm_num))
    (hiξ k (j := 3) (by norm_num)) (hiξ k (j := 4) (by norm_num))
  have hE2 : ∀ k, ∫ ω, (r + σ * ξ k ω) ^ 2 = r ^ 2 + σ ^ 2 := fun k => by
    have e : ∀ ω, (r + σ * ξ k ω) ^ 2 = r ^ 2 + 2 * r * σ * ξ k ω + σ ^ 2 * ξ k ω ^ 2 + 0 * ξ k ω ^ 3 +
        0 * ξ k ω ^ 4 := fun ω => by ring
    simp_rw [e]
    rw [hq k, (hmom k).2.1, (hmom k).2.2.1]
    simp
  have hE4 : ∀ k, ∫ ω, (r + σ * ξ k ω) ^ 4 = r ^ 4 + 6 * r ^ 2 * σ ^ 2 + 3 * σ ^ 4 := fun k => by
    have e : ∀ ω, (r + σ * ξ k ω) ^ 4 = r ^ 4 + 4 * r ^ 3 * σ * ξ k ω + 6 * r ^ 2 * σ ^ 2 * ξ k ω ^ 2 +
        4 * r * σ ^ 3 * ξ k ω ^ 3 + σ ^ 4 * ξ k ω ^ 4 := fun ω => by ring
    simp_rw [e]
    rw [hq k, (hmom k).2.1, (hmom k).2.2.1, (hmom k).2.2.2.1, (hmom k).2.2.2.2]
    simp
    ring
  have hg4 : ∀ k, MemLp (fun ω => r + σ * ξ k ω) 4 := fun k =>
    (memLp_const r).add ((hmom k).1.const_mul σ)
  set Y : Fin n → Ω → ℝ := fun k ω => c k * (r + σ * ξ k ω) ^ 2 with hY
  have hYm : ∀ k, MemLp (Y k) 2 := fun k => by
    rw [hY, memLp_two_iff_integrable_sq (by exact ((((hmom k).1.aestronglyMeasurable.const_mul σ).const_add r).pow 2).const_mul _)]
    have := (integrable_pow_of_memLp (hg4 k) (k := 4) le_rfl).const_mul (c k ^ 2)
    refine this.congr (Filter.Eventually.of_forall fun ω => ?_)
    ring
  have hEY : ∀ k, ∫ ω, Y k ω = c k * (r ^ 2 + σ ^ 2) := fun k => by
    simp only [hY]; rw [integral_const_mul, hE2 k]
  have hVY : ∀ k, variance (Y k) volume ≤ c k ^ 2 * (2 * (r ^ 2 + σ ^ 2) ^ 2) := fun k => by
    rw [variance_eq_sub (hYm k)]
    have h1 : ∫ ω, (Y k ω) ^ 2 = c k ^ 2 * (r ^ 4 + 6 * r ^ 2 * σ ^ 2 + 3 * σ ^ 4) := by
      have e : ∀ ω, Y k ω ^ 2 = c k ^ 2 * (r + σ * ξ k ω) ^ 4 := fun ω => by simp only [hY]; ring
      simp_rw [e]
      rw [integral_const_mul, hE4 k]
    simp only [Pi.pow_apply] at *
    rw [h1, hEY k]
    nlinarith [sq_nonneg (c k), sq_nonneg r, sq_nonneg σ, mul_nonneg (sq_nonneg (c k)) (sq_nonneg (r ^ 2))]
  have hVsum : variance (fun ω => ∑ k, Y k ω) volume = ∑ k, variance (Y k) volume := by
    have := IndepFun.variance_sum (μ := volume) (X := Y) (s := Finset.univ) (fun k _ => hYm k)
      (fun i _ j _ hij => by
        have h1 : ξ i ⟂ᵢ ξ j := hind.indepFun hij
        exact IndepFun.comp (φ := fun x => c i * (r + σ * x) ^ 2) (ψ := fun x => c j * (r + σ * x) ^ 2) h1
          (by fun_prop) (by fun_prop))
    have hfun : (fun ω => ∑ k, Y k ω) = ∑ k, Y k := funext fun ω => (Finset.sum_apply ω Finset.univ Y).symm
    exact (congrArg (fun F => variance F volume) hfun).trans this
  have hSm : MemLp (fun ω => ∑ k, Y k ω) 2 := memLp_finsetSum _ fun k _ => hYm k
  have hES : ∫ ω, ∑ k, Y k ω = r ^ 2 + σ ^ 2 := by
    rw [integral_finsetSum _ fun k _ => (hYm k).integrable (by norm_num)]
    simp only [hEY, ← Finset.sum_mul, hc, one_mul]
  have hcheb := meas_ge_le_variance_div_sq hSm (c := 3 / 4 * (r ^ 2 + σ ^ 2)) (by positivity)
  rw [hES] at hcheb
  refine (measure_mono fun ω hω => ?_).trans (hcheb.trans (ENNReal.ofReal_le_ofReal ?_))
  · have h : 3 / 4 * (r ^ 2 + σ ^ 2) < |∑ k, c k * (r + σ * ξ k ω) ^ 2 - (r ^ 2 + σ ^ 2)| := hω
    exact h.le
  · rw [hVsum, div_le_iff₀ (by positivity)]
    calc ∑ k, variance (Y k) volume ≤ ∑ k, c k ^ 2 * (2 * (r ^ 2 + σ ^ 2) ^ 2) := Finset.sum_le_sum fun k _ => hVY k
      _ = (∑ k, c k ^ 2) * (2 * (r ^ 2 + σ ^ 2) ^ 2) := by rw [Finset.sum_mul]
      _ = 32 / 9 * (∑ k, c k ^ 2) * (3 / 4 * (r ^ 2 + σ ^ 2)) ^ 2 := by ring


lemma ema_weights_pos {b : ℝ} {n : ℕ} (hn : 1 ≤ n) (hb0 : 0 < b) (hb1 : b < 1) (k : Fin n) :
    0 < Ops.emaWeights b n k := by
  rw [ema_weights_lag]
  have : 0 < 1 - b ^ n := by linarith [pow_lt_one₀ hb0.le hb1 (by omega : n ≠ 0)]
  have : 0 < 1 - b := by linarith
  positivity

/-- The constants of `frozen_ratio_rms`: the sandwich of `ratio_rms_sandwich` at K = 3, p = 32/9 Σc² ≤ 1/12. -/
lemma ratio_rms_arith {A s e Ta Tc Wsq M0 U : ℝ} (hA0 : 0 ≤ A) (hs0 : 0 < s) (he : 0 < e) (hTa0 : 0 ≤ Ta)
    (hTc : Tc ≤ 3 / 128) (hAs : Ta * s ^ 2 ≤ A) (hT3 : Wsq * Tc ≤ M0 * Ta)
    (hM2 : 2 ≤ M0)
    (hlow : (1 - Real.sqrt (3 * (32 / 9 * Tc))) * A / (2 * s + e) ^ 2 ≤ U)
    (hup : U ≤ A / (s / 2 + e) ^ 2 + min (Wsq * (32 / 9 * Tc)) (Real.sqrt (3 * (32 / 9 * Tc)) * A / e ^ 2)) :
    A / (8 * (s + e) ^ 2) ≤ U ∧ U ≤ (4 + 15 * M0) * A / (s + e) ^ 2 := by
  have hD : 0 < (s + e) ^ 2 := by positivity
  have hp14 : Real.sqrt (3 * (32 / 9 * Tc)) ≤ 1 / 2 := by
    rw [Real.sqrt_le_iff]; constructor <;> nlinarith
  have hsq0 : 0 ≤ Real.sqrt (3 * (32 / 9 * Tc)) := Real.sqrt_nonneg _
  have hX : 0 ≤ A / (s + e) ^ 2 := by positivity
  constructor
  · calc A / (8 * (s + e) ^ 2) ≤ (1 / 2 * A) / (2 * s + e) ^ 2 := by
          rw [div_le_div_iff₀ (by positivity) (by positivity)]
          have : (2 * s + e) ^ 2 ≤ 4 * (s + e) ^ 2 := by nlinarith
          nlinarith [mul_le_mul_of_nonneg_left this hA0]
      _ ≤ (1 - Real.sqrt (3 * (32 / 9 * Tc))) * A / (2 * s + e) ^ 2 :=
          div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (by linarith) hA0) (by positivity)
      _ ≤ _ := hlow
  · refine hup.trans ?_
    have h1 : A / (s / 2 + e) ^ 2 ≤ 4 * (A / (s + e) ^ 2) := by
      calc A / (s / 2 + e) ^ 2 ≤ A / ((s + e) ^ 2 / 4) :=
            div_le_div_of_nonneg_left hA0 (by positivity) (by nlinarith)
        _ = 4 * (A / (s + e) ^ 2) := by field_simp
    have h2 : min (Wsq * (32 / 9 * Tc)) (Real.sqrt (3 * (32 / 9 * Tc)) * A / e ^ 2) ≤
        15 * M0 * (A / (s + e) ^ 2) := by
      rcases le_total e s with hes | hse
      · refine (min_le_left _ _).trans ?_
        have hsa : Ta ≤ 4 * (A / (s + e) ^ 2) := by
          rw [← mul_div_assoc, le_div_iff₀ hD]
          have : (s + e) ^ 2 ≤ 4 * s ^ 2 := by nlinarith
          nlinarith [mul_le_mul_of_nonneg_left this hTa0]
        have hM0 : 0 ≤ M0 := by linarith
        calc Wsq * (32 / 9 * Tc) = 32 / 9 * (Wsq * Tc) := by ring
          _ ≤ 32 / 9 * (M0 * Ta) := by linarith
          _ ≤ 32 / 9 * (M0 * (4 * (A / (s + e) ^ 2))) := by
              have := mul_le_mul_of_nonneg_left hsa hM0
              linarith
          _ ≤ _ := by nlinarith [mul_nonneg hM0 hX]
      · refine (min_le_right _ _).trans ?_
        have : Real.sqrt (3 * (32 / 9 * Tc)) * A / e ^ 2 ≤ 1 / 2 * A / e ^ 2 :=
          div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hp14 hA0) (by positivity)
        refine this.trans ?_
        calc 1 / 2 * A / e ^ 2 ≤ 1 / 2 * A / ((s + e) ^ 2 / 4) :=
              div_le_div_of_nonneg_left (by positivity) (by positivity) (by nlinarith)
          _ = 2 * (A / (s + e) ^ 2) := by field_simp; ring
          _ ≤ _ := by nlinarith
    calc A / (s / 2 + e) ^ 2 + min (Wsq * (32 / 9 * Tc)) (Real.sqrt (3 * (32 / 9 * Tc)) * A / e ^ 2)
        ≤ 4 * (A / (s + e) ^ 2) + 15 * M0 * (A / (s + e) ^ 2) := add_le_add h1 h2
      _ = _ := by ring

/-- **Frozen ratio RMS**: Adam's executed step under iid Gaussian gradients at a frozen parameter. -/
theorem frozen_ratio_rms {n : ℕ} (hn : 1 ≤ n) (ξ : Fin n → Ω → ℝ) (hmeas : ∀ k, Measurable (ξ k))
    (hind : iIndepFun ξ) (hlaw : ∀ k, HasLaw (ξ k) (gaussianReal 0 1) volume)
    (b1 b2 e r σ : ℝ) (hb1 : 0 ≤ b1) (hlt : b1 ^ 2 < b2) (hb2 : b2 < 1) (he : 0 < e)
    (hs : 0 < r ^ 2 + σ ^ 2) (hc : 2 * max (1 / (n : ℝ)) (1 - b2) ≤ 3 / 128)
    (g : Ω → ℕ → ℝ) (hg : ∀ ω (k : Fin n), g ω (k + 1) = r + σ * ξ k ω) :
    (r ^ 2 + σ ^ 2 * ∑ k, Ops.emaWeights b1 n k ^ 2) /
        (8 * (Real.sqrt (r ^ 2 + σ ^ 2) + e) ^ 2) ≤ ∫ ω, Ops.adamUpdate b1 b2 e (g ω) n ^ 2 ∧
    ∫ ω, Ops.adamUpdate b1 b2 e (g ω) n ^ 2 ≤
      (4 + 15 * (2 * (1 - b1 ^ 2) / (b2 - b1 ^ 2))) * (r ^ 2 + σ ^ 2 * ∑ k, Ops.emaWeights b1 n k ^ 2) /
        (Real.sqrt (r ^ 2 + σ ^ 2) + e) ^ 2 := by
  have hb10 : 0 ≤ b1 := hb1
  have hb20 : 0 < b2 := (sq_nonneg b1).trans_lt hlt
  have hb11 : b1 < 1 := by nlinarith
  set a := Ops.emaWeights b1 n with ha
  set c := Ops.emaWeights b2 n with hcdef
  have ha1 : ∑ k, a k = 1 := Ops.sum_emaWeights hb10 hb11 hn
  have hc1 : ∑ k, c k = 1 := Ops.sum_emaWeights hb20.le hb2 hn
  have ha0 : ∀ k, 0 ≤ a k := fun k => by
    rw [ha, ema_weights_lag]
    exact div_nonneg (mul_nonneg (by linarith) (pow_nonneg hb10 _)) (by linarith [pow_le_one₀ hb10 hb11.le (n := n)])
  have hc0 : ∀ k, 0 < c k := ema_weights_pos hn hb20 hb2
  have hrew : ∀ ω, Ops.adamUpdate b1 b2 e (g ω) n =
      (∑ k, a k * (r + σ * ξ k ω)) / (Real.sqrt (∑ k, c k * (r + σ * ξ k ω) ^ 2) + e) := fun ω => by
    rw [Ops.adamUpdate_eq]
    simp only [hg ω, ha, hcdef]
  simp_rw [hrew]
  obtain ⟨hi2, hi4, hE2, hE4⟩ := gaussian_first_moment ξ hind hlaw a ha1 r σ
  have htail := gaussian_second_moment_tail ξ hind hlaw c hc1 r σ hs
  set A := r ^ 2 + σ ^ 2 * ∑ k, a k ^ 2 with hA
  set s := Real.sqrt (r ^ 2 + σ ^ 2) with hsdef
  have hs0 : 0 < s := Real.sqrt_pos.2 hs
  have hs2 : s ^ 2 = r ^ 2 + σ ^ 2 := Real.sq_sqrt hs.le
  have hTa : ∑ k, a k ^ 2 ≤ 1 := by
    calc ∑ k, a k ^ 2 ≤ ∑ k, a k := Finset.sum_le_sum fun k _ => by
          have : a k ≤ 1 := ha1 ▸ Finset.single_le_sum (fun j _ => ha0 j) (Finset.mem_univ k)
          nlinarith [ha0 k]
      _ = 1 := ha1
  have hTa0 : 0 ≤ ∑ k, a k ^ 2 := Finset.sum_nonneg fun k _ => sq_nonneg _
  have hTc : ∑ k, c k ^ 2 ≤ 3 / 128 := by
    have hW := (sde_filtered_noise_identity_holds b2 n hb20.le hb2 hn).2.2
    rw [← emaWeights_sq_sum] at hW
    linarith
  have hTc0 : 0 ≤ ∑ k, c k ^ 2 := Finset.sum_nonneg fun k _ => sq_nonneg _
  have hA0 : 0 ≤ A := by positivity
  have hAs : (∑ k, a k ^ 2) * s ^ 2 ≤ A := by
    rw [hs2, hA]; nlinarith [sq_nonneg r]
  have hmeasm : Measurable (fun ω => ∑ k, a k * (r + σ * ξ k ω)) := by
    have := fun k => hmeas k
    fun_prop
  have hmeasv : Measurable (fun ω => ∑ k, c k * (r + σ * ξ k ω) ^ 2) := by
    have := fun k => hmeas k
    fun_prop
  have hWn : 0 ≤ ∑ k, a k ^ 2 / c k := Finset.sum_nonneg fun k _ => div_nonneg (sq_nonneg _) (hc0 k).le
  have hsand := ratio_rms_sandwich (fun ω => ∑ k, a k * (r + σ * ξ k ω))
    (fun ω => ∑ k, c k * (r + σ * ξ k ω) ^ 2) hmeasm hmeasv hi2 hi4 s e (Real.sqrt (∑ k, a k ^ 2 / c k))
    (32 / 9 * ∑ k, c k ^ 2) 3 hs0 he (by positivity) (by norm_num)
    (fun ω => Finset.sum_nonneg fun k _ => mul_nonneg (hc0 k).le (sq_nonneg _))
    (fun ω => by
      rw [Real.sq_sqrt hWn]
      exact weighted_cauchy a c hc0 _)
    (by rw [hs2]; exact htail) (by rw [hE2]; simpa [hA] using hE4)
  rw [hE2] at hsand
  obtain ⟨hlow, hup⟩ := hsand
  have hW2 : Real.sqrt (∑ k, a k ^ 2 / c k) ^ 2 = ∑ k, a k ^ 2 / c k := Real.sq_sqrt hWn
  rw [hW2] at hup
  have hM2 : 2 ≤ 2 * (1 - b1 ^ 2) / (b2 - b1 ^ 2) := by
    rw [le_div_iff₀ (by linarith)]; nlinarith
  exact ratio_rms_arith hA0 hs0 he hTa0 hTc hAs (ema_weight_ratio (n := n) hb10 hlt hb2) hM2 hlow hup

end TensorEngine
