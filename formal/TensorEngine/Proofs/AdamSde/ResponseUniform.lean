/- The linear response of the Adam step with a remainder constant free of Λ = √(Σ a²/c) (`claims/adam_sde.py`):
   along the line x + s𝟙 the step's second derivative is at most κ = 2/(√V + e)² + 4|m|/(√V (√V + e)²) (pathwise,
   `Line.lean`; the fundamental theorem of calculus off the one point where V may vanish), so
   E|D(ξ + τ𝟙) − D(ξ)| ≤ ∫_0^τ E κ(ξ + s𝟙) ds (Tonelli), and Taylor gives |R(r) − R(0) − r R'(0)| ≤ M r²/2 on |r| ≤ 1
   when E κ ≤ M on |s| ≤ 1. Two majorants of κ: (2 + 4|m|/√V)/e², with E ≤ (2 + 4√(2K))/e² when E[1/V] ≤ K, and the
   e-free 2/V + 4|m|/V^{3/2} (V > 0 a.s.), with E ≤ 2K₁ + 4√(2K₃) when E[1/V] ≤ K₁ and E[1/V³] ≤ K₃ (AM–GM,
   E m² ≤ 1 + s²). |r| > 1 uses |R(r)| ≤ (1 + |r|)/e. -/
import Mathlib.MeasureTheory.Integral.DivergenceTheorem
import TensorEngine.Proofs.AdamSde.Response

open MeasureTheory ProbabilityTheory Set Interval

noncomputable section

namespace TensorEngine.AdamSde

variable {n : ℕ}

/-- R(r) = E upd(ξ + r𝟙) has derivative E D(ξ + τ𝟙) at every τ. -/
lemma hasDerivAt_mean {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k)
    (hac : ∀ k, c k = 0 → a k = 0) (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (τ : ℝ) :
    HasDerivAt (fun r => ∫ x, upd a c e (fun k => x k + r) ∂γ n) (∫ x, stepD a c e (fun k => x k + τ) ∂γ n) τ := by
  have h : HasDerivAt (fun s => ∫ x, upd a c e (fun k => x k + τ + s) ∂γ n)
      (∫ x, stepD a c e (fun k => x k + τ) ∂γ n) (τ - τ) := by
    rw [sub_self]
    exact hasDerivAt_of_sq_bound fun s => by simpa using response_bound he hc0 hac ha hc τ s
  convert h.comp_sub_const τ τ using 1
  funext r
  congr 1
  funext x
  congr 1
  funext k
  ring

/-- The pathwise curvature bound κ = 2/(√V + e)² + 4|m|/(√V (√V + e)²) (V = Σ c y², m = Σ a y). -/
def kappa (a c : Fin n → ℝ) (e : ℝ) (y : Fin n → ℝ) : ℝ :=
  2 / (Real.sqrt (∑ k, c k * y k ^ 2) + e) ^ 2 +
    4 * |∑ k, a k * y k| / (Real.sqrt (∑ k, c k * y k ^ 2) * (Real.sqrt (∑ k, c k * y k ^ 2) + e) ^ 2)

lemma measurable_kappa (a c : Fin n → ℝ) (e : ℝ) : Measurable (kappa a c e) := by
  unfold kappa
  fun_prop

lemma kappa_shift {a c : Fin n → ℝ} (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (e : ℝ) (x : Fin n → ℝ) (s : ℝ) :
    kappa a c e (fun k => x k + s) =
      2 / (Real.sqrt ((s + ∑ k, c k * x k) ^ 2 + (∑ k, c k * x k ^ 2 - (∑ k, c k * x k) ^ 2)) + e) ^ 2 +
      4 * |∑ k, a k * x k + s| /
        (Real.sqrt ((s + ∑ k, c k * x k) ^ 2 + (∑ k, c k * x k ^ 2 - (∑ k, c k * x k) ^ 2)) *
          (Real.sqrt ((s + ∑ k, c k * x k) ^ 2 + (∑ k, c k * x k ^ 2 - (∑ k, c k * x k) ^ 2)) + e) ^ 2) := by
  unfold kappa
  rw [sum_a_shift ha, sum_c_shift hc]

lemma stepD_shift {a c : Fin n → ℝ} (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (e : ℝ) (x : Fin n → ℝ) (s : ℝ) :
    stepD a c e (fun k => x k + s) = dform (∑ k, a k * x k + s) (s + ∑ k, c k * x k)
      (Real.sqrt ((s + ∑ k, c k * x k) ^ 2 + (∑ k, c k * x k ^ 2 - (∑ k, c k * x k) ^ 2))) e := by
  unfold stepD
  rw [sum_a_shift ha, sum_a_shift hc, sum_c_shift hc, add_comm (∑ k, c k * x k) s]

/-- Pathwise: |D(x + τ𝟙) − D(x)| ≤ ∫_{Ι 0 τ} κ(x + s𝟙) ds, by the fundamental theorem of calculus off the point where
    q = √V vanishes (σ = 0 only), with |g''| ≤ κ where q > 0 and g'' = 0 (Lean's x/0) where q = 0. -/
lemma stepD_sub_le {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k) (hac : ∀ k, c k = 0 → a k = 0)
    (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (x : Fin n → ℝ) (τ : ℝ) :
    ENNReal.ofReal |stepD a c e (fun k => x k + τ) - stepD a c e x| ≤
      ∫⁻ s in Ι 0 τ, ENNReal.ofReal (kappa a c e (fun k => x k + s)) := by
  have hx : stepD a c e x = stepD a c e (fun k => x k + 0) := by simp
  rw [hx]
  simp_rw [stepD_shift ha hc e x, kappa_shift ha hc e x]
  have hσ0 := sigma_nonneg hc0 hc x
  have hline := line_hyp hc0 hac ha hc x
  set m₀ := ∑ k, a k * x k
  set C₀ := ∑ k, c k * x k
  set σ := ∑ k, c k * x k ^ 2 - C₀ ^ 2
  set Λ := Real.sqrt (∑ k, a k ^ 2 / c k)
  set q : ℝ → ℝ := fun s => Real.sqrt ((s + C₀) ^ 2 + σ)
  set D : ℝ → ℝ := fun s => dform (m₀ + s) (s + C₀) (q s) e
  set d2 : ℝ → ℝ := fun s => d2form (m₀ + s) (s + C₀) (q s) e
  set κ : ℝ → ℝ := fun s => 2 / (q s + e) ^ 2 + 4 * |m₀ + s| / (q s * (q s + e) ^ 2)
  show ENNReal.ofReal |D τ - D 0| ≤ ∫⁻ s in Ι 0 τ, ENNReal.ofReal (κ s)
  have hd2 : ∀ s, |d2 s| ≤ κ s ∧ |d2 s| ≤ (2 + 4 * Λ) / e ^ 2 := fun s => by
    rcases (Real.sqrt_nonneg ((s + C₀) ^ 2 + σ)).eq_or_lt with h | h
    · have hq : q s = 0 := h.symm
      simp only [d2, κ, d2form, hq]
      simp only [zero_mul, mul_zero, div_zero, add_zero, abs_zero, zero_add, zero_pow three_ne_zero]
      exact ⟨by positivity, by positivity⟩
    · have hw : |s + C₀| ≤ q s := Real.abs_le_sqrt (by linarith)
      exact ⟨abs_d2form_le_sharp h he.le hw,
        abs_d2form_le h he (Real.sqrt_nonneg _) hw (hline s)⟩
  have hderiv : ∀ s ∈ Ioo (min 0 τ) (max 0 τ) \ {-C₀}, HasDerivAt D (d2 s) s := fun s hs => by
    have h : s + C₀ ≠ 0 := fun h => hs.2 (by simp only [mem_singleton_iff]; linarith)
    exact hasDerivAt_dform e he.le (by positivity)
  have hcont : Continuous D := by
    rcases hσ0.eq_or_lt with hσ | hσ
    · -- σ = 0: m₀ = C₀ and D(s) = e / (|s + C₀| + e)²
      have hm : m₀ = C₀ := by
        have h := hline (-C₀)
        rw [← hσ, neg_add_cancel] at h
        norm_num at h
        linarith
      have hD : D = fun s => e / (|s + C₀| + e) ^ 2 := funext fun s => by
        simp only [D, q]
        rw [← hσ, add_zero, Real.sqrt_sq_eq_abs, hm, add_comm C₀ s, dform_self he]
      rw [hD]
      exact Continuous.div continuous_const (by fun_prop) fun s => by positivity
    · exact continuous_iff_continuousAt.2 fun s => (hasDerivAt_dform (m₀ := m₀) e he.le
        (by positivity : 0 < (s + C₀) ^ 2 + σ)).continuousAt
  have hmeas : Measurable d2 := by
    simp only [d2, q, d2form]
    fun_prop
  have hint : IntegrableOn d2 (Ι 0 τ) :=
    Measure.integrableOn_of_bounded (by simp [Real.volume_uIoc]) hmeas.aestronglyMeasurable
      (ae_of_all _ fun s => by rw [Real.norm_eq_abs]; exact (hd2 s).2)
  have hftc : ∫ s in (0 : ℝ)..τ, d2 s = D τ - D 0 :=
    integral_eq_of_hasDerivAt_off_countable D d2 (countable_singleton _) hcont.continuousOn hderiv
      (intervalIntegrable_iff.2 hint)
  calc ENNReal.ofReal |D τ - D 0| ≤ ENNReal.ofReal (∫ s in Ι 0 τ, |d2 s|) := by
        rw [← hftc]
        exact ENNReal.ofReal_le_ofReal (by
          simpa only [Real.norm_eq_abs] using intervalIntegral.norm_integral_le_integral_norm_uIoc (f := d2)
            (a := 0) (b := τ) (μ := volume))
    _ = ∫⁻ s in Ι 0 τ, ENNReal.ofReal |d2 s| :=
        ofReal_integral_eq_lintegral_ofReal hint.abs (Filter.Eventually.of_forall fun s => abs_nonneg _)
    _ ≤ _ := setLIntegral_mono' measurableSet_uIoc fun s _ => ENNReal.ofReal_le_ofReal (hd2 s).1

/-- |E D(ξ + τ𝟙) − E D(ξ)| ≤ M |τ| when E κ(ξ + s𝟙) ≤ M on |s| ≤ |τ|: the pathwise `stepD_sub_le` and Tonelli. -/
lemma mean_stepD_lip {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k)
    (hac : ∀ k, c k = 0 → a k = 0) (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) {M τ : ℝ} (hM : 0 ≤ M)
    (hκ : ∀ s, |s| ≤ |τ| → ∫⁻ x, ENNReal.ofReal (kappa a c e (fun k => x k + s)) ∂γ n ≤ ENNReal.ofReal M) :
    |∫ x, stepD a c e (fun k => x k + τ) ∂γ n - ∫ x, stepD a c e (fun k => x k + 0) ∂γ n| ≤ M * |τ| := by
  have i1 := integrable_stepD he hc0 hac ha hc τ
  have i0 := integrable_stepD he hc0 hac ha hc 0
  have hmeas : Measurable fun p : (Fin n → ℝ) × ℝ => ENNReal.ofReal (kappa a c e (fun k => p.1 k + p.2)) :=
    ENNReal.measurable_ofReal.comp ((measurable_kappa a c e).comp (by fun_prop))
  set F : (Fin n → ℝ) → ℝ := fun x => stepD a c e (fun k => x k + τ)
  set F0 : (Fin n → ℝ) → ℝ := fun x => stepD a c e (fun k => x k + 0)
  have hlin : ∫⁻ x, ENNReal.ofReal |F x - F0 x| ∂γ n ≤ ENNReal.ofReal (M * |τ|) := by
    calc ∫⁻ x, ENNReal.ofReal |F x - F0 x| ∂γ n
        ≤ ∫⁻ x, (∫⁻ s in Ι 0 τ, ENNReal.ofReal (kappa a c e (fun k => x k + s))) ∂γ n :=
          lintegral_mono fun x => by simpa [F, F0] using stepD_sub_le he hc0 hac ha hc x τ
      _ = ∫⁻ s in Ι 0 τ, ∫⁻ x, ENNReal.ofReal (kappa a c e (fun k => x k + s)) ∂γ n :=
          lintegral_lintegral_swap hmeas.aemeasurable
      _ ≤ ∫⁻ s in Ι 0 τ, ENNReal.ofReal M := setLIntegral_mono' measurableSet_uIoc fun s hs => hκ s (by
          rcases Set.mem_uIoc.1 hs with h | h <;> rw [abs_le] <;> constructor <;> cases abs_cases τ <;> linarith)
      _ = ENNReal.ofReal (M * |τ|) := by
          rw [setLIntegral_const, Real.volume_uIoc, sub_zero, ← ENNReal.ofReal_mul hM]
  clear_value F F0
  calc |∫ x, F x ∂γ n - ∫ x, F0 x ∂γ n| = |∫ x, (F x - F0 x) ∂γ n| := by rw [integral_sub i1 i0]
    _ ≤ ∫ x, |F x - F0 x| ∂γ n := abs_integral_le_integral_abs
    _ = (∫⁻ x, ENNReal.ofReal |F x - F0 x| ∂γ n).toReal :=
        integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun x => abs_nonneg _)
          (i1.sub i0).abs.aestronglyMeasurable
    _ ≤ M * |τ| := ENNReal.toReal_le_of_le_ofReal (by positivity) hlin

/-- The linear response on |r| ≤ 1 from a curvature bound: |E upd(ξ + r𝟙) − E upd(ξ) − r E D(ξ)| ≤ M r²/2 when
    E κ(ξ + s𝟙) ≤ M for |s| ≤ 1 (`mean_stepD_lip` and `taylor_sq`). -/
theorem response_of_kappa {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k)
    (hac : ∀ k, c k = 0 → a k = 0) (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) {M : ℝ} (hM : 0 ≤ M)
    (hκ : ∀ s, |s| ≤ 1 → ∫⁻ x, ENNReal.ofReal (kappa a c e (fun k => x k + s)) ∂γ n ≤ ENNReal.ofReal M)
    {r : ℝ} (hr : |r| ≤ 1) :
    |∫ x, upd a c e (fun k => x k + r) ∂γ n - ∫ x, upd a c e (fun k => x k + 0) ∂γ n -
        r * ∫ x, stepD a c e (fun k => x k + 0) ∂γ n| ≤ M / 2 * r ^ 2 :=
  taylor_sq (g := fun r => ∫ x, upd a c e (fun k => x k + r) ∂γ n)
    (D := fun τ => ∫ x, stepD a c e (fun k => x k + τ) ∂γ n) (hasDerivAt_mean he hc0 hac ha hc) r
    fun _ hτ => mean_stepD_lip he hc0 hac ha hc hM fun s hs => hκ s (hs.trans (hτ.trans hr))

/-- E Σ a (ξ + s)² = 1 + s² for Σ a = 1. -/
lemma integral_sum_shift_sq {a : Fin n → ℝ} (ha : ∑ k, a k = 1) (s : ℝ) :
    ∫ x, ∑ k, a k * (x k + s) ^ 2 ∂γ n = 1 + s ^ 2 := by
  have hp : ∀ y : ℝ, (y + s) ^ 2 = 0 * y ^ 4 + 0 * y ^ 3 + 1 * y ^ 2 + 2 * s * y + s ^ 2 := fun y => by ring
  have hi : Integrable (fun y : ℝ => (y + s) ^ 2) N1 := by
    simp_rw [hp]
    exact integrable_poly _ _ _ _ _
  have h1 : ∀ k, ∫ x, (x k + s) ^ 2 ∂γ n = 1 + s ^ 2 := fun k => by
    rw [integral_coord k (by fun_prop : Measurable fun y : ℝ => (y + s) ^ 2)]
    simp_rw [hp]
    rw [integral_poly]
    ring
  rw [integral_finsetSum _ fun k _ => (integrable_coord_comp k hi).const_mul _]
  simp_rw [integral_const_mul, h1, ← Finset.sum_mul, ha, one_mul]

lemma integrable_sum_shift_sq (a : Fin n → ℝ) (s : ℝ) :
    Integrable (fun x : Fin n → ℝ => ∑ k, a k * (x k + s) ^ 2) (γ n) :=
  integrable_finsetSum _ fun k _ => (integrable_coord_comp k (f := fun y => (y + s) ^ 2) (by
    simpa using ((integrable_pow_gauss 2).add ((integrable_pow_gauss 1).const_mul (2 * s))).add
      (integrable_const (s ^ 2)) |>.congr (Filter.Eventually.of_forall fun y => by simp; ring))).const_mul _

/-- AM–GM: 2|m| w ≤ l A + w²/l for l > 0 and m² ≤ A. -/
lemma amgm_mul {m w A l : ℝ} (hl : 0 < l) (hmA : m ^ 2 ≤ A) : 2 * |m| * w ≤ l * A + w ^ 2 / l := by
  have h : 2 * |m| * w * l ≤ (l * m ^ 2 + w ^ 2 / l) * l := by
    have : (l * m ^ 2 + w ^ 2 / l) * l = (l * |m|) ^ 2 + w ^ 2 := by
      rw [mul_pow, sq_abs]
      field_simp
    nlinarith [sq_nonneg (l * |m| - w)]
  nlinarith [le_of_mul_le_mul_right h hl, mul_le_mul_of_nonneg_left hmA hl.le]

/-- The negative-moment hypothesis along the line: E[1/V(ξ + s𝟙)^p] ≤ K for |s| ≤ 1 (with 1/V^p integrable). -/
def NegMomentLine (c : Fin n → ℝ) (p : ℕ) (K : ℝ) : Prop :=
  ∀ s : ℝ, |s| ≤ 1 → Integrable (fun x : Fin n → ℝ => 1 / (∑ k, c k * (s + x k) ^ 2) ^ p) (γ n) ∧
    ∫ x, 1 / (∑ k, c k * (s + x k) ^ 2) ^ p ∂γ n ≤ K

lemma NegMomentLine.shift {c : Fin n → ℝ} {p : ℕ} {K : ℝ} (h : NegMomentLine c p K) {s : ℝ} (hs : |s| ≤ 1) :
    Integrable (fun x : Fin n → ℝ => 1 / (∑ k, c k * (x k + s) ^ 2) ^ p) (γ n) ∧
      ∫ x, 1 / (∑ k, c k * (x k + s) ^ 2) ^ p ∂γ n ≤ K := by
  simpa only [add_comm s] using h s hs

/-- E[l A + W/l] ≤ 2√(2K) at l = √(K/2), for A = Σ a (ξ + s)² (E A = 1 + s² ≤ 2 on |s| ≤ 1) and E W ≤ K. -/
lemma integral_amgm_le {a : Fin n → ℝ} (ha : ∑ k, a k = 1) {W : (Fin n → ℝ) → ℝ} (hW : Integrable W (γ n))
    {K s : ℝ} (hK : 0 < K) (hs : |s| ≤ 1) (hWK : ∫ x, W x ∂γ n ≤ K) :
    Integrable (fun x => Real.sqrt (K / 2) * ∑ k, a k * (x k + s) ^ 2 + W x / Real.sqrt (K / 2)) (γ n) ∧
      ∫ x, (Real.sqrt (K / 2) * ∑ k, a k * (x k + s) ^ 2 + W x / Real.sqrt (K / 2)) ∂γ n ≤ 2 * Real.sqrt (2 * K) := by
  set l := Real.sqrt (K / 2)
  have hl : 0 < l := Real.sqrt_pos.2 (by positivity)
  have hl2 : l ^ 2 = K / 2 := Real.sq_sqrt (by positivity)
  have hsq : Real.sqrt (2 * K) = 2 * l := by
    rw [show 2 * K = 2 ^ 2 * (K / 2) by ring, Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
  have hA := integrable_sum_shift_sq a s
  refine ⟨(hA.const_mul l).add (hW.div_const l), ?_⟩
  rw [integral_add (hA.const_mul l) (hW.div_const l), integral_const_mul, integral_div, integral_sum_shift_sq ha s]
  have hs2 : s ^ 2 ≤ 1 := by nlinarith [abs_nonneg s, sq_abs s]
  have h1 : l * (1 + s ^ 2) ≤ l * 2 := by gcongr; linarith
  have h2 : (∫ x, W x ∂γ n) / l ≤ K / l := by gcongr
  have h3 : l * 2 + K / l = 2 * Real.sqrt (2 * K) := by
    rw [hsq, show K = 2 * l ^ 2 by linarith]
    field_simp
    ring
  linarith

/-- E κ(ξ + s𝟙) ≤ (2 + 4 √(2K)) / e² when |s| ≤ 1 and E[1/V(ξ + s𝟙)] ≤ K: κ ≤ (2 + 4|m|/√V)/e², `amgm_mul` with
    m² ≤ Σ a y² (Jensen) and `integral_amgm_le`. -/
lemma lintegral_kappa_le {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k) (ha0 : ∀ k, 0 ≤ a k)
    (ha : ∑ k, a k = 1) {K s : ℝ} (hK : 0 < K) (hs : |s| ≤ 1) (hV : NegMomentLine c 1 K) :
    ∫⁻ x, ENNReal.ofReal (kappa a c e (fun k => x k + s)) ∂γ n ≤
      ENNReal.ofReal ((2 + 4 * Real.sqrt (2 * K)) / e ^ 2) := by
  obtain ⟨hVi, hVK⟩ := hV.shift hs
  simp only [pow_one] at hVi hVK
  obtain ⟨hGi, hGK⟩ := integral_amgm_le ha hVi hK hs hVK
  set l := Real.sqrt (K / 2)
  have hl : 0 < l := Real.sqrt_pos.2 (by positivity)
  set G : (Fin n → ℝ) → ℝ := fun x => l * ∑ k, a k * (x k + s) ^ 2 + 1 / (∑ k, c k * (x k + s) ^ 2) / l
  have hpt : ∀ x, kappa a c e (fun k => x k + s) ≤ 2 / e ^ 2 + 2 / e ^ 2 * G x := fun x => by
    set V := ∑ k, c k * (x k + s) ^ 2
    set m := ∑ k, a k * (x k + s)
    have hV0 : 0 ≤ V := Finset.sum_nonneg fun k _ => mul_nonneg (hc0 k) (sq_nonneg _)
    have hj := sigma_nonneg ha0 ha (fun k => x k + s)
    have hamgm := amgm_mul (w := 1 / Real.sqrt V) hl (by linarith : m ^ 2 ≤ ∑ k, a k * (x k + s) ^ 2)
    rw [div_pow, one_pow, Real.sq_sqrt hV0] at hamgm
    have hqe : e ^ 2 ≤ (Real.sqrt V + e) ^ 2 := pow_le_pow_left₀ he.le (by linarith [Real.sqrt_nonneg V]) 2
    have h1 : 2 / (Real.sqrt V + e) ^ 2 ≤ 2 / e ^ 2 := div_le_div_of_nonneg_left (by norm_num) (by positivity) hqe
    have h2 : 4 * |m| / (Real.sqrt V * (Real.sqrt V + e) ^ 2) ≤ 2 / e ^ 2 * (2 * |m| * (1 / Real.sqrt V)) := by
      rw [← div_div, show 2 / e ^ 2 * (2 * |m| * (1 / Real.sqrt V)) = 4 * |m| / Real.sqrt V / e ^ 2 by ring]
      exact div_le_div_of_nonneg_left (by positivity) (by positivity) hqe
    have h3 := mul_le_mul_of_nonneg_left hamgm (by positivity : (0 : ℝ) ≤ 2 / e ^ 2)
    simp only [kappa, G]
    linarith
  have hG : Integrable (fun x => 2 / e ^ 2 + 2 / e ^ 2 * G x) (γ n) := (integrable_const _).add (hGi.const_mul _)
  calc ∫⁻ x, ENNReal.ofReal (kappa a c e (fun k => x k + s)) ∂γ n
      ≤ ∫⁻ x, ENNReal.ofReal (2 / e ^ 2 + 2 / e ^ 2 * G x) ∂γ n :=
        lintegral_mono fun x => ENNReal.ofReal_le_ofReal (hpt x)
    _ = ENNReal.ofReal (∫ x, (2 / e ^ 2 + 2 / e ^ 2 * G x) ∂γ n) := (ofReal_integral_eq_lintegral_ofReal hG
        (Filter.Eventually.of_forall fun x =>
          (show 0 ≤ kappa a c e (fun k => x k + s) by unfold kappa; positivity).trans (hpt x))).symm
    _ ≤ _ := by
        refine ENNReal.ofReal_le_ofReal ?_
        rw [integral_add (integrable_const _) (hGi.const_mul _), integral_const_mul, integral_const]
        simp only [probReal_univ, smul_eq_mul, one_mul]
        have := mul_le_mul_of_nonneg_left hGK (by positivity : (0 : ℝ) ≤ 2 / e ^ 2)
        have h : 2 / e ^ 2 + 2 / e ^ 2 * (2 * Real.sqrt (2 * K)) = (2 + 4 * Real.sqrt (2 * K)) / e ^ 2 := by ring
        linarith

/-- V(x + s𝟙) = Σ c (x + s)² > 0 for a.e. x when Σ c = 1, c ≥ 0 (a coordinate with c_k > 0 has no atom). -/
lemma ae_sum_sq_pos {c : Fin n → ℝ} (hc0 : ∀ k, 0 ≤ c k) (hc : ∑ k, c k = 1) (s : ℝ) :
    ∀ᵐ x ∂γ n, 0 < ∑ k, c k * (x k + s) ^ 2 := by
  obtain ⟨k, hk⟩ : ∃ k, c k ≠ 0 := by
    by_contra h
    simp only [not_exists, ne_eq, not_not] at h
    simp [h] at hc
  have hk0 : 0 < c k := lt_of_le_of_ne (hc0 k) (Ne.symm hk)
  have := nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
  have hnull : γ n ((fun x : Fin n → ℝ => x k) ⁻¹' {-s}) = 0 := by
    rw [(measurePreserving_eval (fun _ : Fin n => N1) k).measure_preimage
      (measurableSet_singleton _).nullMeasurableSet]
    exact measure_singleton _
  rw [ae_iff]
  refine measure_mono_null (fun x hx => ?_) hnull
  have hx : ∑ j, c j * (x j + s) ^ 2 ≤ 0 := not_lt.1 hx
  have hle : c k * (x k + s) ^ 2 ≤ ∑ j, c j * (x j + s) ^ 2 :=
    Finset.single_le_sum (f := fun j => c j * (x j + s) ^ 2) (fun j _ => mul_nonneg (hc0 j) (sq_nonneg _))
      (Finset.mem_univ k)
  have h0 : (x k + s) ^ 2 = 0 := by nlinarith [sq_nonneg (x k + s), mul_nonneg hk0.le (sq_nonneg (x k + s))]
  simp only [mem_preimage, mem_singleton_iff]
  linarith [pow_eq_zero_iff (n := 2) two_ne_zero |>.1 h0]

/-- E κ(ξ + s𝟙) ≤ 2K₁ + 4√(2K₃), free of e, when |s| ≤ 1, E[1/V] ≤ K₁ and E[1/V³] ≤ K₃: a.s. V > 0 and then
    κ ≤ 2/V + 4|m|/V^{3/2}; `amgm_mul` at w = V^{−3/2} and `integral_amgm_le`. -/
lemma lintegral_kappa_le_efree {a c : Fin n → ℝ} {e : ℝ} (he : 0 ≤ e) (hc0 : ∀ k, 0 ≤ c k) (ha0 : ∀ k, 0 ≤ a k)
    (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) {K₁ K₃ s : ℝ} (hK₃ : 0 < K₃) (hs : |s| ≤ 1)
    (hV₁ : NegMomentLine c 1 K₁) (hV₃ : NegMomentLine c 3 K₃) :
    ∫⁻ x, ENNReal.ofReal (kappa a c e (fun k => x k + s)) ∂γ n ≤
      ENNReal.ofReal (2 * K₁ + 4 * Real.sqrt (2 * K₃)) := by
  obtain ⟨hV1i, hV1K⟩ := hV₁.shift hs
  obtain ⟨hV3i, hV3K⟩ := hV₃.shift hs
  simp only [pow_one] at hV1i hV1K
  obtain ⟨hGi, hGK⟩ := integral_amgm_le ha hV3i hK₃ hs hV3K
  set l := Real.sqrt (K₃ / 2)
  have hl : 0 < l := Real.sqrt_pos.2 (by positivity)
  set G : (Fin n → ℝ) → ℝ := fun x => l * ∑ k, a k * (x k + s) ^ 2 + 1 / (∑ k, c k * (x k + s) ^ 2) ^ 3 / l
  set W : (Fin n → ℝ) → ℝ := fun x => 1 / ∑ k, c k * (x k + s) ^ 2
  have hpt : ∀ᵐ x ∂γ n, kappa a c e (fun k => x k + s) ≤ 2 * W x + 2 * G x := by
    filter_upwards [ae_sum_sq_pos hc0 hc s] with x hV
    set V := ∑ k, c k * (x k + s) ^ 2
    set m := ∑ k, a k * (x k + s)
    have hq : 0 < Real.sqrt V := Real.sqrt_pos.2 hV
    have hj := sigma_nonneg ha0 ha (fun k => x k + s)
    have hamgm := amgm_mul (w := 1 / (V * Real.sqrt V)) hl (by linarith : m ^ 2 ≤ ∑ k, a k * (x k + s) ^ 2)
    rw [div_pow, one_pow, mul_pow, Real.sq_sqrt hV.le, ← pow_succ] at hamgm
    have hqe : V ≤ (Real.sqrt V + e) ^ 2 := by
      nlinarith [Real.sq_sqrt hV.le, Real.sqrt_nonneg V]
    have h1 : 2 / (Real.sqrt V + e) ^ 2 ≤ 2 * W x := by
      rw [show 2 * W x = 2 / V by simp only [W, V]; ring]
      exact div_le_div_of_nonneg_left (by norm_num) hV hqe
    have h2 : 4 * |m| / (Real.sqrt V * (Real.sqrt V + e) ^ 2) ≤ 2 * (2 * |m| * (1 / (V * Real.sqrt V))) := by
      rw [← div_div, show 2 * (2 * |m| * (1 / (V * Real.sqrt V))) = 4 * |m| / Real.sqrt V / V by
        field_simp
        ring]
      exact div_le_div_of_nonneg_left (by positivity) hV hqe
    simp only [kappa, G]
    linarith
  have hG : Integrable (fun x => 2 * W x + 2 * G x) (γ n) := (hV1i.const_mul 2).add (hGi.const_mul 2)
  calc ∫⁻ x, ENNReal.ofReal (kappa a c e (fun k => x k + s)) ∂γ n
      ≤ ∫⁻ x, ENNReal.ofReal (2 * W x + 2 * G x) ∂γ n :=
        lintegral_mono_ae (hpt.mono fun x hx => ENNReal.ofReal_le_ofReal hx)
    _ = ENNReal.ofReal (∫ x, (2 * W x + 2 * G x) ∂γ n) := (ofReal_integral_eq_lintegral_ofReal hG
        (hpt.mono fun x hx => (show 0 ≤ kappa a c e (fun k => x k + s) by unfold kappa; positivity).trans hx)).symm
    _ ≤ _ := by
        refine ENNReal.ofReal_le_ofReal ?_
        rw [integral_add (hV1i.const_mul 2) (hGi.const_mul 2), integral_const_mul, integral_const_mul]
        linarith

/-- The Λ-free linear response on |r| ≤ 1: |E upd(ξ + r𝟙) − E upd(ξ) − r E D(ξ)| ≤ (1 + 2 √(2K)) r² / e² when
    E[1/V(ξ + s𝟙)] ≤ K for |s| ≤ 1. -/
theorem response_uniform {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k)
    (hac : ∀ k, c k = 0 → a k = 0) (ha0 : ∀ k, 0 ≤ a k) (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) {K : ℝ}
    (hK : 0 < K) (hV : NegMomentLine c 1 K) {r : ℝ} (hr : |r| ≤ 1) :
    |∫ x, upd a c e (fun k => x k + r) ∂γ n - ∫ x, upd a c e (fun k => x k + 0) ∂γ n -
        r * ∫ x, stepD a c e (fun k => x k + 0) ∂γ n| ≤ (1 + 2 * Real.sqrt (2 * K)) / e ^ 2 * r ^ 2 := by
  have h := response_of_kappa he hc0 hac ha hc (by positivity)
    (fun s hs => lintegral_kappa_le he hc0 ha0 ha hK hs hV) hr
  rwa [show (2 + 4 * Real.sqrt (2 * K)) / e ^ 2 / 2 = (1 + 2 * Real.sqrt (2 * K)) / e ^ 2 by ring] at h

/-- The e-free linear response on |r| ≤ 1: |E upd(ξ + r𝟙) − E upd(ξ) − r E D(ξ)| ≤ (K₁ + 2 √(2K₃)) r² when
    E[1/V(ξ + s𝟙)] ≤ K₁ and E[1/V(ξ + s𝟙)³] ≤ K₃ for |s| ≤ 1. -/
theorem response_efree {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k)
    (hac : ∀ k, c k = 0 → a k = 0) (ha0 : ∀ k, 0 ≤ a k) (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) {K₁ K₃ : ℝ}
    (hK₁ : 0 ≤ K₁) (hK₃ : 0 < K₃) (hV₁ : NegMomentLine c 1 K₁) (hV₃ : NegMomentLine c 3 K₃) {r : ℝ} (hr : |r| ≤ 1) :
    |∫ x, upd a c e (fun k => x k + r) ∂γ n - ∫ x, upd a c e (fun k => x k + 0) ∂γ n -
        r * ∫ x, stepD a c e (fun k => x k + 0) ∂γ n| ≤ (K₁ + 2 * Real.sqrt (2 * K₃)) * r ^ 2 := by
  have h := response_of_kappa he hc0 hac ha hc (by positivity)
    (fun s hs => lintegral_kappa_le_efree he.le hc0 ha0 ha hc hK₃ hs hV₁ hV₃) hr
  rwa [show (2 * K₁ + 4 * Real.sqrt (2 * K₃)) / 2 = K₁ + 2 * Real.sqrt (2 * K₃) by ring] at h

/-- |E upd(ξ + r𝟙)| ≤ (1 + |r|)/e for a ≥ 0 with Σ a = 1 (|upd| ≤ Σ a |x + r| / e, E|ξ| = √(2/π) ≤ 1). -/
lemma abs_mean_upd_le {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (ha0 : ∀ k, 0 ≤ a k) (ha : ∑ k, a k = 1) (r : ℝ) :
    |∫ x, upd a c e (fun k => x k + r) ∂γ n| ≤ (1 + |r|) / e := by
  have h1 : Integrable (fun y : ℝ => y) N1 := by simpa using integrable_pow_gauss 1
  set g : (Fin n → ℝ) → ℝ := fun x => (∑ k, a k * (|x k| + |r|)) / e
  have hg : Integrable g (γ n) := (integrable_finsetSum _ fun k _ =>
    ((integrable_coord_abs h1 k).add (integrable_const _)).const_mul _).div_const e
  have hpt : ∀ x : Fin n → ℝ, |upd a c e (fun k => x k + r)| ≤ g x := fun x =>
    (abs_upd_le a c he _).trans (div_le_div_of_nonneg_right (Finset.sum_le_sum fun k _ => by
      rw [abs_of_nonneg (ha0 k)]
      exact mul_le_mul_of_nonneg_left (abs_add_le _ _) (ha0 k)) he.le)
  have hgint : ∫ x, g x ∂γ n = (Real.sqrt (2 / Real.pi) + |r|) / e := by
    simp only [g]
    rw [integral_div, integral_finsetSum (f := fun k (x : Fin n → ℝ) => a k * (|x k| + |r|)) _ fun k _ =>
      ((integrable_coord_abs h1 k).add (integrable_const _)).const_mul _]
    simp_rw [integral_const_mul, integral_add (integrable_coord_abs h1 _) (integrable_const _),
      integral_abs_coord, integral_const, probReal_univ, smul_eq_mul, one_mul, ← Finset.sum_mul, ha, one_mul]
  have hpi : Real.sqrt (2 / Real.pi) ≤ 1 := Real.sqrt_le_one.2 <| (div_le_one Real.pi_pos).2
    (by linarith [Real.pi_gt_three])
  calc |∫ x, upd a c e (fun k => x k + r) ∂γ n| ≤ ∫ x, |upd a c e (fun k => x k + r)| ∂γ n :=
        abs_integral_le_integral_abs
    _ ≤ ∫ x, g x ∂γ n := integral_mono_of_nonneg (Filter.Eventually.of_forall fun x => abs_nonneg _) hg
        (Filter.Eventually.of_forall hpt)
    _ ≤ (1 + |r|) / e := by
        rw [hgint]
        exact div_le_div_of_nonneg_right (by linarith) he.le

end TensorEngine.AdamSde
