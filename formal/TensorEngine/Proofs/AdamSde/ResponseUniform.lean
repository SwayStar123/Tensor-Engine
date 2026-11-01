/- The linear response of the Adam step with a remainder constant free of Λ = √(Σ a²/c) (`claims/adam_sde.py`):
   along the line x + s𝟙 the step's second derivative is at most curv = (2 + 4 |m| / √V) / e² (pathwise, `Line.lean`),
   so E|D(ξ + τ𝟙) − D(ξ)| ≤ ∫_0^τ E curv(ξ + s𝟙) ds (Tonelli), and E curv ≤ (2 + 4 √(2K)) / e² by AM–GM when
   E m² ≤ 2 and E[1/V] ≤ K on |s| ≤ 1. Taylor then gives |R(r) − R(0) − r R'(0)| ≤ (1 + 2 √(2K)) r² / e² for |r| ≤ 1;
   |r| > 1 uses |R(r)| ≤ (1 + |r|)/e. -/
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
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

/-- The pathwise bound (2 + 4 |Σ a y| / √(Σ c y²)) / e² on the step's second derivative along the line. -/
def curv (a c : Fin n → ℝ) (e : ℝ) (y : Fin n → ℝ) : ℝ :=
  (2 + 4 * |∑ k, a k * y k| / Real.sqrt (∑ k, c k * y k ^ 2)) / e ^ 2

lemma curv_shift {a c : Fin n → ℝ} (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (e : ℝ) (x : Fin n → ℝ) (s : ℝ) :
    curv a c e (fun k => x k + s) = (2 + 4 * |∑ k, a k * x k + s| /
      Real.sqrt ((s + ∑ k, c k * x k) ^ 2 + (∑ k, c k * x k ^ 2 - (∑ k, c k * x k) ^ 2))) / e ^ 2 := by
  unfold curv
  rw [sum_a_shift ha, sum_c_shift hc]

lemma stepD_shift {a c : Fin n → ℝ} (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (e : ℝ) (x : Fin n → ℝ) (s : ℝ) :
    stepD a c e (fun k => x k + s) = dform (∑ k, a k * x k + s) (s + ∑ k, c k * x k)
      (Real.sqrt ((s + ∑ k, c k * x k) ^ 2 + (∑ k, c k * x k ^ 2 - (∑ k, c k * x k) ^ 2))) e := by
  unfold stepD
  rw [sum_a_shift ha, sum_a_shift hc, sum_c_shift hc, add_comm (∑ k, c k * x k) s]

/-- Pathwise: |D(x + τ𝟙) − D(x)| ≤ ∫_{Ι 0 τ} curv(x + s𝟙) ds. For σ > 0 by the fundamental theorem of calculus and
    |g''| ≤ curv; for σ = 0 the line is φ(s + C₀), whose derivative is (2/e²)-Lipschitz, and curv ≥ 2/e². -/
lemma stepD_sub_le {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k) (hac : ∀ k, c k = 0 → a k = 0)
    (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (x : Fin n → ℝ) (τ : ℝ) :
    ENNReal.ofReal |stepD a c e (fun k => x k + τ) - stepD a c e x| ≤
      ∫⁻ s in Ι 0 τ, ENNReal.ofReal (curv a c e (fun k => x k + s)) := by
  have hx : stepD a c e x = stepD a c e (fun k => x k + 0) := by simp
  rw [hx]
  simp_rw [stepD_shift ha hc e x, curv_shift ha hc e x]
  have hσ0 := sigma_nonneg hc0 hc x
  have hline := line_hyp hc0 hac ha hc x
  set m₀ := ∑ k, a k * x k
  set C₀ := ∑ k, c k * x k
  set σ := ∑ k, c k * x k ^ 2 - C₀ ^ 2
  rcases hσ0.eq_or_lt with hσ | hσ
  · -- σ = 0: m₀ = C₀ and D(s) = e / (|s + C₀| + e)²
    have hm : m₀ = C₀ := by
      have h := hline (-C₀)
      rw [← hσ, neg_add_cancel] at h
      norm_num at h
      linarith
    have hD : ∀ s, dform (m₀ + s) (s + C₀) (Real.sqrt ((s + C₀) ^ 2 + σ)) e = e / (|s + C₀| + e) ^ 2 :=
      fun s => by rw [← hσ, add_zero, Real.sqrt_sq_eq_abs, hm, add_comm C₀ s, dform_self he]
    simp_rw [hD]
    have hlip := abs_dphi_sub_le he (τ + C₀) (0 + C₀)
    rw [add_sub_add_right_eq_sub, sub_zero] at hlip
    calc ENNReal.ofReal |e / (|τ + C₀| + e) ^ 2 - e / (|0 + C₀| + e) ^ 2|
        ≤ ENNReal.ofReal (2 / e ^ 2) * volume (Ι 0 τ) := by
          rw [Real.volume_uIoc, sub_zero, ← ENNReal.ofReal_mul (by positivity)]
          exact ENNReal.ofReal_le_ofReal hlip
      _ = ∫⁻ s in Ι 0 τ, ENNReal.ofReal (2 / e ^ 2) := (setLIntegral_const _ _).symm
      _ ≤ _ := setLIntegral_mono' measurableSet_uIoc fun s _ => ENNReal.ofReal_le_ofReal <|
          div_le_div_of_nonneg_right (le_add_of_nonneg_right (by positivity)) (by positivity)
  · -- σ > 0: the fundamental theorem of calculus
    set q : ℝ → ℝ := fun s => Real.sqrt ((s + C₀) ^ 2 + σ)
    have hq : ∀ s, 0 < q s := fun s => Real.sqrt_pos.2 (by positivity)
    set d2 : ℝ → ℝ := fun s => d2form (m₀ + s) (s + C₀) (q s) e
    have hcont : Continuous d2 := by
      have hqc : Continuous q := by fun_prop
      simp only [d2, d2form]
      refine Continuous.add (Continuous.div (by fun_prop) (by fun_prop) fun s => ?_)
        (Continuous.div (by fun_prop) (by fun_prop) fun s => ?_)
      · have := hq s
        positivity
      · have := hq s
        positivity
    have hftc : ∫ s in (0 : ℝ)..τ, d2 s = dform (m₀ + τ) (τ + C₀) (q τ) e - dform (m₀ + 0) (0 + C₀) (q 0) e :=
      intervalIntegral.integral_eq_sub_of_hasDerivAt (fun s _ => hasDerivAt_dform e he hσ s)
        (hcont.intervalIntegrable 0 τ)
    have hint : IntegrableOn (fun s => |d2 s|) (Ι 0 τ) :=
      (intervalIntegrable_iff.1 (hcont.abs.intervalIntegrable 0 τ))
    have hpt : ∀ s, |d2 s| ≤ (2 + 4 * |m₀ + s| / q s) / e ^ 2 := fun s => by
      have h := abs_d2form_le (hq s) he (by positivity : 0 ≤ |m₀ + s| / q s)
        (Real.abs_le_sqrt (by linarith : (s + C₀) ^ 2 ≤ (s + C₀) ^ 2 + σ))
        (div_mul_cancel₀ _ (hq s).ne').symm.le
      simpa only [d2, mul_div_assoc] using h
    calc ENNReal.ofReal |dform (m₀ + τ) (τ + C₀) (q τ) e - dform (m₀ + 0) (0 + C₀) (q 0) e|
        ≤ ENNReal.ofReal (∫ s in Ι 0 τ, |d2 s|) := by
          rw [← hftc]
          exact ENNReal.ofReal_le_ofReal (by
            simpa only [Real.norm_eq_abs] using intervalIntegral.norm_integral_le_integral_norm_uIoc (f := d2)
              (a := 0) (b := τ) (μ := volume))
      _ = ∫⁻ s in Ι 0 τ, ENNReal.ofReal |d2 s| :=
          ofReal_integral_eq_lintegral_ofReal hint (Filter.Eventually.of_forall fun s => abs_nonneg _)
      _ ≤ _ := setLIntegral_mono' measurableSet_uIoc fun s _ => ENNReal.ofReal_le_ofReal (hpt s)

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

/-- AM–GM: 4|m|/√v ≤ 2 (l A + (1/l)(1/v)) for l > 0, v ≥ 0 and m² ≤ A (both sides 0-safe at v = 0). -/
lemma amgm_ratio {m v A l : ℝ} (hl : 0 < l) (hv : 0 ≤ v) (hmA : m ^ 2 ≤ A) :
    4 * |m| / Real.sqrt v ≤ 2 * (l * A + 1 / l * (1 / v)) := by
  have hA : 0 ≤ A := (sq_nonneg m).trans hmA
  rcases hv.eq_or_lt with rfl | hv
  · simp only [Real.sqrt_zero, div_zero, div_zero, mul_zero, add_zero]
    positivity
  have hq : 0 < Real.sqrt v := Real.sqrt_pos.2 hv
  have hvq : v = Real.sqrt v ^ 2 := (Real.sq_sqrt hv.le).symm
  set q := Real.sqrt v
  rw [hvq, div_le_iff₀ hq]
  have hm2 : |m| ^ 2 ≤ A := by rwa [sq_abs]
  have key : 4 * |m| * (l * q) ≤ 2 * (l * A * q * (l * q) + 1) := by
    nlinarith [sq_nonneg (l * |m| * q - 1), mul_le_mul_of_nonneg_left hm2 (by positivity : 0 ≤ l ^ 2 * q ^ 2)]
  have heq : 2 * (l * A + 1 / l * (1 / q ^ 2)) * q * (l * q) = 2 * (l * A * q * (l * q) + 1) := by
    field_simp
  exact le_of_mul_le_mul_right (by rw [heq]; exact key) (by positivity)

/-- E curv(ξ + s𝟙) ≤ (2 + 4 √(2K)) / e² when |s| ≤ 1 and E[1/V(ξ + s𝟙)] ≤ K: `amgm_ratio` at l = √(K/2), with
    m² ≤ Σ a y² (Jensen) and E Σ a (ξ + s)² = 1 + s² ≤ 2. -/
lemma lintegral_curv_le {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k) (ha0 : ∀ k, 0 ≤ a k)
    (ha : ∑ k, a k = 1) {K s : ℝ} (hK : 0 < K) (hs : |s| ≤ 1)
    (hV : Integrable (fun x : Fin n → ℝ => 1 / ∑ k, c k * (s + x k) ^ 2) (γ n))
    (hVK : ∫ x, 1 / ∑ k, c k * (s + x k) ^ 2 ∂γ n ≤ K) :
    ∫⁻ x, ENNReal.ofReal (curv a c e (fun k => x k + s)) ∂γ n ≤
      ENNReal.ofReal ((2 + 4 * Real.sqrt (2 * K)) / e ^ 2) := by
  have hcomm : (fun x : Fin n → ℝ => 1 / ∑ k, c k * (s + x k) ^ 2) = fun x => 1 / ∑ k, c k * (x k + s) ^ 2 := by
    funext x
    simp_rw [add_comm s]
  rw [hcomm] at hV hVK
  set l := Real.sqrt (K / 2)
  have hl : 0 < l := Real.sqrt_pos.2 (by positivity)
  have hl2 : l ^ 2 = K / 2 := Real.sq_sqrt (by positivity)
  have hsq : Real.sqrt (2 * K) = 2 * l := by
    rw [show 2 * K = 2 ^ 2 * (K / 2) by ring, Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
  set A : (Fin n → ℝ) → ℝ := fun x => ∑ k, a k * (x k + s) ^ 2
  set W : (Fin n → ℝ) → ℝ := fun x => 1 / ∑ k, c k * (x k + s) ^ 2
  set G : (Fin n → ℝ) → ℝ := fun x => 2 / e ^ 2 + 2 * l / e ^ 2 * A x + 2 / (l * e ^ 2) * W x
  have hpt : ∀ x, curv a c e (fun k => x k + s) ≤ G x := fun x => by
    have hj := sigma_nonneg ha0 ha (fun k => x k + s)
    have h := amgm_ratio (v := ∑ k, c k * (x k + s) ^ 2) hl
      (Finset.sum_nonneg fun k _ => mul_nonneg (hc0 k) (sq_nonneg (x k + s)))
      (by linarith : (∑ k, a k * (x k + s)) ^ 2 ≤ A x)
    simp only [curv, G, W]
    rw [div_le_iff₀ (by positivity)]
    have : (2 / e ^ 2 + 2 * l / e ^ 2 * A x + 2 / (l * e ^ 2) * (1 / ∑ k, c k * (x k + s) ^ 2)) * e ^ 2 =
        2 + 2 * (l * A x + 1 / l * (1 / ∑ k, c k * (x k + s) ^ 2)) := by
      field_simp
      ring
    linarith
  have hA : Integrable A (γ n) := integrable_finsetSum _ fun k _ =>
    (integrable_coord_comp k (f := fun y => (y + s) ^ 2) (by
      simpa using ((integrable_pow_gauss 2).add ((integrable_pow_gauss 1).const_mul (2 * s))).add
        (integrable_const (s ^ 2)) |>.congr (Filter.Eventually.of_forall fun y => by simp; ring))).const_mul _
  have hG : Integrable G (γ n) := ((integrable_const _).add (hA.const_mul _)).add (hV.const_mul _)
  have hGint : ∫ x, G x ∂γ n ≤ (2 + 4 * Real.sqrt (2 * K)) / e ^ 2 := by
    simp only [G]
    rw [integral_add (f := fun x => 2 / e ^ 2 + 2 * l / e ^ 2 * A x) (g := fun x => 2 / (l * e ^ 2) * W x)
        ((integrable_const _).add (hA.const_mul _)) (hV.const_mul _),
      integral_add (f := fun _ => 2 / e ^ 2) (g := fun x => 2 * l / e ^ 2 * A x) (integrable_const _)
        (hA.const_mul _), integral_const_mul, integral_const_mul,
      integral_const, integral_sum_shift_sq ha s]
    simp only [probReal_univ, smul_eq_mul, one_mul]
    have hs2 : s ^ 2 ≤ 1 := by nlinarith [abs_nonneg s, sq_abs s]
    have h1 : 2 * l / e ^ 2 * (1 + s ^ 2) ≤ 2 * l / e ^ 2 * 2 := by gcongr; linarith
    have h2 : 2 / (l * e ^ 2) * ∫ x, W x ∂γ n ≤ 2 / (l * e ^ 2) * K := by gcongr
    have h3 : 2 / e ^ 2 + 2 * l / e ^ 2 * 2 + 2 / (l * e ^ 2) * K = (2 + 4 * Real.sqrt (2 * K)) / e ^ 2 := by
      rw [hsq, show K = 2 * l ^ 2 by linarith]
      field_simp
      ring
    linarith
  calc ∫⁻ x, ENNReal.ofReal (curv a c e (fun k => x k + s)) ∂γ n ≤ ∫⁻ x, ENNReal.ofReal (G x) ∂γ n :=
        lintegral_mono fun x => ENNReal.ofReal_le_ofReal (hpt x)
    _ = ENNReal.ofReal (∫ x, G x ∂γ n) := (ofReal_integral_eq_lintegral_ofReal hG
        (Filter.Eventually.of_forall fun x =>
          (show 0 ≤ curv a c e (fun k => x k + s) by unfold curv; positivity).trans (hpt x))).symm
    _ ≤ _ := ENNReal.ofReal_le_ofReal hGint

/-- The negative-moment hypothesis along the line: E[1/V(ξ + s𝟙)] ≤ K for |s| ≤ 1 (with 1/V integrable). -/
def NegMomentLine (c : Fin n → ℝ) (K : ℝ) : Prop :=
  ∀ s : ℝ, |s| ≤ 1 → Integrable (fun x : Fin n → ℝ => 1 / ∑ k, c k * (s + x k) ^ 2) (γ n) ∧
    ∫ x, 1 / ∑ k, c k * (s + x k) ^ 2 ∂γ n ≤ K

/-- |E D(ξ + τ𝟙) − E D(ξ)| ≤ (2 + 4 √(2K)) |τ| / e² for |τ| ≤ 1: the pathwise `stepD_sub_le`, Tonelli, and
    `lintegral_curv_le` on Ι 0 τ. -/
lemma mean_stepD_lip {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k)
    (hac : ∀ k, c k = 0 → a k = 0) (ha0 : ∀ k, 0 ≤ a k) (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) {K : ℝ}
    (hK : 0 < K) (hV : NegMomentLine c K) {τ : ℝ} (hτ : |τ| ≤ 1) :
    |∫ x, stepD a c e (fun k => x k + τ) ∂γ n - ∫ x, stepD a c e (fun k => x k + 0) ∂γ n| ≤
      (2 + 4 * Real.sqrt (2 * K)) / e ^ 2 * |τ| := by
  set M := (2 + 4 * Real.sqrt (2 * K)) / e ^ 2
  have i1 := integrable_stepD he hc0 hac ha hc τ
  have i0 := integrable_stepD he hc0 hac ha hc 0
  have hmeas : Measurable fun p : (Fin n → ℝ) × ℝ => ENNReal.ofReal (curv a c e (fun k => p.1 k + p.2)) := by
    unfold curv
    fun_prop
  set F : (Fin n → ℝ) → ℝ := fun x => stepD a c e (fun k => x k + τ)
  set F0 : (Fin n → ℝ) → ℝ := fun x => stepD a c e (fun k => x k + 0)
  have hlin : ∫⁻ x, ENNReal.ofReal |F x - F0 x| ∂γ n ≤ ENNReal.ofReal (M * |τ|) := by
    calc ∫⁻ x, ENNReal.ofReal |F x - F0 x| ∂γ n
        ≤ ∫⁻ x, (∫⁻ s in Ι 0 τ, ENNReal.ofReal (curv a c e (fun k => x k + s))) ∂γ n :=
          lintegral_mono fun x => by simpa [F, F0] using stepD_sub_le he hc0 hac ha hc x τ
      _ = ∫⁻ s in Ι 0 τ, ∫⁻ x, ENNReal.ofReal (curv a c e (fun k => x k + s)) ∂γ n :=
          lintegral_lintegral_swap hmeas.aemeasurable
      _ ≤ ∫⁻ s in Ι 0 τ, ENNReal.ofReal M := setLIntegral_mono' measurableSet_uIoc fun s hs => by
          have hsτ : |s| ≤ |τ| := by
            rcases Set.mem_uIoc.1 hs with h | h <;> rw [abs_le] <;> constructor <;>
              cases abs_cases τ <;> linarith
          obtain ⟨hVi, hVK⟩ := hV s (hsτ.trans hτ)
          exact lintegral_curv_le he hc0 ha0 ha hK (hsτ.trans hτ) hVi hVK
      _ = ENNReal.ofReal (M * |τ|) := by
          rw [setLIntegral_const, Real.volume_uIoc, sub_zero, ← ENNReal.ofReal_mul (by positivity)]
  clear_value F F0
  calc |∫ x, F x ∂γ n - ∫ x, F0 x ∂γ n| = |∫ x, (F x - F0 x) ∂γ n| := by rw [integral_sub i1 i0]
    _ ≤ ∫ x, |F x - F0 x| ∂γ n := abs_integral_le_integral_abs
    _ = (∫⁻ x, ENNReal.ofReal |F x - F0 x| ∂γ n).toReal :=
        integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun x => abs_nonneg _)
          (i1.sub i0).abs.aestronglyMeasurable
    _ ≤ M * |τ| := ENNReal.toReal_le_of_le_ofReal (by positivity) hlin

/-- The Λ-free linear response on |r| ≤ 1: |E upd(ξ + r𝟙) − E upd(ξ) − r E D(ξ)| ≤ (1 + 2 √(2K)) r² / e² when
    E[1/V(ξ + s𝟙)] ≤ K for |s| ≤ 1. -/
theorem response_uniform {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k)
    (hac : ∀ k, c k = 0 → a k = 0) (ha0 : ∀ k, 0 ≤ a k) (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) {K : ℝ}
    (hK : 0 < K) (hV : NegMomentLine c K) {r : ℝ} (hr : |r| ≤ 1) :
    |∫ x, upd a c e (fun k => x k + r) ∂γ n - ∫ x, upd a c e (fun k => x k + 0) ∂γ n -
        r * ∫ x, stepD a c e (fun k => x k + 0) ∂γ n| ≤ (1 + 2 * Real.sqrt (2 * K)) / e ^ 2 * r ^ 2 := by
  have h := taylor_sq (g := fun r => ∫ x, upd a c e (fun k => x k + r) ∂γ n)
    (D := fun τ => ∫ x, stepD a c e (fun k => x k + τ) ∂γ n) (M := (2 + 4 * Real.sqrt (2 * K)) / e ^ 2)
    (hasDerivAt_mean he hc0 hac ha hc) r
    fun τ hτ => mean_stepD_lip he hc0 hac ha0 ha hc hK hV (hτ.trans hr)
  rwa [show (2 + 4 * Real.sqrt (2 * K)) / e ^ 2 / 2 = (1 + 2 * Real.sqrt (2 * K)) / e ^ 2 by ring] at h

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
