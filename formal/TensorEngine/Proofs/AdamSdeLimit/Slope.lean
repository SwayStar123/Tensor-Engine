/- The coordinate slope of the Adam step's line derivative, free of e (`claims/adam_sde_limit.py`, D4 lower bound):
   along y + θ e_k the line derivative D = 1/(q + e) − m C/(q (q + e)²) (q = √V) has derivative
   −(γ w + α C + γ m)/(q (q + e)²) + γ m C w (3q + e)/(q³ (q + e)³) with α = a_k, γ = c_k, w = y_k + θ, and
   |·| ≤ α/V + γ (w² + m² + m⁶ + w⁶ + 3/V³) for every e > 0 (|C| ≤ q, q + e ≥ q, AM–GM). -/
import Mathlib.Analysis.MeanInequalitiesPow
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import TensorEngine.Proofs.AdamSde.Response

open MeasureTheory Set Interval

noncomputable section

namespace TensorEngine.AdamSdeLimit

open AdamSde

/-- D along y + θ e_k, in terms of m₀ = Σ a y, C₀ = Σ c y, A = Σ_{l ≠ k} c_l y_l², z = y_k, α = a_k, g = c_k. -/
def kline (m₀ C₀ A z α g e θ : ℝ) : ℝ :=
  dform (m₀ + α * θ) (C₀ + g * θ) (Real.sqrt (A + g * (z + θ) ^ 2)) e

/-- Its derivative, as a function of m, C, w = z + θ, q. -/
def kform (m C w q α g e : ℝ) : ℝ :=
  -(g * w + α * C + g * m) / (q * (q + e) ^ 2) + g * m * C * w * (3 * q + e) / (q ^ 3 * (q + e) ^ 3)

lemma hasDerivAt_kline {m₀ C₀ A z α g e : ℝ} (hA : 0 < A) (hg : 0 ≤ g) (he : 0 < e) (θ : ℝ) :
    HasDerivAt (kline m₀ C₀ A z α g e)
      (kform (m₀ + α * θ) (C₀ + g * θ) (z + θ) (Real.sqrt (A + g * (z + θ) ^ 2)) α g e) θ := by
  have hV : 0 < A + g * (z + θ) ^ 2 := by positivity
  have hq : 0 < Real.sqrt (A + g * (z + θ) ^ 2) := Real.sqrt_pos.2 hV
  have hp : HasDerivAt (fun θ : ℝ => A + g * (z + θ) ^ 2) (g * (2 * (z + θ))) θ := by
    have := (((hasDerivAt_id' θ).const_add z).pow 2).const_mul g
    simpa using this.const_add A
  have hq' := hp.sqrt hV.ne'
  have hm : HasDerivAt (fun θ : ℝ => m₀ + α * θ) α θ := by
    simpa using ((hasDerivAt_id' θ).const_mul α).const_add m₀
  have hC : HasDerivAt (fun θ : ℝ => C₀ + g * θ) g θ := by
    simpa using ((hasDerivAt_id' θ).const_mul g).const_add C₀
  have hqe := hq'.add_const e
  have hpos : Real.sqrt (A + g * (z + θ) ^ 2) + e ≠ 0 := by positivity
  have h1 := HasDerivAt.inv hqe hpos
  have h2 := HasDerivAt.div (HasDerivAt.mul hm hC) (HasDerivAt.mul hq' (hqe.pow 2))
    (by simp only [Pi.mul_apply, Pi.pow_apply]; positivity)
  have h3 := HasDerivAt.sub h1 h2
  unfold kline dform kform
  convert h3 using 1
  · funext θ
    simp [one_div]
  · have hsq := Real.sq_sqrt hV.le
    set q := Real.sqrt (A + g * (z + θ) ^ 2)
    simp only [Pi.mul_apply, Pi.pow_apply]
    field_simp
    ring

/-- |w| u ≤ (w² + u²)/2 and 3 z u² ≤ z³ + 2 u³ (z, u ≥ 0): the AM–GM steps of `abs_kform_le`. -/
lemma amgm3 {z u : ℝ} (hz : 0 ≤ z) (hu : 0 ≤ u) : 3 * z * u ^ 2 ≤ z ^ 3 + 2 * u ^ 3 := by
  nlinarith [mul_nonneg (sq_nonneg (z - u)) (by positivity : 0 ≤ z + 2 * u)]

/-- e-free bound on the coordinate slope: α/q² + γ (w² + m² + m⁶ + w⁶ + 3/q⁶) when |C| ≤ q. -/
lemma abs_kform_le {m C w q α g e : ℝ} (hq : 0 < q) (he : 0 < e) (hα : 0 ≤ α) (hg : 0 ≤ g) (hC : |C| ≤ q) :
    |kform m C w q α g e| ≤ α / q ^ 2 + g * (w ^ 2 + m ^ 2 + m ^ 6 + w ^ 6 + 3 / q ^ 6) := by
  have hqe : q ≤ q + e := by linarith
  set u := 1 / q
  have hu : 0 < u := by positivity
  have hqu : q * u = 1 := by simp only [u]; field_simp
  -- first term: (γ|w| + α q + γ|m|) / q³
  have t1 : |-(g * w + α * C + g * m) / (q * (q + e) ^ 2)| ≤ (g * |w| + α * q + g * |m|) * u ^ 3 := by
    rw [abs_div, abs_neg, abs_of_pos (by positivity : 0 < q * (q + e) ^ 2)]
    have hnum : |g * w + α * C + g * m| ≤ g * |w| + α * q + g * |m| := by
      refine (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ?_ ?_)) ?_)
      · rw [abs_mul, abs_of_nonneg hg]
      · rw [abs_mul, abs_of_nonneg hα]
        exact mul_le_mul_of_nonneg_left hC hα
      · rw [abs_mul, abs_of_nonneg hg]
    have hden : q ^ 3 ≤ q * (q + e) ^ 2 := by
      rw [pow_succ', mul_le_mul_iff_right₀ hq]
      exact pow_le_pow_left₀ hq.le hqe 2
    calc |g * w + α * C + g * m| / (q * (q + e) ^ 2) ≤ (g * |w| + α * q + g * |m|) / q ^ 3 :=
          div_le_div₀ (by positivity) hnum (by positivity) hden
      _ = (g * |w| + α * q + g * |m|) * u ^ 3 := by simp only [u]; field_simp
  -- second term: 3 γ |m| |w| / q⁴
  have t2 : |g * m * C * w * (3 * q + e) / (q ^ 3 * (q + e) ^ 3)| ≤ 3 * g * (|m| * |w|) * u ^ 4 := by
    rw [abs_div, abs_of_pos (by positivity : 0 < q ^ 3 * (q + e) ^ 3)]
    have hnum : |g * m * C * w * (3 * q + e)| ≤ 3 * g * (|m| * |w|) * (q * (q + e)) := by
      rw [abs_mul, abs_mul, abs_mul, abs_mul, abs_of_nonneg hg, abs_of_pos (by positivity : 0 < 3 * q + e)]
      calc g * |m| * |C| * |w| * (3 * q + e) ≤ g * |m| * q * |w| * (3 * (q + e)) := by
            gcongr
            linarith
        _ = 3 * g * (|m| * |w|) * (q * (q + e)) := by ring
    have hden : q ^ 3 * (q + e) ^ 3 = (q * (q + e)) * (q ^ 2 * (q + e) ^ 2) := by ring
    have hden2 : q ^ 4 ≤ q ^ 2 * (q + e) ^ 2 := by
      rw [show q ^ 4 = q ^ 2 * q ^ 2 by ring]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hq.le hqe 2) (by positivity)
    rw [hden]
    calc |g * m * C * w * (3 * q + e)| / (q * (q + e) * (q ^ 2 * (q + e) ^ 2))
        ≤ 3 * g * (|m| * |w|) * (q * (q + e)) / (q * (q + e) * q ^ 4) :=
          div_le_div₀ (by positivity) hnum (by positivity) (mul_le_mul_of_nonneg_left hden2 (by positivity))
      _ = 3 * g * (|m| * |w|) * u ^ 4 := by simp only [u]; field_simp
  -- AM–GM
  have a1 : |w| * u ^ 3 ≤ (w ^ 2 + u ^ 6) / 2 := by
    nlinarith [sq_nonneg (|w| - u ^ 3), sq_abs w]
  have a2 : |m| * u ^ 3 ≤ (m ^ 2 + u ^ 6) / 2 := by
    nlinarith [sq_nonneg (|m| - u ^ 3), sq_abs m]
  have a3 : 3 * (|m| * |w|) * u ^ 4 ≤ (|m| * |w|) ^ 3 + 2 * u ^ 6 := by
    have := amgm3 (by positivity : 0 ≤ |m| * |w|) (by positivity : 0 ≤ u ^ 2)
    calc 3 * (|m| * |w|) * u ^ 4 = 3 * (|m| * |w|) * (u ^ 2) ^ 2 := by ring
      _ ≤ (|m| * |w|) ^ 3 + 2 * (u ^ 2) ^ 3 := this
      _ = (|m| * |w|) ^ 3 + 2 * u ^ 6 := by ring
  have a4 : (|m| * |w|) ^ 3 ≤ (m ^ 6 + w ^ 6) / 2 := by
    have h6 : ∀ x : ℝ, |x| ^ 6 = x ^ 6 := fun x => by
      rw [show (6 : ℕ) = 2 * 3 by norm_num, pow_mul, sq_abs, ← pow_mul]
    nlinarith [sq_nonneg (|m| ^ 3 - |w| ^ 3), h6 m, h6 w]
  have hu2 : α / q ^ 2 = α * u ^ 2 := by simp only [u]; field_simp
  have hu6 : 3 / q ^ 6 = 3 * u ^ 6 := by simp only [u]; field_simp
  have hαq : α * q * u ^ 3 = α * u ^ 2 := by
    rw [show α * q * u ^ 3 = α * (q * u) * u ^ 2 by ring, hqu, mul_one]
  unfold kform
  rw [hu2, hu6]
  calc _ ≤ _ := abs_add_le _ _
    _ ≤ (g * |w| + α * q + g * |m|) * u ^ 3 + 3 * g * (|m| * |w|) * u ^ 4 := add_le_add t1 t2
    _ = α * u ^ 2 + g * (|w| * u ^ 3) + g * (|m| * u ^ 3) + g * (3 * (|m| * |w|) * u ^ 4) := by
        rw [← hαq]; ring
    _ ≤ α * u ^ 2 + g * ((w ^ 2 + u ^ 6) / 2) + g * ((m ^ 2 + u ^ 6) / 2) +
          g * ((m ^ 6 + w ^ 6) / 2 + 2 * u ^ 6) := by gcongr; linarith
    _ ≤ α * u ^ 2 + g * (w ^ 2 + m ^ 2 + m ^ 6 + w ^ 6 + 3 * u ^ 6) := by
        have h6 : 0 ≤ m ^ 6 := by positivity
        have h6' : 0 ≤ w ^ 6 := by positivity
        nlinarith [mul_nonneg hg (sq_nonneg w), mul_nonneg hg (sq_nonneg m), mul_nonneg hg h6, mul_nonneg hg h6']

variable {n : ℕ}

/-- e_k. -/
abbrev ek (k : Fin n) : Fin n → ℝ := Pi.single k 1

lemma sum_ek (a y : Fin n → ℝ) (k : Fin n) (θ : ℝ) :
    ∑ l, a l * (y l + θ * ek k l) = ∑ l, a l * y l + a k * θ := by
  simp [ek, mul_add, Finset.sum_add_distrib, Pi.single_apply, mul_comm]

lemma sum_sq_ek (c y : Fin n → ℝ) (k : Fin n) (θ : ℝ) :
    ∑ l, c l * (y l + θ * ek k l) ^ 2 = (∑ l, c l * y l ^ 2 - c k * y k ^ 2) + c k * (y k + θ) ^ 2 := by
  have h : ∀ l, c l * (y l + θ * ek k l) ^ 2 = c l * y l ^ 2 + (if l = k then c k * (2 * y k * θ + θ ^ 2) else 0) :=
    fun l => by
    by_cases hl : l = k
    · subst hl
      simp [ek]
      ring
    · simp [ek, hl]
  simp only [h, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  ring

lemma ek_self (y : Fin n → ℝ) (k : Fin n) (θ : ℝ) : y k + θ * ek k k = y k + θ := by simp [ek]

/-- The line derivative along y + θ e_k is `kline`. -/
lemma stepD_ek (a c : Fin n → ℝ) (e : ℝ) (y : Fin n → ℝ) (k : Fin n) (θ : ℝ) :
    stepD a c e (fun l => y l + θ * ek k l) =
      kline (∑ l, a l * y l) (∑ l, c l * y l) (∑ l, c l * y l ^ 2 - c k * y k ^ 2) (y k) (a k) (c k) e θ := by
  unfold stepD kline
  rw [sum_ek, sum_ek, sum_sq_ek]

/-- |Σ a x|^p ≤ Σ a |x|^p for a nonnegative unit-sum row (Jensen). -/
lemma pow_mix_le {a : Fin n → ℝ} (ha0 : ∀ l, 0 ≤ a l) (ha : ∑ l, a l = 1) (x : Fin n → ℝ) (p : ℕ) :
    |∑ l, a l * x l| ^ p ≤ ∑ l, a l * |x l| ^ p := by
  have h1 : |∑ l, a l * x l| ≤ ∑ l, a l * |x l| :=
    (Finset.abs_sum_le_sum_abs _ _).trans_eq (by simp [abs_mul, abs_of_nonneg (ha0 _)])
  exact (pow_le_pow_left₀ (abs_nonneg _) h1 p).trans
    (Real.pow_arith_mean_le_arith_mean_pow Finset.univ a (fun l => |x l|) (fun l _ => ha0 l) ha
      (fun l _ => abs_nonneg _) p)

/-- The e-free majorant of the coordinate slope at the point y. -/
def slopeB (a c : Fin n → ℝ) (k : Fin n) (y : Fin n → ℝ) : ℝ :=
  a k / ∑ l, c l * y l ^ 2 +
    c k * (y k ^ 2 + y k ^ 6 + ∑ l, a l * (y l ^ 2 + y l ^ 6) + 3 / (∑ l, c l * y l ^ 2) ^ 3)

lemma measurable_slopeB (a c : Fin n → ℝ) (k : Fin n) : Measurable (slopeB a c k) := by
  unfold slopeB
  fun_prop

lemma slopeB_nonneg {a c : Fin n → ℝ} (ha0 : ∀ l, 0 ≤ a l) (hc0 : ∀ l, 0 ≤ c l) (k : Fin n) (y : Fin n → ℝ) :
    0 ≤ slopeB a c k y := by
  have hV : 0 ≤ ∑ l, c l * y l ^ 2 := Finset.sum_nonneg fun l _ => mul_nonneg (hc0 l) (sq_nonneg _)
  have hs : 0 ≤ ∑ l, a l * (y l ^ 2 + y l ^ 6) := Finset.sum_nonneg fun l _ => mul_nonneg (ha0 l) (by positivity)
  unfold slopeB
  have := ha0 k
  have := hc0 k
  positivity

/-- Pathwise: |D(y + θ e_k) − D(y)| ≤ ∫_{Ι 0 θ} slopeB(y + τ e_k) dτ when Σ_{l ≠ k} c_l y_l² > 0 (the
    denominator never vanishes on the line). -/
lemma stepD_ek_sub_le {a c : Fin n → ℝ} (ha0 : ∀ l, 0 ≤ a l) (ha : ∑ l, a l = 1) (hc0 : ∀ l, 0 ≤ c l)
    (hc : ∑ l, c l = 1) {e : ℝ} (he : 0 < e) (y : Fin n → ℝ) (k : Fin n)
    (hA : 0 < ∑ l, c l * y l ^ 2 - c k * y k ^ 2) (θ : ℝ) :
    ENNReal.ofReal |stepD a c e (fun l => y l + θ * ek k l) - stepD a c e y| ≤
      ∫⁻ τ in Ι 0 θ, ENNReal.ofReal (slopeB a c k (fun l => y l + τ * ek k l)) := by
  have hy : stepD a c e y = stepD a c e (fun l => y l + 0 * ek k l) := by simp
  rw [hy, stepD_ek, stepD_ek]
  set m₀ := ∑ l, a l * y l
  set C₀ := ∑ l, c l * y l
  set A := ∑ l, c l * y l ^ 2 - c k * y k ^ 2
  have hck := hc0 k
  set q : ℝ → ℝ := fun τ => Real.sqrt (A + c k * (y k + τ) ^ 2)
  have hq : ∀ τ, 0 < q τ := fun τ => Real.sqrt_pos.2 (by positivity)
  set d : ℝ → ℝ := fun τ => kform (m₀ + a k * τ) (C₀ + c k * τ) (y k + τ) (q τ) (a k) (c k) e
  have hcont : Continuous d := by
    have hqc : Continuous q := by fun_prop
    simp only [d, kform]
    refine Continuous.add (Continuous.div (by fun_prop) (by fun_prop) fun s => ?_)
      (Continuous.div (by fun_prop) (by fun_prop) fun s => ?_)
    · have := hq s
      positivity
    · have := hq s
      positivity
  have hftc : ∫ τ in (0 : ℝ)..θ, d τ = kline m₀ C₀ A (y k) (a k) (c k) e θ - kline m₀ C₀ A (y k) (a k) (c k) e 0 :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun τ _ => hasDerivAt_kline hA hck he τ)
      (hcont.intervalIntegrable 0 θ)
  have hint : IntegrableOn (fun τ => |d τ|) (Ι 0 θ) := intervalIntegrable_iff.1 (hcont.abs.intervalIntegrable 0 θ)
  have hpt : ∀ τ, |d τ| ≤ slopeB a c k (fun l => y l + τ * ek k l) := fun τ => by
    set y' : Fin n → ℝ := fun l => y l + τ * ek k l
    have hV : ∑ l, c l * y' l ^ 2 = q τ ^ 2 := by
      rw [Real.sq_sqrt (by positivity)]
      exact sum_sq_ek c y k τ
    have hm : m₀ + a k * τ = ∑ l, a l * y' l := (sum_ek a y k τ).symm
    have hC : C₀ + c k * τ = ∑ l, c l * y' l := (sum_ek c y k τ).symm
    have hw : y k + τ = y' k := (ek_self y k τ).symm
    have hCq : |C₀ + c k * τ| ≤ q τ := by
      rw [hC]
      refine Real.abs_le_sqrt ?_
      have := sigma_nonneg hc0 hc y'
      rw [← sum_sq_ek c y k τ]
      linarith
    have hb := abs_kform_le (m := m₀ + a k * τ) (w := y k + τ) (hq τ) he (ha0 k) hck hCq
    have hm2 : (m₀ + a k * τ) ^ 2 ≤ ∑ l, a l * y' l ^ 2 := by
      have := pow_mix_le ha0 ha y' 2
      simp only [sq_abs] at this
      rwa [hm, ← sq_abs]
    have hm6 : (m₀ + a k * τ) ^ 6 ≤ ∑ l, a l * y' l ^ 6 := by
      have h6 : ∀ x : ℝ, |x| ^ 6 = x ^ 6 := fun x => by
        rw [show (6 : ℕ) = 2 * 3 by norm_num, pow_mul, sq_abs, ← pow_mul]
      have := pow_mix_le ha0 ha y' 6
      simp only [h6] at this
      rwa [hm]
    refine hb.trans ?_
    unfold slopeB
    rw [hV, hw, show (q τ ^ 2) ^ 3 = q τ ^ 6 by ring]
    have hsum : ∑ l, a l * (y' l ^ 2 + y' l ^ 6) = ∑ l, a l * y' l ^ 2 + ∑ l, a l * y' l ^ 6 := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun l _ => by ring
    rw [hsum]
    gcongr ?_ + c k * ?_
    linarith
  calc ENNReal.ofReal |kline m₀ C₀ A (y k) (a k) (c k) e θ - kline m₀ C₀ A (y k) (a k) (c k) e 0|
      ≤ ENNReal.ofReal (∫ τ in Ι 0 θ, |d τ|) := by
        rw [← hftc]
        exact ENNReal.ofReal_le_ofReal (by
          simpa only [Real.norm_eq_abs] using intervalIntegral.norm_integral_le_integral_norm_uIoc (f := d)
            (a := 0) (b := θ) (μ := volume))
    _ = ∫⁻ τ in Ι 0 θ, ENNReal.ofReal |d τ| :=
        ofReal_integral_eq_lintegral_ofReal hint (Filter.Eventually.of_forall fun τ => abs_nonneg _)
    _ ≤ _ := setLIntegral_mono' measurableSet_uIoc fun τ _ => ENNReal.ofReal_le_ofReal (hpt τ)

end TensorEngine.AdamSdeLimit
