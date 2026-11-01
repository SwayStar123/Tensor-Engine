/- The coordinate slope of the Adam step's line derivative, free of e (`claims/adam_sde_limit.py`, D4 lower bound):
   along y + θ e_k the line derivative D = 1/(q + e) − m C/(q (q + e)²) (q = √V) has derivative
   −(γ w + α C + γ m)/(q (q + e)²) + γ m C w (3q + e)/(q³ (q + e)³) with α = a_k, γ = c_k, w = y_k + θ, and
   |·| ≤ α/V + γ (4 (w² + m²) + 2 (m⁶ + w⁶) + (9/8)/V³) for every e > 0 (|C| ≤ q, q + e ≥ q, weighted AM–GM). -/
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

/-- 3 z u² ≤ z³ + 2 u³ (z, u ≥ 0). -/
lemma amgm3 {z u : ℝ} (hz : 0 ≤ z) (hu : 0 ≤ u) : 3 * z * u ^ 2 ≤ z ^ 3 + 2 * u ^ 3 := by
  nlinarith [mul_nonneg (sq_nonneg (z - u)) (by positivity : 0 ≤ z + 2 * u)]

/-- 3 z u² ≤ 4 z³ + u³ (z, u ≥ 0): 4z³ + u³ − 3zu² = (u − 2z)² (u + z), the weighted AM–GM step of `abs_kform_le`. -/
lemma amgm3_four {z u : ℝ} (hz : 0 ≤ z) (hu : 0 ≤ u) : 3 * z * u ^ 2 ≤ 4 * z ^ 3 + u ^ 3 := by
  nlinarith [mul_nonneg (sq_nonneg (u - 2 * z)) (by positivity : 0 ≤ u + z)]

/-- e-free bound on the coordinate slope: α/q² + γ (4 (w² + m²) + 2 (m⁶ + w⁶) + (9/8)/q⁶) when |C| ≤ q. The AM–GM
    weights balance E(ξ + s)⁶ ≤ 76 against the large E[1/V³]. -/
lemma abs_kform_le {m C w q α g e : ℝ} (hq : 0 < q) (he : 0 < e) (hα : 0 ≤ α) (hg : 0 ≤ g) (hC : |C| ≤ q) :
    |kform m C w q α g e| ≤ α / q ^ 2 + g * (4 * (w ^ 2 + m ^ 2) + 2 * (m ^ 6 + w ^ 6) + 9 / 8 / q ^ 6) := by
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
  have a1 : |w| * u ^ 3 ≤ 4 * w ^ 2 + u ^ 6 / 16 := by
    nlinarith [sq_nonneg (8 * |w| - u ^ 3), sq_abs w]
  have a2 : |m| * u ^ 3 ≤ 4 * m ^ 2 + u ^ 6 / 16 := by
    nlinarith [sq_nonneg (8 * |m| - u ^ 3), sq_abs m]
  have a3 : 3 * (|m| * |w|) * u ^ 4 ≤ 4 * (|m| * |w|) ^ 3 + u ^ 6 := by
    have := amgm3_four (by positivity : 0 ≤ |m| * |w|) (by positivity : 0 ≤ u ^ 2)
    calc 3 * (|m| * |w|) * u ^ 4 = 3 * (|m| * |w|) * (u ^ 2) ^ 2 := by ring
      _ ≤ 4 * (|m| * |w|) ^ 3 + (u ^ 2) ^ 3 := this
      _ = 4 * (|m| * |w|) ^ 3 + u ^ 6 := by ring
  have a4 : (|m| * |w|) ^ 3 ≤ (m ^ 6 + w ^ 6) / 2 := by
    have h6 : ∀ x : ℝ, |x| ^ 6 = x ^ 6 := fun x => by
      rw [show (6 : ℕ) = 2 * 3 by norm_num, pow_mul, sq_abs, ← pow_mul]
    nlinarith [sq_nonneg (|m| ^ 3 - |w| ^ 3), h6 m, h6 w]
  have hu2 : α / q ^ 2 = α * u ^ 2 := by simp only [u]; field_simp
  have hu6 : 9 / 8 / q ^ 6 = 9 / 8 * u ^ 6 := by simp only [u]; field_simp
  have hαq : α * q * u ^ 3 = α * u ^ 2 := by
    rw [show α * q * u ^ 3 = α * (q * u) * u ^ 2 by ring, hqu, mul_one]
  unfold kform
  rw [hu2, hu6]
  calc _ ≤ _ := abs_add_le _ _
    _ ≤ (g * |w| + α * q + g * |m|) * u ^ 3 + 3 * g * (|m| * |w|) * u ^ 4 := add_le_add t1 t2
    _ = α * u ^ 2 + g * (|w| * u ^ 3) + g * (|m| * u ^ 3) + g * (3 * (|m| * |w|) * u ^ 4) := by
        rw [← hαq]; ring
    _ ≤ α * u ^ 2 + g * (4 * w ^ 2 + u ^ 6 / 16) + g * (4 * m ^ 2 + u ^ 6 / 16) +
          g * (4 * ((m ^ 6 + w ^ 6) / 2) + u ^ 6) := by gcongr; linarith
    _ ≤ α * u ^ 2 + g * (4 * (w ^ 2 + m ^ 2) + 2 * (m ^ 6 + w ^ 6) + 9 / 8 * u ^ 6) := by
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
  simp only [h, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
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
    c k * (4 * y k ^ 2 + 2 * y k ^ 6 + ∑ l, a l * (4 * y l ^ 2 + 2 * y l ^ 6) + 9 / 8 / (∑ l, c l * y l ^ 2) ^ 3)

lemma measurable_slopeB (a c : Fin n → ℝ) (k : Fin n) : Measurable (slopeB a c k) := by
  unfold slopeB
  fun_prop

lemma slopeB_nonneg {a c : Fin n → ℝ} (ha0 : ∀ l, 0 ≤ a l) (hc0 : ∀ l, 0 ≤ c l) (k : Fin n) (y : Fin n → ℝ) :
    0 ≤ slopeB a c k y := by
  have hV : 0 ≤ ∑ l, c l * y l ^ 2 := Finset.sum_nonneg fun l _ => mul_nonneg (hc0 l) (sq_nonneg _)
  have hs : 0 ≤ ∑ l, a l * (4 * y l ^ 2 + 2 * y l ^ 6) :=
    Finset.sum_nonneg fun l _ => mul_nonneg (ha0 l) (by positivity)
  unfold slopeB
  have := ha0 k
  have := hc0 k
  positivity

/-- The coordinate slope of D at y + θ e_k (`kform` at the point). -/
def kslope (a c : Fin n → ℝ) (e : ℝ) (y : Fin n → ℝ) (k : Fin n) (θ : ℝ) : ℝ :=
  kform (∑ l, a l * y l + a k * θ) (∑ l, c l * y l + c k * θ) (y k + θ)
    (Real.sqrt (∑ l, c l * y l ^ 2 - c k * y k ^ 2 + c k * (y k + θ) ^ 2)) (a k) (c k) e

lemma hasDerivAt_stepD_ek {a c : Fin n → ℝ} (hc0 : ∀ l, 0 ≤ c l) {e : ℝ} (he : 0 < e) (y : Fin n → ℝ)
    (k : Fin n) (hA : 0 < ∑ l, c l * y l ^ 2 - c k * y k ^ 2) (θ : ℝ) :
    HasDerivAt (fun θ => stepD a c e (fun l => y l + θ * ek k l)) (kslope a c e y k θ) θ := by
  simp_rw [stepD_ek]
  exact hasDerivAt_kline hA (hc0 k) he θ

/-- |∂_k D(y + θ e_k)| ≤ slopeB(y + θ e_k), every e > 0. -/
lemma abs_kslope_le {a c : Fin n → ℝ} (ha0 : ∀ l, 0 ≤ a l) (ha : ∑ l, a l = 1) (hc0 : ∀ l, 0 ≤ c l)
    (hc : ∑ l, c l = 1) {e : ℝ} (he : 0 < e) (y : Fin n → ℝ) (k : Fin n)
    (hA : 0 < ∑ l, c l * y l ^ 2 - c k * y k ^ 2) (θ : ℝ) :
    |kslope a c e y k θ| ≤ slopeB a c k (fun l => y l + θ * ek k l) := by
  have hck := hc0 k
  set y' : Fin n → ℝ := fun l => y l + θ * ek k l
  set q := Real.sqrt (∑ l, c l * y l ^ 2 - c k * y k ^ 2 + c k * (y k + θ) ^ 2)
  have hq : 0 < q := Real.sqrt_pos.2 (by positivity)
  have hV : ∑ l, c l * y' l ^ 2 = q ^ 2 := by
    rw [Real.sq_sqrt (by positivity)]
    exact sum_sq_ek c y k θ
  have hm : ∑ l, a l * y l + a k * θ = ∑ l, a l * y' l := (sum_ek a y k θ).symm
  have hC : ∑ l, c l * y l + c k * θ = ∑ l, c l * y' l := (sum_ek c y k θ).symm
  have hw : y k + θ = y' k := (ek_self y k θ).symm
  have hCq : |∑ l, c l * y l + c k * θ| ≤ q := by
    rw [hC]
    refine Real.abs_le_sqrt ?_
    have := sigma_nonneg hc0 hc y'
    rw [← sum_sq_ek c y k θ]
    linarith
  have hb := abs_kform_le (m := ∑ l, a l * y l + a k * θ) (w := y k + θ) hq he (ha0 k) hck hCq
  have hm2 : (∑ l, a l * y l + a k * θ) ^ 2 ≤ ∑ l, a l * y' l ^ 2 := by
    rw [hm]
    simpa only [sq_abs] using pow_mix_le ha0 ha y' 2
  have hm6 : (∑ l, a l * y l + a k * θ) ^ 6 ≤ ∑ l, a l * y' l ^ 6 := by
    have h6 : ∀ x : ℝ, |x| ^ 6 = x ^ 6 := fun x => by
      rw [show (6 : ℕ) = 2 * 3 by norm_num, pow_mul, sq_abs, ← pow_mul]
    rw [hm]
    simpa only [h6] using pow_mix_le ha0 ha y' 6
  refine hb.trans ?_
  unfold slopeB
  rw [hV, hw, show (q ^ 2) ^ 3 = q ^ 6 by ring]
  have hsum : ∑ l, a l * (4 * y' l ^ 2 + 2 * y' l ^ 6) =
      4 * ∑ l, a l * y' l ^ 2 + 2 * ∑ l, a l * y' l ^ 6 := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun l _ => by ring
  rw [hsum]
  have := mul_le_mul_of_nonneg_left (show 4 * (y' k ^ 2 + (∑ l, a l * y l + a k * θ) ^ 2) +
    2 * ((∑ l, a l * y l + a k * θ) ^ 6 + y' k ^ 6) + 9 / 8 / q ^ 6 ≤
      4 * y' k ^ 2 + 2 * y' k ^ 6 + (4 * ∑ l, a l * y' l ^ 2 + 2 * ∑ l, a l * y' l ^ 6) + 9 / 8 / q ^ 6 by
    linarith) hck
  linarith

/-- Polynomial growth of slopeB along y + t e_k when Σ_{l ≠ k} c_l y_l² = A > 0. -/
lemma slopeB_growth {a c : Fin n → ℝ} (ha0 : ∀ l, 0 ≤ a l) (ha : ∑ l, a l = 1) (hc0 : ∀ l, 0 ≤ c l)
    (y : Fin n → ℝ) (k : Fin n) (hA : 0 < ∑ l, c l * y l ^ 2 - c k * y k ^ 2) (t : ℝ) :
    slopeB a c k (fun l => y l + t * ek k l) ≤
      (a k / (∑ l, c l * y l ^ 2 - c k * y k ^ 2) +
        c k * (12 * (1 + ∑ l, |y l|) ^ 6 + 9 / 8 / (∑ l, c l * y l ^ 2 - c k * y k ^ 2) ^ 3)) * (1 + |t|) ^ 6 := by
  set A := ∑ l, c l * y l ^ 2 - c k * y k ^ 2
  set R := ∑ l, |y l|
  have hck := hc0 k
  have hak := ha0 k
  have hR : 0 ≤ R := Finset.sum_nonneg fun l _ => abs_nonneg _
  set X := (1 + R) * (1 + |t|)
  have hX1 : 1 ≤ X := by nlinarith [abs_nonneg t]
  have hT1 : 1 ≤ (1 + |t|) ^ 6 := one_le_pow₀ (by linarith [abs_nonneg t])
  set y' : Fin n → ℝ := fun l => y l + t * ek k l
  have hy' : ∀ l, |y' l| ≤ X := fun l => by
    have h1 : |y' l| ≤ |y l| + |t| := by
      have he : |t * ek k l| ≤ |t| := by
        by_cases hl : l = k
        · subst hl
          simp [ek]
        · simp [ek, hl]
      linarith [abs_add_le (y l) (t * ek k l)]
    have h2 : |y l| ≤ R := Finset.single_le_sum (f := fun l => |y l|) (fun l _ => abs_nonneg _) (Finset.mem_univ l)
    nlinarith [abs_nonneg t]
  have hp2 : ∀ l, y' l ^ 2 ≤ X ^ 6 := fun l => by
    have := pow_le_pow_left₀ (abs_nonneg _) (hy' l) 2
    rw [sq_abs] at this
    exact this.trans (pow_le_pow_right₀ hX1 (by norm_num))
  have hp6 : ∀ l, y' l ^ 6 ≤ X ^ 6 := fun l => by
    have := pow_le_pow_left₀ (abs_nonneg _) (hy' l) 6
    rwa [show (6 : ℕ) = 2 * 3 by norm_num, pow_mul, sq_abs, ← pow_mul] at this
  have hV : ∑ l, c l * y' l ^ 2 = A + c k * (y k + t) ^ 2 := sum_sq_ek c y k t
  have hVA : A ≤ ∑ l, c l * y' l ^ 2 := by rw [hV]; nlinarith [mul_nonneg hck (sq_nonneg (y k + t))]
  have hVpos : 0 < ∑ l, c l * y' l ^ 2 := lt_of_lt_of_le hA hVA
  have h1 : a k / ∑ l, c l * y' l ^ 2 ≤ a k / A := div_le_div_of_nonneg_left hak hA hVA
  have h3 : 9 / 8 / (∑ l, c l * y' l ^ 2) ^ 3 ≤ 9 / 8 / A ^ 3 :=
    div_le_div_of_nonneg_left (by norm_num) (by positivity) (pow_le_pow_left₀ hA.le hVA 3)
  have hsum : ∑ l, a l * (4 * y' l ^ 2 + 2 * y' l ^ 6) ≤ 6 * X ^ 6 := by
    calc ∑ l, a l * (4 * y' l ^ 2 + 2 * y' l ^ 6) ≤ ∑ l, a l * (6 * X ^ 6) :=
          Finset.sum_le_sum fun l _ => mul_le_mul_of_nonneg_left (by linarith [hp2 l, hp6 l]) (ha0 l)
      _ = 6 * X ^ 6 := by rw [← Finset.sum_mul, ha, one_mul]
  have hpoly : 4 * y' k ^ 2 + 2 * y' k ^ 6 + ∑ l, a l * (4 * y' l ^ 2 + 2 * y' l ^ 6) ≤
      12 * (1 + R) ^ 6 * (1 + |t|) ^ 6 := by
    have : X ^ 6 = (1 + R) ^ 6 * (1 + |t|) ^ 6 := by simp only [X]; ring
    linarith [hp2 k, hp6 k]
  unfold slopeB
  have hA3 : 0 ≤ 9 / 8 / A ^ 3 := by positivity
  have hAk : 0 ≤ a k / A := by positivity
  calc a k / ∑ l, c l * y' l ^ 2 + c k * (4 * y' k ^ 2 + 2 * y' k ^ 6 + ∑ l, a l * (4 * y' l ^ 2 + 2 * y' l ^ 6) +
        9 / 8 / (∑ l, c l * y' l ^ 2) ^ 3)
      ≤ a k / A + c k * (12 * (1 + R) ^ 6 * (1 + |t|) ^ 6 + 9 / 8 / A ^ 3) := by gcongr
    _ ≤ (a k / A + c k * (12 * (1 + R) ^ 6 + 9 / 8 / A ^ 3)) * (1 + |t|) ^ 6 := by
        nlinarith [mul_le_mul_of_nonneg_left hT1 hAk, mul_le_mul_of_nonneg_left hT1 (mul_nonneg hck hA3)]

end TensorEngine.AdamSdeLimit
