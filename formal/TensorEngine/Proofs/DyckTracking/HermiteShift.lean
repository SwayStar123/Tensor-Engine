/- Mean-shift stability of tests against Gaussian derivatives, and an integrable envelope uniform in bounded
parameters. -/
import TensorEngine.Proofs.DyckTracking.HermiteBound

open MeasureTheory ProbabilityTheory Real Polynomial Set Filter
open scoped Polynomial ENNReal

noncomputable section

namespace TensorEngine.DyckTracking

open Programs.Measurable

local notation "γ" => gaussianReal 0 1

lemma measurable_hn (n : ℕ) : Measurable fun z : ℝ × ℝ × ℝ => hn n z.1 z.2.1 z.2.2 := by
  have := measurable_eval_he n
  unfold hn gaussDens
  fun_prop

lemma hasDerivAt_hn_y {s : ℝ} (hs : 0 < s) (n : ℕ) (m y : ℝ) :
    HasDerivAt (fun y => hn n m s y) (-hn (n+1) m s y) y := by
  have hξ : HasDerivAt (fun y => (y - m) / s) (1 / s) y := by
    simpa [div_eq_mul_inv] using ((hasDerivAt_id y).sub_const m).div_const s
  have hp : HasDerivAt (fun y => gaussDens m s y) (gaussDens m s y * (-(y - m) / s^2)) y := by
    have h : HasDerivAt (fun y => (√(2 * π) * s)⁻¹ * exp (-(y - m)^2 / (2 * s^2)))
        ((√(2 * π) * s)⁻¹ * (exp (-(y - m)^2 / (2 * s^2)) *
          (-(2 * (y - m)^(2-1) * 1) / (2 * s^2)))) y :=
      ((((hasDerivAt_id y).sub_const m).pow 2).neg.div_const (2 * s^2)).exp.const_mul ((√(2 * π) * s)⁻¹)
    unfold gaussDens
    refine h.congr_deriv ?_
    have h21 : (2 - 1 : ℕ) = 1 := rfl
    simp only [h21, pow_one]
    field_simp
  have h := ((((he n).hasDerivAt ((y - m) / s)).comp y hξ).mul hp).div_const (s^n)
  unfold hn
  refine h.congr_deriv ?_
  simp only [Function.comp_apply, eval_he_succ]
  have := hs.ne'
  field_simp
  ring

/-- Mean derivatives of order at least one integrate to zero. -/
lemma integral_hn_succ {s : ℝ} (hs : 0 < s) (n : ℕ) (m : ℝ) : ∫ y, hn (n+1) m s y = 0 := by
  have hi (k : ℕ) : Integrable (fun y => hn k m s y) := by
    simpa using integrable_mul_hn (G := fun _ => (1 : ℝ)) measurable_const (C := 1) (R := 0) (e := 0)
      (fun y => by simp) zero_le_one le_rfl hs k m
  have := integral_eq_zero_of_hasDerivAt_of_integrable (f := fun y => hn n m s y)
    (f' := fun y => -hn (n+1) m s y) (fun y => hasDerivAt_hn_y hs n m y) (hi (n+1)).neg (hi n)
  rwa [integral_neg, neg_eq_zero] at this

/-- Tests only matter up to their value at a fixed point when integrated against a derivative. -/
lemma integral_mul_hn_sub {G : ℝ → ℝ} {C R : ℝ} {e : ℕ} (hG : Measurable G)
    (hgr : ∀ y, |G y| ≤ C * (1 + R + |y|)^e) (hC : 0 ≤ C) (hR : 0 ≤ R) {s : ℝ} (hs : 0 < s) (n : ℕ) (m c : ℝ) :
    ∫ y, G y * hn (n+1) m s y = ∫ y, (G y - c) * hn (n+1) m s y := by
  have h1 := integrable_mul_hn hG hgr hC hR hs (n+1) m
  have h2 : Integrable (fun y => c * hn (n+1) m s y) := by
    simpa using integrable_mul_hn (G := fun _ => c) measurable_const (C := |c|) (R := 0) (e := 0)
      (fun y => by simp) (abs_nonneg _) le_rfl hs (n+1) m
  simp only [sub_mul]
  rw [integral_sub h1 h2, integral_const_mul, integral_hn_succ hs n m, mul_zero, sub_zero]

lemma abs_integral_mul_hn_sub_le {G : ℝ → ℝ} (hG : Measurable G) {C R : ℝ} {e : ℕ}
    (hgr : ∀ y, |G y| ≤ C * (1 + R + |y|)^e) (hC : 0 ≤ C) (hR : 0 ≤ R) {s : ℝ} (hs : 0 < s) (n : ℕ)
    {m m' B : ℝ} (hm : |m| ≤ B) (hm' : |m'| ≤ B) :
    |(∫ y, G y * hn n m' s y) - ∫ y, G y * hn n m s y| ≤
      |m' - m| * (C * (1 + R + B + s)^e * hCost (n+1) e / s^(n+1)) := by
  set Δ := m' - m with hΔ
  let mt : ℝ → ℝ := fun τ => m + τ * Δ
  have hmt (τ : ℝ) (hτ : τ ∈ Icc (0 : ℝ) 1) : |mt τ| ≤ B := by
    have : mt τ = (1 - τ) * m + τ * m' := by
      simp only [mt, hΔ]
      ring
    rw [this]
    calc |(1 - τ) * m + τ * m'| ≤ |(1 - τ) * m| + |τ * m'| := abs_add_le _ _
      _ = (1 - τ) * |m| + τ * |m'| := by
          rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.mpr hτ.2), abs_of_nonneg hτ.1]
      _ ≤ (1 - τ) * B + τ * B := by
          gcongr
          · exact sub_nonneg.mpr hτ.2
          · exact hτ.1
      _ = B := by ring
  let D : ℝ → ℝ → ℝ := fun τ y => hn (n+1) (mt τ) s y * Δ
  have hcont (y : ℝ) : Continuous fun τ => hn (n+1) (mt τ) s y := by
    refine continuous_iff_continuousAt.2 fun τ => ?_
    exact (hasDerivAt_hn_m hs (n+1) (mt τ) y).continuousAt.comp (by fun_prop : Continuous mt).continuousAt
  have hftc (y : ℝ) : hn n m' s y - hn n m s y = ∫ τ in (0 : ℝ)..1, D τ y := by
    have hd : ∀ τ ∈ uIcc (0 : ℝ) 1, HasDerivAt (fun τ => hn n (mt τ) s y) (D τ y) τ := fun τ _ => by
      have hm' : HasDerivAt mt Δ τ := by
        simpa [mt] using ((hasDerivAt_id τ).mul_const Δ).const_add m
      exact (hasDerivAt_hn_m hs n (mt τ) y).comp τ hm'
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd ((hcont y).mul_const Δ |>.intervalIntegrable _ _)]
    simp [mt, hΔ]
  have hint' := integrable_mul_hn hG hgr hC hR hs n m'
  have hint := integrable_mul_hn hG hgr hC hR hs n m
  have hM0 : 0 ≤ |Δ| * (C * (1 + R + B + s)^e * hCost (n+1) e / s^(n+1)) := by
    have := hCost_nonneg (n+1) e
    have hB : 0 ≤ B := (abs_nonneg _).trans hm
    positivity
  rw [← integral_sub hint' hint, ← Real.norm_eq_abs]
  refine (norm_integral_le_lintegral_norm _).trans (ENNReal.toReal_le_of_le_ofReal hM0 ?_)
  have hDm : Measurable (Function.uncurry D) := by
    have := measurable_hn (n+1)
    unfold D mt
    fun_prop
  have hGm : Measurable fun z : ℝ × ℝ => G z.2 := hG.comp measurable_snd
  calc ∫⁻ y, ENNReal.ofReal ‖G y * hn n m' s y - G y * hn n m s y‖
      = ∫⁻ y, ‖G y * (hn n m' s y - hn n m s y)‖ₑ := lintegral_congr fun y => by
        rw [← mul_sub, ofReal_norm]
    _ ≤ ∫⁻ y, ∫⁻ τ in Ioc (0 : ℝ) 1, ‖G y‖ₑ * ‖D τ y‖ₑ := lintegral_mono fun y => by
        rw [hftc, enorm_mul, intervalIntegral.integral_of_le zero_le_one,
          lintegral_const_mul' _ _ enorm_ne_top]
        exact mul_le_mul_right (enorm_integral_le_lintegral_enorm _) _
    _ = ∫⁻ τ in Ioc (0 : ℝ) 1, ∫⁻ y, ‖G y‖ₑ * ‖D τ y‖ₑ :=
        lintegral_lintegral_swap (Measurable.aemeasurable (by
          have : Measurable fun z : ℝ × ℝ => ‖G z.2‖ₑ * ‖D z.1 z.2‖ₑ :=
            hGm.enorm.mul (hDm.enorm)
          exact this.comp measurable_swap |>.comp (by exact measurable_id)))
    _ ≤ ∫⁻ _ in Ioc (0 : ℝ) 1, ENNReal.ofReal (|Δ| * (C * (1 + R + B + s)^e * hCost (n+1) e / s^(n+1))) := by
        refine setLIntegral_mono measurable_const fun τ hτ => ?_
        have hτ' : τ ∈ Icc (0 : ℝ) 1 := Ioc_subset_Icc_self hτ
        have hpt (y : ℝ) : ‖G y‖ₑ * ‖D τ y‖ₑ = ENNReal.ofReal (|G y * hn (n+1) (mt τ) s y| * |Δ|) := by
          rw [← ofReal_norm, ← ofReal_norm, ← ENNReal.ofReal_mul (norm_nonneg _), Real.norm_eq_abs,
            Real.norm_eq_abs]
          congr 1
          simp only [D, abs_mul]
          ring
        simp_rw [hpt]
        have hi := (integrable_mul_hn hG hgr hC hR hs (n+1) (mt τ)).abs
        rw [← ofReal_integral_eq_lintegral_ofReal (hi.mul_const _) (Eventually.of_forall fun _ => by positivity),
          integral_mul_const]
        refine ENNReal.ofReal_le_ofReal ?_
        rw [mul_comm]
        refine mul_le_mul_of_nonneg_left ((integral_abs_mul_hn_le hG hgr hC hR hs (n+1) (mt τ)).trans ?_)
          (abs_nonneg _)
        have hB : 0 ≤ B := (abs_nonneg _).trans hm
        have := hCost_nonneg (n+1) e
        gcongr
        exact hmt τ hτ'
    _ = ENNReal.ofReal (|Δ| * (C * (1 + R + B + s)^e * hCost (n+1) e / s^(n+1))) := by simp

/-- A polynomial times `exp (-b y²)` is dominated by a multiple of the half-width Gaussian. -/
lemma poly_gauss_le (k : ℕ) {b : ℝ} (hb : 0 < b) (y : ℝ) :
    (1 + |y|)^k * exp (-b * y^2) ≤ 2^k * k.factorial * (2 / b)^k * exp (b / 2) * exp (-(b / 2) * y^2) := by
  have h1 : (1 + |y|)^k ≤ 2^k * (1 + y^2)^k := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (by positivity) (by nlinarith [sq_abs y, sq_nonneg (|y| - 1)]) k
  have h2 : (1 + y^2)^k ≤ k.factorial * (2 / b)^k * exp (b / 2) * exp (b / 2 * y^2) := by
    have := Real.pow_div_factorial_le_exp (b / 2 * (1 + y^2)) (by positivity) k
    rw [div_le_iff₀ (by positivity), mul_pow] at this
    have e : exp (b / 2 * (1 + y^2)) = exp (b / 2) * exp (b / 2 * y^2) := by
      rw [← exp_add]
      ring_nf
    rw [e] at this
    have hb2 : (b / 2)^k * (2 / b)^k = 1 := by
      rw [← mul_pow]
      field_simp
      simp
    calc (1 + y^2)^k = (2 / b)^k * ((b / 2)^k * (1 + y^2)^k) := by
          rw [← mul_assoc, mul_comm ((2 / b)^k), hb2, one_mul]
      _ ≤ (2 / b)^k * (exp (b / 2) * exp (b / 2 * y^2) * k.factorial) :=
          mul_le_mul_of_nonneg_left this (by positivity)
      _ = _ := by ring
  have h3 : (1 + |y|)^k ≤ 2^k * (k.factorial * (2 / b)^k * exp (b / 2) * exp (b / 2 * y^2)) :=
    h1.trans (mul_le_mul_of_nonneg_left h2 (by positivity))
  calc (1 + |y|)^k * exp (-b * y^2)
      ≤ (2^k * (k.factorial * (2 / b)^k * exp (b / 2) * exp (b / 2 * y^2))) * exp (-b * y^2) :=
        mul_le_mul_of_nonneg_right h3 (exp_pos _).le
    _ = 2^k * k.factorial * (2 / b)^k * exp (b / 2) * (exp (b / 2 * y^2) * exp (-b * y^2)) := by ring
    _ = _ := by
        rw [← exp_add]
        ring_nf

lemma integrable_poly_gauss (k : ℕ) {b : ℝ} (hb : 0 < b) :
    Integrable fun y : ℝ => (1 + |y|)^k * exp (-b * y^2) := by
  refine ((integrable_exp_neg_mul_sq (half_pos hb)).const_mul (2^k * (k.factorial : ℝ) * (2 / b)^k *
    exp (b / 2))).mono' (by fun_prop) (Eventually.of_forall fun y => ?_)
  rw [norm_eq_abs, abs_of_nonneg (by positivity)]
  exact poly_gauss_le k hb y

/-- The constant of the envelope below. -/
def envC (n : ℕ) (B l : ℝ) : ℝ := hc n * (1 + (1 + B) / l)^n / l^n * ((√(2 * π) * l)⁻¹ * exp (B^2 / (2 * l^2)))

lemma envC_nonneg (n : ℕ) {B l : ℝ} (hB : 0 ≤ B) (hl : 0 < l) : 0 ≤ envC n B l := by
  have := hc_nonneg n
  unfold envC
  positivity

lemma abs_hn_le {B l S m s : ℝ} (hl : 0 < l) (hm : |m| ≤ B) (hs : l ≤ s) (hS : s ≤ S) (n : ℕ) (y : ℝ) :
    |hn n m s y| ≤ envC n B l * ((1 + |y|)^n * exp (-(1 / (4 * S^2)) * y^2)) := by
  have hs0 : 0 < s := hl.trans_le hs
  have hB : 0 ≤ B := (abs_nonneg _).trans hm
  have hS0 : 0 < S := hs0.trans_le hS
  have hc0 : 0 < √(2 * π) := Real.sqrt_pos.2 (by positivity)
  rw [abs_hn n hs0]
  unfold gaussDens envC
  have h1 : 1 + |(y - m) / s| ≤ (1 + (1 + B) / l) * (1 + |y|) := by
    rw [abs_div, abs_of_pos hs0]
    have : |y - m| ≤ |y| + B := (abs_sub _ _).trans (add_le_add le_rfl hm)
    have h2 : |y - m| / s ≤ (1 + B) / l * (1 + |y|) := by
      rw [div_le_iff₀ hs0]
      calc |y - m| ≤ (1 + B) * (1 + |y|) := by nlinarith [abs_nonneg y]
        _ = (1 + B) / l * (1 + |y|) * l := by field_simp
        _ ≤ (1 + B) / l * (1 + |y|) * s := by gcongr
    nlinarith [abs_nonneg y]
  have h3 : |(he n).eval ((y - m) / s)| ≤ hc n * ((1 + (1 + B) / l) * (1 + |y|))^n :=
    (abs_he_le n _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) h1 n) (hc_nonneg n))
  have h4 : exp (-(y - m)^2 / (2 * s^2)) ≤ exp (B^2 / (2 * l^2)) * exp (-(1 / (4 * S^2)) * y^2) := by
    rw [← exp_add]
    refine exp_le_exp.mpr ?_
    have hy : y^2 / 2 - m^2 ≤ (y - m)^2 := by nlinarith [sq_nonneg (y - 2 * m)]
    have hs2 : l^2 ≤ s^2 := pow_le_pow_left₀ hl.le hs 2
    have hS2 : s^2 ≤ S^2 := pow_le_pow_left₀ hs0.le hS 2
    calc -(y - m)^2 / (2 * s^2) ≤ -(y^2 / 2 - m^2) / (2 * s^2) :=
          div_le_div_of_nonneg_right (neg_le_neg hy) (by positivity)
      _ = -(y^2 / (4 * s^2)) + m^2 / (2 * s^2) := by field_simp; ring
      _ ≤ -(y^2 / (4 * S^2)) + B^2 / (2 * l^2) := by
          have a1 : y^2 / (4 * S^2) ≤ y^2 / (4 * s^2) :=
            div_le_div_of_nonneg_left (sq_nonneg y) (by positivity) (by gcongr)
          have a2 : m^2 / (2 * s^2) ≤ B^2 / (2 * l^2) :=
            div_le_div₀ (sq_nonneg B) (by nlinarith [abs_nonneg m, sq_abs m]) (by positivity) (by gcongr)
          linarith
      _ = B^2 / (2 * l^2) + -(1 / (4 * S^2)) * y^2 := by ring
  have h5 : |(he n).eval ((y - m) / s)| / s^n ≤ hc n * ((1 + (1 + B) / l) * (1 + |y|))^n / l^n :=
    div_le_div₀ (by have := hc_nonneg n; positivity) h3 (by positivity) (pow_le_pow_left₀ hl.le hs n)
  have h6 : (√(2 * π) * s)⁻¹ * exp (-(y - m)^2 / (2 * s^2)) ≤
      (√(2 * π) * l)⁻¹ * (exp (B^2 / (2 * l^2)) * exp (-(1 / (4 * S^2)) * y^2)) :=
    mul_le_mul (inv_anti₀ (by positivity) (by gcongr)) h4 (exp_pos _).le (by positivity)
  calc _ ≤ hc n * ((1 + (1 + B) / l) * (1 + |y|))^n / l^n *
        ((√(2 * π) * l)⁻¹ * (exp (B^2 / (2 * l^2)) * exp (-(1 / (4 * S^2)) * y^2))) :=
        mul_le_mul h5 h6 (by positivity) (by have := hc_nonneg n; positivity)
    _ = _ := by
        rw [mul_pow]
        ring

end TensorEngine.DyckTracking
