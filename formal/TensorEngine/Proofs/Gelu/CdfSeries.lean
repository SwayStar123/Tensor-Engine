/- Soundness of the rational Φ brackets (`Proofs/ActLower/CdfCheck.lean`):
   * `expPoly n t` = Σ_{k<n} c_k t^{2k} (the n-term Maclaurin sum of e^{−t²/2}); for t ≥ 0,
     (−1)^n (e^{−t²/2} − expPoly n t) ≥ 0 (`alt_bound`: its derivative is t (−1)^(n−1) (e^{−t²/2} − expPoly (n−1) t)
     and it vanishes at 0);
   * ∫_0^q expPoly n = `cdfSeries q n`, so for q ≥ 0: cdfSeries q (2m) ≤ ∫_0^q e^{−t²/2} ≤ cdfSeries q (2m + 1);
   * Φ(q) = 1/2 + (∫_0^q e^{−t²/2}) / √(2π), √(2π) ∈ [sqrtTwoPiLo, sqrtTwoPiHi];
   * `cdfOk_sound`: if `cdfOk m a b lo hi` then lo ≤ Φ(v) ≤ hi for every v ∈ [a, b]. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.ActLower.CdfCheck
import TensorEngine.Proofs.Gelu.Cdf

open MeasureTheory ProbabilityTheory Set

namespace TensorEngine.ActLower

open Ops Gelu

/-- Σ_{k<n} c_k t^{2k}. -/
noncomputable def expPoly (t : ℝ) : ℕ → ℝ
  | 0 => 0
  | k + 1 => expPoly t k + cdfCoef k * t ^ (2 * k)

lemma cdfCoef_succ (k : ℕ) : (cdfCoef (k + 1) : ℝ) * (2 * ((k : ℝ) + 1)) = -cdfCoef k := by
  simp only [cdfCoef]
  field_simp

lemma cdfCoef_cast (k : ℕ) : ((cdfCoef k : ℚ) : ℝ) = cdfCoef k := by
  induction k with
  | zero => simp [cdfCoef]
  | succ k ih => simp only [cdfCoef]; push_cast [ih]; ring

lemma cdfSeries_cast (q : ℚ) (n : ℕ) : ((cdfSeries q n : ℚ) : ℝ) = cdfSeries (q : ℝ) n := by
  induction n with
  | zero => simp [cdfSeries]
  | succ n ih => simp only [cdfSeries]; push_cast [ih, cdfCoef_cast]; ring

lemma expPoly_zero_arg (n : ℕ) : expPoly 0 (n + 1) = 1 := by
  induction n with
  | zero => simp [expPoly, cdfCoef]
  | succ n ih => simp [expPoly] at ih ⊢; simpa using ih

/-- d/dt expPoly (n + 1) = −t expPoly n. -/
lemma hasDerivAt_expPoly (n : ℕ) (t : ℝ) : HasDerivAt (fun s => expPoly s (n + 1)) (-t * expPoly t n) t := by
  induction n with
  | zero =>
    have : (fun s => expPoly s 1) = fun _ => (1 : ℝ) := by funext s; simp [expPoly, cdfCoef]
    rw [this]; simpa [expPoly] using hasDerivAt_const t (1 : ℝ)
  | succ n ih =>
    have hp : HasDerivAt (fun s : ℝ => (cdfCoef (n + 1) : ℝ) * s ^ (2 * (n + 1)))
        ((cdfCoef (n + 1) : ℝ) * (((2 * (n + 1) : ℕ) : ℝ) * t ^ (2 * (n + 1) - 1))) t :=
      (hasDerivAt_pow _ t).const_mul _
    have h := ih.add hp
    have e : (fun s => expPoly s (n + 1 + 1)) = fun s => expPoly s (n + 1) + cdfCoef (n + 1) * s ^ (2 * (n + 1)) := by
      funext s; rfl
    rw [e]
    convert h using 1
    have hc := cdfCoef_succ n
    simp only [expPoly]
    rw [show 2 * (n + 1) - 1 = 2 * n + 1 by omega]
    push_cast
    rw [pow_succ]
    linear_combination (-(t ^ (2 * n) * t)) * hc

/-- (−1)^n (e^{−t²/2} − expPoly t n) ≥ 0 for t ≥ 0. -/
theorem alt_bound (n : ℕ) {t : ℝ} (ht : 0 ≤ t) : 0 ≤ (-1) ^ n * (Real.exp (-t ^ 2 / 2) - expPoly t n) := by
  induction n generalizing t with
  | zero => simp [expPoly]; positivity
  | succ n ih =>
    set f : ℝ → ℝ := fun s => (-1) ^ (n + 1) * (Real.exp (-s ^ 2 / 2) - expPoly s (n + 1)) with hf
    have hd : ∀ s, HasDerivAt f (s * ((-1) ^ n * (Real.exp (-s ^ 2 / 2) - expPoly s n))) s := by
      intro s
      have he : HasDerivAt (fun s : ℝ => Real.exp (-s ^ 2 / 2)) (Real.exp (-s ^ 2 / 2) * (-(2 * s) / 2)) s := by
        have := ((hasDerivAt_pow 2 s).neg.div_const 2).exp
        simpa using this
      have := (he.sub (hasDerivAt_expPoly n s)).const_mul ((-1 : ℝ) ^ (n + 1))
      convert this using 1
      ring
    have hmono : MonotoneOn f (Ici 0) :=
      monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici 0) (fun s _ => (hd s).continuousAt.continuousWithinAt)
        (fun s _ => (hd s).hasDerivWithinAt) (fun s hs => by
          rw [interior_Ici] at hs
          exact mul_nonneg (le_of_lt hs) (ih (le_of_lt hs)))
    have h0 : f 0 = 0 := by simp [hf, expPoly_zero_arg]
    have := hmono (mem_Ici.mpr le_rfl) ht ht
    rw [h0] at this
    exact this

lemma continuous_expPoly (n : ℕ) : Continuous fun t => expPoly t n := by
  induction n with
  | zero => simp [expPoly]; exact continuous_const
  | succ n ih => simp only [expPoly]; exact ih.add (continuous_const.mul (continuous_pow _))

/-- ∫_0^q expPoly n = cdfSeries q n. -/
lemma integral_expPoly (q : ℝ) (n : ℕ) : ∫ t in (0 : ℝ)..q, expPoly t n = cdfSeries q n := by
  induction n with
  | zero => simp [expPoly, cdfSeries]
  | succ n ih =>
    simp only [expPoly, cdfSeries]
    have hc : Continuous fun t : ℝ => (cdfCoef n : ℝ) * t ^ (2 * n) := by fun_prop
    rw [intervalIntegral.integral_add ((continuous_expPoly n).intervalIntegrable 0 q) (hc.intervalIntegrable 0 q),
      ih, intervalIntegral.integral_const_mul, integral_pow]
    push_cast
    ring

/-- The series brackets of ∫_0^q e^{−t²/2}, q ≥ 0. -/
theorem integral_bounds (q : ℝ) (hq : 0 ≤ q) (m : ℕ) :
    cdfSeries q (2 * m) ≤ ∫ t in (0 : ℝ)..q, Real.exp (-t ^ 2 / 2) ∧
      ∫ t in (0 : ℝ)..q, Real.exp (-t ^ 2 / 2) ≤ cdfSeries q (2 * m + 1) := by
  have hc : Continuous fun t : ℝ => Real.exp (-t ^ 2 / 2) := by fun_prop
  constructor
  · rw [← integral_expPoly]
    refine intervalIntegral.integral_mono_on hq ((continuous_expPoly _).intervalIntegrable _ _)
      (hc.intervalIntegrable _ _) fun t ht => ?_
    have := alt_bound (2 * m) ht.1
    rw [pow_mul, neg_one_sq, one_pow, one_mul] at this
    linarith
  · rw [← integral_expPoly]
    refine intervalIntegral.integral_mono_on hq (hc.intervalIntegrable _ _)
      ((continuous_expPoly _).intervalIntegrable _ _) fun t ht => ?_
    have := alt_bound (2 * m + 1) ht.1
    rw [pow_succ, pow_mul, neg_one_sq, one_pow, one_mul] at this
    linarith

/-- Φ(q) = 1/2 + (∫_0^q e^{−t²/2}) / √(2π). -/
lemma normCdf_eq_series (q : ℝ) :
    normCdf q = 1 / 2 + (∫ t in (0 : ℝ)..q, Real.exp (-t ^ 2 / 2)) / Real.sqrt (2 * Real.pi) := by
  rw [normCdf_eq_add, normCdf_zero]
  simp only [normPdf]
  rw [intervalIntegral.integral_const_mul]
  ring

lemma sqrtTwoPi_bounds : ((sqrtTwoPiLo : ℚ) : ℝ) ≤ Real.sqrt (2 * Real.pi) ∧
    Real.sqrt (2 * Real.pi) ≤ ((sqrtTwoPiHi : ℚ) : ℝ) := by
  have h1 := Real.pi_gt_d20
  have h2 := Real.pi_lt_d20
  simp only [sqrtTwoPiLo, sqrtTwoPiHi]
  push_cast
  constructor
  · exact Real.le_sqrt_of_sq_le (by norm_num at h1 ⊢; nlinarith)
  · rw [Real.sqrt_le_left (by norm_num)]
    norm_num at h2 ⊢; nlinarith

/-- Φ(q) ≥ `cdfLower m q` and Φ(q) ≤ `cdfUpper m q`. -/
theorem cdf_between (m : ℕ) (q : ℚ) :
    ((cdfLower m q : ℚ) : ℝ) ≤ normCdf q ∧ normCdf q ≤ ((cdfUpper m q : ℚ) : ℝ) := by
  obtain ⟨hsl, hsh⟩ := sqrtTwoPi_bounds
  have hsl0 : (0 : ℝ) < ((sqrtTwoPiLo : ℚ) : ℝ) := by simp only [sqrtTwoPiLo]; norm_num
  have hs0 : 0 < Real.sqrt (2 * Real.pi) := lt_of_lt_of_le hsl0 hsl
  -- bounds of I/√(2π) for an argument p ≥ 0
  have key : ∀ p : ℚ, 0 ≤ p →
      (max (cdfSeries (p : ℝ) (2 * m)) 0) / ((sqrtTwoPiHi : ℚ) : ℝ)
        ≤ (∫ t in (0 : ℝ)..(p : ℝ), Real.exp (-t ^ 2 / 2)) / Real.sqrt (2 * Real.pi) ∧
      (∫ t in (0 : ℝ)..(p : ℝ), Real.exp (-t ^ 2 / 2)) / Real.sqrt (2 * Real.pi)
        ≤ cdfSeries (p : ℝ) (2 * m + 1) / ((sqrtTwoPiLo : ℚ) : ℝ) := by
    intro p hp
    have hp' : (0 : ℝ) ≤ p := by exact_mod_cast hp
    obtain ⟨hlo, hhi⟩ := integral_bounds p hp' m
    have hI : 0 ≤ ∫ t in (0 : ℝ)..(p : ℝ), Real.exp (-t ^ 2 / 2) :=
      intervalIntegral.integral_nonneg hp' fun t _ => (Real.exp_pos _).le
    constructor
    · calc max (cdfSeries (p : ℝ) (2 * m)) 0 / ((sqrtTwoPiHi : ℚ) : ℝ)
          ≤ (∫ t in (0 : ℝ)..(p : ℝ), Real.exp (-t ^ 2 / 2)) / ((sqrtTwoPiHi : ℚ) : ℝ) :=
            div_le_div_of_nonneg_right (max_le hlo hI) (hs0.le.trans hsh)
        _ ≤ _ := div_le_div_of_nonneg_left hI hs0 hsh
    · calc (∫ t in (0 : ℝ)..(p : ℝ), Real.exp (-t ^ 2 / 2)) / Real.sqrt (2 * Real.pi)
          ≤ (∫ t in (0 : ℝ)..(p : ℝ), Real.exp (-t ^ 2 / 2)) / ((sqrtTwoPiLo : ℚ) : ℝ) :=
            div_le_div_of_nonneg_left hI hsl0 hsl
        _ ≤ _ := div_le_div_of_nonneg_right hhi hsl0.le
  unfold cdfLower cdfUpper
  split_ifs with hq
  · obtain ⟨k1, k2⟩ := key q hq
    rw [normCdf_eq_series]
    push_cast [cdfSeries_cast]
    constructor <;> linarith
  · have hq' : 0 ≤ -q := by linarith [not_le.mp hq]
    obtain ⟨k1, k2⟩ := key (-q) hq'
    have hneg : normCdf (q : ℝ) = 1 - normCdf ((-q : ℚ) : ℝ) := by
      push_cast; rw [normCdf_neg]; ring
    rw [hneg, normCdf_eq_series]
    push_cast [cdfSeries_cast] at k1 k2 ⊢
    constructor <;> linarith

/-- **Soundness of the Φ brackets**: if `cdfOk m a b lo hi` then lo ≤ Φ(v) ≤ hi for every real v ∈ [a, b]. -/
theorem cdfOk_sound (m : ℕ) (a b lo hi : ℚ) (h : cdfOk m a b lo hi = true) (v : ℝ) (ha : (a : ℝ) ≤ v)
    (hb : v ≤ (b : ℝ)) : (lo : ℝ) ≤ cdf (gaussianReal 0 1) v ∧ cdf (gaussianReal 0 1) v ≤ (hi : ℝ) := by
  simp only [cdfOk, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨-, hlo⟩, hhi⟩ := h
  have hlo' : (lo : ℝ) ≤ ((cdfLower m a : ℚ) : ℝ) := by exact_mod_cast hlo
  have hhi' : ((cdfUpper m b : ℚ) : ℝ) ≤ (hi : ℝ) := by exact_mod_cast hhi
  have hma := strictMono_normCdf.monotone ha
  have hmb := strictMono_normCdf.monotone hb
  change (lo : ℝ) ≤ normCdf v ∧ normCdf v ≤ (hi : ℝ)
  exact ⟨hlo'.trans ((cdf_between m a).1.trans hma), hmb.trans ((cdf_between m b).2.trans hhi')⟩

end TensorEngine.ActLower
