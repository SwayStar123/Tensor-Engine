/- Branch 1 of the algorithm (|t| < 1): the Maclaurin loop over ℝ is the partial sum
   T_n(t) = Σ_{k<n} (−1)^k t^(2k+1) / (k! (2k+1)) (`taylorSt_real`), and (2/√π) T_n alternates around the true
   erf t (`erf_taylor_bounds`, from the Φ series brackets `ActLower.integral_bounds`: erf t = 2Φ(√2 t) − 1 =
   (2/√π) ∫_0^t e^{−s²} ds), so the loop's error is at most the next term: |erfPos t − erf t| ≤ 1e-40 for 0 ≤ t < 1. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.ErfBridge.Loops
import TensorEngine.Proofs.Gelu.CdfSeries

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ErfBridge

open TensorEngine.Ops Gelu ActLower

/-- T_n(t) = Σ_{k<n} (−1)^k t^(2k+1) / (k! (2k+1)). -/
noncomputable def taylorPoly (t : ℝ) (n : ℕ) : ℝ :=
  ∑ k ∈ Finset.range n, (-1) ^ k * t ^ (2 * k + 1) / ((k.factorial : ℝ) * (2 * k + 1))

lemma taylorPoly_succ (t : ℝ) (n : ℕ) :
    taylorPoly t (n + 1) = taylorPoly t n + (-1) ^ n * t ^ (2 * n + 1) / ((n.factorial : ℝ) * (2 * n + 1)) := by
  simp only [taylorPoly, Finset.sum_range_succ]

/-- The loop state (a_n, s_n) = ((−1)^n t^(2n+1)/n!, T_{n+1}(t)). -/
theorem taylorSt_real (t : ℝ) (n : ℕ) :
    taylorSt t n = ((-1) ^ n * t ^ (2 * n + 1) / (n.factorial : ℝ), taylorPoly t (n + 1)) := by
  induction n with
  | zero => simp [taylorSt_zero, taylorPoly]
  | succ n ih =>
    rw [taylorSt_succ, ih]
    have hf : (n.factorial : ℝ) ≠ 0 := by positivity
    have hn : ((n : ℝ) + 1) ≠ 0 := by positivity
    simp only [taylorStep, ofNat_real, Nat.cast_ofNat, Nat.cast_succ, Prod.mk.injEq]
    constructor
    · rw [Nat.factorial_succ]
      push_cast
      field_simp
      try ring
    · rw [taylorPoly_succ t (n + 1)]
      congr 1
      rw [Nat.factorial_succ]
      push_cast
      field_simp
      try ring

theorem cdfCoef_eq (k : ℕ) : (cdfCoef k : ℝ) = (-1) ^ k / (2 ^ k * k.factorial) := by
  induction k with
  | zero => simp [cdfCoef]
  | succ k ih =>
    simp only [cdfCoef, ih, Nat.factorial_succ]
    push_cast
    have : (k.factorial : ℝ) ≠ 0 := by positivity
    field_simp
    try ring

/-- cdfSeries (√2 t) n = √2 T_n(t). -/
theorem cdfSeries_sqrt_two (t : ℝ) (n : ℕ) : cdfSeries (Real.sqrt 2 * t) n = Real.sqrt 2 * taylorPoly t n := by
  induction n with
  | zero => simp [cdfSeries, taylorPoly]
  | succ n ih =>
    rw [cdfSeries, ih, taylorPoly_succ, cdfCoef_eq]
    have h2 : Real.sqrt 2 ^ (2 * n + 1) = 2 ^ n * Real.sqrt 2 := by
      rw [pow_succ, pow_mul, Real.sq_sqrt (by norm_num)]
    have hf : (n.factorial : ℝ) ≠ 0 := by positivity
    rw [mul_pow, h2]
    field_simp
    try ring

/-- erf t = 2 Φ(√2 t) − 1 (the real instance of `ScalarErf`). -/
theorem erf_eq (t : ℝ) : (ScalarErf.erf t : ℝ) = 2 * normCdf (Real.sqrt 2 * t) - 1 := rfl

/-- (2/√π) T_{2m}(t) ≤ erf t ≤ (2/√π) T_{2m+1}(t) for t ≥ 0. -/
theorem erf_taylor_bounds (t : ℝ) (ht : 0 ≤ t) (m : ℕ) :
    2 / Real.sqrt Real.pi * taylorPoly t (2 * m) ≤ (ScalarErf.erf t : ℝ) ∧
      (ScalarErf.erf t : ℝ) ≤ 2 / Real.sqrt Real.pi * taylorPoly t (2 * m + 1) := by
  have hq : 0 ≤ Real.sqrt 2 * t := by positivity
  obtain ⟨h1, h2⟩ := integral_bounds (Real.sqrt 2 * t) hq m
  rw [cdfSeries_sqrt_two] at h1 h2
  have hs : Real.sqrt (2 * Real.pi) = Real.sqrt 2 * Real.sqrt Real.pi := Real.sqrt_mul (by norm_num) _
  have hp : 0 < Real.sqrt Real.pi := Real.sqrt_pos.mpr Real.pi_pos
  have h2' : 0 < Real.sqrt 2 := by positivity
  have h2n := h2'.ne'
  have hpn := hp.ne'
  rw [erf_eq, normCdf_eq_series, hs]
  have key : 2 * (1 / 2 + (∫ s in (0 : ℝ)..Real.sqrt 2 * t, Real.exp (-s ^ 2 / 2)) / (Real.sqrt 2 * Real.sqrt Real.pi)) - 1
      = 2 / Real.sqrt Real.pi * ((∫ s in (0 : ℝ)..Real.sqrt 2 * t, Real.exp (-s ^ 2 / 2)) / Real.sqrt 2) := by
    field_simp
    try ring
  rw [key]
  have c : 0 < 2 / Real.sqrt Real.pi := by positivity
  constructor
  · apply mul_le_mul_of_nonneg_left _ c.le
    rw [le_div_iff₀ h2']
    linarith
  · apply mul_le_mul_of_nonneg_left _ c.le
    rw [div_le_iff₀ h2']
    linarith

/-- The gap between consecutive partial sums is the next term. -/
theorem taylorPoly_gap (t : ℝ) (m : ℕ) :
    taylorPoly t (2 * m + 1) - taylorPoly t (2 * m) = t ^ (4 * m + 1) / (((2 * m).factorial : ℝ) * (4 * m + 1)) := by
  rw [taylorPoly_succ, add_sub_cancel_left]
  have h1 : (-1 : ℝ) ^ (2 * m) = 1 := by rw [pow_mul]; simp
  rw [h1, one_mul]
  have e : 2 * (2 * m) + 1 = 4 * m + 1 := by ring
  rw [e]
  push_cast
  try ring

/-- The loop value over ℝ is the partial sum T_40. -/
theorem taylorLoop_real (t : ℝ) : taylorLoop t = taylorPoly t 40 := by
  rw [taylorLoop_eq, taylorSt_real]

/-- Branch 1: for 0 ≤ t < 1 the loop value differs from erf t by at most 1e-40. -/
theorem erfPos_small (t : ℝ) (h0 : 0 ≤ t) (h1 : t < 1) :
    |(erfPos t : ℝ) - ScalarErf.erf t| ≤ 1 / 10 ^ 40 := by
  have hdef : (erfPos t : ℝ) = 2 / Real.sqrt Real.pi * taylorPoly t 40 := by
    rw [erfPos]
    simp only [h1, ↓reduceIte]
    rw [taylorLoop_eq, taylorSt_real]
    simp
  obtain ⟨hl, hu⟩ := erf_taylor_bounds t h0 20
  have hl' : 2 / Real.sqrt Real.pi * taylorPoly t 40 ≤ (ScalarErf.erf t : ℝ) := hl
  have hu' : (ScalarErf.erf t : ℝ) ≤ 2 / Real.sqrt Real.pi * taylorPoly t 41 := hu
  have hgap := taylorPoly_gap t 20
  have hF : (((2 * 20).factorial : ℕ) : ℝ) = 815915283247897734345611269596115894272000000000 := by
    have h : (2 * 20).factorial = 815915283247897734345611269596115894272000000000 := by decide +kernel
    rw [h]; norm_num
  have e1 : taylorPoly t (2 * 20 + 1) = taylorPoly t 41 := rfl
  have e2 : taylorPoly t (2 * 20) = taylorPoly t 40 := rfl
  rw [e1, e2, hF] at hgap
  norm_num at hgap
  have hsp : 1 ≤ Real.sqrt Real.pi := by
    rw [Real.one_le_sqrt]; linarith [Real.pi_gt_three]
  have hpow : t ^ 81 ≤ 1 := pow_le_one₀ h0 h1.le
  have hg1 : taylorPoly t 41 - taylorPoly t 40 ≤ 1 / 10 ^ 41 := by
    rw [hgap, div_le_div_iff₀ (by norm_num) (by norm_num)]
    nlinarith [hpow]
  have hg0 : 0 ≤ taylorPoly t 41 - taylorPoly t 40 := by
    rw [hgap]; exact div_nonneg (pow_nonneg h0 81) (by norm_num)
  have hc : 2 / Real.sqrt Real.pi ≤ 2 := by
    rw [div_le_iff₀ (by positivity)]; nlinarith
  have hc0 : 0 ≤ 2 / Real.sqrt Real.pi := by positivity
  have hprod : 2 / Real.sqrt Real.pi * (taylorPoly t 41 - taylorPoly t 40) ≤ 2 * (1 / 10 ^ 41) :=
    mul_le_mul hc hg1 hg0 (by norm_num)
  rw [hdef, abs_le]
  constructor
  · nlinarith
  · nlinarith [mul_nonneg hc0 hg0]

end TensorEngine.ErfBridge
