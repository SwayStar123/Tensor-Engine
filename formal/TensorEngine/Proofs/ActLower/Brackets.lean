/- Soundness of the rational bracket checks (`Proofs/ActLower/Check.lean`): the real value of each Gaussian activation
   moment (`Moment.eval`, the integral against Mathlib's `gaussianReal`, of the executed activation or backward map)
   lies in every enclosure `bracketOk` accepts. This is the enclosure lemma a coefficient-checker atom of these kinds
   needs (`Coefficients.atomOk` / `atomOk_sound`, Proofs/Coefficients/{Check,Atoms}.lean). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.ActLower.Gaussian
import TensorEngine.Proofs.ActLower.Check
import TensorEngine.Proofs.Gelu.Gaussian

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ActLower

open Ops

/-- The real value of a moment at variance v (v < 0 is read as 0, `Real.toNNReal`): E φ(z)² or E φ'(z)², z ~ N(0, v),
    φ the executed activation, φ' its executed backward map at dy = 1. -/
noncomputable def Moment.eval : Moment → ℝ → ℝ
  | .tanhSq, v => ∫ z, (tanhAct z) ^ 2 ∂(gaussianReal 0 v.toNNReal)
  | .siluSq, v => ∫ z, (silu z) ^ 2 ∂(gaussianReal 0 v.toNNReal)
  | .sigmoidSq, v => ∫ z, (sigmoid z) ^ 2 ∂(gaussianReal 0 v.toNNReal)
  | .reluD, v => ∫ z, (reluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal)
  | .tanhD, v => ∫ z, (tanhVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal)
  | .sigmoidD, v => ∫ z, (sigmoidVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal)
  | .siluD, v => ∫ z, (siluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal)
  | .geluSq, v => ∫ z, (gelu z) ^ 2 ∂(gaussianReal 0 v.toNNReal)
  | .geluD, v => ∫ z, (geluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal)

/-- d ≤ 1/√x from d² x ≤ 1 (d ≥ 0, x > 0). -/
lemma le_one_div_sqrt {d x : ℝ} (hd : 0 ≤ d) (hx : 0 < x) (h : d ^ 2 * x ≤ 1) : d ≤ 1 / Real.sqrt x := by
  have hs : 0 < Real.sqrt x := Real.sqrt_pos.mpr hx
  rw [le_div_iff₀ hs]
  have hsq : (d * Real.sqrt x) ^ 2 ≤ 1 := by
    rw [mul_pow, Real.sq_sqrt hx.le]; exact h
  have h0 : 0 ≤ d * Real.sqrt x := mul_nonneg hd hs.le
  nlinarith

/-- A lower bound x/(c + k x) (c > 0, k ≥ 0) increases in x ≥ 0: from lo (c + k a) ≤ a and a ≤ v, lo (c + k v) ≤ v. -/
lemma lower_mono {lo a v c k : ℝ} (ha : 0 ≤ a) (hav : a ≤ v) (hc : 0 < c) (hk : 0 ≤ k)
    (h : lo * (c + k * a) ≤ a) : lo * (c + k * v) ≤ v := by
  have hv : 0 ≤ v := ha.trans hav
  rcases le_or_gt lo 0 with hl | hl
  · have : lo * (c + k * v) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hl (by positivity)
    linarith
  · -- lo k ≤ 1 (else lo (c + k a) > a)
    have hlk : lo * k ≤ 1 := by
      by_contra hcon
      push Not at hcon
      nlinarith
    nlinarith

/-- An upper bound (p + q x)/(r + s x) with p s ≥ q r (r, s > 0) decreases in x ≥ 0: from p + q a ≤ hi (r + s a) and
    a ≤ v, p + q v ≤ hi (r + s v). -/
lemma upper_anti {hi a v p q r s : ℝ} (ha : 0 ≤ a) (hav : a ≤ v) (hr : 0 < r) (hs : 0 < s) (_hq : 0 ≤ q)
    (_hp : 0 ≤ p) (_hpq : q * r ≤ p * s) (h : p + q * a ≤ hi * (r + s * a)) : p + q * v ≤ hi * (r + s * v) := by
  -- hi s ≥ q
  have hhs : q ≤ hi * s := by
    by_contra hcon
    push Not at hcon
    have h1 : hi * (r + s * a) * s < q * (r + s * a) := by
      have : 0 < r + s * a := by positivity
      nlinarith
    nlinarith
  nlinarith

theorem bracketOk_sound (k : Moment) (a b lo hi : ℚ) (h : bracketOk k a b lo hi = true) (v : ℝ)
    (ha : (a : ℝ) ≤ v) (hb : v ≤ (b : ℝ)) : (lo : ℝ) ≤ k.eval v ∧ k.eval v ≤ (hi : ℝ) := by
  cases k <;> simp only [bracketOk, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at h
  · -- tanhSq
    obtain ⟨⟨⟨h0, -⟩, hl⟩, hh⟩ := h
    have h0' : (0 : ℝ) ≤ a := by exact_mod_cast h0
    have hv : 0 ≤ v := h0'.trans ha
    have hl' : (lo : ℝ) * (1 + 3 * a) ≤ a := by exact_mod_cast hl
    simp only [Moment.eval]
    have hlow := gauss_tanh_sq_lower v.toNNReal
    have hup := gauss_tanh_sq_upper v.toNNReal
    rw [Real.coe_toNNReal _ hv] at hlow hup
    constructor
    · have := lower_mono h0' ha one_pos (by norm_num : (0 : ℝ) ≤ 3) hl'
      have hden : 0 < 1 + 3 * v := by positivity
      exact le_trans (by rw [le_div_iff₀ hden]; exact this) hlow
    · refine hup.trans ?_
      have hsq : 0 ≤ 1 / Real.sqrt (1 + 2 * v) := by positivity
      rcases hh with hh | hh
      · have : (1 : ℝ) ≤ hi := by exact_mod_cast hh
        linarith
      · by_cases hhi : (1 : ℚ) ≤ hi
        · have : (1 : ℝ) ≤ hi := by exact_mod_cast hhi
          linarith
        · push Not at hhi
          have hhi' : (hi : ℝ) < 1 := by exact_mod_cast hhi
          have hd : (0 : ℝ) ≤ 1 - hi := by linarith
          have hh' : (1 - (hi : ℝ)) * (1 - hi) * (1 + 2 * b) ≤ 1 := by exact_mod_cast hh
          have hb' : (1 - (hi : ℝ)) ^ 2 * (1 + 2 * v) ≤ 1 := by nlinarith [sq_nonneg (1 - (hi : ℝ))]
          have := le_one_div_sqrt hd (by positivity) hb'
          linarith
  · -- siluSq
    obtain ⟨⟨⟨h0, -⟩, hl⟩, hh⟩ := h
    have h0' : (0 : ℝ) ≤ a := by exact_mod_cast h0
    have hv : 0 ≤ v := h0'.trans ha
    have hl' : 4 * (lo : ℝ) ≤ a := by exact_mod_cast hl
    have hh' : (b : ℝ) ≤ 2 * hi := by exact_mod_cast hh
    simp only [Moment.eval]
    obtain ⟨hlow, hup⟩ := gauss_silu_sq v.toNNReal
    rw [Real.coe_toNNReal _ hv] at hlow hup
    constructor <;> linarith
  · -- sigmoidSq
    obtain ⟨⟨⟨h0, -⟩, hl⟩, hh⟩ := h
    have h0' : (0 : ℝ) ≤ a := by exact_mod_cast h0
    have hv : 0 ≤ v := h0'.trans ha
    have hl' : ((lo : ℝ) - 1 / 4) * (16 + 12 * a) ≤ a := by
      have : (4 * (lo : ℝ) - 1) * (4 + 3 * a) ≤ a := by exact_mod_cast hl
      nlinarith
    simp only [Moment.eval]
    obtain ⟨hlow, hup⟩ := gauss_sigmoid_sq v.toNNReal
    rw [Real.coe_toNNReal _ hv] at hlow hup
    constructor
    · have := lower_mono h0' ha (by norm_num : (0 : ℝ) < 16) (by norm_num : (0 : ℝ) ≤ 12) hl'
      have hden : 0 < 4 * (4 + 3 * v) := by positivity
      have : (lo : ℝ) - 1 / 4 ≤ v / (4 * (4 + 3 * v)) := by
        rw [le_div_iff₀ hden]; nlinarith
      linarith
    · refine hup.trans ?_
      have hsq : 0 ≤ 1 / (4 * Real.sqrt (1 + v / 2)) := by positivity
      by_cases hhi : (1 : ℚ) ≤ 2 * hi
      · have : (1 : ℝ) ≤ 2 * hi := by exact_mod_cast hhi
        linarith
      · push Not at hhi
        rcases hh with hh | hh
        · exact absurd hh (not_le.mpr hhi)
        · have hd : (0 : ℝ) ≤ 4 * (1 / 2 - hi) := by
            have : 2 * (hi : ℝ) < 1 := by exact_mod_cast hhi
            linarith
          have hh' : 16 * ((1 / 2 - (hi : ℝ)) * (1 / 2 - hi)) * (1 + b / 2) ≤ 1 := by
            have : 2 * ((1 - 2 * (hi : ℝ)) * (1 - 2 * hi)) * (2 + b) ≤ 1 := by exact_mod_cast hh
            nlinarith
          have hb' : (4 * (1 / 2 - (hi : ℝ))) ^ 2 * (1 + v / 2) ≤ 1 := by
            nlinarith [sq_nonneg (1 / 2 - (hi : ℝ))]
          have := le_one_div_sqrt hd (by positivity) hb'
          have hs : 0 < Real.sqrt (1 + v / 2) := Real.sqrt_pos.mpr (by positivity)
          have e : 1 / (4 * Real.sqrt (1 + v / 2)) = (1 / Real.sqrt (1 + v / 2)) / 4 := by
            field_simp
          rw [e]
          linarith
  · -- reluD
    obtain ⟨⟨⟨h0, -⟩, hl⟩, hh⟩ := h
    have h0' : (0 : ℝ) < a := by exact_mod_cast h0
    have hv : 0 < v := h0'.trans_le ha
    have hl' : (lo : ℝ) ≤ 1 / 2 := by
      have : 2 * (lo : ℝ) ≤ 1 := by exact_mod_cast hl
      linarith
    have hh' : (1 / 2 : ℝ) ≤ hi := by
      have : (1 : ℝ) ≤ 2 * hi := by exact_mod_cast hh
      linarith
    simp only [Moment.eval]
    rw [gauss_reluVjp_sq v.toNNReal (by simpa using hv)]
    exact ⟨hl', hh'⟩
  · -- tanhD
    obtain ⟨⟨⟨h0, -⟩, hl⟩, hh⟩ := h
    have h0' : (0 : ℝ) ≤ a := by exact_mod_cast h0
    have hv : 0 ≤ v := h0'.trans ha
    have hh' : (1 : ℝ) + 2 * a ≤ hi * (1 + 3 * a) := by exact_mod_cast hh
    simp only [Moment.eval]
    obtain ⟨hlow, hup⟩ := gauss_tanhVjp_sq v.toNNReal
    rw [Real.coe_toNNReal _ hv] at hlow hup
    constructor
    · refine le_trans ?_ hlow
      rcases hl with hl | hl
      · have : (lo : ℝ) ≤ 0 := by exact_mod_cast hl
        exact this.trans (by positivity)
      · by_cases hlo : (lo : ℚ) ≤ 0
        · have : (lo : ℝ) ≤ 0 := by exact_mod_cast hlo
          exact this.trans (by positivity)
        · push Not at hlo
          have hd : (0 : ℝ) ≤ lo := by exact_mod_cast hlo.le
          have hl' : (lo : ℝ) * lo * (1 + 4 * b) ≤ 1 := by exact_mod_cast hl
          exact le_one_div_sqrt hd (by positivity) (by nlinarith)
    · refine hup.trans ?_
      have := upper_anti h0' ha one_pos (by norm_num : (0 : ℝ) < 3) (by norm_num : (0 : ℝ) ≤ 2)
        zero_le_one (by norm_num) hh'
      rw [div_le_iff₀ (by positivity)]
      exact this
  · -- sigmoidD
    obtain ⟨⟨⟨h0, -⟩, hl⟩, hh⟩ := h
    have h0' : (0 : ℝ) ≤ a := by exact_mod_cast h0
    have hv : 0 ≤ v := h0'.trans ha
    have hh' : (2 : ℝ) + 1 * a ≤ hi * (32 + 24 * a) := by
      have : (2 : ℝ) + a ≤ hi * (8 * (4 + 3 * a)) := by exact_mod_cast hh
      nlinarith
    simp only [Moment.eval]
    obtain ⟨hlow, hup⟩ := gauss_sigmoidVjp_sq v.toNNReal
    rw [Real.coe_toNNReal _ hv] at hlow hup
    constructor
    · refine le_trans ?_ hlow
      by_cases hlo : (lo : ℚ) ≤ 0
      · have : (lo : ℝ) ≤ 0 := by exact_mod_cast hlo
        exact this.trans (by positivity)
      · push Not at hlo
        rcases hl with hl | hl
        · exact absurd hl (not_le.mpr hlo)
        · have hlo' : (0 : ℝ) < lo := by exact_mod_cast hlo
          have hd : (0 : ℝ) ≤ 16 * lo := by linarith
          have hl' : 256 * ((lo : ℝ) * lo) * (1 + b) ≤ 1 := by exact_mod_cast hl
          have := le_one_div_sqrt hd (by positivity : (0 : ℝ) < 1 + v) (by nlinarith)
          have hs : 0 < Real.sqrt (1 + v) := Real.sqrt_pos.mpr (by positivity)
          have e : 1 / (16 * Real.sqrt (1 + v)) = (1 / Real.sqrt (1 + v)) / 16 := by field_simp
          rw [e]
          linarith
    · refine hup.trans ?_
      have := upper_anti h0' ha (by norm_num : (0 : ℝ) < 32) (by norm_num : (0 : ℝ) < 24)
        zero_le_one (by norm_num : (0 : ℝ) ≤ 2) (by norm_num) hh'
      rw [div_le_iff₀ (by positivity)]
      nlinarith
  · -- siluD
    obtain ⟨⟨⟨h0, -⟩, hl⟩, hh⟩ := h
    have h0' : (0 : ℝ) ≤ a := by exact_mod_cast h0
    have hv : 0 ≤ v := h0'.trans ha
    have hl' : 8 * (lo : ℝ) ≤ 1 := by exact_mod_cast hl
    have hh' : (9 : ℝ) ≤ 4 * hi := by exact_mod_cast hh
    simp only [Moment.eval]
    obtain ⟨hlow, hup⟩ := gauss_siluVjp_sq v.toNNReal
    constructor <;> linarith
  · -- geluSq
    obtain ⟨⟨⟨h0, -⟩, hl⟩, hh⟩ := h
    have h0' : (0 : ℝ) ≤ a := by exact_mod_cast h0
    have hv : 0 ≤ v := h0'.trans ha
    have hl' : 4 * (lo : ℝ) ≤ a := by exact_mod_cast hl
    have hh' : (b : ℝ) ≤ 2 * hi := by exact_mod_cast hh
    simp only [Moment.eval]
    obtain ⟨hlow, hup⟩ := Gelu.gauss_gelu_sq v.toNNReal
    rw [Real.coe_toNNReal _ hv] at hlow hup
    constructor <;> linarith
  · -- geluD
    obtain ⟨⟨⟨h0, -⟩, hl⟩, hh⟩ := h
    have hl' : 4 * (lo : ℝ) ≤ 1 := by exact_mod_cast hl
    have hh' : (13 : ℝ) ≤ 16 * hi := by exact_mod_cast hh
    simp only [Moment.eval]
    obtain ⟨hlow, hup⟩ := Gelu.gauss_geluVjp_sq v.toNNReal
    constructor <;> linarith

end TensorEngine.ActLower
