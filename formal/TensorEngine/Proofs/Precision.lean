/- Proofs of the Precision claims (`tensor_engine/claims/precision.py`): the grid facts of `Precision.ulp` (a power of
   two, monotone in |x|, in (u|x|, 2u|x|] on normal x), separation of a normal grid point from the others by u|w|, its
   two neighbours w ± ulp w, and the stochastic-rounding law of `rounding.stochastic_round`. -/
import TensorEngine.Generated.Precision
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Constructions.UnitInterval

open MeasureTheory

namespace TensorEngine.Precision

variable {t : ℕ} {emin : ℤ}

lemma two_zpow_pos (n : ℤ) : (0 : ℝ) < 2 ^ n := zpow_pos (by norm_num) n

lemma two_zpow_le {m n : ℤ} (h : m ≤ n) : (2 : ℝ) ^ m ≤ 2 ^ n := zpow_le_zpow_right₀ (by norm_num) h

lemma two_zpow_le_iff {m n : ℤ} : (2 : ℝ) ^ m ≤ 2 ^ n ↔ m ≤ n := zpow_le_zpow_iff_right₀ (by norm_num)

lemma two_zpow_lt_iff {m n : ℤ} : (2 : ℝ) ^ m < 2 ^ n ↔ m < n := zpow_lt_zpow_iff_right₀ (by norm_num)

lemma zpow_log_le {x : ℝ} (hx : 0 < x) : (2 : ℝ) ^ Int.log 2 x ≤ x := by
  have := Int.zpow_log_le_self (b := 2) (by norm_num) hx
  simpa using this

lemma lt_zpow_log {x : ℝ} : x < (2 : ℝ) ^ (Int.log 2 x + 1) := by
  have := Int.lt_zpow_succ_log_self (b := 2) (by norm_num) x
  simpa using this

lemma le_log {x : ℝ} {m : ℤ} (hx : 0 < x) (h : (2 : ℝ) ^ m ≤ x) : m ≤ Int.log 2 x := by
  exact (Int.zpow_le_iff_le_log (b := 2) (x := m) (r := x) (by norm_num) hx).1 (by simpa using h)

/-- u = 2^-t as the zpow the spacing is written in. -/
lemma u_eq : ((2 : ℝ) ^ t)⁻¹ = 2 ^ (-(t : ℤ)) := by
  rw [zpow_neg, zpow_natCast]

lemma spacing_eq (e : ℤ) : (2 : ℝ) ^ (e - t + 1) = 2 * 2 ^ e * ((2 : ℝ) ^ t)⁻¹ := by
  rw [u_eq, show e - t + 1 = 1 + e + (-(t : ℤ)) by ring, zpow_add₀ two_ne_zero, zpow_add₀ two_ne_zero, zpow_one]

lemma ulp_pos (x : ℝ) : 0 < ulp t emin x := by
  unfold ulp; split_ifs <;> exact two_zpow_pos _

lemma ulp_zpow (x : ℝ) : ∃ p : ℤ, ulp t emin x = 2 ^ p := by
  unfold ulp; split_ifs
  exacts [⟨_, rfl⟩, ⟨_, rfl⟩]

lemma ulp_neg (x : ℝ) : ulp t emin (-x) = ulp t emin x := by simp [ulp]

lemma ulp_abs (x : ℝ) : ulp t emin |x| = ulp t emin x := by simp [ulp]

lemma ulp_normal {x : ℝ} (hx : (2 : ℝ) ^ emin ≤ |x|) : ulp t emin x = 2 ^ (Int.log 2 |x| - t + 1) := by
  simp [ulp, not_lt.2 hx]

/-- Every spacing is at least the subnormal one. -/
lemma tiny_le_ulp (x : ℝ) : (2 : ℝ) ^ (emin - t + 1) ≤ ulp t emin x := by
  unfold ulp; split_ifs with h
  · exact le_rfl
  · exact two_zpow_le (by linarith [le_log (lt_of_lt_of_le (two_zpow_pos emin) (not_lt.1 h)) (not_lt.1 h)])

/-- From 2^m up the spacing is at least 2^(m - t + 1). -/
lemma ulp_ge {x : ℝ} {m : ℤ} (h : (2 : ℝ) ^ m ≤ |x|) : (2 : ℝ) ^ (m - t + 1) ≤ ulp t emin x := by
  unfold ulp; split_ifs with hs
  · exact two_zpow_le (by linarith [two_zpow_lt_iff.1 (lt_of_le_of_lt h hs)])
  · exact two_zpow_le (by linarith [le_log (lt_of_lt_of_le (two_zpow_pos m) h) h])

lemma ulp_mono {x y : ℝ} (h : |x| ≤ |y|) : ulp t emin x ≤ ulp t emin y := by
  by_cases hx : |x| < (2 : ℝ) ^ emin
  · rw [show ulp t emin x = 2 ^ (emin - t + 1) by simp [ulp, hx]]
    exact tiny_le_ulp y
  · have hx' := not_lt.1 hx
    have hpos : 0 < |x| := lt_of_lt_of_le (two_zpow_pos emin) hx'
    rw [ulp_normal hx']
    exact ulp_ge ((zpow_log_le hpos).trans h)

/-- The normal-range spacing: u|x| < ulp x ≤ 2u|x|. -/
lemma ulp_bounds {x : ℝ} (hx : (2 : ℝ) ^ emin ≤ |x|) :
    ((2 : ℝ) ^ t)⁻¹ * |x| < ulp t emin x ∧ ulp t emin x ≤ 2 * ((2 : ℝ) ^ t)⁻¹ * |x| := by
  have hpos : 0 < |x| := lt_of_lt_of_le (two_zpow_pos emin) hx
  have hu : 0 < ((2 : ℝ) ^ t)⁻¹ := by positivity
  have hlo := zpow_log_le hpos
  have hhi := lt_zpow_log (x := |x|)
  rw [ulp_normal hx, spacing_eq]
  rw [zpow_add₀ two_ne_zero, zpow_one] at hhi
  constructor
  · nlinarith
  · nlinarith

/-- An integer multiple of 2^q is an integer multiple of 2^p for p ≤ q. -/
lemma int_mul_of_le (k : ℤ) {p q : ℤ} (h : p ≤ q) : ∃ n : ℤ, (k : ℝ) * 2 ^ q = n * 2 ^ p := by
  refine ⟨k * (2 : ℤ) ^ ((q - p).toNat : ℕ), ?_⟩
  push_cast
  rw [← zpow_natCast, Int.toNat_of_nonneg (by omega), mul_assoc, ← zpow_add₀ two_ne_zero, sub_add_cancel]

/-- Distinct integer multiples of 2^r are at least 2^r apart. -/
lemma le_abs_sub {m n r : ℤ} (h : (m : ℝ) * 2 ^ r ≠ n * 2 ^ r) : (2 : ℝ) ^ r ≤ |(m : ℝ) * 2 ^ r - n * 2 ^ r| := by
  have hmn : m - n ≠ 0 := by
    intro e
    apply h
    rw [show m = n by omega]
  have h1 : (1 : ℝ) ≤ |((m - n : ℤ) : ℝ)| := by exact_mod_cast Int.one_le_abs hmn
  rw [← sub_mul, abs_mul, abs_of_pos (two_zpow_pos r)]
  push_cast at h1
  nlinarith [two_zpow_pos r]

/-- A multiple of 2^q whose own spacing is at most 2^q is a grid point. -/
lemma onGrid_of_mul {y : ℝ} {k q : ℤ} (hy : y = k * 2 ^ q) (h : ulp t emin y ≤ 2 ^ q) : OnGrid t emin y := by
  obtain ⟨p, hp⟩ := ulp_zpow (t := t) (emin := emin) y
  rw [hp] at h
  obtain ⟨n, hn⟩ := int_mul_of_le k (two_zpow_le_iff.1 h)
  exact ⟨n, by rw [hp, hy, hn]⟩

lemma onGrid_neg {x : ℝ} (h : OnGrid t emin x) : OnGrid t emin (-x) := by
  obtain ⟨k, hk⟩ := h
  refine ⟨-k, ?_⟩
  rw [ulp_neg]
  conv_lhs => rw [hk]
  push_cast
  ring

/-- The upward neighbour of a nonnegative grid point is a grid point (at a binade's top it is the next power of two). -/
lemma onGrid_add_ulp (ht : 1 ≤ t) {w : ℝ} (hw : OnGrid t emin w) (h0 : 0 ≤ w) : OnGrid t emin (w + ulp t emin w) := by
  obtain ⟨k, hk⟩ := hw
  obtain ⟨p, hp⟩ := ulp_zpow (t := t) (emin := emin) w
  set y := w + ulp t emin w with hy
  have hypos : 0 < y := by linarith [ulp_pos (t := t) (emin := emin) w]
  have hyk : y = ((k + 1 : ℤ) : ℝ) * 2 ^ p := by
    rw [hp] at hk
    rw [hy, hp, hk]
    push_cast
    ring
  by_cases hle : ulp t emin y ≤ 2 ^ p
  · exact onGrid_of_mul hyk hle
  · -- the spacing grew: y is normal, w lies below 2^(log y), and y = 2^(log y)
    have hlt := lt_of_not_ge hle
    have hyn : (2 : ℝ) ^ emin ≤ |y| := by
      by_contra hs
      have : ulp t emin y = 2 ^ (emin - t + 1) := by simp [ulp, lt_of_not_ge hs]
      have := tiny_le_ulp (t := t) (emin := emin) w
      rw [hp] at this
      linarith
    set L := Int.log 2 |y|
    have huy : ulp t emin y = 2 ^ (L - t + 1) := ulp_normal hyn
    have hpL : p < L - t + 1 := two_zpow_lt_iff.1 (by rw [← huy]; exact hlt)
    have hwL : w < 2 ^ L := by
      by_contra hc
      have := ulp_ge (t := t) (emin := emin) (x := w) (m := L) (by rw [abs_of_nonneg h0]; exact not_lt.1 hc)
      rw [hp] at this
      linarith [two_zpow_lt_iff.2 hpL]
    have hLy : (2 : ℝ) ^ L ≤ y :=
      (zpow_log_le (x := |y|) (abs_pos.2 hypos.ne')).trans (abs_of_pos hypos).le
    obtain ⟨M, hM⟩ := int_mul_of_le 1 (show p ≤ L by omega)
    simp only [Int.cast_one, one_mul] at hM
    have hp0 : (0 : ℝ) < 2 ^ p := two_zpow_pos p
    have hkM : (k : ℝ) < M := by
      rw [hp] at hk
      nlinarith
    have hMk : (M : ℝ) ≤ k + 1 := by
      have : (M : ℝ) * 2 ^ p ≤ ((k + 1 : ℤ) : ℝ) * 2 ^ p := by rw [← hM, ← hyk]; exact hLy
      push_cast at this
      nlinarith
    have hMeq : M = k + 1 := by
      have h1 : k < M := by exact_mod_cast hkM
      have h2 : M ≤ k + 1 := by exact_mod_cast hMk
      omega
    have hyL : y = 2 ^ L := by rw [hyk, hM, hMeq]
    refine ⟨2 ^ (t - 1), ?_⟩
    rw [huy, hyL]
    push_cast
    rw [← zpow_natCast, ← zpow_add₀ two_ne_zero]
    congr 1
    push_cast [Nat.cast_sub ht]
    ring

/-- The downward step by the own spacing stays on the grid when it does not grow the magnitude. -/
lemma onGrid_sub_ulp {w : ℝ} (hw : OnGrid t emin w) (h : |w - ulp t emin w| ≤ |w|) :
    OnGrid t emin (w - ulp t emin w) := by
  obtain ⟨k, hk⟩ := hw
  obtain ⟨p, hp⟩ := ulp_zpow (t := t) (emin := emin) w
  refine onGrid_of_mul (k := k - 1) (q := p) ?_ ?_
  · rw [hp] at hk
    rw [hp, hk]
    push_cast
    ring
  · rw [← hp]; exact ulp_mono h

/-- A normal grid point is at least u|w| from every other grid point (exactly u|w| below a power of two). -/
lemma separation_normal (ht : 1 ≤ t) {w g : ℝ} (hw : OnGrid t emin w) (hn : (2 : ℝ) ^ emin ≤ |w|)
    (hg : OnGrid t emin g) (hne : g ≠ w) : ((2 : ℝ) ^ t)⁻¹ * |w| ≤ |g - w| := by
  obtain ⟨kw, hkw⟩ := hw
  obtain ⟨kg, hkg⟩ := hg
  obtain ⟨pg, hpg⟩ := ulp_zpow (t := t) (emin := emin) g
  set e := Int.log 2 |w|
  have hwpos : 0 < |w| := lt_of_lt_of_le (two_zpow_pos emin) hn
  have huw : ulp t emin w = 2 ^ (e - t + 1) := ulp_normal hn
  have hb := ulp_bounds (t := t) hn
  have hu : 0 < ((2 : ℝ) ^ t)⁻¹ := by positivity
  have hu2 : ((2 : ℝ) ^ t)⁻¹ ≤ 1 / 2 := by
    rw [one_div]
    exact inv_anti₀ (by norm_num) (le_self_pow₀ (by norm_num) (by omega))
  have he : (2 : ℝ) ^ e ≤ |w| := zpow_log_le hwpos
  have hgw : |w| - |g| ≤ |g - w| := by
    have := abs_sub_abs_le_abs_sub w g
    rw [abs_sub_comm] at this
    linarith
  by_contra hlt
  push Not at hlt
  by_cases hpe : e - t + 1 ≤ pg
  · -- both are multiples of the spacing at w, which exceeds u|w|
    obtain ⟨n, hn'⟩ := int_mul_of_le kg hpe
    rw [hpg, hn'] at hkg
    rw [huw] at hkw hb
    have := le_abs_sub (m := n) (n := kw) (r := e - t + 1) (by rw [← hkg, ← hkw]; exact hne)
    rw [← hkg, ← hkw] at this
    linarith [hb.1]
  · -- g lies in the binade below 2^e, whose spacing 2^(e - t) keeps it at most 2^e - u 2^e
    push Not at hpe
    have hg_big : (2 : ℝ) ^ (e - 1) ≤ |g| := by
      rw [zpow_sub₀ two_ne_zero, zpow_one]
      nlinarith
    have hlow := ulp_ge (t := t) (emin := emin) hg_big
    rw [hpg] at hlow
    have hpg_eq : pg = e - t := by
      have := two_zpow_le_iff.1 hlow
      omega
    have hg_lt : |g| < 2 ^ e := by
      by_contra hc
      push Not at hc
      have := ulp_ge (t := t) (emin := emin) hc
      rw [hpg, hpg_eq] at this
      have := two_zpow_le_iff.1 this
      omega
    rw [hpg, hpg_eq] at hkg
    have hp0 : (0 : ℝ) < 2 ^ (e - t) := two_zpow_pos _
    have hge : (2 : ℝ) ^ e = (2 : ℝ) ^ t * 2 ^ (e - t) := by
      rw [← zpow_natCast, ← zpow_add₀ two_ne_zero]
      ring_nf
    have habs : |g| = ((|kg| : ℤ) : ℝ) * 2 ^ (e - t) := by
      rw [hkg, abs_mul, abs_of_pos hp0, Int.cast_abs]
    have hk : |kg| < 2 ^ t := by
      have h1 : ((|kg| : ℤ) : ℝ) * 2 ^ (e - t) < (2 : ℝ) ^ t * 2 ^ (e - t) := by
        rw [← habs, ← hge]
        exact hg_lt
      have h2 := lt_of_mul_lt_mul_right h1 hp0.le
      exact_mod_cast h2
    have hk1 : ((|kg| : ℤ) : ℝ) + 1 ≤ (2 : ℝ) ^ t := by
      have : |kg| + 1 ≤ 2 ^ t := hk
      exact_mod_cast this
    have hgle : |g| + 2 ^ (e - t) ≤ 2 ^ e := by
      rw [habs, hge]
      nlinarith
    have hut : ((2 : ℝ) ^ t)⁻¹ * 2 ^ e = 2 ^ (e - t) := by
      rw [u_eq, ← zpow_add₀ two_ne_zero]
      ring_nf
    nlinarith [mul_nonneg (show (0 : ℝ) ≤ 1 - ((2 : ℝ) ^ t)⁻¹ by linarith) (show (0 : ℝ) ≤ |w| - 2 ^ e by linarith)]

/-- Every grid point is at least u|w| from every other one (a subnormal w: the subnormal spacing exceeds 2u|w|). -/
lemma separation (ht : 1 ≤ t) {w g : ℝ} (hw : OnGrid t emin w) (hg : OnGrid t emin g) (hne : g ≠ w) :
    ((2 : ℝ) ^ t)⁻¹ * |w| ≤ |g - w| := by
  by_cases hn : (2 : ℝ) ^ emin ≤ |w|
  · exact separation_normal ht hw hn hg hne
  · push Not at hn
    obtain ⟨kw, hkw⟩ := hw
    obtain ⟨kg, hkg⟩ := hg
    obtain ⟨pg, hpg⟩ := ulp_zpow (t := t) (emin := emin) g
    have huw : ulp t emin w = 2 ^ (emin - t + 1) := by simp [ulp, hn]
    have htiny := tiny_le_ulp (t := t) (emin := emin) g
    rw [hpg] at htiny
    obtain ⟨n, hn'⟩ := int_mul_of_le kg (two_zpow_le_iff.1 htiny)
    rw [hpg, hn'] at hkg
    rw [huw] at hkw
    have hsep := le_abs_sub (m := n) (n := kw) (r := emin - t + 1) (by rw [← hkg, ← hkw]; exact hne)
    rw [← hkg, ← hkw] at hsep
    have hu : (0 : ℝ) < ((2 : ℝ) ^ t)⁻¹ := by positivity
    have hsmall : ((2 : ℝ) ^ t)⁻¹ * |w| ≤ 2 ^ (emin - t + 1) := by
      rw [spacing_eq]
      nlinarith [abs_nonneg w, two_zpow_pos emin]
    linarith

/-- Both neighbours w ± ulp w of a normal grid point are grid points. -/
lemma onGrid_neighbours (ht : 1 ≤ t) {w : ℝ} (hw : OnGrid t emin w) (hn : (2 : ℝ) ^ emin ≤ |w|) :
    OnGrid t emin (w + ulp t emin w) ∧ OnGrid t emin (w - ulp t emin w) := by
  have hb := ulp_bounds (t := t) hn
  have hu2 : ((2 : ℝ) ^ t)⁻¹ ≤ 1 / 2 := by
    rw [one_div]
    exact inv_anti₀ (by norm_num) (le_self_pow₀ (by norm_num) (by omega))
  have hpos := ulp_pos (t := t) (emin := emin) w
  have hsmall : ulp t emin w ≤ |w| := by nlinarith [abs_nonneg w]
  rcases le_or_gt 0 w with h0 | h0
  · rw [abs_of_nonneg h0] at hsmall
    refine ⟨onGrid_add_ulp ht hw h0, onGrid_sub_ulp hw ?_⟩
    rw [abs_of_nonneg h0, abs_of_nonneg (by linarith)]
    linarith
  · rw [abs_of_neg h0] at hsmall
    have hw' := onGrid_neg hw
    constructor
    · have := onGrid_neg (onGrid_sub_ulp hw' (by
        rw [ulp_neg, abs_of_pos (by linarith : (0 : ℝ) < -w), abs_of_nonneg (by linarith)]
        linarith))
      rw [ulp_neg] at this
      convert this using 1
      ring
    · have := onGrid_neg (onGrid_add_ulp ht hw' (by linarith))
      rw [ulp_neg] at this
      convert this using 1
      ring

/-- The move threshold u|w| is tight: at a normal power of two w = 2^e the spacing is 2u|w| (the one below is half), so
    every 0 < d < u|w| leaves w the strictly nearest grid point to w + d. -/
lemma stall_below_unit_at_power (ht : 1 ≤ t) {e : ℤ} (he : emin ≤ e) :
    ulp t emin ((2 : ℝ) ^ e) = 2 * ((2 : ℝ) ^ t)⁻¹ * 2 ^ e ∧
      ∀ d : ℝ, 0 < d → d < ((2 : ℝ) ^ t)⁻¹ * 2 ^ e →
        ∀ g, OnGrid t emin g → g ≠ 2 ^ e → |((2 : ℝ) ^ e + d) - 2 ^ e| < |((2 : ℝ) ^ e + d) - g| := by
  have hp : (0 : ℝ) < 2 ^ e := two_zpow_pos e
  have habs : |(2 : ℝ) ^ e| = 2 ^ e := abs_of_pos hp
  have hlog : Int.log 2 ((2 : ℝ) ^ e) = e := by
    simpa using Int.log_zpow (R := ℝ) (b := 2) (by norm_num) e
  have hsp : (2 : ℝ) ^ (e - t + 1) = 2 * ((2 : ℝ) ^ t)⁻¹ * 2 ^ e := by rw [spacing_eq]; ring
  refine ⟨by rw [ulp_normal (by rw [habs]; exact two_zpow_le he), habs, hlog, hsp], fun d hd0 hd g hg hne => ?_⟩
  rw [show (2 : ℝ) ^ e + d - 2 ^ e = d by ring, abs_of_pos hd0]
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · exact lt_of_lt_of_le (by linarith) (le_abs_self _)
  · -- g above 2^e is a multiple of the spacing 2^(e - t + 1) at 2^e, so at least that far above it
    obtain ⟨kg, hkg⟩ := hg
    obtain ⟨pg, hpg⟩ := ulp_zpow (t := t) (emin := emin) g
    have hge := ulp_ge (t := t) (emin := emin) (x := g) (m := e) (by rw [abs_of_pos (hp.trans hgt)]; exact hgt.le)
    rw [hpg] at hge hkg
    obtain ⟨n, hn⟩ := int_mul_of_le kg (two_zpow_le_iff.1 hge)
    have hw : (2 : ℝ) ^ e = ((2 ^ (t - 1) : ℤ) : ℝ) * 2 ^ (e - t + 1) := by
      push_cast
      rw [← zpow_natCast, ← zpow_add₀ two_ne_zero]
      congr 1
      push_cast [Nat.cast_sub ht]
      ring
    have hsep := le_abs_sub (m := n) (n := 2 ^ (t - 1)) (r := e - t + 1) (by rw [← hn, ← hkg, ← hw]; exact hne)
    rw [← hn, ← hkg, ← hw, abs_of_pos (by linarith), hsp] at hsep
    rw [abs_of_neg (by linarith)]
    linarith

end TensorEngine.Precision

namespace TensorEngine

open Precision

theorem round_nearest_stall_identity_holds : round_nearest_stall_identity := by
  intro t emin w d ht hw u
  have hu : u = ((2 : ℝ) ^ t)⁻¹ := rfl
  clear_value u
  subst hu
  refine ⟨?_, fun hn => ⟨ulp_bounds (t := t) hn, ?_⟩, fun e he hwe => ?_⟩
  · intro hd g hg hne
    have hs := separation ht hw hg hne
    have htri : |g - w| ≤ |(w + d) - g| + |d| := by
      calc |g - w| = |-((w + d) - g) + d| := by ring_nf
        _ ≤ |-((w + d) - g)| + |d| := abs_add_le _ _
        _ = |(w + d) - g| + |d| := by rw [abs_neg]
    rw [show w + d - w = d by ring]
    have : 0 ≤ ((2 : ℝ) ^ t)⁻¹ * |w| := by positivity
    linarith
  · intro hd
    have hb := ulp_bounds (t := t) hn
    have hpos := ulp_pos (t := t) (emin := emin) w
    have hdh : ulp t emin w < 2 * |d| := by linarith [hb.2]
    have hnb := onGrid_neighbours ht hw hn
    rw [show w + d - w = d by ring]
    rcases le_or_gt 0 d with hd0 | hd0
    · refine ⟨w + ulp t emin w, hnb.1, ?_⟩
      rw [abs_of_nonneg hd0] at hdh ⊢
      rw [show w + d - (w + ulp t emin w) = d - ulp t emin w by ring, abs_lt]
      constructor <;> linarith
    · refine ⟨w - ulp t emin w, hnb.2, ?_⟩
      rw [abs_of_neg hd0] at hdh ⊢
      rw [show w + d - (w - ulp t emin w) = d + ulp t emin w by ring, abs_lt]
      constructor <;> linarith
  · subst hwe
    have h := stall_below_unit_at_power (emin := emin) ht he
    simp only [abs_of_pos (two_zpow_pos e), one_mul]
    exact ⟨h.1, h.2 d⟩

theorem stochastic_rounding_variance_identity_holds : stochastic_rounding_variance_identity := by
  intro Ω _ _ t emin U x w ht hU hcdf h a b sign sr u
  have hh : h = ulp t emin x := rfl
  have ha : a = ⌊|x| / h⌋ * h := rfl
  have hb : b = a + h := rfl
  have hsign : sign = if x < 0 then -1 else 1 := rfl
  have hsr : sr = fun ω => sign * (if U ω < (|x| - a) / h then b else a) := rfl
  have hu : u = ((2 : ℝ) ^ t)⁻¹ := rfl
  clear_value h a b sign sr u
  subst hu
  have hpos : 0 < h := hh ▸ ulp_pos x
  have hfl0 : (0 : ℝ) ≤ ⌊|x| / h⌋ := by
    exact_mod_cast Int.floor_nonneg.2 (div_nonneg (abs_nonneg x) hpos.le)
  have ha0 : 0 ≤ a := ha ▸ mul_nonneg hfl0 hpos.le
  have hax : a ≤ |x| := by
    rw [ha]
    calc (⌊|x| / h⌋ : ℝ) * h ≤ |x| / h * h := mul_le_mul_of_nonneg_right (Int.floor_le _) hpos.le
      _ = |x| := div_mul_cancel₀ _ hpos.ne'
  have hxb : |x| < b := by
    rw [hb, ha]
    calc |x| = |x| / h * h := (div_mul_cancel₀ _ hpos.ne').symm
      _ < (⌊|x| / h⌋ + 1) * h := mul_lt_mul_of_pos_right (Int.lt_floor_add_one _) hpos
      _ = _ := by ring
  -- the spacing at a is the spacing at x
  have hua : ulp t emin a = h := by
    apply le_antisymm
    · rw [hh]
      exact ulp_mono (by rw [abs_of_nonneg ha0]; exact hax)
    · by_cases hx : |x| < (2 : ℝ) ^ emin
      · rw [hh, show ulp t emin x = 2 ^ (emin - t + 1) by simp [ulp, hx]]
        exact tiny_le_ulp a
      · push Not at hx
        have hue : h = 2 ^ (Int.log 2 |x| - t + 1) := hh ▸ ulp_normal hx
        have hxpos : 0 < |x| := lt_of_lt_of_le (two_zpow_pos emin) hx
        have he := zpow_log_le hxpos
        have hM : (2 : ℝ) ^ Int.log 2 |x| = ((2 ^ (t - 1) : ℕ) : ℝ) * h := by
          rw [hue]
          push_cast
          rw [← zpow_natCast, ← zpow_add₀ two_ne_zero]
          congr 1
          push_cast [Nat.cast_sub ht]
          ring
        have hfl : ((2 ^ (t - 1) : ℕ) : ℤ) ≤ ⌊|x| / h⌋ := by
          apply Int.le_floor.2
          rw [le_div_iff₀ hpos]
          push_cast at hM ⊢
          rw [← hM]
          exact he
        have hea : (2 : ℝ) ^ Int.log 2 |x| ≤ a := by
          rw [hM, ha]
          exact mul_le_mul_of_nonneg_right (by exact_mod_cast hfl) hpos.le
        rw [hue]
        exact ulp_ge (by rw [abs_of_nonneg ha0]; exact hea)
  have hga : OnGrid t emin a := ⟨⌊|x| / h⌋, by rw [hua]; exact ha⟩
  have hgb : OnGrid t emin b := by
    have := onGrid_add_ulp ht hga ha0
    rwa [hua, ← hb] at this
  -- no grid magnitude strictly between a and b
  have hbetween : ∀ g, OnGrid t emin g → |g| ≤ a ∨ b ≤ |g| := by
    intro g hg
    by_contra hc
    push Not at hc
    obtain ⟨kg, hkg⟩ := hg
    obtain ⟨pg, hpg⟩ := ulp_zpow (t := t) (emin := emin) g
    obtain ⟨p, hp⟩ := ulp_zpow (t := t) (emin := emin) x
    rw [← hh] at hp
    by_cases hpp : p ≤ pg
    · obtain ⟨n, hn⟩ := int_mul_of_le kg hpp
      have hgn : |g| = ((|n| : ℤ) : ℝ) * h := by
        rw [hkg, hpg, hn, abs_mul, ← hp, abs_of_pos hpos, Int.cast_abs]
      have h1 : ((⌊|x| / h⌋ : ℤ) : ℝ) < ((|n| : ℤ) : ℝ) := by
        have : (⌊|x| / h⌋ : ℝ) * h < ((|n| : ℤ) : ℝ) * h := by rw [← hgn, ← ha]; exact hc.1
        exact lt_of_mul_lt_mul_right this hpos.le
      have h2 : ((|n| : ℤ) : ℝ) < ((⌊|x| / h⌋ + 1 : ℤ) : ℝ) := by
        have : ((|n| : ℤ) : ℝ) * h < ((⌊|x| / h⌋ + 1 : ℤ) : ℝ) * h := by
          rw [← hgn]
          push_cast
          rw [add_mul, one_mul, ← ha, ← hb]
          exact hc.2
        exact lt_of_mul_lt_mul_right this hpos.le
      have h1' : ⌊|x| / h⌋ < |n| := by exact_mod_cast h1
      have h2' : |n| < ⌊|x| / h⌋ + 1 := by exact_mod_cast h2
      omega
    · push Not at hpp
      have hmono := ulp_mono (t := t) (emin := emin) (x := a) (y := g)
        (by rw [abs_of_nonneg ha0]; exact hc.1.le)
      rw [hua, hpg, hp] at hmono
      exact absurd (two_zpow_le_iff.1 hmono) (by omega)
  have hgsr : ∀ ω, OnGrid t emin (sr ω) := by
    intro ω
    have hm : OnGrid t emin (if U ω < (|x| - a) / h then b else a) := by
      split_ifs
      exacts [hgb, hga]
    rw [hsr]
    beta_reduce
    rcases (show sign = -1 ∨ sign = 1 by rw [hsign]; split_ifs <;> simp) with hs | hs
    · rw [hs, neg_one_mul]
      exact onGrid_neg hm
    · rw [hs, one_mul]
      exact hm
  -- the law: up with probability θ = (|x| - a) / h
  set θ := (|x| - a) / h with hθ
  have hθ0 : 0 ≤ θ := div_nonneg (by linarith) hpos.le
  have hθ1 : θ ≤ 1 := (div_le_one hpos).2 (by linarith)
  have hθh : θ * h = |x| - a := div_mul_cancel₀ _ hpos.ne'
  set S := {ω | U ω < θ} with hS
  have hSm : MeasurableSet S := measurableSet_lt hU measurable_const
  have hPS : (volume : Measure Ω).real S = θ := by
    rw [measureReal_def, hS, hcdf θ hθ0 hθ1, ENNReal.toReal_ofReal hθ0]
  have hsx : sign * |x| = x := by
    rw [hsign]
    split_ifs with hx
    · rw [abs_of_neg hx]; ring
    · rw [abs_of_nonneg (not_lt.1 hx)]; ring
  have hsq : ∀ m, (sign * m - x) ^ 2 = (m - |x|) ^ 2 := by
    intro m
    rw [hsign]
    split_ifs with hx
    · rw [abs_of_neg hx]; ring
    · rw [abs_of_nonneg (not_lt.1 hx)]; ring
  have hsr1 : sr = fun ω => sign * a + S.indicator (fun _ => sign * h) ω := by
    rw [hsr]
    funext ω
    by_cases hω : U ω < θ
    · simp [hS, Set.indicator, hω, hb]
      ring
    · simp [hS, Set.indicator, hω]
  have hsr2 : (fun ω => (sr ω - x) ^ 2) =
      fun ω => (|x| - a) ^ 2 + S.indicator (fun _ => (b - |x|) ^ 2 - (|x| - a) ^ 2) ω := by
    funext ω
    rw [hsr]
    by_cases hω : U ω < θ
    · simp only [hω, ite_true, hsq, hS, Set.indicator, Set.mem_ofPred_eq]
      ring
    · simp only [hω, ite_false, hsq, hS, Set.indicator, Set.mem_ofPred_eq]
      ring
  refine ⟨hgsr, hax, hxb, hbetween, ?_, ?_, ?_⟩
  · rw [hsr1, integral_add (integrable_const _) ((integrable_const _).indicator hSm), integral_const,
      integral_indicator_const _ hSm, hPS, probReal_univ]
    rw [smul_eq_mul, smul_eq_mul, ← hsx]
    linear_combination sign * hθh
  · rw [hsr2, integral_add (integrable_const _) ((integrable_const _).indicator hSm), integral_const,
      integral_indicator_const _ hSm, hPS, probReal_univ, smul_eq_mul, smul_eq_mul, hb]
    have hx' : |x| = a + θ * h := by linarith
    rw [hx']
    ring
  · intro hxn hw
    have hbd := ulp_bounds (t := t) hxn
    rw [← hh] at hbd
    have hba : b - a = h := by rw [hb]; ring
    rw [hba]
    refine ⟨hbd.1, hbd.2, ?_, ?_⟩
    · have hd : (|x| - a) * (b - |x|) ≤ |x - w| * h := by
        rcases hbetween w hw with hwa | hwb
        · have h1 : |x| - a ≤ |x - w| := by linarith [abs_sub_abs_le_abs_sub x w]
          exact mul_le_mul h1 (by linarith) (by linarith) (abs_nonneg _)
        · have h1 : b - |x| ≤ |x - w| := by
            have := abs_sub_abs_le_abs_sub w x
            rw [abs_sub_comm] at this
            linarith
          calc (|x| - a) * (b - |x|) ≤ h * |x - w| := mul_le_mul (by linarith) h1 (by linarith) hpos.le
            _ = |x - w| * h := by ring
      have := mul_le_mul_of_nonneg_left hbd.2 (abs_nonneg (x - w))
      nlinarith
    · nlinarith [sq_nonneg ((|x| - a) - (b - |x|)), hbd.2, hpos]

/-- The hypotheses of `round_nearest_stall_identity` are satisfiable for every t ≥ 1 and emin: 2^emin is a normal
    grid point. -/
theorem round_nearest_stall_witness (t : ℕ) (emin : ℤ) (ht : 1 ≤ t) :
    OnGrid t emin ((2 : ℝ) ^ emin) ∧ (2 : ℝ) ^ emin ≤ |(2 : ℝ) ^ emin| := by
  have habs : |(2 : ℝ) ^ emin| = 2 ^ emin := abs_of_pos (two_zpow_pos emin)
  have hlog : Int.log 2 ((2 : ℝ) ^ emin) = emin := by
    simpa using Int.log_zpow (R := ℝ) (b := 2) (by norm_num) emin
  refine ⟨⟨2 ^ (t - 1), ?_⟩, habs.ge⟩
  rw [ulp_normal habs.ge, habs, hlog]
  push_cast
  rw [← zpow_natCast, ← zpow_add₀ two_ne_zero]
  congr 1
  push_cast [Nat.cast_sub ht]
  ring

/-- The uniform-draw hypothesis of `stochastic_rounding_variance_identity` is satisfiable: the identity draw on the
    unit interval (the law `torch.rand` samples on its 2^-53 grid). -/
theorem stochastic_rounding_uniform_draw :
    Measurable (fun ω : unitInterval => (ω : ℝ)) ∧
      ∀ c : ℝ, 0 ≤ c → c ≤ 1 → volume {ω : unitInterval | (ω : ℝ) < c} = ENNReal.ofReal c := by
  refine ⟨measurable_subtype_coe, fun c h0 h1 => ?_⟩
  have : {ω : unitInterval | (ω : ℝ) < c} = Set.Iio ⟨c, h0, h1⟩ := rfl
  rw [this, unitInterval.volume_Iio]

end TensorEngine
