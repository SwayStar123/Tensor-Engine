/- The scalar and vector inequalities behind the norms' floor-bound branch (`Proofs/Norm.lean`, the `norm_floor_*`
   claims): a divisor D with D² = k |x|² + eps (k = 1/n for RMS, 1 for unit-L2), which lies in [√eps, √(2 eps)] where
   k |x|² ≤ eps. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.LinearCombination

open Finset

namespace TensorEngine.NormFloor

/-- The attenuation m / (m + eps) against m / eps: at most it, at least half of it where m ≤ eps. -/
theorem ratio_bounds {g2 m eps : ℝ} (hg : 0 ≤ g2) (hm : 0 ≤ m) (heps : 0 < eps) :
    g2 * (m / (m + eps)) ≤ g2 * m / eps ∧ (m ≤ eps → g2 * m / (2 * eps) ≤ g2 * (m / (m + eps))) := by
  have hR : 0 < m + eps := by linarith
  refine ⟨?_, fun hme => ?_⟩
  · rw [mul_div_assoc]
    exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left hm heps (by linarith)) hg
  · rw [mul_div_assoc]
    exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left hm hR (by linarith)) hg

/-- 1 / √(q + eps) for q ≥ 0: positive, its square at most 1 / eps, and at least 1 / (2 eps) where q ≤ eps. -/
theorem inv_sqrt_bounds {q eps : ℝ} (hq : 0 ≤ q) (heps : 0 < eps) :
    0 < 1 / Real.sqrt (q + eps) ∧ (1 / Real.sqrt (q + eps)) ^ 2 ≤ 1 / eps ∧
      (q ≤ eps → 1 / (2 * eps) ≤ (1 / Real.sqrt (q + eps)) ^ 2) := by
  have hR : 0 < q + eps := by linarith
  have hsq : (1 / Real.sqrt (q + eps)) ^ 2 = 1 / (q + eps) := by
    rw [div_pow, one_pow, Real.sq_sqrt hR.le]
  refine ⟨one_div_pos.2 (Real.sqrt_pos.2 hR), ?_, fun h => ?_⟩
  · rw [hsq]
    exact one_div_le_one_div_of_le heps (by linarith)
  · rw [hsq]
    exact one_div_le_one_div_of_le hR (by linarith)

/-- A backward map's mean square V = mu / R - T² (2 - m / R) / (c R²), R = m + eps, whose radial term is bounded by
    Cauchy–Schwarz (T² ≤ c mu m): eps² mu / R³ ≤ V ≤ mu / eps, and mu / (8 eps) ≤ V where m ≤ eps. -/
theorem vjp_bounds {V mu m eps T2 c : ℝ} (heps : 0 < eps) (hm : 0 ≤ m) (hmu : 0 ≤ mu) (hT : 0 ≤ T2)
    (hc : 0 < c) (hTc : T2 ≤ c * (mu * m))
    (hV : V = mu / (m + eps) - T2 * (2 - m / (m + eps)) / (c * (m + eps) ^ 2)) :
    eps ^ 2 * mu / (m + eps) ^ 3 ≤ V ∧ V ≤ mu / eps ∧ (m ≤ eps → mu / (8 * eps) ≤ V) := by
  have hR : 0 < m + eps := by linarith
  have h2 : 0 ≤ 2 - m / (m + eps) := by
    have : m / (m + eps) ≤ 1 := div_le_one_of_le₀ (by linarith) hR.le
    linarith
  have hE : 0 ≤ T2 * (2 - m / (m + eps)) / (c * (m + eps) ^ 2) := by positivity
  have h1 : T2 * (2 - m / (m + eps)) / (c * (m + eps) ^ 2)
      ≤ c * (mu * m) * (2 - m / (m + eps)) / (c * (m + eps) ^ 2) :=
    div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hTc h2) (by positivity)
  have h1' : c * (mu * m) * (2 - m / (m + eps)) / (c * (m + eps) ^ 2)
      = mu / (m + eps) - eps ^ 2 * mu / (m + eps) ^ 3 := by
    field_simp
    ring
  have hup : mu / (m + eps) ≤ mu / eps := div_le_div_of_nonneg_left hmu heps (by linarith)
  refine ⟨by rw [hV]; linarith, by rw [hV]; linarith, fun hme => ?_⟩
  have hlow : mu / (8 * eps) ≤ eps ^ 2 * mu / (m + eps) ^ 3 := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    have h3 : (m + eps) ^ 3 ≤ (2 * eps) ^ 3 := pow_le_pow_left₀ hR.le (by linarith) 3
    nlinarith [mul_le_mul_of_nonneg_left h3 hmu]
  rw [hV]
  linarith

/-- The scalar core of `change_bounds`' upper side: with a² = k A + eps, b² = k B + eps,
    a² B - 2 a b C + b² A ≤ a b (A + B - 2 C) ≤ (a b)² (A + B - 2 C) / eps. -/
theorem change_upper {k eps a b A B C : ℝ} (hk : 0 < k) (heps : 0 < eps) (ha : 0 < a) (hb : 0 < b)
    (ha2 : a ^ 2 = k * A + eps) (hb2 : b ^ 2 = k * B + eps) (hA0 : 0 ≤ A) (hB0 : 0 ≤ B)
    (hD0 : 0 ≤ A + B - 2 * C) :
    (a ^ 2 * B - 2 * (a * b) * C + b ^ 2 * A) / (a * b) ^ 2 ≤ (A + B - 2 * C) / eps := by
  have hab : 0 < a * b := mul_pos ha hb
  -- k (a b (A + B) - a² B - b² A) = (a - b)² (a b + eps)
  have key : k * (a * b * (A + B) - a ^ 2 * B - b ^ 2 * A) = (a - b) ^ 2 * (a * b + eps) := by
    linear_combination (b ^ 2 - a * b) * ha2 + (a ^ 2 - a * b) * hb2
  have h0 : k * 0 ≤ k * (a * b * (A + B) - a ^ 2 * B - b ^ 2 * A) := by
    rw [mul_zero, key]; positivity
  have hkey := le_of_mul_le_mul_left h0 hk
  have habe : eps ≤ a * b := by
    have h1 : eps ≤ a ^ 2 := by rw [ha2]; nlinarith
    have h2 : eps ≤ b ^ 2 := by rw [hb2]; nlinarith
    nlinarith [mul_le_mul h1 h2 heps.le (sq_nonneg a)]
  rw [div_le_div_iff₀ (by positivity) heps]
  calc (a ^ 2 * B - 2 * (a * b) * C + b ^ 2 * A) * eps ≤ a * b * (A + B - 2 * C) * eps :=
        mul_le_mul_of_nonneg_right (by linarith) heps.le
    _ ≤ a * b * (A + B - 2 * C) * (a * b) := mul_le_mul_of_nonneg_left habe (mul_nonneg hab.le hD0)
    _ = (A + B - 2 * C) * (a * b) ^ 2 := by ring

/-- The scalar core of `change_bounds`' lower side on the floor (k A, k B ≤ eps), from the Cauchy–Schwarz facts
    C² ≤ A B, (A - B)² ≤ D (A + B + 2 C) and Q² ≤ Sv D (D = A + B - 2 C, Q = a B + b A - (a + b) C): the map is
    strongly monotone, Q ≥ (a + b) D / 4, so (a b)² D ≤ 8 eps Sv. -/
theorem change_lower {k eps a b A B C Sv : ℝ} (hk : 0 < k) (heps : 0 < eps) (ha : 0 < a) (hb : 0 < b)
    (ha2 : a ^ 2 = k * A + eps) (hb2 : b ^ 2 = k * B + eps) (hx : k * A ≤ eps) (hy : k * B ≤ eps)
    (hD0 : 0 ≤ A + B - 2 * C) (hSv0 : 0 ≤ Sv) (hCS : C ^ 2 ≤ A * B) (hB0 : 0 ≤ B)
    (hAB : (A - B) ^ 2 ≤ (A + B - 2 * C) * (A + B + 2 * C))
    (hQCS : (a * B + b * A - (a + b) * C) ^ 2 ≤ Sv * (A + B - 2 * C)) :
    (a * b) ^ 2 * (A + B - 2 * C) ≤ 8 * eps * Sv := by
  set D := A + B - 2 * C with hDdef
  have hab : 0 < a * b := mul_pos ha hb
  -- 2 k C ≤ a b, so k (A + B + 2 C) ≤ (a + b)² / 2
  have hC : 2 * (k * C) ≤ a * b := by
    have hAB' : (2 * (k * A)) * (2 * (k * B)) ≤ a ^ 2 * b ^ 2 :=
      mul_le_mul (by linarith) (by linarith) (by positivity) (sq_nonneg a)
    have h4 : (2 * (k * C)) ^ 2 ≤ (a * b) ^ 2 :=
      calc (2 * (k * C)) ^ 2 = (2 * k) ^ 2 * C ^ 2 := by ring
        _ ≤ (2 * k) ^ 2 * (A * B) := mul_le_mul_of_nonneg_left hCS (sq_nonneg _)
        _ = (2 * (k * A)) * (2 * (k * B)) := by ring
        _ ≤ a ^ 2 * b ^ 2 := hAB'
        _ = (a * b) ^ 2 := by ring
    exact abs_le_of_sq_le_sq' h4 hab.le |>.2
  have hE : k * (A + B + 2 * C) ≤ (a + b) ^ 2 / 2 := by
    have e : (a + b) ^ 2 / 2 = a ^ 2 / 2 + b ^ 2 / 2 + a * b := by ring
    rw [e]
    linarith
  -- (a - b)² ≤ k D / 2, from k² (A - B)² = (a² - b²)²
  have hkAB : k * (A - B) = a ^ 2 - b ^ 2 := by linarith
  have hdiff : (a - b) ^ 2 * (a + b) ^ 2 ≤ k * D / 2 * (a + b) ^ 2 := by
    have e : (a - b) ^ 2 * (a + b) ^ 2 = k ^ 2 * (A - B) ^ 2 := by
      rw [show k ^ 2 * (A - B) ^ 2 = (k * (A - B)) ^ 2 by ring, hkAB]; ring
    have h1 : k ^ 2 * (A - B) ^ 2 ≤ k ^ 2 * (D * (A + B + 2 * C)) := mul_le_mul_of_nonneg_left hAB (sq_nonneg k)
    have h2 : k ^ 2 * (D * (A + B + 2 * C)) ≤ k * D * ((a + b) ^ 2 / 2) :=
      calc k ^ 2 * (D * (A + B + 2 * C)) = k * D * (k * (A + B + 2 * C)) := by ring
        _ ≤ k * D * ((a + b) ^ 2 / 2) := mul_le_mul_of_nonneg_left hE (mul_nonneg hk.le hD0)
    rw [e]
    calc k ^ 2 * (A - B) ^ 2 ≤ k ^ 2 * (D * (A + B + 2 * C)) := h1
      _ ≤ k * D * ((a + b) ^ 2 / 2) := h2
      _ = k * D / 2 * (a + b) ^ 2 := by ring
  have hdiff' : (a - b) ^ 2 ≤ k * D / 2 := le_of_mul_le_mul_right hdiff (by positivity)
  -- Q ≥ (a + b) D / 4
  have hQ : (a + b) * D / 4 ≤ a * B + b * A - (a + b) * C := by
    have hk1 : k * ((a - b) * (A - B)) = (a - b) ^ 2 * (a + b) := by
      rw [show k * ((a - b) * (A - B)) = (a - b) * (k * (A - B)) by ring, hkAB]; ring
    have hk2 : k * ((a - b) * (A - B)) ≤ k * ((a + b) * D / 2) := by
      rw [hk1]
      calc (a - b) ^ 2 * (a + b) ≤ k * D / 2 * (a + b) :=
            mul_le_mul_of_nonneg_right hdiff' (by positivity)
        _ = k * ((a + b) * D / 2) := by ring
    have h3 := le_of_mul_le_mul_left hk2 hk
    have e2 : 2 * (a * B + b * A - (a + b) * C) = (a + b) * D - (a - b) * (A - B) := by rw [hDdef]; ring
    linarith
  -- 2 (a b)² ≤ eps (a + b)²: a b ≤ 2 eps on the floor
  have hab2 : a * b ≤ 2 * eps := by
    have h : (a * b) ^ 2 ≤ (2 * eps) ^ 2 :=
      calc (a * b) ^ 2 = a ^ 2 * b ^ 2 := by ring
        _ ≤ (2 * eps) * (2 * eps) :=
          mul_le_mul (by linarith) (by linarith) (sq_nonneg b) (by linarith)
        _ = (2 * eps) ^ 2 := by ring
    exact abs_le_of_sq_le_sq' h (by linarith) |>.2
  have hconst : 2 * (a * b) ^ 2 ≤ eps * (a + b) ^ 2 := by
    have e : eps * (a + b) ^ 2 - 2 * (a * b) ^ 2 = eps * (a - b) ^ 2 + 2 * (a * b) * (2 * eps - a * b) := by ring
    have h1 : 0 ≤ eps * (a - b) ^ 2 := by positivity
    have h2 : 0 ≤ 2 * (a * b) * (2 * eps - a * b) := mul_nonneg (by positivity) (by linarith)
    linarith
  rcases hD0.lt_or_eq with hpos | hzero
  · have h1 : ((a + b) * D / 4) ^ 2 ≤ Sv * D := le_trans (pow_le_pow_left₀ (by positivity) hQ 2) hQCS
    have h2 : (a * b) ^ 2 * D * D ≤ 8 * eps * Sv * D :=
      calc (a * b) ^ 2 * D * D = 2 * (a * b) ^ 2 * D ^ 2 / 2 := by ring
        _ ≤ eps * (a + b) ^ 2 * D ^ 2 / 2 := by
          gcongr
        _ = 8 * eps * ((a + b) * D / 4) ^ 2 := by ring
        _ ≤ 8 * eps * (Sv * D) := mul_le_mul_of_nonneg_left h1 (by positivity)
        _ = 8 * eps * Sv * D := by ring
    exact le_of_mul_le_mul_right h2 hpos
  · rw [← hzero, mul_zero]; positivity

/-- A floored normaliser's change (x / a against y / b, a² = k Σ x² + eps, b² = k Σ y² + eps): at most the input's
    change over eps, and, where both k Σ x² and k Σ y² are at most eps, at least an eighth of it (`change_lower`). -/
theorem change_bounds {n : ℕ} (x y : Fin n → ℝ) {k eps a b : ℝ} (hk : 0 < k) (heps : 0 < eps) (ha : 0 < a)
    (hb : 0 < b) (ha2 : a ^ 2 = k * ∑ i, x i ^ 2 + eps) (hb2 : b ^ 2 = k * ∑ i, y i ^ 2 + eps) :
    ∑ i, (y i / b - x i / a) ^ 2 ≤ (∑ i, (y i - x i) ^ 2) / eps ∧
      (k * ∑ i, x i ^ 2 ≤ eps → k * ∑ i, y i ^ 2 ≤ eps →
        (∑ i, (y i - x i) ^ 2) / (8 * eps) ≤ ∑ i, (y i / b - x i / a) ^ 2) := by
  have hA0 : 0 ≤ ∑ i, x i ^ 2 := sum_nonneg fun i _ => sq_nonneg _
  have hB0 : 0 ≤ ∑ i, y i ^ 2 := sum_nonneg fun i _ => sq_nonneg _
  have hD : ∑ i, (y i - x i) ^ 2 = ∑ i, x i ^ 2 + ∑ i, y i ^ 2 - 2 * ∑ i, x i * y i := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hSv : ∑ i, (a * y i - b * x i) ^ 2
      = a ^ 2 * ∑ i, y i ^ 2 - 2 * (a * b) * ∑ i, x i * y i + b ^ 2 * ∑ i, x i ^ 2 := by
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hL : ∑ i, (y i / b - x i / a) ^ 2 = (∑ i, (a * y i - b * x i) ^ 2) / (a * b) ^ 2 := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun i _ => by field_simp
  have hD0 : 0 ≤ ∑ i, x i ^ 2 + ∑ i, y i ^ 2 - 2 * ∑ i, x i * y i := hD ▸ sum_nonneg fun i _ => sq_nonneg _
  refine ⟨by rw [hL, hD, hSv]; exact change_upper hk heps ha hb ha2 hb2 hA0 hB0 hD0, fun hx hy => ?_⟩
  have hCS : (∑ i, x i * y i) ^ 2 ≤ (∑ i, x i ^ 2) * ∑ i, y i ^ 2 := Finset.sum_mul_sq_le_sq_mul_sq _ _ _
  have hAB : (∑ i, x i ^ 2 - ∑ i, y i ^ 2) ^ 2
      ≤ (∑ i, x i ^ 2 + ∑ i, y i ^ 2 - 2 * ∑ i, x i * y i)
        * (∑ i, x i ^ 2 + ∑ i, y i ^ 2 + 2 * ∑ i, x i * y i) := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => x i - y i) (fun i => x i + y i)
    have e1 : ∑ i, (x i - y i) * (x i + y i) = ∑ i, x i ^ 2 - ∑ i, y i ^ 2 := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    have e2 : ∑ i, (x i - y i) ^ 2 = ∑ i, x i ^ 2 + ∑ i, y i ^ 2 - 2 * ∑ i, x i * y i := by
      rw [← hD]
      exact Finset.sum_congr rfl fun i _ => by ring
    have e3 : ∑ i, (x i + y i) ^ 2 = ∑ i, x i ^ 2 + ∑ i, y i ^ 2 + 2 * ∑ i, x i * y i := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rwa [e1, e2, e3] at h
  have hQCS : (a * ∑ i, y i ^ 2 + b * ∑ i, x i ^ 2 - (a + b) * ∑ i, x i * y i) ^ 2
      ≤ (∑ i, (a * y i - b * x i) ^ 2) * (∑ i, x i ^ 2 + ∑ i, y i ^ 2 - 2 * ∑ i, x i * y i) := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => a * y i - b * x i) (fun i => y i - x i)
    have e1 : ∑ i, (a * y i - b * x i) * (y i - x i)
        = a * ∑ i, y i ^ 2 + b * ∑ i, x i ^ 2 - (a + b) * ∑ i, x i * y i := by
      rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rwa [e1, hD] at h
  have hlow := change_lower hk heps ha hb ha2 hb2 hx hy hD0 (sum_nonneg fun i _ => sq_nonneg _) hCS hB0 hAB hQCS
  rw [hL, hD, div_le_div_iff₀ (by positivity) (by positivity)]
  linarith

/-- The clamped norm's radii: with A = max a eps, B = max b eps, eps² (b A - a B)² ≤ (A B)² (a - b)². -/
theorem clamp_radii (eps a b : ℝ) :
    eps ^ 2 * (b * max a eps - a * max b eps) ^ 2 ≤ (max a eps * max b eps) ^ 2 * (a - b) ^ 2 := by
  rcases le_total a eps with h1 | h1 <;> rcases le_total b eps with h2 | h2
  · rw [max_eq_right h1, max_eq_right h2]
    exact le_of_eq (by ring)
  · rw [max_eq_right h1, max_eq_left h2]
    have h : (eps - a) ^ 2 ≤ (a - b) ^ 2 := by
      nlinarith [mul_nonneg (sub_nonneg.2 h2) (by linarith : (0 : ℝ) ≤ b + eps - 2 * a)]
    calc _ = (eps * b) ^ 2 * (eps - a) ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left h (sq_nonneg _)
  · rw [max_eq_left h1, max_eq_right h2]
    have h : (eps - b) ^ 2 ≤ (a - b) ^ 2 := by
      nlinarith [mul_nonneg (sub_nonneg.2 h1) (by linarith : (0 : ℝ) ≤ a + eps - 2 * b)]
    calc _ = (a * eps) ^ 2 * (eps - b) ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left h (sq_nonneg _)
  · rw [max_eq_left h1, max_eq_left h2, show b * a - a * b = 0 by ring]
    nlinarith [sq_nonneg (a * b * (a - b))]

/-- The clamped norm x / max(|x|, eps) is 1/eps-Lipschitz (it is x / eps projected onto the unit ball). -/
theorem clamp_change {n : ℕ} (x y : Fin n → ℝ) {eps : ℝ} (heps : 0 < eps) :
    ∑ i, (y i / max (Real.sqrt (∑ j, y j ^ 2)) eps - x i / max (Real.sqrt (∑ j, x j ^ 2)) eps) ^ 2
      ≤ (∑ i, (y i - x i) ^ 2) / eps ^ 2 := by
  have hp2 : Real.sqrt (∑ j, x j ^ 2) ^ 2 = ∑ j, x j ^ 2 := Real.sq_sqrt (sum_nonneg fun j _ => sq_nonneg _)
  have hq2 : Real.sqrt (∑ j, y j ^ 2) ^ 2 = ∑ j, y j ^ 2 := Real.sq_sqrt (sum_nonneg fun j _ => sq_nonneg _)
  have hC : ∑ i, x i * y i ≤ Real.sqrt (∑ j, x j ^ 2) * Real.sqrt (∑ j, y j ^ 2) :=
    Real.sum_mul_le_sqrt_mul_sqrt _ _ _
  have key := clamp_radii eps (Real.sqrt (∑ j, x j ^ 2)) (Real.sqrt (∑ j, y j ^ 2))
  set p := Real.sqrt (∑ j, x j ^ 2)
  set q := Real.sqrt (∑ j, y j ^ 2)
  set A := max p eps with hA
  set B := max q eps with hB
  have hAe : eps ≤ A := le_max_right _ _
  have hBe : eps ≤ B := le_max_right _ _
  have hA0 : 0 < A := heps.trans_le hAe
  have hB0 : 0 < B := heps.trans_le hBe
  have hee : eps * eps ≤ A * B := mul_le_mul hAe hBe heps.le hA0.le
  have hAB : 0 ≤ A * B * (A * B - eps ^ 2) := mul_nonneg (mul_pos hA0 hB0).le (by nlinarith)
  have hD : ∑ i, (y i - x i) ^ 2 = ∑ i, x i ^ 2 + ∑ i, y i ^ 2 - 2 * ∑ i, x i * y i := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hSv : ∑ i, (A * y i - B * x i) ^ 2
      = A ^ 2 * ∑ i, y i ^ 2 - 2 * (A * B) * ∑ i, x i * y i + B ^ 2 * ∑ i, x i ^ 2 := by
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hL : ∑ i, (y i / B - x i / A) ^ 2 = (∑ i, (A * y i - B * x i) ^ 2) / (A * B) ^ 2 := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun i _ => by field_simp
  rw [hL, hSv, hD, ← hp2, ← hq2, div_le_div_iff₀ (pow_pos (mul_pos hA0 hB0) 2) (pow_pos heps 2)]
  nlinarith [key, mul_le_mul_of_nonneg_right hC hAB]

end TensorEngine.NormFloor
