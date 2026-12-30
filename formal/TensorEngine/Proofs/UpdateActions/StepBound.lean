/- Claim `step_bound` (claims.STEP_BOUND): a step dividing a linear filter of the gradients by a power of a running
   second moment is bounded by the Cauchy-Schwarz constant sqrt(Σ a_k²/b_k), sharply, and the eps placements, Hölder,
   the refusal's witnesses (a diverging sum or a support failure, for per-weight numerators and denominators), monotonicity
   and Minkowski follow. -/
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Algebra.Order.Field.GeomSum
import Mathlib.Analysis.MeanInequalities
import Mathlib.Algebra.EuclideanDomain.Basic
import Mathlib.Algebra.EuclideanDomain.Field

namespace TensorEngine.Rules.Actions

open Finset

theorem stepSum_nonneg {t : ℕ} {a b : ℕ → ℝ} (hb : ∀ k < t, 0 ≤ b k) : 0 ≤ ∑ k ∈ range t, a k ^ 2 / b k :=
  sum_nonneg fun k hk => div_nonneg (sq_nonneg _) (hb k (mem_range.1 hk))

/-- (a) Cauchy-Schwarz on `(a_k/√b_k)(√b_k x_k)`; the terms with `a_k = 0` vanish. -/
theorem stepSum_sq_le {t : ℕ} {a b x : ℕ → ℝ} (hb : ∀ k < t, 0 ≤ b k) (hs : ∀ k < t, a k ≠ 0 → 0 < b k) :
    (∑ k ∈ range t, a k * x k) ^ 2 ≤ (∑ k ∈ range t, a k ^ 2 / b k) * ∑ k ∈ range t, b k * x k ^ 2 := by
  have h1 : ∀ k ∈ range t, a k * x k = (a k / Real.sqrt (b k)) * (Real.sqrt (b k) * x k) := by
    intro k hk
    by_cases ha : a k = 0
    · simp [ha]
    · have := Real.sqrt_pos.2 (hs k (mem_range.1 hk) ha)
      field_simp
  have h2 : ∀ k ∈ range t, a k ^ 2 / b k = (a k / Real.sqrt (b k)) ^ 2 := fun k hk => by
    rw [div_pow, Real.sq_sqrt (hb k (mem_range.1 hk))]
  have h3 : ∀ k ∈ range t, b k * x k ^ 2 = (Real.sqrt (b k) * x k) ^ 2 := fun k hk => by
    rw [mul_pow, Real.sq_sqrt (hb k (mem_range.1 hk))]
  rw [sum_congr rfl h1, sum_congr rfl h2, sum_congr rfl h3]
  exact sum_mul_sq_le_sq_mul_sq _ _ _

/-- (b) attained at `x = a/b`. -/
theorem stepSum_sharp {t : ℕ} {a b : ℕ → ℝ} (hb : ∀ k < t, 0 < b k) :
    (∑ k ∈ range t, a k * (a k / b k)) ^ 2
      = (∑ k ∈ range t, a k ^ 2 / b k) * ∑ k ∈ range t, b k * (a k / b k) ^ 2 := by
  have h1 : ∀ k ∈ range t, a k * (a k / b k) = a k ^ 2 / b k := fun k _ => by ring
  have h2 : ∀ k ∈ range t, b k * (a k / b k) ^ 2 = a k ^ 2 / b k := fun k hk => by
    have := (hb k (mem_range.1 hk)).ne'
    field_simp
  rw [sum_congr rfl h1, sum_congr rfl h2, sq]

theorem abs_stepSum_le {t : ℕ} {a b x : ℕ → ℝ} (hb : ∀ k < t, 0 ≤ b k) (hs : ∀ k < t, a k ≠ 0 → 0 < b k) :
    |∑ k ∈ range t, a k * x k|
      ≤ Real.sqrt (∑ k ∈ range t, a k ^ 2 / b k) * Real.sqrt (∑ k ∈ range t, b k * x k ^ 2) := by
  rw [← Real.sqrt_mul (stepSum_nonneg hb)]
  exact Real.abs_le_sqrt (stepSum_sq_le hb hs)

/-- (c) eps on the root. -/
theorem abs_step_div_le {t : ℕ} {a b x : ℕ → ℝ} {ε : ℝ} (hb : ∀ k < t, 0 ≤ b k) (hs : ∀ k < t, a k ≠ 0 → 0 < b k)
    (hε : 0 ≤ ε) :
    |(∑ k ∈ range t, a k * x k) / (Real.sqrt (∑ k ∈ range t, b k * x k ^ 2) + ε)|
      ≤ Real.sqrt (∑ k ∈ range t, a k ^ 2 / b k) := by
  have hden := add_nonneg (Real.sqrt_nonneg (∑ k ∈ range t, b k * x k ^ 2)) hε
  rw [abs_div, abs_of_nonneg hden]
  rcases hden.eq_or_lt with h | h
  · rw [← h, div_zero]
    exact Real.sqrt_nonneg _
  · rw [div_le_iff₀ h]
    exact (abs_stepSum_le hb hs).trans (mul_le_mul_of_nonneg_left (by linarith) (Real.sqrt_nonneg _))

theorem div_le_of_abs_le {N S V D e : ℝ} (h : |N| ≤ Real.sqrt S * Real.sqrt V) (hV : 0 < V) (hD : V ^ e ≤ D) :
    |N| / D ≤ Real.sqrt S * V ^ (1 / 2 - e) := by
  have hVe : 0 < V ^ e := Real.rpow_pos_of_pos hV e
  calc |N| / D ≤ Real.sqrt S * Real.sqrt V / V ^ e := div_le_div₀ (by positivity) h hVe hD
    _ = Real.sqrt S * V ^ (1 / 2 - e) := by rw [Real.rpow_sub hV, Real.sqrt_eq_rpow V, mul_div_assoc]

/-- (c), (d): a total exponent `e` reads `V^(1/2 - e)`, with eps on the statistic or on the root. -/
theorem abs_step_rpow_le {t : ℕ} {a b x : ℕ → ℝ} {ε e : ℝ} (hb : ∀ k < t, 0 ≤ b k)
    (hs : ∀ k < t, a k ≠ 0 → 0 < b k) (hε : 0 ≤ ε) (he : 0 < e) (hV : 0 < ∑ k ∈ range t, b k * x k ^ 2) :
    |∑ k ∈ range t, a k * x k| / (∑ k ∈ range t, b k * x k ^ 2 + ε) ^ e
        ≤ Real.sqrt (∑ k ∈ range t, a k ^ 2 / b k) * (∑ k ∈ range t, b k * x k ^ 2) ^ (1 / 2 - e) ∧
      |∑ k ∈ range t, a k * x k| / ((∑ k ∈ range t, b k * x k ^ 2) ^ e + ε)
        ≤ Real.sqrt (∑ k ∈ range t, a k ^ 2 / b k) * (∑ k ∈ range t, b k * x k ^ 2) ^ (1 / 2 - e) :=
  ⟨div_le_of_abs_le (abs_stepSum_le hb hs) hV (Real.rpow_le_rpow hV.le (by linarith) he.le),
    div_le_of_abs_le (abs_stepSum_le hb hs) hV (by linarith)⟩

/-- (d) Hölder for a statistic of `|x|^p`, on `f = b^(1/p)|x|` and `g = |a| b^(-1/p)`. -/
theorem abs_stepSum_holder {t : ℕ} {a b x : ℕ → ℝ} {p q : ℝ} (hpq : p.HolderConjugate q) (hb : ∀ k < t, 0 ≤ b k)
    (hs : ∀ k < t, a k ≠ 0 → 0 < b k) :
    |∑ k ∈ range t, a k * x k|
      ≤ (∑ k ∈ range t, |a k| ^ q * b k ^ (1 - q)) ^ (1 / q) * (∑ k ∈ range t, b k * |x k| ^ p) ^ (1 / p) := by
  have hp := hpq.pos
  have hq := hpq.symm.pos
  have hFG : ∀ k ∈ range t, |a k * x k| ≤ (b k ^ (1 / p) * |x k|) * (|a k| * b k ^ (-(1 / p))) := by
    intro k hk
    by_cases ha : a k = 0
    · simp [ha]
    · have h : b k ^ (1 / p) * b k ^ (-(1 / p)) = 1 := by
        rw [← Real.rpow_add (hs k (mem_range.1 hk) ha)]
        simp
      rw [abs_mul]
      linear_combination (-(|a k| * |x k|)) * h
  have hF : ∀ k ∈ range t, abs (b k ^ (1 / p) * |x k|) ^ p = b k * |x k| ^ p := by
    intro k hk
    have hbk := hb k (mem_range.1 hk)
    rw [abs_of_nonneg (mul_nonneg (Real.rpow_nonneg hbk _) (abs_nonneg _)),
      Real.mul_rpow (Real.rpow_nonneg hbk _) (abs_nonneg _), ← Real.rpow_mul hbk, one_div_mul_cancel hp.ne',
      Real.rpow_one]
  have hG : ∀ k ∈ range t, abs (|a k| * b k ^ (-(1 / p))) ^ q = |a k| ^ q * b k ^ (1 - q) := by
    intro k hk
    by_cases ha : a k = 0
    · simp [ha, hq.ne']
    · have hbk := (hs k (mem_range.1 hk) ha).le
      have e : -(1 / p) * q = 1 - q := by
        rw [neg_mul, one_div, inv_mul_eq_div, hpq.symm.div_conj_eq_sub_one]
        ring
      rw [abs_of_nonneg (mul_nonneg (abs_nonneg _) (Real.rpow_nonneg hbk _)),
        Real.mul_rpow (abs_nonneg _) (Real.rpow_nonneg hbk _), ← Real.rpow_mul hbk, e]
  calc |∑ k ∈ range t, a k * x k| ≤ ∑ k ∈ range t, |a k * x k| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ k ∈ range t, (b k ^ (1 / p) * |x k|) * (|a k| * b k ^ (-(1 / p))) := sum_le_sum hFG
    _ ≤ _ := Real.inner_le_Lp_mul_Lq _ _ _ hpq
    _ = _ := by rw [sum_congr rfl hF, sum_congr rfl hG, mul_comm]

/-- (e) diverging `S = Σ aₖ²/bₖ`, per-weight numerators `a'ₜₖ aₖ ≥ m aₖ²` and denominator weights
    `m_b bₖ ≤ b'ₜₖ ≤ M bₖ` at the steps `t ∈ T` (cofinal), a denominator `φₜ(V')` positive and at most `Φ` on
    `[m_b/M, 1]`: on `x = l a/b` with `M l² S = 1` the second moment `V'` stays in `[m_b/M, 1]` while the numerator grows,
    so `|N'|/φₜ(V')` passes every bound, the negation of (c)'s `|N|/D ≤ C V^(1/2 - e)`. -/
theorem step_unbounded_diverging {a b : ℕ → ℝ} {a' b' : ℕ → ℕ → ℝ} {φ : ℕ → ℝ → ℝ} {T : Set ℕ} {m mb M Φ : ℝ}
    (hm : 0 < m) (hmb : 0 < mb) (hM : 0 < M) (hb : ∀ k, 0 ≤ b k) (hT : ∀ n, ∃ t ∈ T, n ≤ t)
    (ha : ∀ t ∈ T, ∀ k < t, m * a k ^ 2 ≤ a' t k * a k)
    (hb' : ∀ t ∈ T, ∀ k < t, mb * b k ≤ b' t k ∧ b' t k ≤ M * b k)
    (hφ : ∀ t ∈ T, ∀ v, mb / M ≤ v → v ≤ 1 → 0 < φ t v ∧ φ t v ≤ Φ)
    (hS : ∀ B : ℝ, ∃ t, B < ∑ k ∈ range t, a k ^ 2 / b k) (B : ℝ) :
    ∃ t ∈ T, ∃ x : ℕ → ℝ, mb / M ≤ ∑ k ∈ range t, b' t k * x k ^ 2 ∧ ∑ k ∈ range t, b' t k * x k ^ 2 ≤ 1 ∧
      B < |∑ k ∈ range t, a' t k * x k| / φ t (∑ k ∈ range t, b' t k * x k ^ 2) := by
  have hr : 0 < Real.sqrt M := Real.sqrt_pos.2 hM
  have hw : 0 < ((|B| + 1) * (|Φ| + 1) * Real.sqrt M) / m := by positivity
  obtain ⟨t₀, ht₀⟩ := hS ((((|B| + 1) * (|Φ| + 1) * Real.sqrt M) / m) ^ 2)
  obtain ⟨t, hTt, htt⟩ := hT t₀
  have ht : (((|B| + 1) * (|Φ| + 1) * Real.sqrt M) / m) ^ 2 < ∑ k ∈ range t, a k ^ 2 / b k :=
    lt_of_lt_of_le ht₀ (sum_le_sum_of_subset_of_nonneg (range_mono htt) fun k _ _ => div_nonneg (sq_nonneg _) (hb k))
  have hS0 : 0 < ∑ k ∈ range t, a k ^ 2 / b k := lt_of_le_of_lt (sq_nonneg _) ht
  have hs := (Real.lt_sqrt hw.le).2 ht
  have hsS : Real.sqrt (∑ k ∈ range t, a k ^ 2 / b k) ^ 2 = ∑ k ∈ range t, a k ^ 2 / b k := Real.sq_sqrt hS0.le
  set S := ∑ k ∈ range t, a k ^ 2 / b k with hSdef
  set s := Real.sqrt S
  have hs0 : 0 < s := hw.trans hs
  have hms : (|B| + 1) * (|Φ| + 1) * Real.sqrt M < m * s := by
    rw [div_lt_iff₀ hm] at hs
    linarith
  obtain ⟨l, hl0, hl⟩ : ∃ l, 0 < l ∧ l = (s * Real.sqrt M)⁻¹ := ⟨_, by positivity, rfl⟩
  have hlS : M * l ^ 2 * S = 1 := by
    rw [← hsS, hl]
    have := Real.sq_sqrt hM.le
    field_simp
    nlinarith
  have hvar : ∑ k ∈ range t, b k * (l * (a k / b k)) ^ 2 = l ^ 2 * S := by
    rw [hSdef, mul_sum]
    refine sum_congr rfl fun k _ => ?_
    by_cases hbk : b k = 0
    · simp [hbk]
    · field_simp
  have hlo : mb / M ≤ ∑ k ∈ range t, b' t k * (l * (a k / b k)) ^ 2 := by
    calc mb / M = mb * (l ^ 2 * S) := by
          rw [div_eq_iff hM.ne']
          linear_combination (-mb) * hlS
      _ = ∑ k ∈ range t, mb * (b k * (l * (a k / b k)) ^ 2) := by rw [← hvar, mul_sum]
      _ ≤ _ := sum_le_sum fun k hk => by
          have := mul_le_mul_of_nonneg_right (hb' t hTt k (mem_range.1 hk)).1 (sq_nonneg (l * (a k / b k)))
          linarith
  have hhi : ∑ k ∈ range t, b' t k * (l * (a k / b k)) ^ 2 ≤ 1 := by
    calc _ ≤ ∑ k ∈ range t, M * (b k * (l * (a k / b k)) ^ 2) := sum_le_sum fun k hk => by
          have := mul_le_mul_of_nonneg_right (hb' t hTt k (mem_range.1 hk)).2 (sq_nonneg (l * (a k / b k)))
          linarith
      _ = 1 := by rw [← mul_sum, hvar, ← hlS]; ring
  have hN : l * m * S ≤ ∑ k ∈ range t, a' t k * (l * (a k / b k)) := by
    rw [hSdef, mul_sum]
    refine sum_le_sum fun k hk => ?_
    by_cases hbk : b k = 0
    · simp [hbk]
    · have hbp : 0 < b k := lt_of_le_of_ne (hb k) (Ne.symm hbk)
      have h := ha t hTt k (mem_range.1 hk)
      have e1 : l * m * (a k ^ 2 / b k) = l * (m * a k ^ 2) / b k := by ring
      have e2 : a' t k * (l * (a k / b k)) = l * (a' t k * a k) / b k := by ring
      rw [e1, e2]
      gcongr
  set N := ∑ k ∈ range t, a' t k * (l * (a k / b k))
  obtain ⟨hp, hle⟩ := hφ t hTt _ hlo hhi
  have hNm : m * s / Real.sqrt M ≤ N := by
    refine le_trans (le_of_eq ?_) hN
    rw [hl, ← hsS]
    field_simp
  have hNpos : 0 < N := lt_of_lt_of_le (by positivity) hNm
  refine ⟨t, hTt, fun k => l * (a k / b k), hlo, hhi, ?_⟩
  rw [abs_of_pos hNpos, lt_div_iff₀ hp]
  have h1 : |B| * |Φ| < m * s / Real.sqrt M := by
    rw [lt_div_iff₀ hr]
    nlinarith [mul_pos hr (show 0 < |B| + |Φ| + 1 by positivity)]
  calc B * φ t _ ≤ |B| * φ t _ := mul_le_mul_of_nonneg_right (le_abs_self B) hp.le
    _ ≤ |B| * |Φ| := mul_le_mul_of_nonneg_left (hle.trans (le_abs_self Φ)) (abs_nonneg B)
    _ < N := h1.trans_le hNm

/-- (e) a support failure `aₖ ≠ 0 = bₖ` (some `bⱼ > 0`): a large `x` at the unsupported lag `k` and the unit-scaled `xⱼ`
    at lag `j` keep `V' = b'ₜⱼ xⱼ²` in `[m_b/M, 1]` (`b'ₜₖ = 0`) while the numerator grows, at `ε = 0` too. -/
theorem step_unbounded_support {a b : ℕ → ℝ} {a' b' : ℕ → ℕ → ℝ} {φ : ℕ → ℝ → ℝ} {T : Set ℕ} {m mb M Φ : ℝ} {k j : ℕ}
    (hm : 0 < m) (hmb : 0 < mb) (hM : 0 < M) (hbj : 0 < b j) (hT : ∀ n, ∃ t ∈ T, n ≤ t)
    (ha : ∀ t ∈ T, ∀ k < t, m * a k ^ 2 ≤ a' t k * a k)
    (hb' : ∀ t ∈ T, ∀ k < t, mb * b k ≤ b' t k ∧ b' t k ≤ M * b k)
    (hφ : ∀ t ∈ T, ∀ v, mb / M ≤ v → v ≤ 1 → 0 < φ t v ∧ φ t v ≤ Φ)
    (hak : a k ≠ 0) (hbk : b k = 0) (B : ℝ) :
    ∃ t ∈ T, ∃ x : ℕ → ℝ, mb / M ≤ ∑ i ∈ range t, b' t i * x i ^ 2 ∧ ∑ i ∈ range t, b' t i * x i ^ 2 ≤ 1 ∧
      B < |∑ i ∈ range t, a' t i * x i| / φ t (∑ i ∈ range t, b' t i * x i ^ 2) := by
  have hk0 : k ≠ j := by
    rintro rfl
    linarith
  obtain ⟨t, hTt, hkt'⟩ := hT (k + j + 1)
  have hkt : k < t := by omega
  have h0t : j < t := by omega
  have hb'k : b' t k = 0 := le_antisymm (by simpa [hbk] using (hb' t hTt k hkt).2) (by simpa [hbk] using (hb' t hTt k hkt).1)
  have hMb : 0 < M * b j := mul_pos hM hbj
  obtain ⟨s, hs0, hs2⟩ : ∃ s : ℝ, 0 < s ∧ s ^ 2 = (M * b j)⁻¹ :=
    ⟨(Real.sqrt (M * b j))⁻¹, by positivity, by rw [inv_pow, Real.sq_sqrt hMb.le]⟩
  have hak2 : 0 < m * a k ^ 2 := mul_pos hm (by positivity)
  set c := (|B| * |Φ| + |a' t j| * s + 1) / (m * a k ^ 2) with hc
  have hc0 : 0 < c := by positivity
  have hN : ∑ i ∈ range t, a' t i * (if i = k then c * a k else if i = j then s else 0)
      = a' t k * (c * a k) + a' t j * s := by
    rw [sum_eq_add_of_mem k j (mem_range.2 hkt) (mem_range.2 h0t) hk0]
    · simp [hk0.symm]
    · intro i _ hi
      simp [hi.1, hi.2]
  have hV : ∑ i ∈ range t, b' t i * (if i = k then c * a k else if i = j then s else 0) ^ 2 = b' t j * s ^ 2 := by
    rw [sum_eq_add_of_mem k j (mem_range.2 hkt) (mem_range.2 h0t) hk0]
    · simp [hk0.symm, hb'k]
    · intro i _ hi
      simp [hi.1, hi.2]
  have h00 := hb' t hTt j h0t
  have hlo : mb / M ≤ b' t j * s ^ 2 := by
    rw [hs2, ← div_eq_mul_inv, le_div_iff₀ hMb, div_mul_eq_mul_div, div_le_iff₀ hM]
    nlinarith [h00.1]
  have hhi : b' t j * s ^ 2 ≤ 1 := by
    rw [hs2, ← div_eq_mul_inv, div_le_one hMb]
    exact h00.2
  obtain ⟨hp, hle⟩ := hφ t hTt _ hlo hhi
  refine ⟨t, hTt, fun i => if i = k then c * a k else if i = j then s else 0, by rwa [hV], by rwa [hV], ?_⟩
  rw [hN, hV]
  have hge : |B| * |Φ| + 1 ≤ a' t k * (c * a k) + a' t j * s := by
    have h1 : c * (m * a k ^ 2) ≤ c * (a' t k * a k) := mul_le_mul_of_nonneg_left (ha t hTt k hkt) hc0.le
    have h2 : c * (m * a k ^ 2) = |B| * |Φ| + |a' t j| * s + 1 := by
      rw [hc]
      field_simp
    nlinarith [neg_abs_le (a' t j), mul_le_mul_of_nonneg_right (neg_abs_le (a' t j)) hs0.le,
      mul_le_mul_of_nonneg_right (le_abs_self (a' t j)) hs0.le]
  have hpos' : 0 < a' t k * (c * a k) + a' t j * s := lt_of_lt_of_le (by positivity) hge
  rw [abs_of_pos hpos', lt_div_iff₀ hp]
  calc B * φ t _ ≤ |B| * φ t _ := mul_le_mul_of_nonneg_right (le_abs_self B) hp.le
    _ ≤ |B| * |Φ| := mul_le_mul_of_nonneg_left (hle.trans (le_abs_self Φ)) (abs_nonneg B)
    _ < _ := by linarith

/-- (e) a diverging `S` or a support failure makes the step unbounded (the two cases above). -/
theorem step_unbounded {a b : ℕ → ℝ} {a' b' : ℕ → ℕ → ℝ} {φ : ℕ → ℝ → ℝ} {T : Set ℕ} {m mb M Φ : ℝ}
    (hm : 0 < m) (hmb : 0 < mb) (hM : 0 < M) (hb : ∀ k, 0 ≤ b k) (hT : ∀ n, ∃ t ∈ T, n ≤ t)
    (ha : ∀ t ∈ T, ∀ k < t, m * a k ^ 2 ≤ a' t k * a k)
    (hb' : ∀ t ∈ T, ∀ k < t, mb * b k ≤ b' t k ∧ b' t k ≤ M * b k)
    (hφ : ∀ t ∈ T, ∀ v, mb / M ≤ v → v ≤ 1 → 0 < φ t v ∧ φ t v ≤ Φ)
    (hS : (0 < b 0 ∧ ∀ B : ℝ, ∃ t, B < ∑ k ∈ range t, a k ^ 2 / b k) ∨ ∃ k j, a k ≠ 0 ∧ b k = 0 ∧ 0 < b j)
    (B : ℝ) :
    ∃ t ∈ T, ∃ x : ℕ → ℝ, mb / M ≤ ∑ k ∈ range t, b' t k * x k ^ 2 ∧ ∑ k ∈ range t, b' t k * x k ^ 2 ≤ 1 ∧
      B < |∑ k ∈ range t, a' t k * x k| / φ t (∑ k ∈ range t, b' t k * x k ^ 2) := by
  rcases hS with ⟨-, hS⟩ | ⟨k, j, hak, hbk, hbj⟩
  · exact step_unbounded_diverging hm hmb hM hb hT ha hb' hφ hS B
  · exact step_unbounded_support hm hmb hM hbj hT ha hb' hφ hak hbk B

/-- (f) monotone in the weights. -/
theorem stepSum_mono {t : ℕ} {a a' b b' : ℕ → ℝ} (ha : ∀ k < t, |a k| ≤ a' k) (hb' : ∀ k < t, 0 < b' k)
    (hbb : ∀ k < t, b' k ≤ b k) : ∑ k ∈ range t, a k ^ 2 / b k ≤ ∑ k ∈ range t, a' k ^ 2 / b' k :=
  sum_le_sum fun k hk => by
    have hk := mem_range.1 hk
    have h := abs_le.1 (ha k hk)
    exact div_le_div₀ (sq_nonneg _) (sq_le_sq' h.1 h.2) (hb' k hk) (hbb k hk)

theorem sqrt_sum_sq_add_le (s : Finset ℕ) (u v : ℕ → ℝ) {α : ℝ} (hα : 0 ≤ α) :
    Real.sqrt (∑ k ∈ s, (u k + α * v k) ^ 2) ≤ Real.sqrt (∑ k ∈ s, u k ^ 2) + α * Real.sqrt (∑ k ∈ s, v k ^ 2) := by
  have hU : 0 ≤ ∑ k ∈ s, u k ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  have hW : 0 ≤ ∑ k ∈ s, v k ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  have hX : ∑ k ∈ s, u k * v k ≤ Real.sqrt (∑ k ∈ s, u k ^ 2) * Real.sqrt (∑ k ∈ s, v k ^ 2) := by
    rw [← Real.sqrt_mul hU]
    exact (le_abs_self _).trans (Real.abs_le_sqrt (sum_mul_sq_le_sq_mul_sq _ _ _))
  have e : ∑ k ∈ s, (u k + α * v k) ^ 2
      = ∑ k ∈ s, u k ^ 2 + 2 * α * ∑ k ∈ s, u k * v k + α ^ 2 * ∑ k ∈ s, v k ^ 2 := by
    rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun k _ => by ring
  rw [Real.sqrt_le_left (add_nonneg (Real.sqrt_nonneg _) (mul_nonneg hα (Real.sqrt_nonneg _))), e]
  have h2 : (Real.sqrt (∑ k ∈ s, u k ^ 2) + α * Real.sqrt (∑ k ∈ s, v k ^ 2)) ^ 2
      = ∑ k ∈ s, u k ^ 2 + 2 * α * (Real.sqrt (∑ k ∈ s, u k ^ 2) * Real.sqrt (∑ k ∈ s, v k ^ 2))
        + α ^ 2 * ∑ k ∈ s, v k ^ 2 := by
    rw [← Real.sq_sqrt hU, ← Real.sq_sqrt hW]
    simp only [Real.sqrt_sq (Real.sqrt_nonneg _)]
    ring
  rw [h2]
  nlinarith [mul_le_mul_of_nonneg_left hX hα]

/-- (g) two numerator filters: Minkowski in `ℓ²` with weights `1/b`. -/
theorem sqrt_stepSum_add_le {t : ℕ} {a₁ a₂ b : ℕ → ℝ} {α : ℝ} (hb : ∀ k < t, 0 < b k) (hα : 0 ≤ α) :
    Real.sqrt (∑ k ∈ range t, (a₁ k + α * a₂ k) ^ 2 / b k)
      ≤ Real.sqrt (∑ k ∈ range t, a₁ k ^ 2 / b k) + α * Real.sqrt (∑ k ∈ range t, a₂ k ^ 2 / b k) := by
  have key : ∀ c : ℕ → ℝ, ∀ k ∈ range t, c k ^ 2 / b k = (c k / Real.sqrt (b k)) ^ 2 := fun c k hk => by
    rw [div_pow, Real.sq_sqrt (hb k (mem_range.1 hk)).le]
  have h1 : ∀ k ∈ range t, (a₁ k + α * a₂ k) ^ 2 / b k
      = (a₁ k / Real.sqrt (b k) + α * (a₂ k / Real.sqrt (b k))) ^ 2 := fun k hk => by
    rw [(key (fun k => a₁ k + α * a₂ k) k hk : _)]
    ring
  rw [sum_congr rfl h1, sum_congr rfl (key a₁), sum_congr rfl (key a₂)]
  exact sqrt_sum_sq_add_le _ (fun k => a₁ k / Real.sqrt (b k)) (fun k => a₂ k / Real.sqrt (b k)) hα

end TensorEngine.Rules.Actions
