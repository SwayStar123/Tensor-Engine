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

/-- (e) diverging `S = Σ aₖ²/bₖ`, numerators `a'ₜₖ aₖ ≥ m aₖ²` and denominators `0 ≤ b'ₜₖ ≤ M bₖ` (positive where `bₖ`
    is) at every lag: unbounded, on `x = l a/b` with `M l² S = 1`, which fixes the denominator and grows the numerator. -/
theorem step_unbounded_diverging {a b : ℕ → ℝ} {a' b' : ℕ → ℕ → ℝ} {m M ε₁ ε₂ e : ℝ} (hm : 0 < m) (hM : 0 < M)
    (hε₁ : 0 ≤ ε₁) (hε₂ : 0 ≤ ε₂) (he : 0 < e) (hb : ∀ k, 0 ≤ b k)
    (ha : ∀ t k, k < t → m * a k ^ 2 ≤ a' t k * a k)
    (hb' : ∀ t k, k < t → 0 ≤ b' t k ∧ b' t k ≤ M * b k) (hpos : ∀ t k, k < t → 0 < b k → 0 < b' t k)
    (hS : ∀ B : ℝ, ∃ t, B < ∑ k ∈ range t, a k ^ 2 / b k) (B : ℝ) :
    ∃ (t : ℕ) (x : ℕ → ℝ),
      B < |(∑ k ∈ range t, a' t k * x k) / ((∑ k ∈ range t, b' t k * x k ^ 2 + ε₁) ^ e + ε₂)| := by
  have hr : 0 < Real.sqrt M := Real.sqrt_pos.2 hM
  have hD1 : 0 < (1 + ε₁) ^ e + ε₂ :=
    add_pos_of_pos_of_nonneg (Real.rpow_pos_of_pos (by linarith) e) hε₂
  obtain ⟨t, ht⟩ := hS ((((|B| + 1) * ((1 + ε₁) ^ e + ε₂) * Real.sqrt M) / m) ^ 2)
  have hw : 0 < ((|B| + 1) * ((1 + ε₁) ^ e + ε₂) * Real.sqrt M) / m := by positivity
  have hS0 : 0 < ∑ k ∈ range t, a k ^ 2 / b k := lt_of_le_of_lt (sq_nonneg _) ht
  have hs := (Real.lt_sqrt hw.le).2 ht
  have hsS : Real.sqrt (∑ k ∈ range t, a k ^ 2 / b k) ^ 2 = ∑ k ∈ range t, a k ^ 2 / b k := Real.sq_sqrt hS0.le
  set S := ∑ k ∈ range t, a k ^ 2 / b k with hSdef
  set s := Real.sqrt S
  have hs0 : 0 < s := hw.trans hs
  have hms : (|B| + 1) * ((1 + ε₁) ^ e + ε₂) * Real.sqrt M < m * s := by
    rw [div_lt_iff₀ hm] at hs
    linarith
  obtain ⟨l, hl0, hl⟩ : ∃ l, 0 < l ∧ l = (s * Real.sqrt M)⁻¹ := ⟨_, by positivity, rfl⟩
  have hlS : M * l ^ 2 * S = 1 := by
    rw [← hsS, hl]
    have := Real.sq_sqrt hM.le
    field_simp
    nlinarith
  refine ⟨t, fun k => l * (a k / b k), ?_⟩
  have hN : l * m * S ≤ ∑ k ∈ range t, a' t k * (l * (a k / b k)) := by
    rw [hSdef, mul_sum]
    refine sum_le_sum fun k hk => ?_
    by_cases hbk : b k = 0
    · simp [hbk]
    · have hbp : 0 < b k := lt_of_le_of_ne (hb k) (Ne.symm hbk)
      have h := ha t k (mem_range.1 hk)
      have e1 : l * m * (a k ^ 2 / b k) = l * (m * a k ^ 2) / b k := by ring
      have e2 : a' t k * (l * (a k / b k)) = l * (a' t k * a k) / b k := by ring
      rw [e1, e2]
      gcongr
  have hV : ∑ k ∈ range t, b' t k * (l * (a k / b k)) ^ 2 ≤ 1 := by
    rw [← hlS, hSdef, mul_sum]
    refine sum_le_sum fun k hk => ?_
    by_cases hbk : b k = 0
    · simp [hbk]
    · calc b' t k * (l * (a k / b k)) ^ 2 ≤ M * b k * (l * (a k / b k)) ^ 2 :=
            mul_le_mul_of_nonneg_right (hb' t k (mem_range.1 hk)).2 (sq_nonneg _)
        _ = M * l ^ 2 * (a k ^ 2 / b k) := by field_simp
  have hVpos : 0 < ∑ k ∈ range t, b' t k * (l * (a k / b k)) ^ 2 := by
    obtain ⟨k, hk, hpk⟩ : ∃ k ∈ range t, 0 < a k ^ 2 / b k := by
      by_contra hn
      push Not at hn
      exact absurd (sum_nonpos hn) (not_le.2 hS0)
    have hbk : 0 < b k := by
      by_contra hn
      have : b k = 0 := le_antisymm (not_lt.1 hn) (hb k)
      simp [this] at hpk
    have hak : a k ≠ 0 := by
      intro h
      simp [h] at hpk
    have hx : l * (a k / b k) ≠ 0 := mul_ne_zero hl0.ne' (div_ne_zero hak hbk.ne')
    calc 0 < b' t k * (l * (a k / b k)) ^ 2 := mul_pos (hpos t k (mem_range.1 hk) hbk) (by positivity)
      _ ≤ _ := single_le_sum (f := fun k => b' t k * (l * (a k / b k)) ^ 2)
          (fun j hj => mul_nonneg (hb' t j (mem_range.1 hj)).1 (sq_nonneg _)) hk
  set N := ∑ k ∈ range t, a' t k * (l * (a k / b k))
  set V := ∑ k ∈ range t, b' t k * (l * (a k / b k)) ^ 2
  have hD : 0 < (V + ε₁) ^ e + ε₂ :=
    add_pos_of_pos_of_nonneg (Real.rpow_pos_of_pos (by linarith) e) hε₂
  have hDle : (V + ε₁) ^ e + ε₂ ≤ (1 + ε₁) ^ e + ε₂ := by
    have := Real.rpow_le_rpow (by linarith) (show V + ε₁ ≤ 1 + ε₁ by linarith) he.le
    linarith
  have hNm : m * s / Real.sqrt M ≤ N := by
    refine le_trans (le_of_eq ?_) hN
    rw [hl, ← hsS]
    field_simp
  have hNpos : 0 < N := lt_of_lt_of_le (by positivity) hNm
  rw [abs_of_pos (div_pos hNpos hD), lt_div_iff₀ hD]
  have h1 : |B| * ((1 + ε₁) ^ e + ε₂) < m * s / Real.sqrt M := by
    rw [lt_div_iff₀ hr]
    nlinarith [mul_pos hD1 hr, abs_nonneg B]
  calc B * ((V + ε₁) ^ e + ε₂) ≤ |B| * ((V + ε₁) ^ e + ε₂) := mul_le_mul_of_nonneg_right (le_abs_self B) hD.le
    _ ≤ |B| * ((1 + ε₁) ^ e + ε₂) := mul_le_mul_of_nonneg_left hDle (abs_nonneg B)
    _ < N := h1.trans_le hNm

/-- (e) a support failure `aₖ ≠ 0 = bₖ` (`bⱼ > 0` somewhere): unbounded, on a large `x` at the unsupported lag `k` and
    `x = 1` at the supported lag `j`, whose denominator stays fixed and positive even at `ε = 0`. -/
theorem step_unbounded_support {a b : ℕ → ℝ} {a' b' : ℕ → ℕ → ℝ} {m M ε₁ ε₂ e : ℝ} {K k j : ℕ} (hm : 0 < m)
    (hε₁ : 0 ≤ ε₁) (hε₂ : 0 ≤ ε₂) (ha : ∀ t k, K ≤ k → k < t → m * a k ^ 2 ≤ a' t k * a k)
    (hb' : ∀ t k, k < t → 0 ≤ b' t k ∧ b' t k ≤ M * b k) (hpos : ∀ t k, k < t → 0 < b k → 0 < b' t k)
    (hK : K ≤ k) (hak : a k ≠ 0) (hbk : b k = 0) (hj : 0 < b j) (B : ℝ) :
    ∃ (t : ℕ) (x : ℕ → ℝ),
      B < |(∑ i ∈ range t, a' t i * x i) / ((∑ i ∈ range t, b' t i * x i ^ 2 + ε₁) ^ e + ε₂)| := by
  have hkj : k ≠ j := by
    rintro rfl
    linarith
  have hkt : k < max k j + 1 := by omega
  have hjt : j < max k j + 1 := by omega
  set t := max k j + 1
  have hb'k : b' t k = 0 := le_antisymm (by simpa [hbk] using (hb' t k hkt).2) (hb' t k hkt).1
  have hβ : 0 < b' t j := hpos t j hjt hj
  have hD : 0 < (b' t j + ε₁) ^ e + ε₂ :=
    add_pos_of_pos_of_nonneg (Real.rpow_pos_of_pos (by linarith) e) hε₂
  have hak2 : 0 < m * a k ^ 2 := mul_pos hm (by positivity)
  set c := (|B| * ((b' t j + ε₁) ^ e + ε₂) + |a' t j| + 1) / (m * a k ^ 2) with hc
  have hc0 : 0 < c := by positivity
  refine ⟨t, fun i => if i = k then c * a k else if i = j then 1 else 0, ?_⟩
  have hN : ∑ i ∈ range t, a' t i * (if i = k then c * a k else if i = j then 1 else 0)
      = a' t k * (c * a k) + a' t j := by
    rw [sum_eq_add_of_mem k j (mem_range.2 hkt) (mem_range.2 hjt) hkj]
    · simp [hkj.symm]
    · intro i _ hi
      simp [hi.1, hi.2]
  have hV : ∑ i ∈ range t, b' t i * (if i = k then c * a k else if i = j then 1 else 0) ^ 2 = b' t j := by
    rw [sum_eq_add_of_mem k j (mem_range.2 hkt) (mem_range.2 hjt) hkj]
    · simp [hkj.symm, hb'k]
    · intro i _ hi
      simp [hi.1, hi.2]
  rw [hN, hV]
  have hge : |B| * ((b' t j + ε₁) ^ e + ε₂) + 1 ≤ a' t k * (c * a k) + a' t j := by
    have h1 : c * (m * a k ^ 2) ≤ c * (a' t k * a k) := mul_le_mul_of_nonneg_left (ha t k hK hkt) hc0.le
    have h2 : c * (m * a k ^ 2) = |B| * ((b' t j + ε₁) ^ e + ε₂) + |a' t j| + 1 := by
      rw [hc]
      field_simp
    nlinarith [neg_abs_le (a' t j)]
  have hpos' : 0 < a' t k * (c * a k) + a' t j := lt_of_lt_of_le (by positivity) hge
  rw [abs_of_pos (div_pos hpos' hD), lt_div_iff₀ hD]
  nlinarith [le_abs_self B, mul_le_mul_of_nonneg_right (le_abs_self B) hD.le]

/-- (e) the lags below `K` set aside: a diverging tail or a support failure past `K` makes the step unbounded. -/
theorem step_unbounded {a b : ℕ → ℝ} {a' b' : ℕ → ℕ → ℝ} {m M ε₁ ε₂ e : ℝ} {K : ℕ} (hm : 0 < m) (hM : 0 < M)
    (hε₁ : 0 ≤ ε₁) (hε₂ : 0 ≤ ε₂) (he : 0 < e) (hb : ∀ k, 0 ≤ b k) (ha : ∀ t k, K ≤ k → k < t → m * a k ^ 2 ≤ a' t k * a k)
    (hb' : ∀ t k, k < t → 0 ≤ b' t k ∧ b' t k ≤ M * b k) (hpos : ∀ t k, k < t → 0 < b k → 0 < b' t k)
    (hS : (∀ B : ℝ, ∃ t, B < ∑ k ∈ range t, a k ^ 2 / b k) ∨ ∃ k j, K ≤ k ∧ a k ≠ 0 ∧ b k = 0 ∧ 0 < b j) (B : ℝ) :
    ∃ (t : ℕ) (x : ℕ → ℝ),
      B < |(∑ k ∈ range t, a' t k * x k) / ((∑ k ∈ range t, b' t k * x k ^ 2 + ε₁) ^ e + ε₂)| := by
  rcases hS with hS | ⟨k, j, hK, hak, hbk, hj⟩
  · have hnn : ∀ k, 0 ≤ a k ^ 2 / b k := fun k => div_nonneg (sq_nonneg _) (hb k)
    refine step_unbounded_diverging (a := fun k => if K ≤ k then a k else 0) hm hM hε₁ hε₂ he hb
      (fun t k hk => ?_) hb' hpos (fun B' => ?_) B
    · by_cases h : K ≤ k
      · simpa [h] using ha t k h hk
      · simp [h]
    · obtain ⟨t, ht⟩ := hS (B' + ∑ k ∈ range K, a k ^ 2 / b k)
      refine ⟨t, ?_⟩
      have hsplit : ∑ k ∈ range t, a k ^ 2 / b k
          = ∑ k ∈ range t, (if K ≤ k then a k else 0) ^ 2 / b k
            + ∑ k ∈ (range t).filter (· < K), a k ^ 2 / b k := by
        rw [sum_filter, ← sum_add_distrib]
        refine sum_congr rfl fun k _ => ?_
        by_cases h : K ≤ k
        · simp [h, not_lt.2 h]
        · simp [h, lt_of_not_ge h]
      have hle : ∑ k ∈ (range t).filter (· < K), a k ^ 2 / b k ≤ ∑ k ∈ range K, a k ^ 2 / b k :=
        sum_le_sum_of_subset_of_nonneg (fun k hk => mem_range.2 (by simpa using (mem_filter.1 hk).2))
          fun k _ _ => hnn k
      linarith
  · exact step_unbounded_support hm hε₁ hε₂ ha hb' hpos hK hak hbk hj B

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
