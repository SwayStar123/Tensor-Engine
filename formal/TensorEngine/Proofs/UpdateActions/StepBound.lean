/- Claim `step_bound` (claims.STEP_BOUND): a step dividing a linear filter of the gradients by a power of a running
   second moment is bounded by the Cauchy-Schwarz constant sqrt(Σ a_k²/b_k), sharply, and the eps placements, Hölder,
   the refusal's witnesses, monotonicity, Minkowski and the bias-corrected witnesses follow. -/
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

/-- (e) a support failure gives unbounded steps. -/
theorem step_unbounded_support {t k : ℕ} {a b : ℕ → ℝ} {ε : ℝ} (M : ℝ) (hk : k < t) (ha : a k ≠ 0) (hb : b k = 0)
    (hε : 0 < ε) :
    ∃ x : ℕ → ℝ, M < |(∑ j ∈ range t, a j * x j) / (Real.sqrt (∑ j ∈ range t, b j * x j ^ 2) + ε)| := by
  refine ⟨fun j => if j = k then (|M| + 1) * ε / a k else 0, ?_⟩
  have hN : ∑ j ∈ range t, a j * (if j = k then (|M| + 1) * ε / a k else 0) = (|M| + 1) * ε := by
    rw [sum_eq_single k]
    · simp [mul_div_cancel₀ _ ha]
    · intro j _ hj
      simp [hj]
    · intro h
      exact absurd (mem_range.2 hk) h
  have hV : ∑ j ∈ range t, b j * (if j = k then (|M| + 1) * ε / a k else 0) ^ 2 = 0 := by
    refine sum_eq_zero fun j _ => ?_
    by_cases hj : j = k
    · subst hj
      simp [hb]
    · simp [hj]
  rw [hN, hV, Real.sqrt_zero, zero_add, mul_div_cancel_right₀ _ hε.ne', abs_of_pos (by positivity)]
  linarith [le_abs_self M]

/-- (e) a diverging sum gives unbounded steps, on `x = λ a/b` with `λ` large. -/
theorem step_unbounded_sum {a b : ℕ → ℝ} {ε : ℝ} (hb : ∀ k, 0 ≤ b k) (hε : 0 ≤ ε)
    (hS : ∀ M : ℝ, ∃ t, M < ∑ k ∈ range t, a k ^ 2 / b k) (M : ℝ) :
    ∃ (t : ℕ) (x : ℕ → ℝ),
      M < |(∑ k ∈ range t, a k * x k) / (Real.sqrt (∑ k ∈ range t, b k * x k ^ 2) + ε)| := by
  obtain ⟨t, ht⟩ := hS ((|M| + 1) ^ 2)
  have hc : 0 < |M| + 1 := by positivity
  have hS0 : 0 < ∑ k ∈ range t, a k ^ 2 / b k := lt_of_le_of_lt (sq_nonneg _) ht
  have hs : |M| + 1 < Real.sqrt (∑ k ∈ range t, a k ^ 2 / b k) := (Real.lt_sqrt hc.le).2 ht
  have hsS : Real.sqrt (∑ k ∈ range t, a k ^ 2 / b k) ^ 2 = ∑ k ∈ range t, a k ^ 2 / b k := Real.sq_sqrt hS0.le
  set S := ∑ k ∈ range t, a k ^ 2 / b k with hS'
  set s := Real.sqrt S
  have hd : 0 < s * (s - (|M| + 1)) := mul_pos (hc.trans hs) (by linarith)
  obtain ⟨l, hl0, hl⟩ : ∃ l, 0 < l ∧ l * (s * (s - (|M| + 1))) = (|M| + 1) * ε + 1 :=
    ⟨((|M| + 1) * ε + 1) / (s * (s - (|M| + 1))), by positivity, div_mul_cancel₀ _ hd.ne'⟩
  refine ⟨t, fun k => l * (a k / b k), ?_⟩
  have hN : ∑ k ∈ range t, a k * (l * (a k / b k)) = l * S := by
    rw [hS', mul_sum]
    exact sum_congr rfl fun k _ => by ring
  have hV : ∑ k ∈ range t, b k * (l * (a k / b k)) ^ 2 = l ^ 2 * S := by
    rw [hS', mul_sum]
    refine sum_congr rfl fun k _ => ?_
    by_cases hbk : b k = 0
    · simp [hbk]
    · field_simp
  rw [hN, hV, Real.sqrt_mul (sq_nonneg l), Real.sqrt_sq hl0.le]
  have hpos : 0 < l * s + ε := by nlinarith [hc.trans hs]
  have : |M| + 1 < l * S / (l * s + ε) := by
    rw [lt_div_iff₀ hpos, ← hsS]
    nlinarith
  exact lt_of_le_of_lt (by linarith [le_abs_self M]) (this.trans_le (le_abs_self _))

/-- (i) per-step factors in [m, M] on the numerator and the root second moment keep an unbounded step unbounded. -/
theorem step_unbounded_scaled {a b c e : ℕ → ℝ} {m M ε : ℝ} (hm : 0 < m) (hM : 1 ≤ M) (hε : 0 ≤ ε)
    (hc : ∀ t, m ≤ c t ∧ c t ≤ M) (he : ∀ t, m ≤ e t ∧ e t ≤ M)
    (hS : ∀ B : ℝ, ∃ (t : ℕ) (x : ℕ → ℝ),
      B < |(∑ k ∈ range t, a k * x k) / (Real.sqrt (∑ k ∈ range t, b k * x k ^ 2) + ε)|) (B : ℝ) :
    ∃ (t : ℕ) (x : ℕ → ℝ),
      B < |c t * (∑ k ∈ range t, a k * x k) / (e t * Real.sqrt (∑ k ∈ range t, b k * x k ^ 2) + ε)| := by
  have hM0 : 0 < M := by linarith
  obtain ⟨t, x, h⟩ := hS ((|B| + 1) * M / m)
  refine ⟨t, x, ?_⟩
  set N := ∑ k ∈ range t, a k * x k
  set R := Real.sqrt (∑ k ∈ range t, b k * x k ^ 2)
  have hR : 0 ≤ R := Real.sqrt_nonneg _
  have hw : 0 < (|B| + 1) * M / m := by positivity
  have hP : 0 < R + ε := by
    by_contra hn
    have : R + ε = 0 := le_antisymm (not_lt.1 hn) (by linarith)
    rw [this, div_zero, abs_zero] at h
    linarith
  have hem : 0 < e t := hm.trans_le (he t).1
  have hQ : 0 < e t * R + ε := by
    by_contra hn
    nlinarith [mul_nonneg hem.le hR, mul_le_mul_of_nonneg_right (he t).1 hR]
  rw [abs_div, abs_of_pos hP, lt_div_iff₀ hP, div_mul_eq_mul_div, div_lt_iff₀ hm] at h
  rw [abs_div, abs_of_pos hQ, lt_div_iff₀ hQ, abs_mul, abs_of_pos (hm.trans_le (hc t).1)]
  have hQP : e t * R + ε ≤ M * (R + ε) := by nlinarith [mul_le_mul_of_nonneg_right (he t).2 hR]
  have h1 : B * (e t * R + ε) ≤ |B| * (M * (R + ε)) :=
    calc B * (e t * R + ε) ≤ |B| * (e t * R + ε) := mul_le_mul_of_nonneg_right (le_abs_self B) hQ.le
      _ ≤ |B| * (M * (R + ε)) := mul_le_mul_of_nonneg_left hQP (abs_nonneg B)
  have h3 : m * |N| ≤ c t * |N| := mul_le_mul_of_nonneg_right (hc t).1 (abs_nonneg N)
  nlinarith [mul_pos hM0 hP]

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
