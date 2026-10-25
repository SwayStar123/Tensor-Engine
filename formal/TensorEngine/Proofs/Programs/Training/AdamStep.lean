/- Closed-form lemmas for the attained-step-magnitude assumption (`ATTAINED_STEP_MAGNITUDE`,
   `docs/research/gain_cotangent_nondegeneracy.md` §4) about abstract Adam sequences (u = m̂/(√v̂ + ε)): step-1
   magnitude (`adam_first_step_magnitude`), `v̂ ≤ G²` (`adam_second_moment_le`), bias-corrected momentum as a convex step
   (`adam_momentum_hat_step` and its weights) and the later-step pairing under the cone and persistence conditions
   (`adam_late_pairing`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Pow.Real

open Finset

noncomputable section

namespace TensorEngine.Programs.Training

/-- Pointwise: |g|/(|g|+ε) ≥ ½ min(|g|/ε, 1). -/
lemma adam_ratio_ge_half_min (g ε : ℝ) (hε : 0 < ε) : (1 / 2) * min (|g| / ε) 1 ≤ |g| / (|g| + ε) := by
  have h0 := abs_nonneg g
  rw [le_div_iff₀ (by positivity)]
  rcases le_total (|g| / ε) 1 with h | h
  · rw [min_eq_left h, div_le_one hε] at *
    have : |g| / ε * ε = |g| := div_mul_cancel₀ _ hε.ne'
    nlinarith [mul_nonneg (div_nonneg h0 hε.le) h0, div_nonneg h0 hε.le]
  · rw [min_eq_right h]
    rw [one_le_div hε] at h
    linarith

/-- Step 1 (ε-damped) attains a fixed fraction of its sign size, weighted by w with ∑ w = 1. -/
theorem adam_first_step_magnitude {n : ℕ} (w g : Fin n → ℝ) (ε : ℝ) (hε : 0 < ε) (hw : ∀ j, 0 ≤ w j)
    (hw1 : ∑ j, w j = 1) :
    (1 / 4) * (∑ j, w j * min (|g j| / ε) 1) ^ 2 ≤ ∑ j, w j * (g j / (|g j| + ε)) ^ 2 := by
  set m : Fin n → ℝ := fun j => min (|g j| / ε) 1 with hm
  have hpt : ∀ j, (1 / 4) * m j ^ 2 ≤ (g j / (|g j| + ε)) ^ 2 := by
    intro j
    have h := adam_ratio_ge_half_min (g j) ε hε
    have hm0 : 0 ≤ m j := le_min (div_nonneg (abs_nonneg _) hε.le) zero_le_one
    have : (g j / (|g j| + ε)) ^ 2 = (|g j| / (|g j| + ε)) ^ 2 := by rw [div_pow, div_pow, sq_abs]
    rw [this]
    nlinarith [mul_nonneg hm0 hm0, mul_self_le_mul_self (by positivity) h]
  have hjensen : (∑ j, w j * m j) ^ 2 ≤ ∑ j, w j * m j ^ 2 := by
    set c := ∑ j, w j * m j
    have h0 : 0 ≤ ∑ j, w j * (m j - c) ^ 2 := sum_nonneg fun j _ => mul_nonneg (hw j) (sq_nonneg _)
    have : ∑ j, w j * (m j - c) ^ 2 = ∑ j, w j * m j ^ 2 - 2 * c * c + c ^ 2 * ∑ j, w j := by
      have e : ∀ j, w j * (m j - c) ^ 2 = w j * m j ^ 2 - 2 * c * (w j * m j) + c ^ 2 * w j := fun j => by ring
      simp only [e, sum_add_distrib, sum_sub_distrib, ← mul_sum]
      rw [show ∑ i, w i * m i = c from rfl]
    rw [hw1] at this
    nlinarith
  calc (1 / 4) * (∑ j, w j * m j) ^ 2 ≤ (1 / 4) * ∑ j, w j * m j ^ 2 := by linarith
    _ = ∑ j, w j * ((1 / 4) * m j ^ 2) := by rw [mul_sum]; exact sum_congr rfl fun j _ => by ring
    _ ≤ _ := sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hpt j) (hw j)

/-- The bias-corrected second moment is at most the running max: v̂ = V/(1-β₂^(t+1)) ≤ G². -/
theorem adam_second_moment_le (β₂ : ℝ) (h0 : 0 < β₂) (h1 : β₂ < 1) (V g : ℕ → ℝ) (G : ℝ) (t : ℕ)
    (hV0 : V 0 = 0) (hV : ∀ s, V (s + 1) = β₂ * V s + (1 - β₂) * g s ^ 2) (hG : ∀ s ≤ t, |g s| ≤ G) :
    Real.sqrt (V (t + 1) / (1 - β₂ ^ (t + 1))) ≤ G := by
  have hind : ∀ k ≤ t + 1, V k ≤ (1 - β₂ ^ k) * G ^ 2 := by
    intro k
    induction k with
    | zero => intro _; simp [hV0]
    | succ k ih =>
      intro hk
      have hgk : g k ^ 2 ≤ G ^ 2 := sq_le_sq' (by linarith [hG k (by omega), neg_abs_le (g k), abs_nonneg (g k)])
          (le_trans (le_abs_self _) (hG k (by omega)))
      rw [hV k, pow_succ β₂ k]
      have := ih (by omega)
      nlinarith [mul_le_mul_of_nonneg_left this h0.le, mul_le_mul_of_nonneg_left hgk (sub_nonneg.2 h1.le)]
  have hpos : 0 < 1 - β₂ ^ (t + 1) := sub_pos.2 (pow_lt_one₀ h0.le h1 (by omega))
  have hG0 : 0 ≤ G := le_trans (abs_nonneg _) (hG 0 (Nat.zero_le _))
  calc Real.sqrt (V (t + 1) / (1 - β₂ ^ (t + 1))) ≤ Real.sqrt (G ^ 2) := by
        apply Real.sqrt_le_sqrt
        rw [div_le_iff₀ hpos]
        linarith [hind (t + 1) le_rfl]
    _ = G := Real.sqrt_sq hG0

/-- Later-step pairing: under the cone and persistence conditions, the step pairs with g at least
θ κ ρ a ∑|g|. -/
theorem adam_late_pairing {n : ℕ} (g mprev G D : Fin n → ℝ) (ε a b θ κ ρ : ℝ) (hD : ∀ j, 0 < D j)
    (hDG : ∀ j, D j ≤ G j + ε) (ha : 0 ≤ a) (hθ : 0 ≤ θ) (hκ : 0 ≤ κ)
    (hcone : -(1 - θ) * a * ∑ j, g j ^ 2 / D j ≤ b * ∑ j, g j * mprev j / D j)
    (hpers : ρ * ∑ j, |g j| ≤ ∑ j ∈ univ.filter (fun j => κ * (G j + ε) ≤ |g j|), |g j|) :
    θ * κ * ρ * a * ∑ j, |g j| ≤ ∑ j, g j * ((a * g j + b * mprev j) / D j) := by
  have hid : ∑ j, g j * ((a * g j + b * mprev j) / D j)
      = a * ∑ j, g j ^ 2 / D j + b * ∑ j, g j * mprev j / D j := by
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun j _ => by ring
  have hfilt : κ * ∑ j ∈ univ.filter (fun j => κ * (G j + ε) ≤ |g j|), |g j| ≤ ∑ j, g j ^ 2 / D j := by
    rw [mul_sum]
    calc ∑ j ∈ univ.filter (fun j => κ * (G j + ε) ≤ |g j|), κ * |g j|
        ≤ ∑ j ∈ univ.filter (fun j => κ * (G j + ε) ≤ |g j|), g j ^ 2 / D j := by
          apply sum_le_sum
          intro j hj
          have hj' := (mem_filter.1 hj).2
          rw [le_div_iff₀ (hD j), ← sq_abs (g j), sq]
          have := mul_le_mul_of_nonneg_left (hDG j) hκ
          nlinarith [abs_nonneg (g j),
            mul_le_mul_of_nonneg_left (hj'.trans' (mul_le_mul_of_nonneg_left (hDG j) hκ)) (abs_nonneg (g j))]
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (filter_subset _ _)
          (fun j _ _ => div_nonneg (sq_nonneg _) (hD j).le)
  have hS : 0 ≤ ∑ j, g j ^ 2 / D j := sum_nonneg fun j _ => div_nonneg (sq_nonneg _) (hD j).le
  rw [hid]
  have h1 : θ * a * ∑ j, g j ^ 2 / D j ≤ a * ∑ j, g j ^ 2 / D j + b * ∑ j, g j * mprev j / D j := by
    nlinarith
  have h2 : θ * a * (κ * (ρ * ∑ j, |g j|)) ≤ θ * a * ∑ j, g j ^ 2 / D j := by
    apply mul_le_mul_of_nonneg_left _ (mul_nonneg hθ ha)
    calc κ * (ρ * ∑ j, |g j|) ≤ κ * ∑ j ∈ univ.filter (fun j => κ * (G j + ε) ≤ |g j|), |g j| :=
          mul_le_mul_of_nonneg_left hpers hκ
      _ ≤ _ := hfilt
  nlinarith

/-- Bias-corrected momentum is the step `m̂ₖ₊₁ = a gₖ + b m̂ₖ` with the explicit weights `a`, `b`. -/
theorem adam_momentum_hat_step (β₁ : ℝ) (h0 : 0 ≤ β₁) (h1 : β₁ < 1) (m g : ℕ → ℝ) (hm0 : m 0 = 0)
    (hm : ∀ s, m (s + 1) = β₁ * m s + (1 - β₁) * g s) (k : ℕ) :
    m (k + 1) / (1 - β₁ ^ (k + 1)) = (1 - β₁) / (1 - β₁ ^ (k + 1)) * g k +
      β₁ * (1 - β₁ ^ k) / (1 - β₁ ^ (k + 1)) * (m k / (1 - β₁ ^ k)) := by
  have hp : 0 < 1 - β₁ ^ (k + 1) := sub_pos.2 (pow_lt_one₀ h0 h1 (by omega))
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp only [hm0, hm, zero_add, pow_zero, sub_self, mul_zero, zero_div, pow_one, mul_zero]
    ring
  · have hq : 1 - β₁ ^ k ≠ 0 := (sub_pos.2 (pow_lt_one₀ h0 h1 hk.ne')).ne'
    rw [hm k]
    field_simp
    ring

/-- The two weights of `adam_momentum_hat_step` sum to 1. -/
theorem adam_momentum_hat_weights_sum (β₁ : ℝ) (h0 : 0 ≤ β₁) (h1 : β₁ < 1) (k : ℕ) :
    (1 - β₁) / (1 - β₁ ^ (k + 1)) + β₁ * (1 - β₁ ^ k) / (1 - β₁ ^ (k + 1)) = 1 := by
  have hp : 0 < 1 - β₁ ^ (k + 1) := sub_pos.2 (pow_lt_one₀ h0 h1 (by omega))
  field_simp
  ring

/-- The weight of the new gradient in `adam_momentum_hat_step` is at least `1 - β₁`. -/
theorem adam_momentum_hat_weight_ge (β₁ : ℝ) (h0 : 0 ≤ β₁) (h1 : β₁ < 1) (k : ℕ) :
    1 - β₁ ≤ (1 - β₁) / (1 - β₁ ^ (k + 1)) := by
  have hp : 0 < 1 - β₁ ^ (k + 1) := sub_pos.2 (pow_lt_one₀ h0 h1 (by omega))
  have hp' : 0 ≤ β₁ ^ (k + 1) := pow_nonneg h0 _
  rw [le_div_iff₀ hp]
  nlinarith [sub_pos.2 h1]
