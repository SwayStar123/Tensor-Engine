/- Proofs for `tensor_engine/claims/adam_sde_variants.py`: the AdamSde claims for numerator rows of any sum, by
   rescaling the unit-sum ones (`Proofs/AdamSde.lean`), and AdEMAMix's rows: Adam's at (β1, β2) plus α (1 − β3^t) times
   Adam's at (β3, β2), with Λ bounded by Minkowski. -/
import TensorEngine.Generated.AdamSdeVariants
import TensorEngine.Proofs.AdamSde

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open AdamSde

namespace AdamSde

/-- AdEMAMix's row: the bias-corrected β1 row plus α (1 − β3^(t+1)) times the bias-corrected β3 row, whose product is
    the uncorrected slow EMA's weight (1 − β3) β3^(t−k). -/
lemma mixture_row (b1 : ℝ) {b3 : ℝ} (α : ℝ) (hb30 : 0 ≤ b3) (hb31 : b3 < 1) {K : ℕ} (t k : Fin K) :
    (if k ≤ t then Ops.emaWeight b1 ((t : ℕ) + 1) ((k : ℕ) + 1) + α * ((1 - b3) * b3 ^ ((t : ℕ) - (k : ℕ)))
      else 0) = emaRow b1 t k + α * (1 - b3 ^ ((t : ℕ) + 1)) * emaRow b3 t k := by
  unfold emaRow
  split_ifs
  · have hne : 1 - b3 ^ ((t : ℕ) + 1) ≠ 0 := by linarith [pow_lt_one₀ hb30 hb31 (by omega : (t : ℕ) + 1 ≠ 0)]
    simp only [Ops.emaWeight, Nat.add_sub_add_right]
    field_simp
  · simp

/-- Minkowski for the weighted sums Σ x²/c (c ≥ 0): √(Σ (x + y)²/c) ≤ √(Σ x²/c) + √(Σ y²/c). -/
lemma sqrt_sum_sq_div_add_le {n : ℕ} (x y c : Fin n → ℝ) (hc : ∀ k, 0 ≤ c k) :
    Real.sqrt (∑ k, (x k + y k) ^ 2 / c k) ≤
      Real.sqrt (∑ k, x k ^ 2 / c k) + Real.sqrt (∑ k, y k ^ 2 / c k) := by
  have hsq : ∀ z : Fin n → ℝ, ∀ k, z k ^ 2 / c k = (z k / Real.sqrt (c k)) ^ 2 := fun z k => by
    rw [div_pow, Real.sq_sqrt (hc k)]
  set v : Fin n → ℝ := fun k => x k / Real.sqrt (c k)
  set w : Fin n → ℝ := fun k => y k / Real.sqrt (c k)
  have hexp : ∑ k, (x k + y k) ^ 2 / c k = ∑ k, v k ^ 2 + 2 * ∑ k, v k * w k + ∑ k, w k ^ 2 := by
    have h : ∀ k, (x k + y k) ^ 2 / c k = v k ^ 2 + 2 * (v k * w k) + w k ^ 2 := fun k => by
      rw [hsq (fun k => x k + y k) k, add_div]
      ring
    simp only [h, Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [hexp, Finset.sum_congr rfl fun k _ => hsq x k, Finset.sum_congr rfl fun k _ => hsq y k]
  set P := ∑ k, v k ^ 2
  set Q := ∑ k, w k ^ 2
  have hP : 0 ≤ P := Finset.sum_nonneg fun k _ => sq_nonneg _
  have hQ : 0 ≤ Q := Finset.sum_nonneg fun k _ => sq_nonneg _
  have hcs : ∑ k, v k * w k ≤ Real.sqrt P * Real.sqrt Q := by
    rw [← Real.sqrt_mul hP]
    exact (le_abs_self _).trans (Real.abs_le_sqrt (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ v w))
  rw [← Real.sqrt_sq (by positivity : 0 ≤ Real.sqrt P + Real.sqrt Q)]
  refine Real.sqrt_le_sqrt ?_
  nlinarith [Real.sq_sqrt hP, Real.sq_sqrt hQ]

end AdamSde

theorem adam_sde_mixture_tie_identity_holds : adam_sde_mixture_tie_identity := by
  intro K b1 b2 b3 α f s e ξ hb10 hb11 hb20 hb21 hb30 hb31 hα hs a c
  have ha : ∀ t k, a t k = emaRow b1 t k + α * (1 - b3 ^ ((t : ℕ) + 1)) * emaRow b3 t k := fun t k =>
    mixture_row b1 α hb30 hb31 t k
  have hβ : ∀ t : Fin K, 0 ≤ α * (1 - b3 ^ ((t : ℕ) + 1)) := fun t =>
    mul_nonneg hα (by linarith [pow_le_one₀ hb30 hb31.le (n := (t : ℕ) + 1)])
  refine ⟨fun t k => ?_, fun t => ?_, emaRow_nonneg hb20 hb21, sum_emaRow hb20 hb21, fun hb2 t k h => ?_,
    fun t => ?_⟩
  · rw [ha]
    exact add_nonneg (emaRow_nonneg hb10 hb11 t k) (mul_nonneg (hβ t) (emaRow_nonneg hb30 hb31 t k))
  · simp only [ha, Finset.sum_add_distrib, ← Finset.mul_sum, sum_emaRow hb10 hb11, sum_emaRow hb30 hb31, mul_one]
  · rw [ha, emaRow_eq_zero hb2 hb21 t k h, emaRow_eq_zero (b1 := b3) hb2 hb21 t k h]
    ring
  · have hfast : Ops.adamUpdate b1 b2 (e * s) (fun j => f + s * ξ j) ((t : ℕ) + 1) =
        (∑ k, emaRow b1 t k * (f / s + ξ ((k : ℕ) + 1))) /
          (Real.sqrt (∑ k, emaRow b2 t k * (f / s + ξ ((k : ℕ) + 1)) ^ 2) + e) :=
      (adam_sde_executed_tie_identity_holds K b1 b2 f s e ξ hb10 hb11 hb20 hb21 hs).2.2.2.2.2 t
    have hslow : Ops.adamUpdate b3 b2 (e * s) (fun j => f + s * ξ j) ((t : ℕ) + 1) =
        (∑ k, emaRow b3 t k * (f / s + ξ ((k : ℕ) + 1))) /
          (Real.sqrt (∑ k, emaRow b2 t k * (f / s + ξ ((k : ℕ) + 1)) ^ 2) + e) :=
      (adam_sde_executed_tie_identity_holds K b3 b2 f s e ξ hb30 hb31 hb20 hb21 hs).2.2.2.2.2 t
    show _ = (∑ k, a t k * (f / s + ξ ((k : ℕ) + 1))) /
      (Real.sqrt (∑ k, emaRow b2 t k * (f / s + ξ ((k : ℕ) + 1)) ^ 2) + e)
    rw [hfast, hslow, ← mul_div_assoc, ← add_div, Finset.mul_sum, ← Finset.sum_add_distrib]
    congr 1
    exact Finset.sum_congr rfl fun k _ => by rw [ha]; ring

theorem adam_sde_scaled_susceptibility_bounds_identity_holds : adam_sde_scaled_susceptibility_bounds_identity := by
  intro Ω _ _ n ξ a c e hind hlaw he ha0 hc0 hc J
  set I : Fin n → ℝ := fun k => ∫ x, x k ^ 2 / (Real.sqrt (∑ l, c l * x l ^ 2) + e) ∂γ n
  have hJ : J = ∑ k, a k * I k := Finset.sum_congr rfl fun k _ => by
    congr 1
    exact integral_vec hind hlaw (F := fun x => x k ^ 2 / (Real.sqrt (∑ l, c l * x l ^ 2) + e)) (by fun_prop)
  have hb := fun k => suscept_bounds c hc0 hc he k
  rw [hJ]
  refine ⟨Finset.sum_le_sum fun k _ => ?_, ?_, ?_, fun hac => ?_⟩
  · rw [div_eq_mul_one_div]
    exact mul_le_mul_of_nonneg_left (hb k).1 (ha0 k)
  · rw [Finset.sum_div]
    refine Finset.sum_le_sum fun k _ => ?_
    rw [div_eq_mul_one_div]
    exact mul_le_mul_of_nonneg_left (hb k).2.1 (ha0 k)
  · have hs : ∑ k, a k * I k - (∑ k, a k) / (1 + e) = ∑ k, a k * (I k - 1 / (1 + e)) := by
      simp only [mul_sub, Finset.sum_sub_distrib, Finset.sum_div, mul_one_div]
    rw [hs, Finset.sum_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => ?_)
    rw [abs_mul, abs_of_nonneg (ha0 k)]
    exact mul_le_mul_of_nonneg_left (hb k).2.2 (ha0 k)
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    by_cases hk : c k = 0
    · simp [hac k hk, hk]
    · calc a k * I k ≤ a k * (Real.sqrt (2 / Real.pi) / Real.sqrt (c k)) :=
            mul_le_mul_of_nonneg_left (suscept_upper c hc0 he (lt_of_le_of_ne (hc0 k) (Ne.symm hk))) (ha0 k)
        _ = Real.sqrt (2 / Real.pi) * (a k / Real.sqrt (c k)) := by ring

theorem adam_sde_scaled_linear_response_identity_holds : adam_sde_scaled_linear_response_identity := by
  intro Ω _ _ n ξ a c e hind hlaw he hc0 hac hA hc u J r
  set A := ∑ k, a k
  set a' : Fin n → ℝ := fun k => a k / A
  have ha' : ∑ k, a' k = 1 := by
    simp only [a', ← Finset.sum_div]
    exact div_self hA.ne'
  have hac' : ∀ k, c k = 0 → a' k = 0 := fun k h => by simp [a', hac k h]
  have h : |(∫ ω, (∑ k, a' k * (r + ξ k ω)) / (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e)) -
      (∑ k, a' k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e)) * r| ≤
      (1 + 2 * Real.sqrt (∑ k, a' k ^ 2 / c k)) / e ^ 2 * r ^ 2 :=
    adam_sde_linear_response_identity_holds n ξ a' c e hind hlaw he hc0 hac' ha' hc r
  have hscale : ∀ z : Fin n → ℝ, ∑ k, a k * z k = A * ∑ k, a' k * z k := fun z => by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by simp only [a']; field_simp
  have hu : (fun ω => u r ω) = fun ω =>
      A * ((∑ k, a' k * (r + ξ k ω)) / (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e)) := by
    funext ω
    simp only [u]
    rw [hscale fun k => r + ξ k ω, mul_div_assoc]
  have hJ : J = A * ∑ k, a' k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e) :=
    hscale fun k => ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e)
  have hΛ : Real.sqrt (∑ k, a' k ^ 2 / c k) = Real.sqrt (∑ k, a k ^ 2 / c k) / A := by
    have : ∑ k, a' k ^ 2 / c k = (∑ k, a k ^ 2 / c k) / A ^ 2 := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun k _ => by simp only [a']; rw [div_pow]; ring
    rw [this, Real.sqrt_div' _ (sq_nonneg A), Real.sqrt_sq hA.le]
  rw [show (∫ ω, u r ω) = ∫ ω, A * ((∑ k, a' k * (r + ξ k ω)) /
      (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e)) from congrArg (fun F => ∫ ω, F ω) hu,
    integral_const_mul, hJ, mul_assoc, ← mul_sub, abs_mul, abs_of_pos hA]
  calc A * |_| ≤ A * ((1 + 2 * Real.sqrt (∑ k, a' k ^ 2 / c k)) / e ^ 2 * r ^ 2) :=
        mul_le_mul_of_nonneg_left h hA.le
    _ = (A + 2 * Real.sqrt (∑ k, a k ^ 2 / c k)) / e ^ 2 * r ^ 2 := by
        rw [hΛ]
        field_simp

theorem adam_sde_scaled_var_m_lower_identity_holds : adam_sde_scaled_var_m_lower_identity := by
  intro n K a
  have hW : ∑ k, ∑ t, a t k = ∑ t, ∑ k, a t k := Finset.sum_comm
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Fin n => (1 : ℝ)) (fun k => ∑ t, a t k)
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at hcs
  rw [hW] at hcs
  refine ⟨hW, hcs, fun h1 => le_trans ?_ hcs⟩
  have hK : (K : ℝ) ≤ ∑ t, ∑ k, a t k := by
    calc (K : ℝ) = ∑ _t : Fin K, (1 : ℝ) := by simp
      _ ≤ _ := Finset.sum_le_sum fun t _ => h1 t
  exact pow_le_pow_left₀ (Nat.cast_nonneg K) hK 2

theorem adam_sde_mixture_lambda_identity_holds : adam_sde_mixture_lambda_identity := by
  intro K b1 b2 b3 α t hb10 hb11 hb20 hb21 hb30 hb31 hα h1 h3 a c
  set β := α * (1 - b3 ^ ((t : ℕ) + 1))
  have hb3t : 0 ≤ b3 ^ ((t : ℕ) + 1) := pow_nonneg hb30 _
  have hβ0 : 0 ≤ β := mul_nonneg hα (by linarith [pow_le_one₀ hb30 hb31.le (n := (t : ℕ) + 1)])
  have hβα : β ≤ α := by nlinarith
  have ha : ∀ k, a k = emaRow b1 t k + β * emaRow b3 t k := fun k => mixture_row b1 α hb30 hb31 t k
  have l1 : ∑ k, emaRow b1 t k ^ 2 / emaRow b2 t k ≤ b2 / ((1 - b2) * (b2 - b1 ^ 2)) :=
    (adam_sde_ema_lambda_identity_holds K b1 b2 t hb10 hb11 hb20 hb21).1 h1
  have l3 : ∑ k, emaRow b3 t k ^ 2 / emaRow b2 t k ≤ b2 / ((1 - b2) * (b2 - b3 ^ 2)) :=
    (adam_sde_ema_lambda_identity_holds K b3 b2 t hb30 hb31 hb20 hb21).1 h3
  have hslow : Real.sqrt (∑ k, (β * emaRow b3 t k) ^ 2 / emaRow b2 t k) =
      β * Real.sqrt (∑ k, emaRow b3 t k ^ 2 / emaRow b2 t k) := by
    have : ∑ k, (β * emaRow b3 t k) ^ 2 / emaRow b2 t k = β ^ 2 * ∑ k, emaRow b3 t k ^ 2 / emaRow b2 t k := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun k _ => by ring
    rw [this, Real.sqrt_mul (sq_nonneg β), Real.sqrt_sq hβ0]
  show Real.sqrt (∑ k, a k ^ 2 / emaRow b2 t k) ≤ _
  simp only [ha]
  calc Real.sqrt (∑ k, (emaRow b1 t k + β * emaRow b3 t k) ^ 2 / emaRow b2 t k)
      ≤ Real.sqrt (∑ k, emaRow b1 t k ^ 2 / emaRow b2 t k) +
          Real.sqrt (∑ k, (β * emaRow b3 t k) ^ 2 / emaRow b2 t k) :=
        sqrt_sum_sq_div_add_le _ _ _ (emaRow_nonneg hb20.le hb21 t)
    _ ≤ _ := by
        rw [hslow]
        exact add_le_add (Real.sqrt_le_sqrt l1)
          (mul_le_mul hβα (Real.sqrt_le_sqrt l3) (Real.sqrt_nonneg _) hα)

end TensorEngine
