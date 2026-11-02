/- Proofs for `tensor_engine/claims/adam_sde_variants.py`: the AdamSde claims for numerator rows of any sum, by
   rescaling the unit-sum ones (`Proofs/AdamSde.lean`), and AdEMAMix's rows: Adam's at (β1, β2) plus α (1 − β3^t) times
   Adam's at (β3, β2), whose remainder is β-free from the β2 row's negative moment (Λ by Minkowski at steps 1, 2), and
   whose e-free J, remainder and diffusion bound are (1 + α) times Adam's (`adam_sde_linear_response_efree`,
   `adam_sde_integrated_covariance_efree`). -/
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

/-- A step with numerator rows of sum A > 0 is A times the unit-sum step of a/A: its remainder is A times that one's. -/
lemma scaled_remainder {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {n : ℕ}
    (ξ : Fin n → Ω → ℝ) (a c : Fin n → ℝ) (e r B : ℝ) (hA : 0 < ∑ k, a k)
    (h : |(∫ ω, (∑ k, a k / (∑ l, a l) * (r + ξ k ω)) / (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e)) -
      (∑ k, a k / (∑ l, a l) * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e)) * r| ≤ B * r ^ 2) :
    |(∫ ω, (∑ k, a k * (r + ξ k ω)) / (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e)) -
      (∑ k, a k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e)) * r| ≤ (∑ k, a k) * B * r ^ 2 := by
  set A := ∑ k, a k
  have hscale : ∀ z : Fin n → ℝ, ∑ k, a k * z k = A * ∑ k, a k / A * z k := fun z => by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by field_simp
  have hu : (fun ω => (∑ k, a k * (r + ξ k ω)) / (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e)) = fun ω =>
      A * ((∑ k, a k / A * (r + ξ k ω)) / (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e)) := by
    funext ω
    rw [hscale fun k => r + ξ k ω, mul_div_assoc]
  rw [hu, integral_const_mul, hscale fun k => ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e), mul_assoc,
    ← mul_sub, abs_mul, abs_of_pos hA, mul_assoc]
  exact mul_le_mul_of_nonneg_left h hA.le

/-- AdEMAMix's row at steps 1 and 2: Λ = √(Σ a²/c) ≤ (1 + α) √(2/β2), by Minkowski over the fast and slow rows. -/
lemma mixture_lambda_early {b1 b2 b3 α : ℝ} (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb20 : 0 < b2) (hb21 : b2 < 1)
    (hb30 : 0 ≤ b3) (hb31 : b3 < 1) (hα : 0 ≤ α) {K : ℕ} (t : Fin K) (ht : (t : ℕ) ≤ 1) :
    Real.sqrt (∑ k, (emaRow b1 t k + α * (1 - b3 ^ ((t : ℕ) + 1)) * emaRow b3 t k) ^ 2 / emaRow b2 t k) ≤
      (1 + α) * Real.sqrt (2 / b2) := by
  set β := α * (1 - b3 ^ ((t : ℕ) + 1))
  have hβ0 : 0 ≤ β := mul_nonneg hα (by linarith [pow_le_one₀ hb30 hb31.le (n := (t : ℕ) + 1)])
  have hβα : β ≤ α := by nlinarith [pow_nonneg hb30 ((t : ℕ) + 1)]
  have hslow : Real.sqrt (∑ k, (β * emaRow b3 t k) ^ 2 / emaRow b2 t k) =
      β * Real.sqrt (∑ k, emaRow b3 t k ^ 2 / emaRow b2 t k) := by
    have : ∑ k, (β * emaRow b3 t k) ^ 2 / emaRow b2 t k = β ^ 2 * ∑ k, emaRow b3 t k ^ 2 / emaRow b2 t k := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun k _ => by ring
    rw [this, Real.sqrt_mul (sq_nonneg β), Real.sqrt_sq hβ0]
  have l1 := Real.sqrt_le_sqrt (lambda_sq_early hb10 hb11 hb20 hb21 t ht)
  have l3 := Real.sqrt_le_sqrt (lambda_sq_early hb30 hb31 hb20 hb21 t ht)
  calc Real.sqrt (∑ k, (emaRow b1 t k + β * emaRow b3 t k) ^ 2 / emaRow b2 t k)
      ≤ Real.sqrt (∑ k, emaRow b1 t k ^ 2 / emaRow b2 t k) +
          Real.sqrt (∑ k, (β * emaRow b3 t k) ^ 2 / emaRow b2 t k) :=
        sqrt_sum_sq_div_add_le _ _ _ (emaRow_nonneg hb20.le hb21 t)
    _ ≤ (1 + α) * Real.sqrt (2 / b2) := by
        rw [hslow]
        nlinarith [Real.sqrt_nonneg (2 / b2)]

/-- ℓ² Minkowski for a mixture column: W ≤ W_f + α W_s with W ≥ 0 bounds √Σ W² by the fast and slow bounds. -/
lemma mixture_l2_le {n : ℕ} (W Wf Ws : Fin n → ℝ) {α F G : ℝ} (hα : 0 ≤ α) (h0 : ∀ k, 0 ≤ W k)
    (h : ∀ k, W k ≤ Wf k + α * Ws k) (hF : Real.sqrt (∑ k, Wf k ^ 2) ≤ F) (hG : Real.sqrt (∑ k, Ws k ^ 2) ≤ G) :
    Real.sqrt (∑ k, W k ^ 2) ≤ F + α * G := by
  calc Real.sqrt (∑ k, W k ^ 2) ≤ Real.sqrt (∑ k, (Wf k + α * Ws k) ^ 2) :=
        Real.sqrt_le_sqrt (Finset.sum_le_sum fun k _ => pow_le_pow_left₀ (h0 k) (h k) 2)
    _ ≤ Real.sqrt (∑ k, Wf k ^ 2) + Real.sqrt (∑ k, (α * Ws k) ^ 2) := sqrt_sum_add_sq_le _ _ _
    _ = Real.sqrt (∑ k, Wf k ^ 2) + α * Real.sqrt (∑ k, Ws k ^ 2) := by
        simp_rw [mul_pow]
        rw [← Finset.mul_sum, Real.sqrt_mul (sq_nonneg α), Real.sqrt_sq hα]
    _ ≤ F + α * G := add_le_add hF (mul_le_mul_of_nonneg_left hG hα)

/-- AdEMAMix's rows against weights m ≥ 0: Σ_t a_tk m_tk ≥ 0 and ≤ the fast rows' plus α times the slow rows', since
    α (1 − β3^(t+1)) ≤ α. -/
lemma mixture_col_le {b1 b3 α : ℝ} (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb30 : 0 ≤ b3) (hb31 : b3 < 1) (hα : 0 ≤ α)
    {K : ℕ} {a : Fin K → Fin K → ℝ}
    (ha : ∀ t k, a t k = emaRow b1 t k + α * (1 - b3 ^ ((t : ℕ) + 1)) * emaRow b3 t k)
    (m : Fin K → Fin K → ℝ) (hm : ∀ t k, 0 ≤ m t k) (k : Fin K) :
    0 ≤ ∑ t, a t k * m t k ∧
      ∑ t, a t k * m t k ≤ ∑ t, emaRow b1 t k * m t k + α * ∑ t, emaRow b3 t k * m t k := by
  have hβ0 : ∀ t : Fin K, 0 ≤ α * (1 - b3 ^ ((t : ℕ) + 1)) := fun t =>
    mul_nonneg hα (by linarith [pow_le_one₀ hb30 hb31.le (n := (t : ℕ) + 1)])
  have hβα : ∀ t : Fin K, α * (1 - b3 ^ ((t : ℕ) + 1)) ≤ α := fun t => by
    nlinarith [pow_nonneg hb30 ((t : ℕ) + 1)]
  refine ⟨Finset.sum_nonneg fun t _ => mul_nonneg ?_ (hm t k), ?_⟩
  · rw [ha]
    exact add_nonneg (emaRow_nonneg hb10 hb11 t k) (mul_nonneg (hβ0 t) (emaRow_nonneg hb30 hb31 t k))
  · rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun t _ => ?_
    rw [ha]
    have h3 : 0 ≤ emaRow b3 t k * m t k := mul_nonneg (emaRow_nonneg hb30 hb31 t k) (hm t k)
    nlinarith [mul_le_mul_of_nonneg_right (hβα t) h3]

/-- A term of a sum over steps, nonzero only before step 4: x / y = x * (1 / y) under the indicator. -/
lemma ite_div_eq (p : Prop) [Decidable p] (x y : ℝ) : (if p then x / y else 0) = x * if p then 1 / y else 0 := by
  split_ifs <;> simp [div_eq_mul_inv]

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
  have h := adam_sde_linear_response_identity_holds n ξ a' c e hind hlaw he hc0 hac' ha' hc r
  have hΛ : Real.sqrt (∑ k, a' k ^ 2 / c k) = Real.sqrt (∑ k, a k ^ 2 / c k) / A := by
    have : ∑ k, a' k ^ 2 / c k = (∑ k, a k ^ 2 / c k) / A ^ 2 := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun k _ => by simp only [a']; rw [div_pow]; ring
    rw [this, Real.sqrt_div' _ (sq_nonneg A), Real.sqrt_sq hA.le]
  refine (scaled_remainder ξ a c e r _ hA h).trans_eq ?_
  rw [hΛ]
  field_simp
  rfl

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

theorem adam_sde_mixture_linear_response_identity_holds : adam_sde_mixture_linear_response_identity := by
  intro Ω _ _ ξ K b1 b2 b3 α bmin e t hind hlaw hb10 hb11 hb30 hb31 hα hbmin hb2min hb21 he a c KV L r
  have hb20 : 0 < b2 := hbmin.trans_le hb2min
  set β := α * (1 - b3 ^ ((t : ℕ) + 1))
  have hβ0 : 0 ≤ β := mul_nonneg hα (by linarith [pow_le_one₀ hb30 hb31.le (n := (t : ℕ) + 1)])
  have hβα : β ≤ α := by nlinarith [pow_nonneg hb30 ((t : ℕ) + 1)]
  have ha : ∀ k, a k = emaRow b1 t k + β * emaRow b3 t k := fun k => mixture_row b1 α hb30 hb31 t k
  have hsum : ∑ k, a k = 1 + β := by
    simp only [ha, Finset.sum_add_distrib, ← Finset.mul_sum, sum_emaRow hb10 hb11, sum_emaRow hb30 hb31, mul_one]
  have hA : 0 < ∑ k, a k := by rw [hsum]; linarith
  have ha0 : ∀ k, 0 ≤ a k := fun k => by
    rw [ha]
    exact add_nonneg (emaRow_nonneg hb10 hb11 t k) (mul_nonneg hβ0 (emaRow_nonneg hb30 hb31 t k))
  have hc0 : ∀ k, 0 ≤ c k := emaRow_nonneg hb20.le hb21 t
  have hc : ∑ k, c k = 1 := sum_emaRow hb20.le hb21 t
  have hac : ∀ k, c k = 0 → a k = 0 := fun k h => by
    rw [ha, emaRow_eq_zero hb20 hb21 t k h, emaRow_eq_zero (b1 := b3) hb20 hb21 t k h]
    ring
  have hindζ : iIndepFun fun k : Fin K => ξ ((k : ℕ) + 1) :=
    hind.precomp fun i j h => Fin.ext (by simpa using h)
  have hlawζ : ∀ k : Fin K, HasLaw (ξ ((k : ℕ) + 1)) (gaussianReal 0 1) := fun k => hlaw _
  by_cases ht : 2 ≤ (t : ℕ)
  · have hneg := (adam_sde_ema_linear_response_identity_holds ξ K b1 b2 bmin e t hind hlaw hb10 hb11 hbmin hb2min
      hb21 he ht).1
    have hu := adam_sde_linear_response_uniform_identity_holds K (fun k ω => ξ ((k : ℕ) + 1) ω)
      (fun k => a k / ∑ l, a l) c e KV hindζ hlawζ he (fun k => div_nonneg (ha0 k) hA.le) hc0
      (fun k h => by simp [hac k h]) (by simp only [← Finset.sum_div]; exact div_self hA.ne') hc
      (by positivity) (fun s _ => hneg s) r
    have h := scaled_remainder (fun k ω => ξ ((k : ℕ) + 1) ω) a c e r _ hA hu
    have hML : max ((1 + 2 * Real.sqrt (2 * KV)) / e ^ 2) (3 / e) ≤ L := le_max_left _ _
    refine h.trans ?_
    rw [hsum]
    exact mul_le_mul_of_nonneg_right (mul_le_mul (by linarith) hML (le_max_of_le_right (by positivity)) (by linarith))
      (sq_nonneg r)
  · have hΛ : Real.sqrt (∑ k, a k ^ 2 / c k) ≤ (1 + α) * Real.sqrt (2 / b2) := by
      have := mixture_lambda_early hb10 hb11 hb20 hb21 hb30 hb31 hα t (by omega)
      simp only [ha]
      exact this
    have hΛ2 : Real.sqrt (∑ k, a k ^ 2 / c k) ≤ (1 + α) * Real.sqrt (2 / bmin) :=
      hΛ.trans (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (div_le_div_of_nonneg_left (by norm_num) hbmin hb2min))
        (by linarith))
    have h := adam_sde_scaled_linear_response_identity_holds K (fun k ω => ξ ((k : ℕ) + 1) ω) a c e hindζ hlawζ he
      hc0 hac hA hc r
    have hLe : (1 + 2 * Real.sqrt (2 / bmin)) / e ^ 2 ≤ L := le_max_right _ _
    refine h.trans ?_
    rw [hsum]
    calc (1 + β + 2 * Real.sqrt (∑ k, a k ^ 2 / c k)) / e ^ 2 * r ^ 2
        ≤ (1 + α) * ((1 + 2 * Real.sqrt (2 / bmin)) / e ^ 2) * r ^ 2 := by
          rw [← mul_div_assoc]
          refine mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right ?_ (by positivity)) (sq_nonneg r)
          nlinarith
      _ ≤ (1 + α) * L * r ^ 2 :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hLe (by linarith)) (sq_nonneg r)

theorem adam_sde_mixture_efree_identity_holds : adam_sde_mixture_efree_identity := by
  intro Ω _ _ ξ b1 b2 b3 α bmin e hind hlaw hb10 hb11 hb30 hb31 hα hbmin hb2min hb21 he K t a c K₁ K₃ J
  have hb20 : 0 < b2 := hbmin.trans_le hb2min
  set β := α * (1 - b3 ^ ((t : ℕ) + 1))
  have hβ0 : 0 ≤ β := mul_nonneg hα (by linarith [pow_le_one₀ hb30 hb31.le (n := (t : ℕ) + 1)])
  have hβα : β ≤ α := by nlinarith [pow_nonneg hb30 ((t : ℕ) + 1)]
  have ha : ∀ k, a k = emaRow b1 t k + β * emaRow b3 t k := fun k => mixture_row b1 α hb30 hb31 t k
  have hsum : ∑ k, a k = 1 + β := by
    simp only [ha, Finset.sum_add_distrib, ← Finset.mul_sum, sum_emaRow hb10 hb11, sum_emaRow hb30 hb31, mul_one]
  have hA : 0 < ∑ k, a k := by rw [hsum]; linarith
  have ha0 : ∀ k, 0 ≤ a k := fun k => by
    rw [ha]
    exact add_nonneg (emaRow_nonneg hb10 hb11 t k) (mul_nonneg hβ0 (emaRow_nonneg hb30 hb31 t k))
  have hc0 : ∀ k, 0 ≤ c k := emaRow_nonneg hb20.le hb21 t
  have hc : ∑ k, c k = 1 := sum_emaRow hb20.le hb21 t
  have hac : ∀ k, c k = 0 → a k = 0 := fun k h => by
    rw [ha, emaRow_eq_zero hb20 hb21 t k h, emaRow_eq_zero (b1 := b3) hb20 hb21 t k h]
    ring
  obtain ⟨hindζ, hlawζ⟩ := iid_window hind hlaw K
  have hK₁ : 0 < K₁ := by positivity
  have hK₃ : 0 < K₃ := by positivity
  have hB : 0 ≤ K₁ + 2 * Real.sqrt (2 * K₃) := by positivity
  have hb2 : ∀ K : ℕ, bmin ≤ (fun _ : ℕ => b2) K ∧ (fun _ : ℕ => b2) K < 1 := fun _ => ⟨hb2min, hb21⟩
  have hneg₁ : 2 ≤ (t : ℕ) → ∀ s : ℝ, Integrable (fun ω => 1 / ∑ k, c k * (s + ξ ((k : ℕ) + 1) ω) ^ 2) ∧
      ∫ ω, 1 / ∑ k, c k * (s + ξ ((k : ℕ) + 1) ω) ^ 2 ≤ K₁ := fun ht s => by
    obtain ⟨hi, hle⟩ := adam_sde_ema_neg_moment_identity_holds ξ (fun _ => b2) bmin 1 hind hlaw hbmin hb2 le_rfl
      K t ht s
    simp only [pow_one] at hi hle
    exact ⟨hi, hle.trans_eq (by show _ = 3 * Real.exp (1 / bmin) / bmin ^ 2; norm_num)⟩
  have hneg₃ : 6 ≤ (t : ℕ) → ∀ s : ℝ, Integrable (fun ω => 1 / (∑ k, c k * (s + ξ ((k : ℕ) + 1) ω) ^ 2) ^ 3) ∧
      ∫ ω, 1 / (∑ k, c k * (s + ξ ((k : ℕ) + 1) ω) ^ 2) ^ 3 ≤ K₃ := fun ht s => by
    obtain ⟨hi, hle⟩ := adam_sde_ema_neg_moment_identity_holds ξ (fun _ => b2) bmin 3 hind hlaw hbmin hb2
      (by norm_num) K t ht s
    exact ⟨hi, hle.trans_eq (by
      show _ = (7 * Real.exp (1 / bmin) / bmin ^ 6) ^ 3 / 15
      simp only [Finset.prod_range_succ, Finset.prod_range_zero]
      norm_num)⟩
  have ha1 : ∑ k, a k / ∑ l, a l = 1 := by
    simp only [← Finset.sum_div]
    exact div_self hA.ne'
  have hac' : ∀ k, c k = 0 → a k / ∑ l, a l = 0 := fun k h => by simp [hac k h]
  have ha0' : ∀ k, 0 ≤ a k / ∑ l, a l := fun k => div_nonneg (ha0 k) hA.le
  have hJ : J = (∑ k, a k) * ∑ k, a k / (∑ l, a l) *
      ∫ ω, ξ ((k : ℕ) + 1) ω ^ 2 / (Real.sqrt (∑ l, c l * ξ ((l : ℕ) + 1) ω ^ 2) + e) := by
    change ∑ k, a k * _ = _
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by field_simp
  refine ⟨fun ht => ?_, fun ht r hr => ?_⟩
  · obtain ⟨hi, hle⟩ := hneg₁ ht 0
    simp only [zero_add] at hi hle
    have h := suscept_le_efree hindζ hlawζ he ha0' hc0 hac' ha1 hK₁ hi hle
    rw [hJ]
    calc (∑ k, a k) * ∑ k, a k / (∑ l, a l) *
          ∫ ω, ξ ((k : ℕ) + 1) ω ^ 2 / (Real.sqrt (∑ l, c l * ξ ((l : ℕ) + 1) ω ^ 2) + e)
        ≤ (∑ k, a k) * Real.sqrt (3 * K₁) := mul_le_mul_of_nonneg_left h hA.le
      _ ≤ (1 + α) * Real.sqrt (3 * K₁) :=
          mul_le_mul_of_nonneg_right (by rw [hsum]; linarith) (Real.sqrt_nonneg _)
  · have hu := adam_sde_linear_response_efree_identity_holds K (fun k ω => ξ ((k : ℕ) + 1) ω)
      (fun k => a k / ∑ l, a l) c e K₁ K₃ hindζ hlawζ he ha0' hc0 hac' ha1 hc hK₁ hK₃
      (fun s _ => hneg₁ (by omega) s) (fun s _ => hneg₃ ht s)
    have h := scaled_remainder (fun k ω => ξ ((k : ℕ) + 1) ω) a c e r _ hA (hu.2 r hr)
    refine h.trans ?_
    rw [hsum]
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (by linarith) hB) (sq_nonneg r)

theorem adam_sde_mixture_covariance_efree_identity_holds : adam_sde_mixture_covariance_efree_identity := by
  intro Ω _ _ ξ b1 b2 b3 α bmin e hind hlaw hb10 hb11 hb30 hb31 hα hbmin hb2min hb21 he a c K₂ S K
  have hb20 : 0 < b2 := hbmin.trans_le hb2min
  obtain ⟨hindζ, hlawζ⟩ := iid_window hind hlaw K
  have hK₂ : 0 < K₂ := by positivity
  have ha : ∀ t k, a K t k = emaRow b1 t k + α * (1 - b3 ^ ((t : ℕ) + 1)) * emaRow b3 t k := fun t k =>
    mixture_row b1 α hb30 hb31 t k
  have hc : ∀ t k, c K t k = emaRow b2 t k := fun _ _ => rfl
  have ha0 : ∀ t k, 0 ≤ a K t k := fun t k => by
    rw [ha]
    exact add_nonneg (emaRow_nonneg hb10 hb11 t k) (mul_nonneg (mul_nonneg hα (by
      linarith [pow_le_one₀ hb30 hb31.le (n := (t : ℕ) + 1)])) (emaRow_nonneg hb30 hb31 t k))
  have hc0 : ∀ t k, 0 ≤ c K t k := fun t k => emaRow_nonneg hb20.le hb21 t k
  have hac : ∀ t k, c K t k = 0 → a K t k = 0 := fun t k h => by
    rw [ha, emaRow_eq_zero hb20 hb21 t k h, emaRow_eq_zero (b1 := b3) hb20 hb21 t k h]
    ring
  have hV : ∀ t : Fin K, 4 ≤ (t : ℕ) →
      Integrable (fun ω => 1 / (∑ k, c K t k * ξ ((k : ℕ) + 1) ω ^ 2) ^ 2) ∧
        ∫ ω, 1 / (∑ k, c K t k * ξ ((k : ℕ) + 1) ω ^ 2) ^ 2 ≤ K₂ := fun t ht => by
    obtain ⟨hi, hle⟩ := adam_sde_ema_neg_moment_identity_holds ξ (fun _ => b2) bmin 2 hind hlaw hbmin
      (fun _ => ⟨hb2min, hb21⟩) (by norm_num) K t (by omega) 0
    simp only [zero_add] at hi hle
    exact ⟨hi, hle.trans_eq (by
      show _ = (5 * Real.exp (1 / bmin) / bmin ^ 4) ^ 2 / 3
      simp only [Finset.prod_range_succ, Finset.prod_range_zero]
      norm_num)⟩
  have h := adam_sde_integrated_covariance_efree_identity_holds K K (fun k ω => ξ ((k : ℕ) + 1) ω) (a K) (c K) e K₂ 4
    hindζ hlawζ he hK₂ ha0 hc0 hac hV
  have hS : S K = fun ω => ∑ t : Fin K, (∑ k, a K t k * ξ ((k : ℕ) + 1) ω) *
      (1 / (Real.sqrt (∑ k, c K t k * ξ ((k : ℕ) + 1) ω ^ 2) + e)) := by
    funext ω
    exact Finset.sum_congr rfl fun t _ => div_eq_mul_one_div _ _
  rw [hS]
  refine ⟨h.1, h.2.trans ?_⟩
  -- Σ_k W_k² ≤ (1 + α)² 6K from the fast rows' column sums
  have hW : Real.sqrt (∑ k, (∑ t, a K t k) ^ 2) ≤ (1 + α) * Real.sqrt (6 * K) := by
    have hcol := fun b (hb0 : 0 ≤ b) (hb1 : b < 1) =>
      Real.sqrt_le_sqrt (AdamSdeLimit.sum_colW_sq hb0 hb1 K)
    have := mixture_l2_le (fun k => ∑ t, a K t k) (fun k => ∑ t, emaRow b1 t k) (fun k => ∑ t, emaRow b3 t k) hα
      (fun k => (mixture_col_le hb10 hb11 hb30 hb31 hα ha (fun _ _ => 1) (fun _ _ => zero_le_one) k).1.trans_eq
        (Finset.sum_congr rfl fun t _ => mul_one _))
      (fun k => by
        simpa only [mul_one] using (mixture_col_le hb10 hb11 hb30 hb31 hα ha (fun _ _ => 1)
          (fun _ _ => zero_le_one) k).2)
      (hcol b1 hb10 hb11) (hcol b3 hb30 hb31)
    linarith
  -- the early-step term ≤ (1 + α) 8/β_min^{3/2}
  have hE : Real.sqrt (∑ k, (∑ t : Fin K, if (t : ℕ) < 4 then a K t k / Real.sqrt (c K t k) else 0) ^ 2) ≤
      (1 + α) * (8 / (bmin * Real.sqrt bmin)) := by
    have hm : ∀ t k : Fin K, 0 ≤ if (t : ℕ) < 4 then 1 / Real.sqrt (emaRow b2 t k) else 0 := fun t k => by
      split_ifs
      · positivity
      · exact le_rfl
    have hcol := fun k => mixture_col_le hb10 hb11 hb30 hb31 hα ha _ hm k
    have hWE : ∀ (x : Fin K → Fin K → ℝ) (k : Fin K),
        ∑ t : Fin K, (if (t : ℕ) < 4 then x t k / Real.sqrt (emaRow b2 t k) else 0) =
          ∑ t : Fin K, x t k * if (t : ℕ) < 4 then 1 / Real.sqrt (emaRow b2 t k) else 0 :=
      fun x k => Finset.sum_congr rfl fun t _ => ite_div_eq _ _ _
    have := mixture_l2_le
      (fun k => ∑ t : Fin K, if (t : ℕ) < 4 then a K t k / Real.sqrt (c K t k) else 0)
      (fun k => ∑ t : Fin K, if (t : ℕ) < 4 then emaRow b1 t k / Real.sqrt (emaRow b2 t k) else 0)
      (fun k => ∑ t : Fin K, if (t : ℕ) < 4 then emaRow b3 t k / Real.sqrt (emaRow b2 t k) else 0) hα
      (fun k => (hcol k).1.trans_eq (hWE (a K) k).symm)
      (fun k => ((hWE (a K) k).trans_le (hcol k).2).trans_eq (by
        rw [hWE (emaRow b1) k, hWE (emaRow b3) k]))
      (ema_early_sum_le hb10 hb11 hbmin hb2min hb21 K) (ema_early_sum_le hb30 hb31 hbmin hb2min hb21 K)
    linarith
  calc Real.sqrt (Real.sqrt (3 * K₂)) * Real.sqrt (∑ k, (∑ t, a K t k) ^ 2) +
        Real.sqrt (∑ k, (∑ t : Fin K, if (t : ℕ) < 4 then a K t k / Real.sqrt (c K t k) else 0) ^ 2)
      ≤ Real.sqrt (Real.sqrt (3 * K₂)) * ((1 + α) * Real.sqrt (6 * K)) + (1 + α) * (8 / (bmin * Real.sqrt bmin)) :=
        add_le_add (mul_le_mul_of_nonneg_left hW (Real.sqrt_nonneg _)) hE
    _ = (1 + α) * (Real.sqrt (Real.sqrt (3 * K₂)) * Real.sqrt (6 * K) + 8 / (bmin * Real.sqrt bmin)) := by ring

end TensorEngine
