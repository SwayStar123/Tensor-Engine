/- The horizon increment of the executed Adam step (`claims/adam_sde_limit.py`): K updates `Ops.adamUpdate` at
   gradients f + s ξ_j with f/s = φ/√K, eps = e s, are the increment S(φ/√K) of `Increment.lean` on the shipped rows
   (`adam_sde_executed_tie`), whose column sums give K ≤ Σ W² ≤ 6K; and the remainder of steps 1, 2 is uniform
   (Λ² ≤ 2/β2: their β2 weights are ≥ β2/2). -/
import TensorEngine.Proofs.AdamSdeLimit.Columns
import TensorEngine.Proofs.AdamSdeLimit.Increment

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.AdamSdeLimit

open AdamSde

/-- The β2 weights of steps 1 and 2 are at least β2/2. -/
lemma emaWeight_early {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) {n m : ℕ} (hn : n ≤ 1) (hm : m ≤ n) :
    b / 2 ≤ Ops.emaWeight b (n + 1) (m + 1) := by
  unfold Ops.emaWeight
  interval_cases n <;> interval_cases m
  · rw [show (0 : ℕ) + 1 - (0 + 1) = 0 by rfl, pow_zero, mul_one, zero_add, pow_one, div_self (by linarith)]
    linarith
  · show b / 2 ≤ (1 - b) * b ^ 1 / (1 - b ^ 2)
    rw [pow_one, le_div_iff₀ (by nlinarith)]
    nlinarith [mul_pos (mul_pos hb0 (sub_pos.2 hb1)) (sub_pos.2 hb1)]
  · show b / 2 ≤ (1 - b) * b ^ 0 / (1 - b ^ 2)
    rw [pow_zero, mul_one, le_div_iff₀ (by nlinarith)]
    have := mul_le_mul_of_nonneg_left (show b * (1 + b) / 2 ≤ 1 by nlinarith) (sub_pos.2 hb1).le
    nlinarith

/-- Λ_t² = Σ_k a_k²/c_k ≤ 2/β2 at steps 1 and 2 (t ≤ 1), for every β1. -/
lemma lambda_sq_early {b1 b2 : ℝ} (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb20 : 0 < b2) (hb21 : b2 < 1) {K : ℕ}
    (t : Fin K) (ht : (t : ℕ) ≤ 1) : ∑ k, emaRow b1 t k ^ 2 / emaRow b2 t k ≤ 2 / b2 := by
  calc ∑ k, emaRow b1 t k ^ 2 / emaRow b2 t k ≤ ∑ k, 2 / b2 * emaRow b1 t k := Finset.sum_le_sum fun k _ => by
        have ha0 := emaRow_nonneg hb10 hb11 t k
        have ha1 : emaRow b1 t k ≤ 1 :=
          (sum_emaRow hb10 hb11 t) ▸ Finset.single_le_sum (fun l _ => emaRow_nonneg hb10 hb11 t l) (Finset.mem_univ k)
        by_cases hk : k ≤ t
        · have hc : b2 / 2 ≤ emaRow b2 t k := by
            simp only [emaRow, ite_eq_left hk]
            exact emaWeight_early hb20 hb21 ht (Fin.le_iff_val_le_val.1 hk)
          calc emaRow b1 t k ^ 2 / emaRow b2 t k ≤ emaRow b1 t k ^ 2 / (b2 / 2) :=
                div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) hc
            _ ≤ 2 / b2 * emaRow b1 t k := by
                have h2 : 2 / b2 * emaRow b1 t k * b2 = 2 * emaRow b1 t k := by field_simp
                rw [div_div_eq_mul_div, div_le_iff₀ hb20, h2]
                nlinarith
        · simp [emaRow, hk]
    _ = 2 / b2 := by rw [← Finset.mul_sum, sum_emaRow hb10 hb11 t, mul_one]

/-- K ≤ Σ_k W_k² ≤ 6K for the shipped rows (`adam_sde_var_m_lower`, `sum_colW_sq`). -/
lemma colW_sq_bounds {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) (K : ℕ) :
    (K : ℝ) ≤ ∑ k : Fin K, (∑ t, emaRow b t k) ^ 2 ∧ ∑ k : Fin K, (∑ t, emaRow b t k) ^ 2 ≤ 6 * K := by
  refine ⟨?_, sum_colW_sq hb0 hb1 K⟩
  have h := (adam_sde_var_m_lower_identity_holds K K (fun t k => emaRow b t k) (sum_emaRow hb0 hb1)).2
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · simp
  · exact le_of_mul_le_mul_left (by rwa [← sq]) (by exact_mod_cast hK : (0 : ℝ) < K)

/-- K · (φ/√K) = φ √K. -/
lemma nat_mul_div_sqrt (K : ℕ) (φ : ℝ) : (K : ℝ) * (φ / Real.sqrt K) = φ * Real.sqrt K := by
  calc (K : ℝ) * (φ / Real.sqrt K) = φ * (K / Real.sqrt K) := by ring
    _ = φ * Real.sqrt K := by rw [Real.div_sqrt]

/-- K · (φ/√K)² ≤ φ². -/
lemma nat_mul_div_sqrt_sq (K : ℕ) (φ : ℝ) : (K : ℝ) * (φ / Real.sqrt K) ^ 2 ≤ φ ^ 2 := by
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · simp [sq_nonneg]
  · have hKr : (0 : ℝ) < K := by exact_mod_cast hK
    rw [div_pow, Real.sq_sqrt hKr.le, mul_div_cancel₀ _ hKr.ne']

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- The executed increment's mean and standard deviation, given a remainder bound L for every step. -/
theorem executed_bounds {ξ : ℕ → Ω → ℝ} (hind : iIndepFun ξ) (hlaw : ∀ j, HasLaw (ξ j) N1) {b1 b2 e φ s L : ℝ}
    (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb20 : 0 < b2) (hb21 : b2 < 1) (hs : 0 < s) (he : 0 < e) (hφ : 0 ≤ φ)
    (hL0 : 0 ≤ L) (K : ℕ)
    (hL : ∀ t : Fin K, |(∫ ω, (∑ k, emaRow b1 t k * (φ / Real.sqrt K + ξ ((k : ℕ) + 1) ω)) /
        (Real.sqrt (∑ k, emaRow b2 t k * (φ / Real.sqrt K + ξ ((k : ℕ) + 1) ω) ^ 2) + e)) -
      (∑ k, emaRow b1 t k * ∫ ω, ξ ((k : ℕ) + 1) ω ^ 2 /
        (Real.sqrt (∑ l, emaRow b2 t l * ξ ((l : ℕ) + 1) ω ^ 2) + e)) * (φ / Real.sqrt K)|
      ≤ L * (φ / Real.sqrt K) ^ 2) :
    let S : Ω → ℝ := fun ω => ∑ t : Fin K,
      Ops.adamUpdate b1 b2 (e * s) (fun j => φ * s / Real.sqrt K + s * ξ j ω) ((t : ℕ) + 1)
    φ * Real.sqrt K / (Real.sqrt 3 + e) - L * φ ^ 2 ≤ ∫ ω, S ω ∧
      ∫ ω, S ω ≤ φ * Real.sqrt K / e + L * φ ^ 2 ∧
      Real.sqrt K * (1 / (Real.sqrt 3 + e) - (1 + e) / e ^ 2 * φ) ≤ Real.sqrt (variance S volume) ∧
      Real.sqrt (variance S volume) ≤ Real.sqrt K * (Real.sqrt 6 / e + (1 + e) / e ^ 2 * φ) := by
  intro S
  set ξK : Fin K → Ω → ℝ := fun k => ξ ((k : ℕ) + 1)
  have hindK : iIndepFun ξK := hind.precomp fun i j h => Fin.ext (by simpa using h)
  have hlawK : ∀ k, HasLaw (ξK k) N1 := fun k => hlaw _
  set a : Fin K → Fin K → ℝ := fun t k => emaRow b1 t k
  set c : Fin K → Fin K → ℝ := fun t k => emaRow b2 t k
  have ha0 : ∀ t k, 0 ≤ a t k := emaRow_nonneg hb10 hb11
  have ha : ∀ t, ∑ k, a t k = 1 := sum_emaRow hb10 hb11
  have hc0 : ∀ t k, 0 ≤ c t k := emaRow_nonneg hb20.le hb21
  have hc : ∀ t, ∑ k, c t k = 1 := sum_emaRow hb20.le hb21
  set r := φ / Real.sqrt K
  have hr : 0 ≤ r := div_nonneg hφ (Real.sqrt_nonneg _)
  have hS : S = fun ω => incr a c e r (fun k => ξK k ω) := funext fun ω => by
    refine Finset.sum_congr rfl fun t _ => ?_
    have h := (adam_sde_executed_tie_identity_holds K b1 b2 (φ * s / Real.sqrt K) s e (fun j => ξ j ω) hb10 hb11
      hb20.le hb21 hs).2.2.2.2.2 t
    rw [h, div_right_comm, mul_div_cancel_right₀ _ hs.ne']
    rfl
  have hmean := incr_mean_bounds hindK hlawK he ha0 ha hc0 hc hr hL
  have hcol := colW_sq_bounds hb10 hb11 K
  have hsd := incr_sd_bounds hindK hlawK he ha0 ha hc0 hc (V := 6) (by norm_num) hcol.1 hcol.2 hr
  rw [hS]
  have h1 := nat_mul_div_sqrt K φ
  have h2 := mul_le_mul_of_nonneg_left (nat_mul_div_sqrt_sq K φ) hL0
  have h3e : 0 < Real.sqrt 3 + e := by positivity
  have hm1 : (K : ℝ) * r / (Real.sqrt 3 + e) = φ * Real.sqrt K / (Real.sqrt 3 + e) := by rw [h1]
  have hm2 : (K : ℝ) * r / e = φ * Real.sqrt K / e := by rw [h1]
  have hm3 : r * K * ((1 + e) / e ^ 2) = Real.sqrt K * ((1 + e) / e ^ 2 * φ) := by
    rw [mul_comm r, h1]
    ring
  have hm4 : Real.sqrt 6 * Real.sqrt K / e = Real.sqrt K * (Real.sqrt 6 / e) := by ring
  have hm5 : Real.sqrt K / (Real.sqrt 3 + e) = Real.sqrt K * (1 / (Real.sqrt 3 + e)) := by ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · linarith [hmean.1]
  · linarith [hmean.2]
  · have := hsd.1
    rw [hm3, hm5] at this
    linarith
  · have := hsd.2
    rw [hm3, hm4] at this
    linarith

end TensorEngine.AdamSdeLimit
