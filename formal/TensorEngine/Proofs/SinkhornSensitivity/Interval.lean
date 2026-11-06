import TensorEngine.Proofs.SinkhornSensitivity.Defs
import TensorEngine.Proofs.SinkhornSensitivity.Potential

open scoped BigOperators
open Finset

namespace TensorEngine.SinkhornSensitivity

variable {n : ℕ}

/-- The executed initial column potential lies in an explicit interval around a balanced fixed point. -/
theorem initial_interval (hn : 1 ≤ n) (ε : ℝ) (hε0 : 0 < ε) (hε1 : ε < 1)
    (B : Fin n → Fin n → ℝ) (p q : Fin n → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ j, 0 < q j) (R : ℝ) (hR : 1 ≤ R)
    (hpR : ∀ i, 1 ≤ p i ∧ p i ≤ R)
    (hqR : ∀ j, (∑ i, Real.exp (B i j)) / (R * (1 - ε)) ≤ q j ∧
      q j ≤ (∑ i, Real.exp (B i j)) / (1 - ε))
    (hs : ∀ j, (1 + n * ε) / R ≤ ∑ i, Real.exp (B i j)) :
    let zstar : State n := (fun i => Real.log (p i), fun j => -Real.log (q j))
    let D : ℝ := Real.log R + max (-Real.log (1 - ε)) (Real.log (1 + ε * R))
    ∃ a b, a ≤ b ∧ b - a ≤ D ∧
      (∀ i, zstar.1 i + a ≤ (initPot ε B).1 i ∧
        (initPot ε B).1 i ≤ zstar.1 i + b) ∧
      (∀ j, zstar.2 j + a ≤ (initPot ε B).2 j ∧
        (initPot ε B).2 j ≤ zstar.2 j + b) := by
  dsimp
  let a0 := -Real.log (1 - ε)
  let b0 := Real.log (1 + ε * R / (1 + n * ε))
  refine ⟨min (-Real.log R) (-Real.log R + a0 - b0), max 0 a0, ?_, ?_, ?_, ?_⟩
  · have ha0 : 0 ≤ a0 := by
      dsimp [a0]; exact neg_nonneg.mpr (Real.log_nonpos (by linarith) (by linarith))
    exact le_trans (min_le_left _ _) (le_trans (neg_nonpos.mpr (Real.log_nonneg hR)) (le_max_left _ _))
  · have h1e : 0 < 1 - ε := sub_pos.mpr hε1
    have ha0 : 0 ≤ a0 := by
      dsimp [a0]; exact neg_nonneg.mpr (Real.log_nonpos (by linarith) (by linarith))
    have hn0 : (0 : ℝ) ≤ n := by positivity
    have hden : 0 < 1 + (n : ℝ) * ε := by nlinarith
    have hb0 : 0 ≤ b0 := by
      dsimp [b0]; apply Real.log_nonneg
      exact le_add_of_nonneg_right (div_nonneg (mul_nonneg (le_of_lt hε0) (le_trans (by norm_num) hR)) hden.le)
    have hb0le : b0 ≤ Real.log (1 + ε * R) := by
      dsimp [b0]
      apply Real.strictMonoOn_log.monotoneOn
      · exact add_pos_of_pos_of_nonneg (by norm_num) (div_nonneg (mul_nonneg hε0.le (le_trans (by norm_num) hR)) hden.le)
      · exact add_pos_of_pos_of_nonneg (by norm_num) (mul_nonneg hε0.le (le_trans (by norm_num) hR))
      · have : 1 ≤ 1 + (n : ℝ) * ε := by nlinarith
        have := div_le_self (mul_nonneg (le_of_lt hε0) (le_trans (by norm_num) hR)) this
        linarith
    rw [max_eq_right ha0, min_def]
    split_ifs <;> dsimp [a0] at * <;> linarith [le_max_left (-Real.log (1 - ε)) (Real.log (1 + ε * R)),
      le_max_right (-Real.log (1 - ε)) (Real.log (1 + ε * R))]
  · intro i
    simp only [initPot, Pi.zero_apply]
    have hlo : 0 ≤ Real.log (p i) := Real.log_nonneg (hpR i).1
    have hhi : Real.log (p i) ≤ Real.log R := Real.strictMonoOn_log.monotoneOn (hp i) (lt_of_lt_of_le (hp i) (hpR i).2) (hpR i).2
    constructor
    · linarith [min_le_left (-Real.log R) (-Real.log R + a0 - b0)]
    · have ha0 : 0 ≤ a0 := by
        dsimp [a0]; exact neg_nonneg.mpr (Real.log_nonpos (by linarith) (by linarith))
      rw [max_eq_right ha0]
      linarith
  · intro j
    simp only [initPot]
    let s : ℝ := ∑ i, Real.exp (B i j)
    have hspos : 0 < s := Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨⟨0, hn⟩, mem_univ _⟩
    have hepos : 0 < 1 - ε := sub_pos.mpr hε1
    have hqlo := (hqR j).1
    have hqhi := (hqR j).2
    have hsum := hs j
    change -Real.log (q j) + min (-Real.log R) (-Real.log R + a0 - b0) ≤ -Real.log (s + ε) ∧
      -Real.log (s + ε) ≤ -Real.log (q j) + max 0 a0
    have hu : q j ≤ (s + ε) / (1 - ε) := by
      apply le_trans hqhi
      apply div_le_div_of_nonneg_right (by linarith) (le_of_lt hepos)
    have hupperlog : Real.log (q j) ≤ Real.log (s + ε) + a0 := by
      have hsε : 0 < s + ε := by linarith
      have hh := Real.strictMonoOn_log.monotoneOn (hq j) (div_pos hsε hepos) hu
      rw [Real.log_div hsε.ne' hepos.ne'] at hh
      dsimp [a0]
      linarith
    have hlowerlog : Real.log (s + ε) ≤ Real.log (q j) + Real.log R + b0 - a0 := by
      have hn0 : (0 : ℝ) ≤ n := by positivity
      have hden : 0 < 1 + (n : ℝ) * ε := by nlinarith
      have hsR : 1 ≤ s * R / (1 + (n : ℝ) * ε) := by
        apply (le_div_iff₀ hden).2
        have := (mul_le_mul_of_nonneg_right hsum (le_of_lt (lt_of_lt_of_le (by norm_num) hR)))
        field_simp at this ⊢
        nlinarith
      have hqbase : s ≤ q j * R * (1 - ε) := by
        simpa [s, mul_assoc] using
          (div_le_iff₀ (mul_pos (lt_of_lt_of_le (by norm_num) hR) hepos)).mp hqlo
      have hextra : ε ≤ (q j * R * (1 - ε)) * (ε * R / (1 + (n : ℝ) * ε)) := by
        have hm := mul_le_mul_of_nonneg_right hqbase
          (div_nonneg (mul_nonneg hε0.le (le_trans (by norm_num) hR)) hden.le)
        have he : ε ≤ s * (ε * R / (1 + (n : ℝ) * ε)) := by
          have := mul_le_mul_of_nonneg_left hsR hε0.le
          field_simp [hden.ne'] at this ⊢
          nlinarith
        exact le_trans he hm
      have hraw : s + ε ≤ q j * R * (1 - ε) *
          (1 + ε * R / (1 + (n : ℝ) * ε)) := by nlinarith
      have hh := Real.strictMonoOn_log.monotoneOn (by positivity : 0 < s + ε)
        (mul_pos (mul_pos (mul_pos (hq j) (lt_of_lt_of_le (by norm_num) hR)) hepos)
          (add_pos_of_pos_of_nonneg (by norm_num) (div_nonneg (mul_nonneg hε0.le (le_trans (by norm_num) hR)) hden.le))) hraw
      rw [Real.log_mul (mul_ne_zero (mul_ne_zero (hq j).ne' (ne_of_gt (lt_of_lt_of_le (by norm_num) hR))) hepos.ne')
          (ne_of_gt (add_pos_of_pos_of_nonneg (by norm_num) (div_nonneg (mul_nonneg hε0.le (le_trans (by norm_num) hR)) hden.le))),
        Real.log_mul (mul_ne_zero (hq j).ne' (ne_of_gt (lt_of_lt_of_le (by norm_num) hR))) hepos.ne',
        Real.log_mul (hq j).ne' (ne_of_gt (lt_of_lt_of_le (by norm_num) hR))] at hh
      dsimp [a0, b0]
      linarith
    constructor
    · linarith [min_le_right (-Real.log R) (-Real.log R + a0 - b0)]
    · have ha0 : 0 ≤ a0 := by
        dsimp [a0]; exact neg_nonneg.mpr (Real.log_nonpos (by linarith) (by linarith))
      rw [max_eq_right ha0]
      linarith

/-- Coordinate intervals give entrywise comparison with the balanced scaling. -/
theorem interval_entries (B : Fin n → Fin n → ℝ) (z zstar : State n) (a b D : ℝ)
    (hlo : ∀ i, zstar.1 i + a ≤ z.1 i ∧ z.1 i ≤ zstar.1 i + b)
    (hhi : ∀ j, zstar.2 j + a ≤ z.2 j ∧ z.2 j ≤ zstar.2 j + b)
    (hab : b - a ≤ D) : ∀ i j,
      Real.exp (-D) * scaled B zstar i j ≤ scaled B z i j ∧
      scaled B z i j ≤ Real.exp D * scaled B zstar i j := by
  intro i j
  simp only [scaled]
  constructor
  · rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    linarith [(hlo i).2, (hhi j).1]
  · rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    linarith [(hlo i).1, (hhi j).2]

/-- Every marginal in the invariant interval has the explicit floor. -/
theorem interval_marginals (B : Fin n → Fin n → ℝ) (z zstar : State n) (a b D ε : ℝ)
    (hlo : ∀ i, zstar.1 i + a ≤ z.1 i ∧ z.1 i ≤ zstar.1 i + b)
    (hhi : ∀ j, zstar.2 j + a ≤ z.2 j ∧ z.2 j ≤ zstar.2 j + b)
    (hab : b - a ≤ D)
    (hrow : ∀ i, ∑ j, scaled B zstar i j = 1 - ε)
    (hcol : ∀ j, ∑ i, scaled B zstar i j = 1 - ε) :
    (∀ i, (1 - ε) * Real.exp (-D) ≤ ∑ j, scaled B z i j) ∧
    (∀ j, (1 - ε) * Real.exp (-D) ≤ ∑ i, scaled B z i j) := by
  constructor <;> intro k
  · rw [mul_comm, ← hrow k, Finset.mul_sum]
    exact Finset.sum_le_sum fun j _ => (interval_entries B z zstar a b D hlo hhi hab k j).1
  · rw [mul_comm, ← hcol k, Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => (interval_entries B z zstar a b D hlo hhi hab i k).1

/-- Entries in the invariant interval have uniform lower and upper bounds. -/
theorem interval_entry_bounds (hn : 1 ≤ n) (ε : ℝ) (_hε1 : ε < 1)
    (B : Fin n → Fin n → ℝ) (z zstar : State n) (a b D R : ℝ) (hR : 1 ≤ R)
    (hlo : ∀ i, zstar.1 i + a ≤ z.1 i ∧ z.1 i ≤ zstar.1 i + b)
    (hhi : ∀ j, zstar.2 j + a ≤ z.2 j ∧ z.2 j ≤ zstar.2 j + b)
    (hab : b - a ≤ D) (hrow : ∀ i, ∑ j, scaled B zstar i j = 1 - ε)
    (hratio : ∀ i j k, scaled B zstar i j ≤ R ^ 2 * scaled B zstar i k) :
    ∀ i j, ((1 - ε) * Real.exp (-D)) / (n * R ^ 2) ≤ scaled B z i j ∧
      scaled B z i j ≤ (1 - ε) * Real.exp D * R ^ 2 / n := by
  intro i j
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hR2 : 0 < R ^ 2 := sq_pos_of_pos (lt_of_lt_of_le (by norm_num) hR)
  have hlowstar : (1 - ε) / (n * R ^ 2) ≤ scaled B zstar i j := by
    rw [← hrow i]
    apply (div_le_iff₀ (mul_pos hnpos hR2)).2
    calc
      ∑ k, scaled B zstar i k ≤ ∑ _k : Fin n, R ^ 2 * scaled B zstar i j :=
        Finset.sum_le_sum fun k _ => hratio i k j
      _ = scaled B zstar i j * (n * R ^ 2) := by simp [mul_assoc, mul_comm]
  have huppstar : scaled B zstar i j ≤ (1 - ε) * R ^ 2 / n := by
    rw [← hrow i]
    apply (le_div_iff₀ hnpos).2
    calc
      scaled B zstar i j * n = ∑ _k : Fin n, scaled B zstar i j := by simp [mul_comm]
      _ ≤ ∑ k, R ^ 2 * scaled B zstar i k := Finset.sum_le_sum fun k _ => hratio i j k
      _ = (∑ k, scaled B zstar i k) * R ^ 2 := by rw [Finset.sum_mul]; simp [mul_comm]
  have he := interval_entries B z zstar a b D hlo hhi hab i j
  constructor
  · calc
      (1 - ε) * Real.exp (-D) / (n * R ^ 2) = Real.exp (-D) * ((1 - ε) / (n * R ^ 2)) := by ring
      _ ≤ Real.exp (-D) * scaled B zstar i j := mul_le_mul_of_nonneg_left hlowstar (Real.exp_pos _).le
      _ ≤ scaled B z i j := he.1
  · calc
      scaled B z i j ≤ Real.exp D * scaled B zstar i j := he.2
      _ ≤ Real.exp D * ((1 - ε) * R ^ 2 / n) := mul_le_mul_of_nonneg_left huppstar (Real.exp_pos _).le
      _ = (1 - ε) * Real.exp D * R ^ 2 / n := by ring

#print axioms initial_interval
#print axioms interval_entries
#print axioms interval_marginals
#print axioms interval_entry_bounds

end TensorEngine.SinkhornSensitivity
