/- Closed lower bounds for finite pivot minima from local polynomial recurrences. -/
import TensorEngine.Proofs.LongTraining.RatePivot

noncomputable section

namespace TensorEngine.LongTraining

lemma finitePivotFloor_le_one (p : ℕ → ℝ) (k : ℕ) : finitePivotFloor p k ≤ 1 := by
  induction k with
  | zero => exact le_rfl
  | succ k ih => exact (min_le_left _ _).trans ih

/-- A lower bound on every nonzero pivot is also a lower bound on the certificate's
finite minimum, provided it is at most one. -/
lemma le_finitePivotFloor {p : ℕ → ℝ} {K : ℕ} {a : ℝ} (ha : a ≤ 1)
    (hp : ∀ k < K, p k ≠ 0 → a ≤ p k) : a ≤ finitePivotFloor p K := by
  induction K with
  | zero => exact ha
  | succ K ih =>
    rw [finitePivotFloor, le_min_iff]
    constructor
    · exact ih (fun k hk => hp k (by omega))
    · split_ifs with h
      · exact ha
      · exact hp K (by omega) h

lemma exp_pivot_floor_step {P : ℝ} (hP : 0 ≤ P) (k : ℕ) :
    Real.exp (-P * 5 ^ (k + 1)) ≤
      Real.exp (-P) * Real.exp (-P * 5 ^ k) ^ 4 := by
  rw [← Real.exp_nat_mul, ← Real.exp_add]
  apply Real.exp_le_exp.mpr
  have hp : (1 : ℝ) ≤ 5 ^ k := one_le_pow₀ (by norm_num)
  rw [pow_succ]
  norm_num only [Nat.cast_ofNat]
  nlinarith [mul_nonneg hP (sub_nonneg.mpr hp)]

/-- A fourth-power local recurrence costs only an exponential factor in the
logarithm of the inverse pivot floor. Zero pivots are treated exactly as in the
certificate: they are skipped. -/
theorem finitePivotFloor_exp_lower {p : ℕ → ℝ} {P : ℝ} {K : ℕ}
    (hP : 0 ≤ P)
    (hstep : ∀ k < K, Real.exp (-P) * finitePivotFloor p k ^ 4 ≤
      if p k = 0 then 1 else p k) :
    Real.exp (-P * 5 ^ K) ≤ finitePivotFloor p K := by
  induction K with
  | zero =>
    simp only [finitePivotFloor, pow_zero, mul_one]
    exact Real.exp_le_one_iff.mpr (by linarith)
  | succ K ih =>
    have hk := ih (fun k hk => hstep k (by omega))
    rw [finitePivotFloor, le_min_iff]
    constructor
    · refine le_trans (Real.exp_le_exp.mpr ?_) hk
      have hp : 0 ≤ P * 5 ^ K := mul_nonneg hP (by positivity)
      rw [pow_succ]
      nlinarith
    · refine (exp_pivot_floor_step hP K).trans ?_
      exact (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (Real.exp_pos _).le hk 4)
        (Real.exp_pos _).le).trans (hstep K (by omega))

/-- A double-exponential lower floor follows when the logarithmic one-step
penalty has an exponential upper bound. -/
theorem finitePivotFloor_double_exp_lower {p : ℕ → ℝ} {P Q : ℝ} {K : ℕ}
    (hP : 0 ≤ P) (hPQ : P * 5 ^ K ≤ Real.exp Q)
    (hstep : ∀ k < K, Real.exp (-P) * finitePivotFloor p k ^ 4 ≤
      if p k = 0 then 1 else p k) :
    Real.exp (-Real.exp Q) ≤ finitePivotFloor p K := by
  exact (Real.exp_le_exp.mpr (by linarith)).trans (finitePivotFloor_exp_lower hP hstep)

#print axioms finitePivotFloor_exp_lower
#print axioms finitePivotFloor_double_exp_lower

/-- A local lower bound through any earlier pivot gives a closed lower bound
for every pivot. The truncation at one allows quadratic and quartic recurrences
to use the same statement. -/
theorem pivot_exp_lower_of_previous {p : ℕ → ℝ} {P : ℝ} {K : ℕ}
    (hP : 0 ≤ P) (hp : ∀ k < K, 0 ≤ p k)
    (hstep : ∀ k < K, Real.exp (-(2 * P)) ≤ p k ^ 2 ∨
      ∃ j < k, Real.exp (-(2 * P)) * (min 1 (p j)) ^ 4 ≤ p k ^ 2) :
    ∀ k < K, Real.exp (-P * 5 ^ k) ≤ p k := by
  intro k
  induction k using Nat.strong_induction_on with
  | h k ih =>
    intro hk
    have hsq : Real.exp (-P * 5 ^ k) ^ 2 ≤ p k ^ 2 := by
      rcases hstep k hk with hbase | ⟨j, hj, hrec⟩
      · refine le_trans ?_ hbase
        rw [← Real.exp_nat_mul]
        apply Real.exp_le_exp.mpr
        have hpow : (1 : ℝ) ≤ 5 ^ k := one_le_pow₀ (by norm_num)
        norm_num only [Nat.cast_ofNat]
        nlinarith [mul_nonneg hP (sub_nonneg.mpr hpow)]
      · have hprev := ih j hj (hj.trans hk)
        have he1 : Real.exp (-P * 5 ^ j) ≤ 1 :=
          Real.exp_le_one_iff.mpr (by nlinarith [pow_nonneg (by norm_num : (0 : ℝ) ≤ 5) j])
        have hm : Real.exp (-P * 5 ^ j) ≤ min 1 (p j) := le_min he1 hprev
        have hm4 := pow_le_pow_left₀ (Real.exp_pos _).le hm 4
        refine le_trans ?_ ((mul_le_mul_of_nonneg_left hm4 (Real.exp_pos _).le).trans hrec)
        rw [← Real.exp_nat_mul, ← Real.exp_nat_mul, ← Real.exp_add]
        apply Real.exp_le_exp.mpr
        have hpow : 5 ^ (j + 1) ≤ (5 : ℝ) ^ k :=
          pow_le_pow_right₀ (by norm_num) (by omega)
        have hpow1 : (1 : ℝ) ≤ 5 ^ j := one_le_pow₀ (by norm_num)
        rw [pow_succ] at hpow
        norm_num only [Nat.cast_ofNat]
        nlinarith [mul_nonneg hP (sub_nonneg.mpr hpow),
          mul_nonneg hP (sub_nonneg.mpr hpow1)]
    exact (sq_le_sq₀ (Real.exp_pos _).le (hp k hk)).mp hsq

theorem finitePivotFloor_exp_lower_of_previous {p : ℕ → ℝ} {P : ℝ} {K : ℕ}
    (hP : 0 ≤ P) (hp : ∀ k < K, 0 ≤ p k)
    (hstep : ∀ k < K, Real.exp (-(2 * P)) ≤ p k ^ 2 ∨
      ∃ j < k, Real.exp (-(2 * P)) * (min 1 (p j)) ^ 4 ≤ p k ^ 2) :
    Real.exp (-P * 5 ^ K) ≤ finitePivotFloor p K := by
  apply le_finitePivotFloor
  · exact Real.exp_le_one_iff.mpr (by nlinarith [pow_nonneg (by norm_num : (0 : ℝ) ≤ 5) K])
  · intro k hk _
    refine le_trans (Real.exp_le_exp.mpr ?_) (pivot_exp_lower_of_previous hP hp hstep k hk)
    have hpow : (5 : ℝ) ^ k ≤ 5 ^ K := pow_le_pow_right₀ (by norm_num) hk.le
    nlinarith [mul_nonneg hP (sub_nonneg.mpr hpow)]

#print axioms finitePivotFloor_exp_lower_of_previous

end TensorEngine.LongTraining
