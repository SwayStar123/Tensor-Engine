import TensorEngine.Proofs.SinkhornSensitivity.SweepJacobian

/-! Column-sum identities and an elementary exponential estimate. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

/-- A column update records both its reciprocal denominator and its resulting column sum. -/
theorem column_sum_readout [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (z : State n) (j : Fin n) :
    let Y := scaled B (rowPot ε B z.1 z.2, z.2)
    let g := (sweep ε B z).2 j - z.2 j
    Real.exp g = 1 / ((∑ i, Y i j) + ε) ∧
      ∑ i, scaled B (sweep ε B z) i j = 1 - ε * Real.exp g := by
  classical
  dsimp only
  let x' := rowPot ε B z.1 z.2
  let S := ∑ i, scaled B (x', z.2) i j
  have hS : 0 < S := by
    apply Finset.sum_pos'
    · intro i _
      exact (Real.exp_pos _).le
    · exact ⟨Classical.choice inferInstance, Finset.mem_univ _, Real.exp_pos _⟩
  have hD : 0 < S + ε := add_pos_of_pos_of_nonneg hS hε
  have hg : (sweep ε B z).2 j - z.2 j = -Real.log (S + ε) := by
    simp only [sweep, colPot, S, x', scaled]
    have heq : (∑ i, Real.exp (B i j - x' i)) + ε * Real.exp (-z.2 j) =
        Real.exp (-z.2 j) * (S + ε) := by
      rw [mul_add, Finset.mul_sum]
      congr 1
      · apply Finset.sum_congr rfl
        intro i _
        simp only [scaled]
        rw [← Real.exp_add]
        congr 1
        ring
      · ring
    change colPot ε B x' z.2 j - z.2 j = -Real.log (S + ε)
    rw [colPot, heq, Real.log_mul (Real.exp_ne_zero _) hD.ne', Real.log_exp]
    ring
  have hexp : Real.exp ((sweep ε B z).2 j - z.2 j) = 1 / (S + ε) := by
    rw [hg, Real.exp_neg, Real.exp_log hD]
    simp only [one_div]
  constructor
  · exact hexp
  · rw [scaled_sweep ε B z hε (Nat.one_le_of_lt j.isLt),
      ← scaled_rowPot ε B z hε, hexp]
    simp_rw [Ops.sinkhornCols_apply]
    change (∑ i, scaled B (x', z.2) i j / (S + ε)) = _
    rw [← Finset.sum_div]
    change S / (S + ε) = 1 - ε * (1 / (S + ε))
    field_simp [hD.ne']
    ring

/-- An exponential deviation is Lipschitz with loss `1 / m` under the stated upper bound. -/
theorem exp_sub_one_le (g m : ℝ) (hm0 : 0 < m) (hm1 : m ≤ 1)
    (hg : Real.exp g ≤ 1 / m) : |Real.exp g - 1| ≤ |g| / m := by
  by_cases h : 0 ≤ g
  · rw [abs_of_nonneg (sub_nonneg.mpr (Real.one_le_exp h)), abs_of_nonneg h]
    calc
      Real.exp g - 1 ≤ g * Real.exp g := by
        have H := Real.add_one_le_exp (-g)
        have he : 0 < Real.exp g := Real.exp_pos g
        nlinarith [show Real.exp (-g) * Real.exp g = 1 by rw [← Real.exp_add]; simp]
      _ ≤ g * (1 / m) := mul_le_mul_of_nonneg_left hg h
      _ = g / m := by ring
  · have hg0 : g < 0 := lt_of_not_ge h
    rw [abs_of_nonpos (sub_nonpos.mpr (Real.exp_le_one_iff.mpr hg0.le)),
      abs_of_neg hg0]
    simp only [neg_sub]
    change 1 - Real.exp g ≤ -g / m
    calc
      1 - Real.exp g ≤ -g := by linarith [Real.add_one_le_exp g]
      _ ≤ -g / m := by
        apply (le_div_iff₀ hm0).2
        nlinarith


#print axioms column_sum_readout
#print axioms exp_sub_one_le

end TensorEngine.SinkhornSensitivity
