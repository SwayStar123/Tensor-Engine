/- The second derivative of the initial Sinkhorn potential derivative. -/
import TensorEngine.Proofs.SinkhornSensitivity.Iterates

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

/-- The initial potential derivative has a uniformly bounded second derivative. -/
theorem potDeriv_zero_second [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B B1 B2 : ℝ → Fin n → Fin n → ℝ) (s : ℝ)
    (hB : ∀ t i j, HasDerivAt (fun r => B r i j) (B1 t i j) t)
    (hB1 : ∀ i j, HasDerivAt (fun r => B1 r i j) (B2 s i j) s)
    (h1 : ∀ i j, |B1 s i j| ≤ 2) (h2 : ∀ i j, |B2 s i j| ≤ 2) :
    ∃ v : State n,
      (∀ i, HasDerivAt (fun r => (potDeriv ε B B1 0 r).1 i) (v.1 i) s) ∧
      (∀ j, HasDerivAt (fun r => (potDeriv ε B B1 0 r).2 j) (v.2 j) s) ∧
      (∀ i, v.1 i = 0) ∧ ∀ j, |v.2 j| ≤ 10 := by
  classical
  let D : Fin n → ℝ := fun j => (∑ i, Real.exp (B s i j)) + ε
  let N : Fin n → ℝ := fun j => ∑ i, Real.exp (B s i j) * B1 s i j
  let N' : Fin n → ℝ := fun j =>
    ∑ i, Real.exp (B s i j) * (B1 s i j ^ 2 + B2 s i j)
  let v : State n := (0, fun j => -(N' j / D j - (N j / D j) ^ 2))
  refine ⟨v, ?_, ?_, ?_, ?_⟩
  · intro i
    simpa [potDeriv, v] using (hasDerivAt_const s (0 : ℝ))
  · intro j
    have hDpos : 0 < D j := by
      dsimp [D]
      have hsum : 0 < ∑ i, Real.exp (B s i j) :=
        Finset.sum_pos' (fun i _ => (Real.exp_pos _).le)
          ⟨Classical.choice inferInstance, Finset.mem_univ _, Real.exp_pos _⟩
      linarith
    have hD : HasDerivAt (fun r => (∑ i, Real.exp (B r i j)) + ε) (N j) s := by
      convert (HasDerivAt.sum fun i (_ : i ∈ Finset.univ) => (hB s i j).exp).add_const ε using 1
      · ext r
        simp only [Finset.sum_apply]
    have hN : HasDerivAt (fun r => ∑ i, Real.exp (B r i j) * B1 r i j) (N' j) s := by
      convert HasDerivAt.sum (fun i (_ : i ∈ Finset.univ) => (hB s i j).exp.mul (hB1 i j)) using 1
      · ext r
        simp only [Finset.sum_apply, Pi.mul_apply]
      · dsimp [N']
        apply Finset.sum_congr rfl
        intro i _
        ring
    have hq := hN.div hD hDpos.ne'
    convert hq.neg using 1
    · funext r
      simp only [potDeriv]
      simp [div_eq_mul_inv, add_comm]
    · dsimp [v, D, N, N']
      field_simp [hDpos.ne']
  · intro i
    rfl
  · intro j
    have hDpos : 0 < D j := by
      dsimp [D]
      have hsum : 0 < ∑ i, Real.exp (B s i j) :=
        Finset.sum_pos' (fun i _ => (Real.exp_pos _).le)
          ⟨Classical.choice inferInstance, Finset.mem_univ _, Real.exp_pos _⟩
      linarith
    have hN : |N j / D j| ≤ 2 := by
      rw [abs_div, abs_of_pos hDpos]
      apply (div_le_iff₀ hDpos).2
      calc
        |N j| ≤ ∑ i, |Real.exp (B s i j) * B1 s i j| := by
          dsimp [N]
          exact Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ i, Real.exp (B s i j) * 2 := Finset.sum_le_sum fun i _ => by
          rw [abs_mul, abs_of_pos (Real.exp_pos _)]
          exact mul_le_mul_of_nonneg_left (h1 i j) (Real.exp_pos _).le
        _ ≤ 2 * D j := by
          rw [← Finset.sum_mul]
          dsimp [D]
          nlinarith [hε]
    have hNp : |N' j / D j| ≤ 6 := by
      rw [abs_div, abs_of_pos hDpos]
      apply (div_le_iff₀ hDpos).2
      calc
        |N' j| ≤ ∑ i, |Real.exp (B s i j) * (B1 s i j ^ 2 + B2 s i j)| := by
          dsimp [N']
          exact Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ i, Real.exp (B s i j) * 6 := Finset.sum_le_sum fun i _ => by
          rw [abs_mul, abs_of_pos (Real.exp_pos _)]
          apply mul_le_mul_of_nonneg_left _ (Real.exp_pos _).le
          calc
            |B1 s i j ^ 2 + B2 s i j| ≤ |B1 s i j ^ 2| + |B2 s i j| := abs_add_le _ _
            _ = |B1 s i j| ^ 2 + |B2 s i j| := by rw [abs_pow]
            _ ≤ 2 ^ 2 + 2 := add_le_add (pow_le_pow_left₀ (abs_nonneg _) (h1 i j) 2) (h2 i j)
            _ = 6 := by norm_num
        _ ≤ 6 * D j := by
          rw [← Finset.sum_mul]
          dsimp [D]
          nlinarith [hε]
    dsimp [v]
    rw [abs_neg]
    calc
      |N' j / D j - (N j / D j) ^ 2| ≤ |N' j / D j| + |(N j / D j) ^ 2| := abs_sub _ _
      _ ≤ 6 + 4 := by
        apply add_le_add hNp
        rw [abs_pow]
        nlinarith [sq_nonneg (2 - |N j / D j|), abs_nonneg (N j / D j)]
      _ = 10 := by norm_num

#print axioms potDeriv_zero_second

end TensorEngine.SinkhornSensitivity
