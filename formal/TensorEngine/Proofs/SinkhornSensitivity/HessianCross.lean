import TensorEngine.Proofs.SinkhornSensitivity.Iterates
import TensorEngine.Proofs.SinkhornSensitivity.SweepHessian
import TensorEngine.Proofs.SinkhornSensitivity.Uniform
import TensorEngine.Proofs.SinkhornSensitivity.HessianBlock
/-! The cross estimate between a new row potential and an old column potential. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

/-- A differentiated row update remains close to every old column coordinate. -/
theorem potDeriv_cross [Nonempty (Fin n)] (ε H : ℝ) (hε0 : 0 < ε)
    (hε1 : ε < 1) (Z E : Fin n → Fin n → ℝ) (hE : ∀ i j, |E i j| ≤ 1)
    (B1 : ℝ → Fin n → Fin n → ℝ)
    (hB : ∀ t i j, HasDerivAt
      (fun r => logInput ε (fun a b => Z a b + r * E a b) i j) (B1 t i j) t)
    (hB1 : ∀ t i j, |B1 t i j| ≤ 2)
    (B2 : Fin n → Fin n → ℝ) (s : ℝ)
    (hB2 : ∀ i j, HasDerivAt (fun r => B1 r i j) (B2 i j) s)
    (hB2b : ∀ i j, |B2 i j| ≤ 2)
    (hs : ∀ i j, |Z i j + s * E i j| ≤ H) (k : ℕ) :
    let Bs := fun t => logInput ε (fun a b => Z a b + t * E a b)
    ∀ i j, |(potDeriv ε Bs B1 (k + 1) s).1 i - B1 s i j -
      (potDeriv ε Bs B1 k s).2 j| ≤ sinkSecondSpan ε H := by
  classical
  dsimp only
  let Bs := fun t => logInput ε (fun a b => Z a b + t * E a b)
  let z := pot ε (Bs s) k
  let v := potDeriv ε Bs B1 k s
  let X := scaled (Bs s) z
  let α := fun i => ε / ((∑ l, X i l) + ε)
  let P := fun i j => X i j / ∑ l, X i l
  have ho : OscLe v (8 / sinkGap ε H) := by
    simpa [Bs, v] using
      (potDeriv_osc ε H hε0 hε1 Z E hE B1 hB hB1 s hs k)
  have hw := block_weights_facts ε hε0.le (Bs s) z.1 z.2
  have hforce (i : Fin n) :
      |∑ l, rowW ε (Bs s) z.1 z.2 i l * B1 s i l| ≤ 2 :=
    (weighted_abs_le ε hε0.le (Bs s) z.1 z.2 (B1 s) 2 (hB1 s)).1 i
  intro i j
  have havg : |α i * v.1 i + (1 - α i) * ∑ l, P i l * v.2 l - v.2 j| ≤
      8 / sinkGap ε H := by
    have ha : 0 ≤ α i ∧ α i ≤ 1 := by
      simpa [X, α] using hw.2.2.2.2.1 i
    have hp0 : ∀ a b, 0 ≤ P a b := by
      simpa [X, P] using hw.1
    have hp1 : ∀ a, ∑ b, P a b = 1 := by
      simpa [X, P] using hw.2.1
    have hsump : |∑ l, P i l * (v.2 l - v.2 j)| ≤ 8 / sinkGap ε H := by
      calc
        |∑ l, P i l * (v.2 l - v.2 j)| ≤
            ∑ l, P i l * |v.2 l - v.2 j| := by
              calc
                |_| ≤ ∑ l, |P i l * (v.2 l - v.2 j)| :=
                  Finset.abs_sum_le_sum_abs _ _
                _ = _ := by apply Finset.sum_congr rfl; intro l _; rw [abs_mul,
                  abs_of_nonneg (hp0 i l)]
        _ ≤ ∑ l, P i l * (8 / sinkGap ε H) :=
          Finset.sum_le_sum fun l _ => mul_le_mul_of_nonneg_left
            (ho (Sum.inr l) (Sum.inr j)) (hp0 i l)
        _ = 8 / sinkGap ε H := by rw [← Finset.sum_mul, hp1 i, one_mul]
    have hx := ho (Sum.inl i) (Sum.inr j)
    have hna : 0 ≤ 1 - α i := by linarith [ha.2]
    rw [show α i * v.1 i + (1 - α i) * ∑ l, P i l * v.2 l - v.2 j =
      α i * (v.1 i - v.2 j) + (1 - α i) * ∑ l, P i l * (v.2 l - v.2 j) by
        simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp1 i]; ring]
    calc
      |_ + _| ≤ |α i * (v.1 i - v.2 j)| +
          |(1 - α i) * ∑ l, P i l * (v.2 l - v.2 j)| := abs_add_le _ _
      _ = α i * |v.1 i - v.2 j| + (1 - α i) *
          |∑ l, P i l * (v.2 l - v.2 j)| := by
            rw [abs_mul, abs_mul, abs_of_nonneg ha.1, abs_of_nonneg hna]
      _ ≤ α i * (8 / sinkGap ε H) + (1 - α i) * (8 / sinkGap ε H) :=
        add_le_add (mul_le_mul_of_nonneg_left hx ha.1)
          (mul_le_mul_of_nonneg_left hsump hna)
      _ = 8 / sinkGap ε H := by ring
  have heq := row_expr_block ε hε0.le (Bs s) z.1 z.2 (B1 s) v.1 v.2 i
  have hrow : (potDeriv ε Bs B1 (k + 1) s).1 i =
      α i * v.1 i + (1 - α i) * ∑ l, P i l * v.2 l +
        ∑ l, rowW ε (Bs s) z.1 z.2 i l * B1 s i l := by
    simpa [potDeriv, z, v, X, α, P] using heq
  rw [hrow]
  calc
    |_ - B1 s i j - v.2 j| ≤
        |α i * v.1 i + (1 - α i) * ∑ l, P i l * v.2 l - v.2 j| +
          |∑ l, rowW ε (Bs s) z.1 z.2 i l * B1 s i l| + |B1 s i j| := by
            rw [show α i * v.1 i + (1 - α i) * ∑ l, P i l * v.2 l +
              (∑ l, rowW ε (Bs s) z.1 z.2 i l * B1 s i l) - B1 s i j - v.2 j =
              (α i * v.1 i + (1 - α i) * ∑ l, P i l * v.2 l - v.2 j) +
              (∑ l, rowW ε (Bs s) z.1 z.2 i l * B1 s i l) - B1 s i j by ring]
            exact (abs_sub _ _).trans (add_le_add (abs_add_le _ _) le_rfl)
    _ ≤ 8 / sinkGap ε H + 2 + 2 :=
      add_le_add (add_le_add havg (hforce i)) (hB1 s i j)
    _ = sinkSecondSpan ε H := by rw [sinkSecondSpan]; ring


end TensorEngine.SinkhornSensitivity
