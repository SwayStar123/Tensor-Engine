import TensorEngine.Proofs.SinkhornSensitivity.Iterates
import TensorEngine.Proofs.SinkhornSensitivity.SweepHessian
import TensorEngine.Proofs.SinkhornSensitivity.Uniform
import TensorEngine.Proofs.SinkhornSensitivity.HessianBlock
/-! The row half of the second-derivative estimate for potential iteration. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

/-- The second derivative of a row update is a stochastic block plus bounded forcing. -/
theorem potDeriv_second_row [Nonempty (Fin n)] (ε H : ℝ) (hε0 : 0 < ε)
    (hε1 : ε < 1) (Z E : Fin n → Fin n → ℝ) (hE : ∀ i j, |E i j| ≤ 1)
    (B1 : ℝ → Fin n → Fin n → ℝ)
    (hB : ∀ t i j, HasDerivAt
      (fun r => logInput ε (fun a b => Z a b + r * E a b) i j) (B1 t i j) t)
    (hB1 : ∀ t i j, |B1 t i j| ≤ 2)
    (B2 : Fin n → Fin n → ℝ) (s : ℝ)
    (hB2 : ∀ i j, HasDerivAt (fun r => B1 r i j) (B2 i j) s)
    (hB2b : ∀ i j, |B2 i j| ≤ 2)
    (hs : ∀ i j, |Z i j + s * E i j| ≤ H) (k : ℕ) (v : State n)
    (hvx : ∀ i, HasDerivAt (fun r =>
      (potDeriv ε (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 k r).1 i)
      (v.1 i) s)
    (hvy : ∀ j, HasDerivAt (fun r =>
      (potDeriv ε (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 k r).2 j)
      (v.2 j) s) :
    let Bs := fun t => logInput ε (fun a b => Z a b + t * E a b)
    let z := pot ε (Bs s) k
    let X := scaled (Bs s) z
    let α := fun i => ε / ((∑ l, X i l) + ε)
    let P := fun i j => X i j / ∑ l, X i l
    ∃ fx : Fin n → ℝ, (∀ i, |fx i| ≤ sinkSecondForce ε H) ∧
      ∀ i, HasDerivAt (fun r => (potDeriv ε Bs B1 (k + 1) r).1 i)
        (α i * v.1 i + (1 - α i) * ∑ j, P i j * v.2 j + fx i) s := by
  classical
  dsimp only
  let Bs : ℝ → Fin n → Fin n → ℝ :=
    fun t => logInput ε (fun a b => Z a b + t * E a b)
  let z := pot ε (Bs s) k
  let X := scaled (Bs s) z
  let α := fun i => ε / ((∑ l, X i l) + ε)
  let P := fun i j => X i j / ∑ l, X i l
  let d := sinkSecondSpan ε H
  have hp := pot_hasDerivAt ε hε0.le Bs B1 (by simpa [Bs] using hB)
  have ho := potDeriv_osc ε H hε0 hε1 Z E hE B1 hB hB1 s hs k
  have hH : 0 ≤ H := le_trans (abs_nonneg _)
    (hs (Classical.choice inferInstance) (Classical.choice inferInstance))
  have hgap : 0 < sinkGap ε H := (sinkGap_general hε0 hε1 hH).1
  have hcross (i j : Fin n) :
      |B1 s i j + (potDeriv ε Bs B1 k s).2 j -
        (potDeriv ε Bs B1 k s).1 i| ≤ d := by
    have ho' : OscLe (potDeriv ε Bs B1 k s) (8 / sinkGap ε H) := by
      simpa [Bs] using ho
    calc
      |B1 s i j + (potDeriv ε Bs B1 k s).2 j -
          (potDeriv ε Bs B1 k s).1 i| ≤ |B1 s i j| + |(potDeriv ε Bs B1 k s).2 j -
          (potDeriv ε Bs B1 k s).1 i| := by
            rw [show B1 s i j + (potDeriv ε Bs B1 k s).2 j -
              (potDeriv ε Bs B1 k s).1 i = B1 s i j +
              ((potDeriv ε Bs B1 k s).2 j -
                (potDeriv ε Bs B1 k s).1 i) by ring]
            exact abs_add_le _ _
      _ ≤ 2 + 8 / sinkGap ε H :=
        add_le_add (hB1 s i j) (ho' (Sum.inr j) (Sum.inl i))
      _ ≤ d := by dsimp [d, sinkSecondSpan]; linarith
  have hd (i : Fin n) (l m : Fin n ⊕ Unit) :
      |Sum.elim (fun j => B1 s i j + (potDeriv ε Bs B1 k s).2 j)
          (fun _ => (potDeriv ε Bs B1 k s).1 i) l -
        Sum.elim (fun j => B1 s i j + (potDeriv ε Bs B1 k s).2 j)
          (fun _ => (potDeriv ε Bs B1 k s).1 i) m| ≤ d := by
    have ho' : OscLe (potDeriv ε Bs B1 k s) (8 / sinkGap ε H) := by
      simpa [Bs] using ho
    cases l with
    | inl j =>
      cases m with
      | inl j' =>
        simp only [Sum.elim_inl]
        calc
          |(B1 s i j + _ ) - (B1 s i j' + _)| ≤
              |B1 s i j| + |B1 s i j'| +
                |(potDeriv ε Bs B1 k s).2 j - (potDeriv ε Bs B1 k s).2 j'| := by
                  rw [show (B1 s i j + (potDeriv ε Bs B1 k s).2 j) -
                    (B1 s i j' + (potDeriv ε Bs B1 k s).2 j') =
                    (B1 s i j - B1 s i j') +
                    ((potDeriv ε Bs B1 k s).2 j -
                      (potDeriv ε Bs B1 k s).2 j') by ring]
                  exact (abs_add_le _ _).trans (add_le_add (abs_sub _ _) le_rfl)
          _ ≤ 2 + 2 + 8 / sinkGap ε H :=
            add_le_add (add_le_add (hB1 s i j) (hB1 s i j'))
              (ho' (Sum.inr j) (Sum.inr j'))
          _ = d := by norm_num [d, sinkSecondSpan]
      | inr u =>
        simp only [Sum.elim_inl, Sum.elim_inr]
        exact hcross i j
    | inr u =>
      cases m with
      | inl j =>
        simpa only [Sum.elim_inl, Sum.elim_inr, abs_sub_comm] using hcross i j
      | inr u' =>
        simp only [Sum.elim_inr, sub_self, abs_zero]
        dsimp [d, sinkSecondSpan]
        positivity
  choose V hV0 hVd hderiv using fun i => rowPot_second ε hε0.le s d Bs
    (fun r => (pot ε (Bs r) k).1) (fun r => (pot ε (Bs r) k).2) B1
    (fun r => (potDeriv ε Bs B1 k r).1)
    (fun r => (potDeriv ε Bs B1 k r).2) B2 v.1 v.2
    (by simpa [Bs] using hB) (fun t => (hp k t).1) (fun t => (hp k t).2)
    hB2 hvx hvy i (hd i)
  let fx : Fin n → ℝ := fun i =>
    (∑ j, rowW ε (Bs s) z.1 z.2 i j * B2 i j) + V i
  refine ⟨fx, ?_, ?_⟩
  · intro i
    have hw := (weighted_abs_le ε hε0.le (Bs s) z.1 z.2 B2 2 hB2b).1 i
    calc
      |fx i| ≤ |∑ j, rowW ε (Bs s) z.1 z.2 i j * B2 i j| + |V i| :=
        abs_add_le _ _
      _ ≤ 2 + d ^ 2 / 4 := by rw [abs_of_nonneg (hV0 i)]; exact add_le_add hw (hVd i)
      _ = sinkSecondForce ε H := by rfl
  · intro i
    have heq := row_expr_block ε hε0.le (Bs s) z.1 z.2 B2 v.1 v.2 i
    have hd' := hderiv i
    simpa [potDeriv, z, X, α, P, fx, add_assoc, heq] using hd'


end TensorEngine.SinkhornSensitivity
