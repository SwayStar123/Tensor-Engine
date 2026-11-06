import TensorEngine.Proofs.SinkhornSensitivity.Executed
import TensorEngine.Proofs.SinkhornSensitivity.SweepJacobian
import TensorEngine.Proofs.SinkhornSensitivity.BlockForced
import TensorEngine.Proofs.SinkhornSensitivity.Segment

/-! Coordinate readout bounds for one executed Sinkhorn sweep. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

/-- A sweep moves every coordinate by at most the oscillation from a fixed point. -/
theorem readout_bound [Nonempty (Fin n)] (ε : ℝ) (B : Fin n → Fin n → ℝ)
    (zstar : State n) (a b : ℝ) (hε : 0 ≤ ε)
    (hstar : sweep ε B zstar = zstar) :
    ∀ z d, InInterval zstar a b z → OscLe (z - zstar) d →
      (∀ i, |(sweep ε B z).1 i - z.1 i| ≤ d) ∧
      ∀ j, |(sweep ε B z).2 j - z.2 j| ≤ d := by
  classical
  intro z d _hz hv
  let vx : Fin n → ℝ := fun i => z.1 i - zstar.1 i
  let vy : Fin n → ℝ := fun j => z.2 j - zstar.2 j
  let x : ℝ → Fin n → ℝ := fun s i => zstar.1 i + s * vx i
  let y : ℝ → Fin n → ℝ := fun s j => zstar.2 j + s * vy j
  have hv' : OscLe (vx, vy) d := by
    intro r s
    exact hv r s
  have hderiv (t : ℝ) :
      let X := scaled B (x t, y t)
      let xr := rowPot ε B (x t) (y t)
      let Y := scaled B (xr, y t)
      let α := fun i => ε / ((∑ l, X i l) + ε)
      let P := fun i j => X i j / ∑ l, X i l
      let β := fun j => ε / ((∑ k, Y k j) + ε)
      let Q := fun j i => Y i j / ∑ k, Y k j
      let vx' := fun i => α i * vx i + (1 - α i) * ∑ j, P i j * vy j
      let vy' := fun j => β j * vy j + (1 - β j) * ∑ i, Q j i * vx' i
      ((∀ i, HasDerivAt (fun s => (sweep ε B (x s, y s)).1 i - x s i)
          (vx' i - vx i) t) ∧
       (∀ j, HasDerivAt (fun s => (sweep ε B (x s, y s)).2 j - y s j)
          (vy' j - vy j) t)) ∧
      (∀ i, |vx' i - vx i| ≤ d) ∧ ∀ j, |vy' j - vy j| ≤ d := by
    dsimp only
    have hx : ∀ i, HasDerivAt (fun s => x s i) (vx i) t := by
      intro i
      convert (hasDerivAt_const t (zstar.1 i)).add
        ((hasDerivAt_id t).mul_const (vx i)) using 1
      funext s
      rfl
      simp
    have hy : ∀ j, HasDerivAt (fun s => y s j) (vy j) t := by
      intro j
      convert (hasDerivAt_const t (zstar.2 j)).add
        ((hasDerivAt_id t).mul_const (vy j)) using 1
      funext s
      rfl
      simp
    have hs := sweep_state_osc ε hε t B x y vx vy hx hy
    let X := scaled B (x t, y t)
    let xr := rowPot ε B (x t) (y t)
    let Y := scaled B (xr, y t)
    let α := fun i => ε / ((∑ l, X i l) + ε)
    let P := fun i j => X i j / ∑ l, X i l
    let β := fun j => ε / ((∑ k, Y k j) + ε)
    let Q := fun j i => Y i j / ∑ k, Y k j
    have hX (i j : Fin n) : 0 < X i j := Real.exp_pos _
    have hY (i j : Fin n) : 0 < Y i j := Real.exp_pos _
    have hXs (i : Fin n) : 0 < ∑ l, X i l :=
      Finset.sum_pos (fun j _ => hX i j) ⟨Classical.choice inferInstance, Finset.mem_univ _⟩
    have hYs (j : Fin n) : 0 < ∑ k, Y k j :=
      Finset.sum_pos (fun i _ => hY i j) ⟨Classical.choice inferInstance, Finset.mem_univ _⟩
    have hP0 : ∀ i j, 0 ≤ P i j := fun i j => div_nonneg (hX i j).le (hXs i).le
    have hP1 : ∀ i, ∑ j, P i j = 1 := by
      intro i
      simp only [P]
      rw [← Finset.sum_div]
      exact div_self (ne_of_gt (hXs i))
    have hQ0 : ∀ j i, 0 ≤ Q j i := fun j i => div_nonneg (hY i j).le (hYs j).le
    have hQ1 : ∀ j, ∑ i, Q j i = 1 := by
      intro j
      simp only [Q]
      rw [← Finset.sum_div]
      exact div_self (ne_of_gt (hYs j))
    have hα : ∀ i, 0 ≤ α i ∧ α i ≤ 1 := by
      intro i
      constructor
      · exact div_nonneg hε (add_nonneg (hXs i).le hε)
      · exact (div_le_one (add_pos_of_pos_of_nonneg (hXs i) hε)).2
          (le_add_of_nonneg_left (hXs i).le)
    have hβ : ∀ j, 0 ≤ β j ∧ β j ≤ 1 := by
      intro j
      constructor
      · exact div_nonneg hε (add_nonneg (hYs j).le hε)
      · exact (div_le_one (add_pos_of_pos_of_nonneg (hYs j) hε)).2
          (le_add_of_nonneg_left (hYs j).le)
    have havg := block_avg d P Q α β vx vy hP0 hP1 hQ0 hQ1 hα hβ hv'
    refine ⟨⟨fun i => (hs.1 i).sub (hx i), fun j => (hs.2 j).sub (hy j)⟩, ?_⟩
    simpa only [X, xr, Y, α, P, β, Q] using havg
  constructor
  · intro i
    let g : ℝ → ℝ := fun s => (sweep ε B (x s, y s)).1 i - x s i
    let g' : ℝ → ℝ := fun s =>
      let X := scaled B (x s, y s)
      let Y := scaled B (rowPot ε B (x s) (y s), y s)
      let α := fun k => ε / ((∑ l, X k l) + ε)
      let P := fun k j => X k j / ∑ l, X k l
      α i * vx i + (1 - α i) * ∑ j, P i j * vy j - vx i
    have hm := coord_mvt g g' d (fun s _ => (hderiv s).1.1 i)
      (fun s _ => (hderiv s).2.1 i)
    have hg0 : g 0 = 0 := by simp [g, x, y, hstar]
    have hxy : (x 1, y 1) = z := by
      ext i <;> simp [x, y, vx, vy]
    have hx1 : x 1 i = z.1 i := congrArg (fun w : State n => w.1 i) hxy
    simpa only [g, hg0, sub_zero, hxy, hx1] using hm
  · intro j
    let g : ℝ → ℝ := fun s => (sweep ε B (x s, y s)).2 j - y s j
    let g' : ℝ → ℝ := fun s =>
      let X := scaled B (x s, y s)
      let Y := scaled B (rowPot ε B (x s) (y s), y s)
      let α := fun i => ε / ((∑ l, X i l) + ε)
      let P := fun i k => X i k / ∑ l, X i l
      let β := fun k => ε / ((∑ i, Y i k) + ε)
      let Q := fun k i => Y i k / ∑ l, Y l k
      let vx' := fun i => α i * vx i + (1 - α i) * ∑ k, P i k * vy k
      β j * vy j + (1 - β j) * ∑ i, Q j i * vx' i - vy j
    have hm := coord_mvt g g' d (fun s _ => (hderiv s).1.2 j)
      (fun s _ => (hderiv s).2.2 j)
    have hg0 : g 0 = 0 := by simp [g, x, y, hstar]
    have hxy : (x 1, y 1) = z := by
      ext i <;> simp [x, y, vx, vy]
    have hy1 : y 1 j = z.2 j := congrArg (fun w : State n => w.2 j) hxy
    simpa only [g, hg0, sub_zero, hxy, hy1] using hm

#print axioms readout_bound

end TensorEngine.SinkhornSensitivity
