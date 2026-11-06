import TensorEngine.Proofs.SinkhornSensitivity.SweepDeriv
import TensorEngine.Proofs.SinkhornSensitivity.Potential

/-! The componentwise Jacobian of one potential sweep. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

/-- Column weights are the floor weight and conditional probabilities of the row half-step. -/
theorem colWeights_conditional [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (j : Fin n) :
    let x' := rowPot ε B x y
    let Y := scaled B (x', y)
    colA ε B x' y j = ε / ((∑ i, Y i j) + ε) ∧
      ∀ i, colW ε B x' y j i / (1 - colA ε B x' y j) =
        Y i j / ∑ k, Y k j := by
  classical
  dsimp
  have hS : 0 < ∑ k, Real.exp (B k j - rowPot ε B x y k) :=
    Finset.sum_pos' (fun k _ => (Real.exp_pos _).le)
      ⟨Classical.choice inferInstance, Finset.mem_univ _, Real.exp_pos _⟩
  have hD : 0 < (∑ k, Real.exp (B k j - rowPot ε B x y k)) +
      ε * Real.exp (-y j) := by positivity
  have hY : (∑ k, scaled B (rowPot ε B x y, y) k j) =
      Real.exp (y j) * ∑ k, Real.exp (B k j - rowPot ε B x y k) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    simp only [scaled]
    rw [← Real.exp_add]
    congr 1 <;> ring
  constructor
  · simp only [colA]
    rw [hY]
    field_simp [Real.exp_ne_zero]
    have he : Real.exp (-y j) * Real.exp (y j) = 1 := by rw [← Real.exp_add]; simp
    calc
      _ = ε * (∑ k, Real.exp (B k j - rowPot ε B x y k)) *
          (Real.exp (-y j) * Real.exp (y j)) + ε ^ 2 * Real.exp (-y j) := by ring
      _ = _ := by rw [he]; ring
  · intro i
    simp only [colW, colA, scaled]
    field_simp [hS.ne', hD.ne', Real.exp_ne_zero]
    simp_rw [show ∀ k, Real.exp (B k j - rowPot ε B x y k + y j) =
        Real.exp (y j) * Real.exp (B k j - rowPot ε B x y k) by
      intro k; rw [← Real.exp_add]; congr 1 <;> ring]
    rw [← Finset.mul_sum]
    ring

/-- The derivative of a sweep has the stochastic block form, with controlled forcing. -/
theorem sweep_hasDerivAt [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε) (t e : ℝ)
    (B : ℝ → Fin n → Fin n → ℝ) (x y : ℝ → Fin n → ℝ)
    (B1 : Fin n → Fin n → ℝ) (x1 y1 : Fin n → ℝ)
    (hB : ∀ i j, HasDerivAt (fun s => B s i j) (B1 i j) t)
    (hx : ∀ i, HasDerivAt (fun s => x s i) (x1 i) t)
    (hy : ∀ j, HasDerivAt (fun s => y s j) (y1 j) t) :
    let X := scaled (B t) (x t, y t)
    let x' := fun s => rowPot ε (B s) (x s) (y s)
    let Y := scaled (B t) (x' t, y t)
    let α := fun i => ε / ((∑ l, X i l) + ε)
    let P := fun i j => X i j / ∑ l, X i l
    let β := fun j => ε / ((∑ k, Y k j) + ε)
    let Q := fun j i => Y i j / ∑ k, Y k j
    let fx := fun i => ∑ j, rowW ε (B t) (x t) (y t) i j * B1 i j
    let vx' := fun i => α i * x1 i + (1 - α i) * (∑ j, P i j * y1 j) + fx i
    let fy := fun j => -∑ i, colW ε (B t) (x' t) (y t) j i * B1 i j
    let vy' := fun j => β j * y1 j + (1 - β j) * (∑ i, Q j i * vx' i) + fy j
    (∀ i, HasDerivAt (fun s => (sweep ε (B s) (x s, y s)).1 i) (vx' i) t) ∧
    (∀ j, HasDerivAt (fun s => (sweep ε (B s) (x s, y s)).2 j) (vy' j) t) ∧
    ((∀ i j, |B1 i j| ≤ e) → (∀ i, |fx i| ≤ e) ∧ ∀ j, |fy j| ≤ e) := by
  classical
  dsimp
  have hr := fun i => rowWeights_facts ε hε (B t) (x t) (y t) i
  have hc := fun j => colWeights_facts ε hε (B t)
    (rowPot ε (B t) (x t) (y t)) (y t) j
  have hcond := fun j => colWeights_conditional ε hε (B t) (x t) (y t) j
  let vx : Fin n → ℝ := fun i =>
    (∑ j, rowW ε (B t) (x t) (y t) i j * (B1 i j + y1 j)) +
      rowA ε (B t) (x t) (y t) i * x1 i
  have hrow (i j) : rowW ε (B t) (x t) (y t) i j =
      (1 - rowA ε (B t) (x t) (y t) i) *
        (scaled (B t) (x t, y t) i j / ∑ l, scaled (B t) (x t, y t) i l) := by
    simp only [rowW, rowA, scaled]
    have hs : 0 < ∑ l, Real.exp (B t i l + y t l) :=
      Finset.sum_pos' (fun l _ => (Real.exp_pos _).le)
        ⟨Classical.choice inferInstance, Finset.mem_univ _, Real.exp_pos _⟩
    have hd : 0 < ∑ l, Real.exp (B t i l + y t l) + ε * Real.exp (x t i) := by positivity
    field_simp [hs.ne', hd.ne', Real.exp_ne_zero]
    simp_rw [show ∀ l, Real.exp (B t i l - x t i + y t l) =
        Real.exp (-x t i) * Real.exp (B t i l + y t l) by
      intro l; rw [← Real.exp_add]; congr 1 <;> ring]
    rw [← Finset.mul_sum]
    ring_nf
  have hvx (i) : vx i = ε / ((∑ l, scaled (B t) (x t, y t) i l) + ε) * x1 i +
      (1 - ε / ((∑ l, scaled (B t) (x t, y t) i l) + ε)) *
        (∑ j, (scaled (B t) (x t, y t) i j / ∑ l, scaled (B t) (x t, y t) i l) * y1 j) +
      ∑ j, rowW ε (B t) (x t) (y t) i j * B1 i j := by
    rw [← (hr i).2.2.2.1]
    have hyw : ∑ j, rowW ε (B t) (x t) (y t) i j * y1 j =
        (1 - rowA ε (B t) (x t) (y t) i) *
          ∑ j, (scaled (B t) (x t, y t) i j / ∑ l, scaled (B t) (x t, y t) i l) * y1 j := by
      simp_rw [hrow]
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      ring
    simp only [vx]
    rw [Finset.sum_congr rfl (fun j _ => mul_add _ _ _), Finset.sum_add_distrib]
    rw [hyw]
    ring
  have hx' : ∀ i, HasDerivAt (fun s => rowPot ε (B s) (x s) (y s) i) (vx i) t :=
    fun i => rowPot_hasDerivAt ε hε t B x y B1 x1 y1 hB hx hy i
  constructor
  · intro i
    convert hx' i using 1
    · rfl
    · exact (hvx i).symm
  constructor
  · intro j
    have H := colPot_hasDerivAt ε hε t B
      (fun s => rowPot ε (B s) (x s) (y s)) y B1 vx y1 hB hx' hy j
    rw [hcond j |>.1] at H
    have hw := (hcond j).2
    have hone : 1 - colA ε (B t) (rowPot ε (B t) (x t) (y t)) (y t) j ≠ 0 := by
      simp only [colA]
      have hs : 0 < ∑ k, Real.exp (B t k j - rowPot ε (B t) (x t) (y t) k) :=
        Finset.sum_pos' (fun k _ => (Real.exp_pos _).le)
          ⟨Classical.choice inferInstance, Finset.mem_univ _, Real.exp_pos _⟩
      have hd : 0 < (∑ k, Real.exp (B t k j - rowPot ε (B t) (x t) (y t) k)) +
          ε * Real.exp (-y t j) := by positivity
      rw [show 1 - ε * Real.exp (-y t j) /
          ((∑ k, Real.exp (B t k j - rowPot ε (B t) (x t) (y t) k)) +
            ε * Real.exp (-y t j)) =
          (∑ k, Real.exp (B t k j - rowPot ε (B t) (x t) (y t) k)) /
            ((∑ k, Real.exp (B t k j - rowPot ε (B t) (x t) (y t) k)) +
              ε * Real.exp (-y t j)) by field_simp [hd.ne']; ring]
      exact div_ne_zero hs.ne' hd.ne'
    have hw' (i) : colW ε (B t) (rowPot ε (B t) (x t) (y t)) (y t) j i =
        (1 - colA ε (B t) (rowPot ε (B t) (x t) (y t)) (y t) j) *
          (scaled (B t) (rowPot ε (B t) (x t) (y t), y t) i j /
            ∑ k, scaled (B t) (rowPot ε (B t) (x t) (y t), y t) k j) := by
      have := (div_eq_iff hone).mp (hw i)
      linarith
    have hq : (1 - colA ε (B t) (rowPot ε (B t) (x t) (y t)) (y t) j) *
        (∑ i, (scaled (B t) (rowPot ε (B t) (x t) (y t), y t) i j /
          ∑ k, scaled (B t) (rowPot ε (B t) (x t) (y t), y t) k j) * vx i) =
        ∑ i, colW ε (B t) (rowPot ε (B t) (x t) (y t)) (y t) j i * vx i := by
      simp_rw [hw']
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [(hcond j).1] at hq
    apply H.congr_deriv
    simp_rw [← hvx]
    rw [hq]
    rw [Finset.sum_congr rfl (fun i _ => mul_sub _ _ _), Finset.sum_sub_distrib]
    ring
  · intro he
    constructor
    · intro i
      calc
        |∑ j, rowW ε (B t) (x t) (y t) i j * B1 i j| ≤
            ∑ j, rowW ε (B t) (x t) (y t) i j * |B1 i j| := by
              calc
                _ ≤ ∑ j, |rowW ε (B t) (x t) (y t) i j * B1 i j| :=
                  Finset.abs_sum_le_sum_abs _ _
                _ = _ := by simp [abs_mul, abs_of_nonneg ((hr i).1 _)]
        _ ≤ e * ∑ j, rowW ε (B t) (x t) (y t) i j := by
              rw [Finset.mul_sum]
              apply Finset.sum_le_sum
              intro j _
              rw [mul_comm e]
              exact mul_le_mul_of_nonneg_left (he i j) ((hr i).1 j)
        _ ≤ e := by
              apply mul_le_of_le_one_right
              · exact le_trans (abs_nonneg _) (he i (Classical.choice inferInstance))
              · linarith [(hr i).2.2.1, (hr i).2.1]
    · intro j
      rw [abs_neg]
      calc
        |∑ i, colW ε (B t) (rowPot ε (B t) (x t) (y t)) (y t) j i * B1 i j| ≤
            ∑ i, colW ε (B t) (rowPot ε (B t) (x t) (y t)) (y t) j i * |B1 i j| := by
              calc
                _ ≤ ∑ i, |colW ε (B t) (rowPot ε (B t) (x t) (y t)) (y t) j i * B1 i j| :=
                  Finset.abs_sum_le_sum_abs _ _
                _ = _ := by simp [abs_mul, abs_of_nonneg ((hc j).1 _)]
        _ ≤ e * ∑ i, colW ε (B t) (rowPot ε (B t) (x t) (y t)) (y t) j i := by
              rw [Finset.mul_sum]
              apply Finset.sum_le_sum
              intro i _
              rw [mul_comm e]
              exact mul_le_mul_of_nonneg_left (he i j) ((hc j).1 i)
        _ ≤ e := by
              apply mul_le_of_le_one_right
              · exact le_trans (abs_nonneg _) (he (Classical.choice inferInstance) j)
              · linarith [(hc j).2.2, (hc j).2.1]

/-- With fixed data, the sweep derivative is exactly the unforced stochastic block map. -/
theorem sweep_state_osc [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε) (t : ℝ)
    (B : Fin n → Fin n → ℝ) (x y : ℝ → Fin n → ℝ) (x1 y1 : Fin n → ℝ)
    (hx : ∀ i, HasDerivAt (fun s => x s i) (x1 i) t)
    (hy : ∀ j, HasDerivAt (fun s => y s j) (y1 j) t) :
    let X := scaled B (x t, y t)
    let x' := fun s => rowPot ε B (x s) (y s)
    let Y := scaled B (x' t, y t)
    let α := fun i => ε / ((∑ l, X i l) + ε)
    let P := fun i j => X i j / ∑ l, X i l
    let β := fun j => ε / ((∑ k, Y k j) + ε)
    let Q := fun j i => Y i j / ∑ k, Y k j
    let vx' := fun i => α i * x1 i + (1 - α i) * ∑ j, P i j * y1 j
    let vy' := fun j => β j * y1 j + (1 - β j) * ∑ i, Q j i * vx' i
    (∀ i, HasDerivAt (fun s => (sweep ε B (x s, y s)).1 i) (vx' i) t) ∧
      ∀ j, HasDerivAt (fun s => (sweep ε B (x s, y s)).2 j) (vy' j) t := by
  classical
  have hB : ∀ i j, HasDerivAt (fun _s : ℝ => B i j) 0 t := fun i j => hasDerivAt_const _ _
  have H := sweep_hasDerivAt ε hε t 0 (fun _ => B) x y (fun _ _ => 0) x1 y1 hB hx hy
  constructor
  · simpa only [mul_zero, Finset.sum_const_zero, add_zero] using H.1
  · simpa only [mul_zero, Finset.sum_const_zero, add_zero, neg_zero] using H.2.1

#print axioms colWeights_conditional
#print axioms sweep_hasDerivAt
#print axioms sweep_state_osc

end TensorEngine.SinkhornSensitivity
