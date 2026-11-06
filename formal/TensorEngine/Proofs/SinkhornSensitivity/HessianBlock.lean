import TensorEngine.Proofs.SinkhornSensitivity.SweepJacobian

/-! Algebraic block form of the weighted derivative expressions. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

private lemma one_sub_rowA_pos [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (i : Fin n) :
    0 < 1 - rowA ε B x y i := by
  have h := rowWeights_facts ε hε B x y i
  have hs : 0 < ∑ j, rowW ε B x y i j :=
    Finset.sum_pos' (fun j _ => h.1 j) ⟨Classical.choice inferInstance,
      Finset.mem_univ _, by
        simp only [rowW]
        positivity⟩
  linarith [h.2.2.1]

private lemma rowW_eq [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (i j : Fin n) :
    rowW ε B x y i j = (1 - rowA ε B x y i) *
      (scaled B (x, y) i j / ∑ l, scaled B (x, y) i l) := by
  have h := (rowWeights_facts ε hε B x y i).2.2.2.2 j
  have hm := (div_eq_iff (ne_of_gt (one_sub_rowA_pos ε hε B x y i))).mp h
  nlinarith

private lemma one_sub_colA_pos [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (j : Fin n) :
    0 < 1 - colA ε B x y j := by
  have h := colWeights_facts ε hε B x y j
  have hs : 0 < ∑ i, colW ε B x y j i :=
    Finset.sum_pos' (fun i _ => h.1 i) ⟨Classical.choice inferInstance,
      Finset.mem_univ _, by
        simp only [colW]
        positivity⟩
  linarith [h.2.2]

private lemma colW_eq [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (x0 y0 : Fin n → ℝ) (j i : Fin n) :
    colW ε B (rowPot ε B x0 y0) y0 j i =
      (1 - colA ε B (rowPot ε B x0 y0) y0 j) *
        (scaled B (rowPot ε B x0 y0, y0) i j /
          ∑ k, scaled B (rowPot ε B x0 y0, y0) k j) := by
  have h := (colWeights_conditional ε hε B x0 y0 j).2 i
  have hm := (div_eq_iff (ne_of_gt
    (one_sub_colA_pos ε hε B (rowPot ε B x0 y0) y0 j))).mp h
  nlinarith

/-- The row derivative expression is the first stochastic block plus its forcing. -/
theorem row_expr_block [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (x0 y0 : Fin n → ℝ)
    (c : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (i : Fin n) :
    let X := scaled B (x0, y0)
    let α := fun i => ε / ((∑ l, X i l) + ε)
    let P := fun i j => X i j / ∑ l, X i l
    ∑ j, rowW ε B x0 y0 i j * (c i j + y j) + rowA ε B x0 y0 i * x i =
      α i * x i + (1 - α i) * ∑ j, P i j * y j +
        ∑ j, rowW ε B x0 y0 i j * c i j := by
  dsimp
  rw [← (rowWeights_facts ε hε B x0 y0 i).2.2.2.1]
  have hyw : ∑ j, rowW ε B x0 y0 i j * y j =
      (1 - rowA ε B x0 y0 i) *
        ∑ j, (scaled B (x0, y0) i j / ∑ l, scaled B (x0, y0) i l) * y j := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    rw [rowW_eq ε hε B x0 y0]
    ring
  rw [Finset.sum_congr rfl (fun j _ => mul_add _ _ _), Finset.sum_add_distrib, hyw]
  ring

/-- The column derivative expression is the second stochastic block minus its forcing. -/
theorem col_expr_block [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (x0 y0 : Fin n → ℝ)
    (c : Fin n → Fin n → ℝ) (x' y : Fin n → ℝ) (j : Fin n) :
    let Y := scaled B (rowPot ε B x0 y0, y0)
    let β := fun j => ε / ((∑ k, Y k j) + ε)
    let Q := fun j i => Y i j / ∑ k, Y k j
    ∑ i, colW ε B (rowPot ε B x0 y0) y0 j i * (x' i - c i j) +
        colA ε B (rowPot ε B x0 y0) y0 j * y j =
      β j * y j + (1 - β j) * ∑ i, Q j i * x' i -
        ∑ i, colW ε B (rowPot ε B x0 y0) y0 j i * c i j := by
  dsimp
  rw [← (colWeights_conditional ε hε B x0 y0 j).1]
  have hxw : ∑ i, colW ε B (rowPot ε B x0 y0) y0 j i * x' i =
      (1 - colA ε B (rowPot ε B x0 y0) y0 j) *
        ∑ i, (scaled B (rowPot ε B x0 y0, y0) i j /
          ∑ k, scaled B (rowPot ε B x0 y0, y0) k j) * x' i := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [colW_eq ε hε B x0 y0]
    ring
  rw [Finset.sum_congr rfl (fun i _ => mul_sub _ _ _), Finset.sum_sub_distrib, hxw]
  ring

/-- Row and column forcing averages preserve a uniform absolute bound. -/
theorem weighted_abs_le [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (x0 y0 : Fin n → ℝ)
    (c : Fin n → Fin n → ℝ) (e : ℝ) (h : ∀ i j, |c i j| ≤ e) :
    (∀ i, |∑ j, rowW ε B x0 y0 i j * c i j| ≤ e) ∧
      ∀ j, |∑ i, colW ε B (rowPot ε B x0 y0) y0 j i * c i j| ≤ e := by
  constructor
  · intro i
    have hw := rowWeights_facts ε hε B x0 y0 i
    calc
      |∑ j, rowW ε B x0 y0 i j * c i j| ≤
          ∑ j, rowW ε B x0 y0 i j * |c i j| := by
        calc
          |∑ j, rowW ε B x0 y0 i j * c i j| ≤
              ∑ j, |rowW ε B x0 y0 i j * c i j| := Finset.abs_sum_le_sum_abs _ _
          _ = _ := by simp [abs_mul, abs_of_nonneg (hw.1 _)]
      _ ≤ e * ∑ j, rowW ε B x0 y0 i j := by
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun j _ => by
          rw [mul_comm e]; exact mul_le_mul_of_nonneg_left (h i j) (hw.1 j)
      _ ≤ e := by
        apply mul_le_of_le_one_right
        · exact le_trans (abs_nonneg _) (h i (Classical.choice inferInstance))
        · linarith [hw.2.2.1, hw.2.1]
  · intro j
    have hw := colWeights_facts ε hε B (rowPot ε B x0 y0) y0 j
    calc
      |∑ i, colW ε B (rowPot ε B x0 y0) y0 j i * c i j| ≤
          ∑ i, colW ε B (rowPot ε B x0 y0) y0 j i * |c i j| := by
        calc
          |∑ i, colW ε B (rowPot ε B x0 y0) y0 j i * c i j| ≤
              ∑ i, |colW ε B (rowPot ε B x0 y0) y0 j i * c i j| :=
            Finset.abs_sum_le_sum_abs _ _
          _ = _ := by simp [abs_mul, abs_of_nonneg (hw.1 _)]
      _ ≤ e * ∑ i, colW ε B (rowPot ε B x0 y0) y0 j i := by
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun i _ => by
          rw [mul_comm e]; exact mul_le_mul_of_nonneg_left (h i j) (hw.1 i)
      _ ≤ e := by
        apply mul_le_of_le_one_right
        · exact le_trans (abs_nonneg _) (h (Classical.choice inferInstance) j)
        · linarith [hw.2.2, hw.2.1]

/-- The conditional block coefficients are stochastic and the floor weights lie in `[0,1]`. -/
theorem block_weights_facts [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (x0 y0 : Fin n → ℝ) :
    let X := scaled B (x0, y0)
    let α := fun i => ε / ((∑ l, X i l) + ε)
    let P := fun i j => X i j / ∑ l, X i l
    let Y := scaled B (rowPot ε B x0 y0, y0)
    let β := fun j => ε / ((∑ k, Y k j) + ε)
    let Q := fun j i => Y i j / ∑ k, Y k j
    (∀ i j, 0 ≤ P i j) ∧ (∀ i, ∑ j, P i j = 1) ∧
    (∀ j i, 0 ≤ Q j i) ∧ (∀ j, ∑ i, Q j i = 1) ∧
    (∀ i, 0 ≤ α i ∧ α i ≤ 1) ∧ ∀ j, 0 ≤ β j ∧ β j ≤ 1 := by
  classical
  dsimp
  have xpos (i j) : 0 < scaled B (x0, y0) i j := Real.exp_pos _
  have ypos (i j) : 0 < scaled B (rowPot ε B x0 y0, y0) i j := Real.exp_pos _
  have xs (i) : 0 < ∑ l, scaled B (x0, y0) i l :=
    Finset.sum_pos' (fun l _ => (xpos i l).le)
      ⟨Classical.choice inferInstance, Finset.mem_univ _, xpos _ _⟩
  have ys (j) : 0 < ∑ k, scaled B (rowPot ε B x0 y0, y0) k j :=
    Finset.sum_pos' (fun k _ => (ypos k j).le)
      ⟨Classical.choice inferInstance, Finset.mem_univ _, ypos _ _⟩
  refine ⟨fun i j => div_nonneg (xpos i j).le (xs i).le, ?_,
    fun j i => div_nonneg (ypos i j).le (ys j).le, ?_, ?_, ?_⟩
  · intro i; rw [← Finset.sum_div]; exact div_self (xs i).ne'
  · intro j; rw [← Finset.sum_div]; exact div_self (ys j).ne'
  · intro i
    constructor
    · exact div_nonneg hε (by linarith [xs i])
    · exact (div_le_one (by linarith [xs i])).2 (by linarith [xs i])
  · intro j
    constructor
    · exact div_nonneg hε (by linarith [ys j])
    · exact (div_le_one (by linarith [ys j])).2 (by linarith [ys j])

#print axioms row_expr_block
#print axioms col_expr_block
#print axioms weighted_abs_le
#print axioms block_weights_facts

end TensorEngine.SinkhornSensitivity
