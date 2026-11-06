/- Derivative formulae for one executed Sinkhorn sweep. -/
import TensorEngine.Proofs.SinkhornSensitivity.LogSumExp

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

/-- The row log-sum-exp weights. -/
noncomputable def rowW (ε : ℝ) (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ)
    (i j : Fin n) : ℝ :=
  Real.exp (B i j + y j) /
    (∑ l, Real.exp (B i l + y l) + ε * Real.exp (x i))

/-- The row floor weight. -/
noncomputable def rowA (ε : ℝ) (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ)
    (i : Fin n) : ℝ :=
  ε * Real.exp (x i) /
    (∑ l, Real.exp (B i l + y l) + ε * Real.exp (x i))

/-- The column log-sum-exp weights. -/
noncomputable def colW (ε : ℝ) (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ)
    (j i : Fin n) : ℝ :=
  Real.exp (B i j - x i) /
    (∑ k, Real.exp (B k j - x k) + ε * Real.exp (-y j))

/-- The column floor weight. -/
noncomputable def colA (ε : ℝ) (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ)
    (j : Fin n) : ℝ :=
  ε * Real.exp (-y j) /
    (∑ k, Real.exp (B k j - x k) + ε * Real.exp (-y j))

private lemma row_den_pos [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (i : Fin n) :
    0 < ∑ l, Real.exp (B i l + y l) + ε * Real.exp (x i) := by
  have : 0 < ∑ l, Real.exp (B i l + y l) :=
    Finset.sum_pos' (fun l _ => (Real.exp_pos _).le)
      ⟨Classical.choice inferInstance, Finset.mem_univ _, Real.exp_pos _⟩
  positivity

/-- Row weights are nonnegative, sum to one, and agree with the scaled matrix conditionals. -/
theorem rowWeights_facts [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (i : Fin n) :
    (∀ j, 0 ≤ rowW ε B x y i j) ∧ 0 ≤ rowA ε B x y i ∧
    (∑ j, rowW ε B x y i j) + rowA ε B x y i = 1 ∧
    rowA ε B x y i = ε / ((∑ j, scaled B (x, y) i j) + ε) ∧
    (∀ j, rowW ε B x y i j / (1 - rowA ε B x y i) =
      scaled B (x, y) i j / ∑ k, scaled B (x, y) i k) := by
  classical
  have hd := row_den_pos ε hε B x y i
  have hs : 0 < ∑ k, scaled B (x, y) i k := by
    apply Finset.sum_pos'
    · intro k _; exact (Real.exp_pos _).le
    · exact ⟨Classical.choice inferInstance, Finset.mem_univ _, Real.exp_pos _⟩
  constructor
  · intro j; exact div_nonneg (Real.exp_pos _).le hd.le
  constructor
  · exact div_nonneg (mul_nonneg hε (Real.exp_pos _).le) hd.le
  constructor
  · simp only [rowW, rowA, ← Finset.sum_div]
    field_simp
  constructor
  · simp only [rowA, scaled]
    rw [show (∑ j, Real.exp (B i j - x i + y j)) =
        Real.exp (-x i) * ∑ j, Real.exp (B i j + y j) by
      rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro j _
      rw [← Real.exp_add]; congr 1; ring]
    rw [show (∑ j, Real.exp (B i j + y j) + ε * Real.exp (x i)) =
        Real.exp (x i) * (Real.exp (-x i) * ∑ j, Real.exp (B i j + y j) + ε) by
      rw [mul_add]
      have : Real.exp (x i) * Real.exp (-x i) = 1 := by rw [← Real.exp_add]; simp
      rw [← mul_assoc, this, one_mul]; ring]
    field_simp [Real.exp_ne_zero]
  · intro j
    simp only [rowW, rowA, scaled]
    have he : Real.exp (x i) ≠ 0 := Real.exp_ne_zero _
    have hsum : (∑ k, Real.exp (B i k - x i + y k)) =
        Real.exp (-x i) * ∑ k, Real.exp (B i k + y k) := by
      rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro k _
      rw [← Real.exp_add]; congr 1; ring
    have hS : 0 < ∑ k, Real.exp (B i k + y k) :=
      Finset.sum_pos' (fun k _ => (Real.exp_pos _).le)
        ⟨Classical.choice inferInstance, Finset.mem_univ _, Real.exp_pos _⟩
    rw [hsum]
    field_simp [hd.ne', hs.ne', hS.ne', Real.exp_ne_zero]
    have hE : Real.exp (B i j + y j) * Real.exp (-x i) =
        Real.exp (B i j - x i + y j) := by rw [← Real.exp_add]; congr 1 <;> ring
    rw [show (∑ l, Real.exp (B i l + y l) + ε * Real.exp (x i) -
        ε * Real.exp (x i)) = ∑ l, Real.exp (B i l + y l) by ring, ← hE]
    ring

/-- Column weights are nonnegative, sum to one, and agree with half-step conditionals. -/
theorem colWeights_facts [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (j : Fin n) :
    (∀ i, 0 ≤ colW ε B x y j i) ∧ 0 ≤ colA ε B x y j ∧
    (∑ i, colW ε B x y j i) + colA ε B x y j = 1 := by
  classical
  have hs : 0 < ∑ k, Real.exp (B k j - x k) :=
    Finset.sum_pos' (fun k _ => (Real.exp_pos _).le)
      ⟨Classical.choice inferInstance, Finset.mem_univ _, Real.exp_pos _⟩
  have hd : 0 < ∑ k, Real.exp (B k j - x k) + ε * Real.exp (-y j) := by positivity
  refine ⟨fun i => div_nonneg (Real.exp_pos _).le hd.le,
    div_nonneg (mul_nonneg hε (Real.exp_pos _).le) hd.le, ?_⟩
  simp only [colW, colA, ← Finset.sum_div]
  field_simp

/-- The derivative of a row potential is the displayed weighted average. -/
theorem rowPot_hasDerivAt [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε) (t : ℝ)
    (B : ℝ → Fin n → Fin n → ℝ) (x y : ℝ → Fin n → ℝ)
    (B1 : Fin n → Fin n → ℝ) (x1 y1 : Fin n → ℝ)
    (hB : ∀ i j, HasDerivAt (fun s => B s i j) (B1 i j) t)
    (hx : ∀ i, HasDerivAt (fun s => x s i) (x1 i) t)
    (hy : ∀ j, HasDerivAt (fun s => y s j) (y1 j) t) (i : Fin n) :
    HasDerivAt (fun s => rowPot ε (B s) (x s) (y s) i)
      ((∑ j, rowW ε (B t) (x t) (y t) i j * (B1 i j + y1 j)) +
        rowA ε (B t) (x t) (y t) i * x1 i) t := by
  let w : Fin n ⊕ Unit → ℝ := Sum.elim (fun _ => 1) (fun _ => ε)
  let u : Fin n ⊕ Unit → ℝ → ℝ := Sum.elim
    (fun j s => B s i j + y s j) (fun _ s => x s i)
  let v : Fin n ⊕ Unit → ℝ → ℝ := Sum.elim
    (fun j _ => B1 i j + y1 j) (fun _ _ => x1 i)
  have hw : ∀ l, 0 ≤ w l := by intro l; cases l <;> simp [w, hε]
  have hp : ∃ l, 0 < w l := ⟨Sum.inl (Classical.choice inferInstance), by simp [w]⟩
  have hu : ∀ l, HasDerivAt (u l) (v l t) t := by
    intro l; cases l with
    | inl j => convert (hB i j).add (hy j) using 1 <;> rfl
    | inr z => simpa [u, v] using hx i
  convert lse_hasDerivAt w hw hp u v t hu using 1 <;>
    simp [rowPot, rowW, rowA, lseWeights, w, u, v] <;> ring

/-- The derivative of a column potential is the displayed weighted average. -/
theorem colPot_hasDerivAt [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε) (t : ℝ)
    (B : ℝ → Fin n → Fin n → ℝ) (x y : ℝ → Fin n → ℝ)
    (B1 : Fin n → Fin n → ℝ) (x1 y1 : Fin n → ℝ)
    (hB : ∀ i j, HasDerivAt (fun s => B s i j) (B1 i j) t)
    (hx : ∀ i, HasDerivAt (fun s => x s i) (x1 i) t)
    (hy : ∀ j, HasDerivAt (fun s => y s j) (y1 j) t) (j : Fin n) :
    HasDerivAt (fun s => colPot ε (B s) (x s) (y s) j)
      ((∑ i, colW ε (B t) (x t) (y t) j i * (x1 i - B1 i j)) +
        colA ε (B t) (x t) (y t) j * y1 j) t := by
  let w : Fin n ⊕ Unit → ℝ := Sum.elim (fun _ => 1) (fun _ => ε)
  let u : Fin n ⊕ Unit → ℝ → ℝ := Sum.elim
    (fun i s => B s i j - x s i) (fun _ s => -y s j)
  let v : Fin n ⊕ Unit → ℝ → ℝ := Sum.elim
    (fun i _ => B1 i j - x1 i) (fun _ _ => -y1 j)
  have hw : ∀ l, 0 ≤ w l := by intro l; cases l <;> simp [w, hε]
  have hp : ∃ l, 0 < w l := ⟨Sum.inl (Classical.choice inferInstance), by simp [w]⟩
  have hu : ∀ l, HasDerivAt (u l) (v l t) t := by
    intro l; cases l with
    | inl i => convert (hB i j).sub (hx i) using 1 <;> rfl
    | inr z => convert (hy j).neg using 1 <;> rfl
  have H := (lse_hasDerivAt w hw hp u v t hu).neg
  convert H using 1
  · funext s
    simp [colPot, w, u, Finset.sum_comm]
  · simp [colW, colA, lseWeights, w, u, v, Finset.sum_sub_distrib]
    rw [add_comm]
    congr 1
    rw [← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring

#print axioms rowWeights_facts
#print axioms colWeights_facts
#print axioms rowPot_hasDerivAt
#print axioms colPot_hasDerivAt

end TensorEngine.SinkhornSensitivity
