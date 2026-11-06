import TensorEngine.Proofs.SinkhornSensitivity.BlockOsc

/-! Forced estimates for the two-block Jacobian. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

private lemma stochastic_abs_le {n : ℕ} (R : Fin n → Fin n → ℝ) (v : Fin n → ℝ)
    (e : ℝ) (hR0 : ∀ i j, 0 ≤ R i j) (hR1 : ∀ i, ∑ j, R i j = 1)
    (hv : ∀ j, |v j| ≤ e) (i : Fin n) : |∑ j, R i j * v j| ≤ e := by
  calc
    |∑ j, R i j * v j| ≤ ∑ j, |R i j * v j| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ j, R i j * |v j| := by
      apply Finset.sum_congr rfl
      intro j _
      rw [abs_mul, abs_of_nonneg (hR0 i j)]
    _ ≤ ∑ j, R i j * e := Finset.sum_le_sum fun j _ ↦
      mul_le_mul_of_nonneg_left (hv j) (hR0 i j)
    _ = e := by rw [← Finset.sum_mul, hR1 i, one_mul]

/-- Each unforced block output stays within the input oscillation of its old coordinate. -/
theorem block_avg {n : ℕ} (d : ℝ) (P Q : Fin n → Fin n → ℝ)
    (α β vx vy : Fin n → ℝ)
    (hP0 : ∀ i j, 0 ≤ P i j) (hP1 : ∀ i, ∑ j, P i j = 1)
    (hQ0 : ∀ j i, 0 ≤ Q j i) (hQ1 : ∀ j, ∑ i, Q j i = 1)
    (hα : ∀ i, 0 ≤ α i ∧ α i ≤ 1) (hβ : ∀ j, 0 ≤ β j ∧ β j ≤ 1)
    (hv : OscLe (vx, vy) d) :
    (∀ i, |(α i * vx i + (1 - α i) * ∑ j, P i j * vy j) - vx i| ≤ d) ∧
    (∀ j, |(β j * vy j + (1 - β j) * ∑ i, Q j i *
      (α i * vx i + (1 - α i) * ∑ l, P i l * vy l)) - vy j| ≤ d) := by
  let bx : Fin n → ℝ := fun i ↦ α i * vx i + (1 - α i) * ∑ j, P i j * vy j
  have hbx (i : Fin n) : |bx i - vx i| ≤ d := by
    have hs : |∑ j, P i j * (vy j - vx i)| ≤ d :=
      stochastic_abs_le P (fun j ↦ vy j - vx i) d hP0 hP1
        (fun j ↦ hv (Sum.inr j) (Sum.inl i)) i
    have h1 : 0 ≤ 1 - α i := sub_nonneg.mpr (hα i).2
    dsimp [bx]
    rw [show α i * vx i + (1 - α i) * ∑ j, P i j * vy j - vx i =
      (1 - α i) * ∑ j, P i j * (vy j - vx i) by
        simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hP1]; ring,
      abs_mul, abs_of_nonneg h1]
    have hd : 0 ≤ d := le_trans (abs_nonneg (vx i - vx i))
      (hv (Sum.inl i) (Sum.inl i))
    exact le_trans (mul_le_mul_of_nonneg_left hs h1) (by nlinarith [(hα i).1])
  have hby (j : Fin n) :
      |(β j * vy j + (1 - β j) * ∑ i, Q j i * bx i) - vy j| ≤ d := by
    have horig (i l : Fin n) : |vy l - vy j| ≤ d := hv (Sum.inr l) (Sum.inr j)
    have hinner (i : Fin n) : |bx i - vy j| ≤ d := by
      have hp := stochastic_abs_le P (fun l ↦ vy l - vy j) d hP0 hP1 (horig i) i
      have hx := hv (Sum.inl i) (Sum.inr j)
      have ha := hα i
      have hna : 0 ≤ 1 - α i := by linarith
      dsimp [bx]
      rw [show α i * vx i + (1 - α i) * ∑ l, P i l * vy l - vy j =
        α i * (vx i - vy j) + (1 - α i) * ∑ l, P i l * (vy l - vy j) by
          simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hP1]; ring]
      calc
        |_ + _| ≤ |α i * (vx i - vy j)| + |(1 - α i) * ∑ l, P i l * (vy l - vy j)| := abs_add_le _ _
        _ = α i * |vx i - vy j| + (1 - α i) * |∑ l, P i l * (vy l - vy j)| := by
          rw [abs_mul, abs_mul, abs_of_nonneg ha.1, abs_of_nonneg hna]
        _ ≤ α i * d + (1 - α i) * d :=
          add_le_add (mul_le_mul_of_nonneg_left hx ha.1)
            (mul_le_mul_of_nonneg_left hp hna)
        _ = d := by ring
    have hq := stochastic_abs_le Q (fun i ↦ bx i - vy j) d hQ0 hQ1 hinner j
    have hb := hβ j
    have hnb : 0 ≤ 1 - β j := by linarith
    rw [show β j * vy j + (1 - β j) * ∑ i, Q j i * bx i - vy j =
      (1 - β j) * ∑ i, Q j i * (bx i - vy j) by
        simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hQ1]; ring,
      abs_mul, abs_of_nonneg hnb]
    have hd : 0 ≤ d := le_trans (abs_nonneg (vy j - vy j))
      (hv (Sum.inr j) (Sum.inr j))
    exact le_trans (mul_le_mul_of_nonneg_left hq hnb) (by nlinarith [hb.1])
  exact ⟨hbx, hby⟩

/-- Bounded additive forcing enlarges the block oscillation by at most four forcing radii. -/
theorem block_forced_osc {n : ℕ} (τ a d e : ℝ) (P Q : Fin n → Fin n → ℝ)
    (α β vx vy fx fy : Fin n → ℝ)
    (hτ0 : 0 ≤ τ) (hτ1 : τ ≤ 1) (ha0 : 0 ≤ a) (ha1 : a ≤ 1)
    (hP0 : ∀ i j, 0 ≤ P i j) (hP1 : ∀ i, ∑ j, P i j = 1)
    (htv : ∀ i k, ∑ j, max (P i j - P k j) 0 ≤ τ)
    (hQ0 : ∀ j i, 0 ≤ Q j i) (hQ1 : ∀ j, ∑ i, Q j i = 1)
    (hα : ∀ i, 0 ≤ α i ∧ α i ≤ a) (hβ : ∀ j, 0 ≤ β j ∧ β j ≤ a)
    (hv : OscLe (vx, vy) d) (he0 : 0 ≤ e)
    (hfx : ∀ i, |fx i| ≤ e) (hfy : ∀ j, |fy j| ≤ e) :
    OscLe
      (fun i => α i * vx i + (1 - α i) * ∑ j, P i j * vy j + fx i,
       fun j => β j * vy j + (1 - β j) * ∑ i, Q j i *
         (α i * vx i + (1 - α i) * ∑ l, P i l * vy l + fx i) + fy j)
      ((1 - (1 - a) ^ 2 * (1 - τ)) * d + 4 * e) := by
  let bx : Fin n → ℝ := fun i ↦ α i * vx i + (1 - α i) * ∑ j, P i j * vy j
  let bout : Fin n → ℝ := fun j ↦ β j * vy j + (1 - β j) * ∑ i, Q j i * bx i
  let dx : Fin n → ℝ := fx
  let dy : Fin n → ℝ := fun j ↦ (1 - β j) * ∑ i, Q j i * fx i + fy j
  let xforced : Fin n → ℝ := fun i ↦ bx i + dx i
  let yforced : Fin n → ℝ := fun j ↦ bout j + dy j
  let xraw : Fin n → ℝ := fun i ↦
    α i * vx i + (1 - α i) * ∑ j, P i j * vy j + fx i
  let yraw : Fin n → ℝ := fun j ↦
    β j * vy j + (1 - β j) * ∑ i, Q j i *
      (α i * vx i + (1 - α i) * ∑ l, P i l * vy l + fx i) + fy j
  have hxforced (i : Fin n) :
      α i * vx i + (1 - α i) * ∑ j, P i j * vy j + fx i = xforced i := by
    rfl
  have hyforced (j : Fin n) :
      β j * vy j + (1 - β j) * ∑ i, Q j i *
        (α i * vx i + (1 - α i) * ∑ l, P i l * vy l + fx i) + fy j =
        yforced j := by
    dsimp [yforced, bout, dy, bx]
    simp_rw [mul_add]
    rw [Finset.sum_add_distrib]
    ring
  have hbase : OscLe (bx, bout) ((1 - (1 - a) ^ 2 * (1 - τ)) * d) :=
    block_jacobian_osc τ a d P Q α β vx vy hτ0 hτ1 ha0 ha1 hP0 hP1 htv
      hQ0 hQ1 hα hβ hv
  have hdx (i : Fin n) : |dx i| ≤ 2 * e := by
    dsimp [dx]
    linarith [hfx i]
  have hdy (j : Fin n) : |dy j| ≤ 2 * e := by
    have hs := stochastic_abs_le Q fx e hQ0 hQ1 hfx j
    have hb := hβ j
    have hnb : 0 ≤ 1 - β j := by linarith
    have hba : β j ≤ 1 := le_trans hb.2 ha1
    dsimp [dy]
    calc
      |(1 - β j) * ∑ i, Q j i * fx i + fy j| ≤
          |(1 - β j) * ∑ i, Q j i * fx i| + |fy j| := abs_add_le _ _
      _ = (1 - β j) * |∑ i, Q j i * fx i| + |fy j| := by
        rw [abs_mul, abs_of_nonneg hnb]
      _ ≤ (1 - β j) * e + e :=
        add_le_add (mul_le_mul_of_nonneg_left hs hnb) (hfy j)
      _ ≤ 2 * e := by nlinarith
  change OscLe (xraw, yraw) _
  have hout (t : Fin n ⊕ Fin n) :
      Sum.elim xraw yraw t = Sum.elim xforced yforced t := by
    cases t with
    | inl i => exact hxforced i
    | inr j => exact hyforced j
  intro p q
  rw [hout p, hout q]
  have hsplit (t : Fin n ⊕ Fin n) :
      Sum.elim xforced yforced t = Sum.elim bx bout t + Sum.elim dx dy t := by
    cases t <;> rfl
  rw [hsplit p, hsplit q]
  have hp : |Sum.elim dx dy p| ≤ 2 * e := by
    cases p with
    | inl i => exact hdx i
    | inr j => exact hdy j
  have hq : |Sum.elim dx dy q| ≤ 2 * e := by
    cases q with
    | inl i => exact hdx i
    | inr j => exact hdy j
  have hpert : |Sum.elim dx dy p - Sum.elim dx dy q| ≤ 4 * e := by
    calc
      |_ - _| ≤ |Sum.elim dx dy p| + |Sum.elim dx dy q| := abs_sub _ _
      _ ≤ 2 * e + 2 * e := add_le_add hp hq
      _ = 4 * e := by ring
  have hb := hbase p q
  calc
    |_ + _ - (_ + _)| = |(Sum.elim bx bout p - Sum.elim bx bout q) +
        (Sum.elim dx dy p - Sum.elim dx dy q)| := by ring_nf
    _ ≤ |Sum.elim bx bout p - Sum.elim bx bout q| +
        |Sum.elim dx dy p - Sum.elim dx dy q| := abs_add_le _ _
    _ ≤ (1 - (1 - a) ^ 2 * (1 - τ)) * d + 4 * e := add_le_add hb hpert

/-- Forced block outputs remain close to their corresponding old coordinates. -/
theorem forced_avg {n : ℕ} (d e : ℝ) (P Q : Fin n → Fin n → ℝ)
    (α β vx vy fx fy : Fin n → ℝ)
    (hP0 : ∀ i j, 0 ≤ P i j) (hP1 : ∀ i, ∑ j, P i j = 1)
    (hQ0 : ∀ j i, 0 ≤ Q j i) (hQ1 : ∀ j, ∑ i, Q j i = 1)
    (hα : ∀ i, 0 ≤ α i ∧ α i ≤ 1) (hβ : ∀ j, 0 ≤ β j ∧ β j ≤ 1)
    (hv : OscLe (vx, vy) d) (he0 : 0 ≤ e)
    (hfx : ∀ i, |fx i| ≤ e) (hfy : ∀ j, |fy j| ≤ e) :
    (∀ j, |(β j * vy j + (1 - β j) * ∑ i, Q j i *
      (α i * vx i + (1 - α i) * ∑ l, P i l * vy l + fx i) + fy j) - vy j| ≤
      d + 2 * e) ∧
    (∀ i, |(α i * vx i + (1 - α i) * ∑ j, P i j * vy j + fx i) - vx i| ≤
      d + e) := by
  let bx : Fin n → ℝ := fun i ↦ α i * vx i + (1 - α i) * ∑ j, P i j * vy j
  let bout : Fin n → ℝ := fun j ↦ β j * vy j + (1 - β j) * ∑ i, Q j i * bx i
  obtain ⟨hbx, hby⟩ := block_avg d P Q α β vx vy hP0 hP1 hQ0 hQ1 hα hβ hv
  constructor
  · intro j
    have hs := stochastic_abs_le Q fx e hQ0 hQ1 hfx j
    have hnb : 0 ≤ 1 - β j := by linarith [(hβ j).2]
    have hdelta : |(1 - β j) * ∑ i, Q j i * fx i + fy j| ≤ 2 * e := by
      calc
        |_ + _| ≤ |(1 - β j) * ∑ i, Q j i * fx i| + |fy j| := abs_add_le _ _
        _ = (1 - β j) * |∑ i, Q j i * fx i| + |fy j| := by
          rw [abs_mul, abs_of_nonneg hnb]
        _ ≤ (1 - β j) * e + e := add_le_add
          (mul_le_mul_of_nonneg_left hs hnb) (hfy j)
        _ ≤ 2 * e := by nlinarith [(hβ j).1]
    have hb := hby j
    have heq :
        β j * vy j + (1 - β j) * ∑ i, Q j i *
          (α i * vx i + (1 - α i) * ∑ l, P i l * vy l + fx i) + fy j - vy j =
        (bout j - vy j) + ((1 - β j) * ∑ i, Q j i * fx i + fy j) := by
      dsimp [bout, bx]
      simp_rw [mul_add]
      rw [Finset.sum_add_distrib]
      ring
    rw [heq]
    exact le_trans (abs_add_le _ _) (add_le_add hb hdelta)
  · intro i
    have hb := hbx i
    rw [show α i * vx i + (1 - α i) * ∑ j, P i j * vy j + fx i - vx i =
      (bx i - vx i) + fx i by dsimp [bx]; ring]
    exact le_trans (abs_add_le _ _) (add_le_add hb (hfx i))

#print axioms block_avg
#print axioms block_forced_osc
#print axioms forced_avg

end TensorEngine.SinkhornSensitivity

