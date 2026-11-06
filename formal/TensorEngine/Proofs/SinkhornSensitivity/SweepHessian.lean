/- Second derivatives and variance bounds for one Sinkhorn sweep. -/
import TensorEngine.Proofs.SinkhornSensitivity.SweepDeriv

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

/-- The second row-potential derivative is a mean acceleration plus a bounded variance. -/
theorem rowPot_second [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε) (t d : ℝ)
    (B : ℝ → Fin n → Fin n → ℝ) (x y : ℝ → Fin n → ℝ)
    (B1 : ℝ → Fin n → Fin n → ℝ) (x1 y1 : ℝ → Fin n → ℝ)
    (B2 : Fin n → Fin n → ℝ) (x2 y2 : Fin n → ℝ)
    (hB : ∀ s i j, HasDerivAt (fun r => B r i j) (B1 s i j) s)
    (hx : ∀ s i, HasDerivAt (fun r => x r i) (x1 s i) s)
    (hy : ∀ s j, HasDerivAt (fun r => y r j) (y1 s j) s)
    (hB1 : ∀ i j, HasDerivAt (fun s => B1 s i j) (B2 i j) t)
    (hx1 : ∀ i, HasDerivAt (fun s => x1 s i) (x2 i) t)
    (hy1 : ∀ j, HasDerivAt (fun s => y1 s j) (y2 j) t)
    (i : Fin n)
    (hd : ∀ l m : Fin n ⊕ Unit,
      |Sum.elim (fun j => B1 t i j + y1 t j) (fun _ => x1 t i) l -
       Sum.elim (fun j => B1 t i j + y1 t j) (fun _ => x1 t i) m| ≤ d) :
    ∃ V : ℝ, 0 ≤ V ∧ V ≤ d ^ 2 / 4 ∧
      HasDerivAt
        (fun s => (∑ j, rowW ε (B s) (x s) (y s) i j *
          (B1 s i j + y1 s j)) + rowA ε (B s) (x s) (y s) i * x1 s i)
        ((∑ j, rowW ε (B t) (x t) (y t) i j * (B2 i j + y2 j)) +
          rowA ε (B t) (x t) (y t) i * x2 i + V) t := by
  let w : Fin n ⊕ Unit → ℝ := Sum.elim (fun _ => 1) (fun _ => ε)
  let u : Fin n ⊕ Unit → ℝ → ℝ := Sum.elim
    (fun j s => B s i j + y s j) (fun _ s => x s i)
  let v : Fin n ⊕ Unit → ℝ → ℝ := Sum.elim
    (fun j s => B1 s i j + y1 s j) (fun _ s => x1 s i)
  let a : Fin n ⊕ Unit → ℝ → ℝ := Sum.elim
    (fun j _ => B2 i j + y2 j) (fun _ _ => x2 i)
  let p := lseWeights w (fun l => u l t)
  let V := (∑ l, p l * v l t ^ 2) - (∑ l, p l * v l t) ^ 2
  have hw : ∀ l, 0 ≤ w l := by intro l; cases l <;> simp [w, hε]
  have hp : ∃ l, 0 < w l := ⟨Sum.inl (Classical.choice inferInstance), by simp [w]⟩
  have hu : ∀ l, HasDerivAt (u l) (v l t) t := by
    intro l; cases l with
    | inl j => convert (hB t i j).add (hy t j) using 1 <;> rfl
    | inr z => simpa [u, v] using hx t i
  have hv : ∀ l, HasDerivAt (v l) (a l t) t := by
    intro l; cases l with
    | inl j => convert (hB1 i j).add (hy1 j) using 1 <;> rfl
    | inr z => simpa [v, a] using hx1 i
  have hprob := lseWeights_prob w (fun l => u l t) hw hp
  have hd' : ∀ l m, |v l t - v m t| ≤ d := by simpa [v] using hd
  have hvar := variance_le_osc_sq p (fun l => v l t) d hprob.1 hprob.2 hd'
  refine ⟨V, hvar.1, hvar.2, ?_⟩
  have H := lse_mean_hasDerivAt w hw hp u v a t hu hv
  convert H using 1 <;> simp [rowW, rowA, lseWeights, w, u, v, a, p, V] <;> ring

/-- The second column-potential derivative is a mean acceleration minus a bounded variance. -/
theorem colPot_second [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε) (t d : ℝ)
    (B : ℝ → Fin n → Fin n → ℝ) (x y : ℝ → Fin n → ℝ)
    (B1 : ℝ → Fin n → Fin n → ℝ) (x1 y1 : ℝ → Fin n → ℝ)
    (B2 : Fin n → Fin n → ℝ) (x2 y2 : Fin n → ℝ)
    (hB : ∀ s i j, HasDerivAt (fun r => B r i j) (B1 s i j) s)
    (hx : ∀ s i, HasDerivAt (fun r => x r i) (x1 s i) s)
    (hy : ∀ s j, HasDerivAt (fun r => y r j) (y1 s j) s)
    (hB1 : ∀ i j, HasDerivAt (fun s => B1 s i j) (B2 i j) t)
    (hx1 : ∀ i, HasDerivAt (fun s => x1 s i) (x2 i) t)
    (hy1 : ∀ j, HasDerivAt (fun s => y1 s j) (y2 j) t)
    (j : Fin n)
    (hd : ∀ l m : Fin n ⊕ Unit,
      |Sum.elim (fun i => x1 t i - B1 t i j) (fun _ => y1 t j) l -
       Sum.elim (fun i => x1 t i - B1 t i j) (fun _ => y1 t j) m| ≤ d) :
    ∃ V : ℝ, 0 ≤ V ∧ V ≤ d ^ 2 / 4 ∧
      HasDerivAt
        (fun s => (∑ i, colW ε (B s) (x s) (y s) j i *
          (x1 s i - B1 s i j)) + colA ε (B s) (x s) (y s) j * y1 s j)
        ((∑ i, colW ε (B t) (x t) (y t) j i * (x2 i - B2 i j)) +
          colA ε (B t) (x t) (y t) j * y2 j - V) t := by
  let w : Fin n ⊕ Unit → ℝ := Sum.elim (fun _ => 1) (fun _ => ε)
  let u : Fin n ⊕ Unit → ℝ → ℝ := Sum.elim
    (fun i s => B s i j - x s i) (fun _ s => -y s j)
  let v : Fin n ⊕ Unit → ℝ → ℝ := Sum.elim
    (fun i s => B1 s i j - x1 s i) (fun _ s => -y1 s j)
  let a : Fin n ⊕ Unit → ℝ → ℝ := Sum.elim
    (fun i _ => B2 i j - x2 i) (fun _ _ => -y2 j)
  let p := lseWeights w (fun l => u l t)
  let V := (∑ l, p l * v l t ^ 2) - (∑ l, p l * v l t) ^ 2
  have hw : ∀ l, 0 ≤ w l := by intro l; cases l <;> simp [w, hε]
  have hp : ∃ l, 0 < w l := ⟨Sum.inl (Classical.choice inferInstance), by simp [w]⟩
  have hu : ∀ l, HasDerivAt (u l) (v l t) t := by
    intro l; cases l with
    | inl i => convert (hB t i j).sub (hx t i) using 1 <;> rfl
    | inr z => convert (hy t j).neg using 1 <;> rfl
  have hv : ∀ l, HasDerivAt (v l) (a l t) t := by
    intro l; cases l with
    | inl i => convert (hB1 i j).sub (hx1 i) using 1 <;> rfl
    | inr z => convert (hy1 j).neg using 1 <;> rfl
  have hprob := lseWeights_prob w (fun l => u l t) hw hp
  have hd' : ∀ l m, |v l t - v m t| ≤ d := by
    intro l m
    have hvq (q : Fin n ⊕ Unit) : v q t =
        -Sum.elim (fun i => x1 t i - B1 t i j) (fun _ => y1 t j) q := by
      cases q <;> simp [v] <;> ring
    rw [hvq l, hvq m]
    convert hd m l using 1 <;> ring
  have hvar := variance_le_osc_sq p (fun l => v l t) d hprob.1 hprob.2 hd'
  refine ⟨V, hvar.1, hvar.2, ?_⟩
  have H := (lse_mean_hasDerivAt w hw hp u v a t hu hv).neg
  have pinl (s : ℝ) (k : Fin n) :
      lseWeights w (fun l => u l s) (Sum.inl k) = colW ε (B s) (x s) (y s) j k := by
    simp [lseWeights, colW, w, u]
  have pinr (s : ℝ) (z : Unit) :
      lseWeights w (fun l => u l s) (Sum.inr z) = colA ε (B s) (x s) (y s) j := by
    simp [lseWeights, colA, w, u]
  convert H using 1
  · funext s
    change _ = -(∑ l, lseWeights w (fun l => u l s) l * v l s)
    rw [Fintype.sum_sum_type]
    simp [pinl, pinr, v]
    rw [← Finset.sum_neg_distrib]
    rw [add_comm]
    congr 1
    apply Finset.sum_congr rfl
    intro k _
    ring
  · rw [Fintype.sum_sum_type, Fintype.sum_sum_type, Fintype.sum_sum_type]
    simp [pinl, pinr, v, a, p, V]
    have haeq : (∑ k, colW ε (B t) (x t) (y t) j k * (x2 k - B2 k j)) =
        -(∑ k, colW ε (B t) (x t) (y t) j k * (B2 k j - x2 k)) := by
      rw [← Finset.sum_neg_distrib]
      apply Finset.sum_congr rfl
      intro k _
      ring
    rw [haeq]
    ring

#print axioms rowPot_second
#print axioms colPot_second

end TensorEngine.SinkhornSensitivity
