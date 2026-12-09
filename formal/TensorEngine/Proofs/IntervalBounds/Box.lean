/- T3 Lemma 0: on the box l ≤ x ≤ u a max-plus rule is at most its box supremum, attained at a vertex. -/
import TensorEngine.Proofs.IntervalBounds.Defs

namespace TensorEngine.IntervalBounds

variable {ι κ : Type*} [Fintype ι]

/-- a x ≤ a⁺ u − a⁻ l termwise for l ≤ x ≤ u, and the max is monotone. -/
theorem maxPlus_le_box (J : Finset κ) (hJ : J.Nonempty) (c : κ → ℝ) (a : κ → ι → ℝ) {u l x : ι → ℝ}
    (hl : ∀ i, l i ≤ x i) (hu : ∀ i, x i ≤ u i) : maxPlus J hJ c a x ≤ box J hJ c a u l := by
  unfold maxPlus box
  refine Finset.sup'_mono_fun fun j _ => ?_
  refine add_le_add le_rfl (Finset.sum_le_sum fun i _ => ?_)
  rcases le_total 0 (a j i) with h | h
  · rw [max_eq_left h, min_eq_right h, zero_mul, add_zero]
    exact mul_le_mul_of_nonneg_left (hu i) h
  · rw [max_eq_right h, min_eq_left h, zero_mul, zero_add]
    exact mul_le_mul_of_nonpos_left (hl i) h

/-- The vertex x_i = u_i where a_ji ≥ 0, else l_i, of a maximising j attains the box supremum. -/
theorem exists_maxPlus_eq_box (J : Finset κ) (hJ : J.Nonempty) (c : κ → ℝ) (a : κ → ι → ℝ) {u l : ι → ℝ}
    (hlu : ∀ i, l i ≤ u i) :
    ∃ x : ι → ℝ, (∀ i, l i ≤ x i ∧ x i ≤ u i) ∧ maxPlus J hJ c a x = box J hJ c a u l := by
  obtain ⟨j, hj, hbox⟩ :=
    Finset.exists_mem_eq_sup' hJ (fun k => c k + ∑ i, (max (a k i) 0 * u i + min (a k i) 0 * l i))
  let x : ι → ℝ := fun i => if 0 ≤ a j i then u i else l i
  have hx : ∀ i, l i ≤ x i ∧ x i ≤ u i := by
    intro i
    dsimp only [x]
    by_cases h : 0 ≤ a j i
    · rw [ite_eq_left h]
      exact ⟨hlu i, le_rfl⟩
    · rw [ite_eq_right h]
      exact ⟨le_rfl, hlu i⟩
  refine ⟨x, hx, le_antisymm (maxPlus_le_box J hJ c a (fun i => (hx i).1) (fun i => (hx i).2)) ?_⟩
  have hterm : ∀ i, max (a j i) 0 * u i + min (a j i) 0 * l i = a j i * x i := by
    intro i
    dsimp only [x]
    by_cases h : 0 ≤ a j i
    · rw [ite_eq_left h, max_eq_left h, min_eq_right h, zero_mul, add_zero]
    · have hle : a j i ≤ 0 := le_of_not_ge h
      rw [ite_eq_right h, max_eq_right hle, min_eq_left hle, zero_mul, zero_add]
  have hsum : ∑ i, (max (a j i) 0 * u i + min (a j i) 0 * l i) = ∑ i, a j i * x i :=
    Finset.sum_congr rfl fun i _ => hterm i
  calc
    box J hJ c a u l = c j + ∑ i, (max (a j i) 0 * u i + min (a j i) 0 * l i) := hbox
    _ = c j + ∑ i, a j i * x i := by rw [hsum]
    _ ≤ maxPlus J hJ c a x := Finset.le_sup' (fun k => c k + ∑ i, a k i * x i) hj

end TensorEngine.IntervalBounds
