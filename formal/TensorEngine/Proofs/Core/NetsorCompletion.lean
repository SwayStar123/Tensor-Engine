/- A fresh standard score may replace the normalized row sum of an iid Gaussian block.
   Preserve the orthogonal coordinates; the completed tape is again fully iid. -/
import TensorEngine.Proofs.Programs.Gauss

noncomputable section

namespace TensorEngine.Core.Netsor.Completion

open TensorEngine.Programs
open MeasureTheory

abbrev Draw (M n : ℕ) := Idx M n ⊕ (Fin M × Fin n)

variable {M n : ℕ} (use : Fin M → Bool)

/-- Replace precisely the component in the all-ones direction for each active row. -/
def complete : (Draw M n → ℝ) →ₗ[ℝ] (Idx M n → ℝ) where
  toFun x a := if use a.1 then
    x (.inl a) - (∑ k, x (.inl (a.1, a.2.1, k))) / n + x (.inr (a.1, a.2.1)) / Real.sqrt n
    else x (.inl a)
  map_add' x y := by
    funext a
    simp only [Pi.add_apply, Finset.sum_add_distrib]
    split <;> ring
  map_smul' r x := by
    funext a
    simp only [Pi.smul_apply, smul_eq_mul, ← Finset.mul_sum, RingHom.id_apply]
    split <;> ring

theorem read (hn : 0 < n) (x : Draw M n → ℝ) (m : Fin M) (h : use m = true) (i : Fin n) :
    (∑ j, complete use x (m, i, j)) * (1 / Real.sqrt n) = x (.inr (m, i)) := by
  simp only [complete, LinearMap.coe_mk, AddHom.coe_mk, h, ite_true, Finset.sum_add_distrib,
    Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hp : (0 : ℝ) < n := by exact_mod_cast hn
  rw [mul_div_cancel₀ _ hp.ne', sub_self, zero_add]
  have hs := (Real.sqrt_pos.mpr hp).ne'
  field_simp
  rw [Real.sq_sqrt hp.le, mul_comm]

private theorem left (m b : Fin M) (i a j k : Fin n) :
    coefOf (complete use) (m,i,j) (.inl (b,a,k)) =
      if b = m ∧ a = i then
        (if k = j then 1 else 0) - (if use m then 1 / (n : ℝ) else 0) else 0 := by
  by_cases hm : b = m
  · subst b
    by_cases hi : a = i
    · subst a
      cases hu : use m <;>
        simp [coefOf, complete, Pi.single_apply, hu, show (j = k) = (k = j) from propext eq_comm]
    · simp [coefOf, complete, hi, Ne.symm hi]
  · simp [coefOf, complete, hm, Ne.symm hm]

private theorem right (m b : Fin M) (i a j : Fin n) :
    coefOf (complete use) (m,i,j) (.inr (b,a)) =
      if b = m ∧ a = i then (if use m then 1 / Real.sqrt n else 0) else 0 := by
  by_cases hm : b = m
  · subst b
    by_cases hi : a = i
    · subst a
      cases hu : use m <;> simp [coefOf, complete, hu]
    · simp [coefOf, complete, hi, Ne.symm hi]
  · simp [coefOf, complete, hm, Ne.symm hm]

private theorem gram (hn : 0 < n) (j l : Fin n) (active : Bool) :
    (∑ k : Fin n, ((if k = j then 1 else 0) - (if active then 1 / (n : ℝ) else 0)) *
      ((if k = l then 1 else 0) - (if active then 1 / (n : ℝ) else 0))) +
        (if active then 1 / Real.sqrt n else 0) * (if active then 1 / Real.sqrt n else 0) =
      if j = l then 1 else 0 := by
  have hp : (0 : ℝ) < n := by exact_mod_cast hn
  cases active
  · simp
    simp only [eq_comm (a := l) (b := j)]
  simp only [ite_true, sub_mul, mul_sub, Finset.sum_sub_distrib, ite_mul, mul_ite, mul_one, one_mul,
    zero_mul, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  simp only [eq_comm (a := l) (b := j)]
  rw [← sq (1 / Real.sqrt n), div_pow, Real.sq_sqrt hp.le]
  field_simp
  ring

/-- All entries are jointly standard, including the untouched matrices. -/
theorem law (n : ℕ) :
    (stdG (Draw M n)).map (complete use) = matsLaw M n := by
  rw [← stdG_idx]
  apply map_linear_orthonormal
  rintro ⟨m,i,j⟩ ⟨b,a,l⟩
  simp_rw [Fintype.sum_sum_type, Fintype.sum_prod_type, left, right]
  rw [← Finset.sum_add_distrib, Finset.sum_eq_single m]
  · rw [← Finset.sum_add_distrib, Finset.sum_eq_single i]
    · by_cases hm : m = b
      · subst b
        by_cases hi : i = a
        · subst a
          simpa using gram (Nat.zero_lt_of_lt j.isLt) j l (use m)
        · simp [hi]
      · simp [hm]
    · intro a' _ ha'
      simp [ha']
    · simp
  · intro b' _ hb'
    simp [hb']
  · simp

end TensorEngine.Core.Netsor.Completion
