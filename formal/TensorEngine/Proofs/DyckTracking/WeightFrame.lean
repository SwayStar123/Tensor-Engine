/- One finite family spans a space of tables with coefficients adapted to any entry
   weights. Eliminate a lightest remaining coordinate, preserving earlier zeros. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators

open Finset
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

variable {J : Type} [Fintype J]

/-- Every label is charged to a lightest coordinate in its support. The family and
constant are chosen before the weights, including before any zero weights. -/
theorem weight_frame (V : (J → ℝ) → Prop) (h0 : V 0)
    (hsub : ∀ a b, V a → V b → ∀ t : ℝ, V (fun j => a j - t * b j))
    (hscale : ∀ a, V a → ∀ t : ℝ, V (fun j => t * a j)) :
    ∃ (L : ℕ) (B : Fin L → J → ℝ) (C : ℝ), 0 ≤ C ∧ (∀ l, V (B l)) ∧
      ∀ (w a : J → ℝ), V a → (∀ j, |a j| ≤ w j) →
        ∃ p : Fin L → ℝ, (∀ j, ∑ l, p l * B l j = a j) ∧
          ∀ l j, B l j ≠ 0 → |p l| ≤ C * w j := by
  let I := Finset J × J
  have hp (i : I) : ∃ b : J → ℝ, V b ∧ (∀ j ∉ i.1, b j = 0) ∧
      (∀ a, V a → (∀ j ∉ i.1, a j = 0) → a i.2 ≠ 0 → b i.2 = 1) := by
    by_cases h : ∃ a, V a ∧ (∀ j ∉ i.1, a j = 0) ∧ a i.2 ≠ 0
    · obtain ⟨a, ha, hs, hn⟩ := h
      exact ⟨_, hscale a ha (a i.2)⁻¹, fun j hj => by rw [hs j hj, mul_zero], fun _ _ _ _ => inv_mul_cancel₀ hn⟩
    · exact ⟨0, h0, fun _ _ => rfl, fun a ha hs hn => (h ⟨a, ha, hs, hn⟩).elim⟩
  choose b hv hz hb using hp
  let A := ∑ i, ∑ j, |b i j|
  have hA : 0 ≤ A := sum_nonneg fun _ _ => sum_nonneg fun _ _ => abs_nonneg _
  have hB (i j) : |b i j| ≤ A := (single_le_sum (f := fun l => |b i l|) (fun _ _ => abs_nonneg _)
    (mem_univ j)).trans (single_le_sum (f := fun t => ∑ l, |b t l|) (fun _ _ => sum_nonneg fun _ _ => abs_nonneg _)
      (mem_univ i))
  let e := (Fintype.equivFin I).symm
  let c : ℕ → ℝ := fun m => (2 + A)^m
  have hc (m) : 1 ≤ c m := one_le_pow₀ (by linarith)
  refine ⟨_, fun l => b (e l), c (Fintype.card J), zero_le_one.trans (hc _), fun l => hv _, fun w a ha hw => ?_⟩
  have hw0 j : 0 ≤ w j := (abs_nonneg _).trans (hw j)
  have aux (s : Finset J) (x : J → ℝ) (hx : V x) (hs : ∀ j ∉ s, x j = 0)
      (D : ℝ) (hD : 0 ≤ D) (hle : ∀ j, |x j| ≤ D * w j) :
      ∃ p : I → ℝ, (∀ j, ∑ l, p l * b l j = x j) ∧ ∀ l j, b l j ≠ 0 → |p l| ≤ c s.card * D * w j := by
    induction s using Finset.strongInductionOn generalizing x D with
    | _ s ih =>
      rcases s.eq_empty_or_nonempty with h | h
      · subst s
        refine ⟨0, fun j => by simp [hs j], fun l j _ => ?_⟩
        simp only [Pi.zero_apply, abs_zero]
        exact mul_nonneg (mul_nonneg (zero_le_one.trans (hc _)) hD) (hw0 _)
      obtain ⟨j, hj, hmin⟩ := exists_min_image s w h
      let i : I := (s, j)
      let y := fun l => x l - x j * b i l
      have hy : ∀ l ∉ s.erase j, y l = 0 := by
        intro l hl
        by_cases he : l = j
        · subst l
          by_cases h0 : x j = 0
          · simp [y, h0]
          have he' : b i j = 1 := hb i x hx hs h0
          simp [y, he']
        · have hn := fun h : l ∈ s => hl (mem_erase.mpr ⟨he, h⟩)
          simp [y, hs l hn]
          exact Or.inr (hz i l hn)
      have hd : 0 ≤ (1 + A)*D := mul_nonneg (by linarith) hD
      have hyb (l) : |y l| ≤ (1 + A)*D*w l := by
        by_cases hl : l ∈ s
        · have ht := (hle j).trans (mul_le_mul_of_nonneg_left (hmin l hl) hD)
          refine (abs_sub _ _).trans ?_
          rw [abs_mul]
          exact (add_le_add (hle l) (mul_le_mul ht (hB i l) (abs_nonneg _) (mul_nonneg hD (hw0 l)))).trans_eq (by ring)
        · rw [hy l (fun h => hl (mem_of_mem_erase h)), abs_zero]
          exact mul_nonneg hd (hw0 _)
      obtain ⟨p, hp, hbound⟩ := ih _ (erase_ssubset hj) y (hsub x (b i) hx (hv _) _) hy _ hd hyb
      refine ⟨fun l => p l + if l = i then x j else 0, fun l => ?_, fun l t ht => ?_⟩
      · rw [sum_congr rfl fun t _ => add_mul _ _ _, sum_add_distrib, hp,
          sum_eq_single i (f := fun t => (if t = i then x j else 0) * b t l)
            (fun t _ hn => by simp [hn]) (by simp)]
        simp only [ite_true, y]
        ring
      have hinc : |if l = i then x j else (0 : ℝ)| ≤ D * w t := by
        split
        · rename_i hli
          subst l
          have hm : t ∈ s := by
            by_contra hn
            exact ht (hz i t hn)
          exact (hle j).trans (mul_le_mul_of_nonneg_left (hmin t hm) hD)
        · rw [abs_zero]
          exact mul_nonneg hD (hw0 _)
      have ce : c s.card = c (s.erase j).card * (2 + A) := by
        unfold c
        rw [← pow_succ, card_erase_add_one hj]
      rw [ce]
      refine (abs_add_le _ _).trans ((add_le_add (hbound l t ht) hinc).trans ?_)
      nlinarith [mul_le_mul_of_nonneg_right (hc (s.erase j).card) (mul_nonneg hD (hw0 t))]
  obtain ⟨p, hs, hb'⟩ := aux univ a ha (by simp) 1 zero_le_one (by simpa using hw)
  refine ⟨fun l => p (e l), fun j => (e.sum_comp fun l => p l * b l j).trans (hs j), fun l j hj => ?_⟩
  simpa only [card_univ, mul_one] using hb' (e l) j hj

end TensorEngine.DyckTracking
