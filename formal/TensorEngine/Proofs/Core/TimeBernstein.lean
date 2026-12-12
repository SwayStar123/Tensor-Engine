/- A strict sign of Bernstein coefficients, allowing zeros, certifies a strict sign inside the box. -/
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Nat.Choose.Sum
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import TensorEngine.Core.TimeFilter

namespace TensorEngine.Core.Time

noncomputable def Poly.eval (p : Poly) (g : ℝ × ℝ) : ℝ := (p.map fun m => (m.2 : ℝ) * g.1 ^ m.1.1 * g.2 ^ m.1.2).sum

namespace Poly

open Finset

private theorem choose_eq (n k : ℕ) : choose n k = n.choose k := by
  induction n generalizing k with
  | zero => cases k <;> simp [choose]
  | succ n ih => cases k <;> simp [choose, ih, Nat.choose_succ_succ]

private noncomputable def basis (m i : ℕ) (x : ℝ) := x ^ i * (1 - x) ^ (m - i) * m.choose i

private noncomputable def factor (m k i : ℕ) : ℝ := (i.choose k : ℝ) / m.choose k

private theorem expand {m k : ℕ} (h : k ≤ m) (x : ℝ) :
    ∑ i ∈ range (m + 1), factor m k i * basis m i x = x ^ k := by
  rw [show m + 1 = k + (m - k + 1) by omega, sum_range_add, sum_eq_zero, zero_add]
  · have one := add_pow x (1 - x) (m - k)
    rw [add_sub_cancel, one_pow] at one
    conv =>
      rhs
      rw [← mul_one (x ^ k), one, Finset.mul_sum]
    refine sum_congr rfl fun i _ => ?_
    have hc : (m.choose (k+i) : ℝ) * (k+i).choose k = (m.choose k : ℝ) * (m-k).choose i := by
      exact_mod_cast Nat.choose_mul (Nat.le_add_right k i) (n := m) |>.trans
        (by rw [Nat.add_sub_cancel_left])
    have hn : (m.choose k : ℝ) ≠ 0 := by exact_mod_cast (Nat.choose_pos h).ne'
    unfold factor basis
    rw [pow_add, ← Nat.sub_sub]
    field_simp
    linear_combination x ^ k * x ^ i * (1 - x) ^ (m - k - i) * hc
  · intro i hi
    simp [factor, Nat.choose_eq_zero_of_lt (mem_range.mp hi)]

private def coeff (p : Poly) (m n i j : ℕ) : ℚ :=
  (p.map fun (k, a) =>
    if k.1 ≤ i && k.2 ≤ j then
      a * mkRat (choose i k.1) (choose m k.1) * mkRat (choose j k.2) (choose n k.2) else 0).sum

private theorem coeff_cons (a : (ℕ × ℕ) × ℚ) (p : Poly) (m n i j : ℕ) :
    (coeff (a :: p) m n i j : ℝ) =
    a.2 * factor m a.1.1 i * factor n a.1.2 j + coeff p m n i j := by
  simp only [coeff, List.map_cons, List.sum_cons, Rat.cast_add, Bool.and_eq_true, decide_eq_true_eq]
  congr 1
  split
  · simp [choose_eq, Rat.mkRat_eq_div, factor]
  · rename_i h
    rcases not_and_or.mp h with h | h <;> simp [factor, Nat.choose_eq_zero_of_lt (lt_of_not_ge h)]

private theorem eval_eq (p : Poly) {m n : ℕ} (hp : ∀ a ∈ p, a.1.1 ≤ m ∧ a.1.2 ≤ n) (x y : ℝ) :
    p.eval (x,y) = ∑ i ∈ range (m+1), ∑ j ∈ range (n+1),
      (coeff p m n i j : ℝ) * basis m i x * basis n j y := by
  induction p with
  | nil => simp [eval, coeff]
  | cons a p ih =>
    rw [List.forall_mem_cons] at hp
    simp only [coeff_cons, add_mul, sum_add_distrib, ← ih hp.2]
    change a.2 * x ^ a.1.1 * y ^ a.1.2 + eval p (x,y) = _
    congr 1
    conv =>
      lhs
      rw [← expand hp.1.1 x, Finset.mul_sum, ← expand hp.1.2 y, Finset.sum_mul]
    refine sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    exact sum_congr rfl fun j _ => by ring

private theorem degree (l : List ℕ) (a : ℕ) : ∀ b ∈ l, b ≤ l.foldl Nat.max a := by
  suffices a ≤ l.foldl Nat.max a ∧ ∀ b ∈ l, b ≤ l.foldl Nat.max a from this.2
  induction l generalizing a with
  | nil => simp
  | cons b l ih =>
    rw [List.foldl_cons, List.forall_mem_cons]
    obtain ⟨le, rest⟩ := ih (max a b)
    exact ⟨(le_max_left ..).trans le, (le_max_right ..).trans le, rest⟩

private theorem strict {p : Poly} {g : ℝ × ℝ} (h1 : 0 < g.1 ∧ g.1 < 1) (h2 : 0 < g.2 ∧ g.2 < 1)
    (s : ℝ) (ha : ∀ a ∈ p.bernstein, 0 ≤ s * a) (he : ∃ a ∈ p.bernstein, 0 < s * a) :
    0 < s * p.eval g := by
  let m := (p.map (·.1.1)).foldl Nat.max 0
  let n := (p.map (·.1.2)).foldl Nat.max 0
  have hp : ∀ a ∈ p, a.1.1 ≤ m ∧ a.1.2 ≤ n := fun a h =>
    ⟨degree _ 0 _ (List.mem_map_of_mem h), degree _ 0 _ (List.mem_map_of_mem h)⟩
  have pos {d i : ℕ} (hi : i < d+1) {x : ℝ} (hx : 0 < x ∧ x < 1) : 0 < basis d i x :=
    mul_pos (mul_pos (pow_pos hx.1 _) (pow_pos (sub_pos.mpr hx.2) _))
      (by exact_mod_cast Nat.choose_pos (Nat.le_of_lt_succ hi))
  change ∀ a ∈ (List.range (m+1)).flatMap (fun i => (List.range (n+1)).map (coeff p m n i)), _ at ha
  change ∃ a ∈ (List.range (m+1)).flatMap (fun i => (List.range (n+1)).map (coeff p m n i)), _ at he
  simp only [List.mem_flatMap, List.mem_map, List.mem_range] at ha he
  obtain ⟨_, ⟨i, hi, j, hj, rfl⟩, h⟩ := he
  rw [eval_eq p hp g.1 g.2, ← sum_product', Finset.mul_sum]
  simp only [← mul_assoc]
  refine sum_pos' ?_ ⟨(i,j), mem_product.mpr ⟨mem_range.mpr hi, mem_range.mpr hj⟩,
    mul_pos (mul_pos h (pos hi h1)) (pos hj h2)⟩
  rintro ⟨u,v⟩ huv
  simp only [mem_product, mem_range] at huv
  exact mul_nonneg (mul_nonneg (ha _ ⟨u, huv.1, v, huv.2, rfl⟩) (pos huv.1 h1).le) (pos huv.2 h2).le

theorem signOnBox_pos {p : Poly} (h : p.signOnBox = .pos) {g : ℝ × ℝ} (h1 : 0 < g.1 ∧ g.1 < 1)
    (h2 : 0 < g.2 ∧ g.2 < 1) : 0 < p.eval g := by
  simp only [signOnBox] at h
  split at h
  · rename_i ha
    simp only [Bool.and_eq_true, List.all_eq_true, List.any_eq_true, decide_eq_true_eq] at ha
    simpa using strict (p := p) h1 h2 1 (by simpa using ha.1) (by simpa using ha.2)
  · split at h <;> contradiction

theorem signOnBox_neg {p : Poly} (h : p.signOnBox = .neg) {g : ℝ × ℝ} (h1 : 0 < g.1 ∧ g.1 < 1)
    (h2 : 0 < g.2 ∧ g.2 < 1) : p.eval g < 0 := by
  simp only [signOnBox] at h
  split at h
  · contradiction
  split at h
  · rename_i ha
    simp only [Bool.and_eq_true, List.all_eq_true, List.any_eq_true, decide_eq_true_eq] at ha
    simpa using strict (p := p) h1 h2 (-1) (by simpa using ha.1) (by simpa using ha.2)
  · contradiction

end Poly
end TensorEngine.Core.Time
