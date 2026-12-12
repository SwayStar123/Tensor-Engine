/- Soundness of `Core/SignLog.lean`. The two sides of the comparison are natural numbers; neither precision,
   the method of finding a common base, nor its coprimality is a premise. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Core.SignLog

namespace TensorEngine.Core.SignLog

private def value (x : Bound) := x.m * 2 ^ x.e

private def Contains (x : Box) (a : Nat) := value x.1 ≤ a ∧ a ≤ value x.2

private theorem below_sound {x y : Bound} (h : x.below y = true) : value x < value y := by
  simp only [Bound.below, Nat.shiftLeft_eq] at h
  unfold value
  split at h
  · rename_i he
    have h' : x.m < y.m * 2 ^ (y.e - x.e) :=
      (of_decide_eq_true h).trans_le (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) (min_le_left _ _)))
    have hh := Nat.mul_lt_mul_of_pos_right h' (Nat.two_pow_pos x.e)
    rwa [mul_assoc, ← pow_add, Nat.sub_add_cancel he] at hh
  · rename_i he
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    have hh := Nat.mul_lt_mul_of_pos_right h.2 (Nat.two_pow_pos y.e)
    rwa [mul_assoc, ← pow_add, Nat.sub_add_cancel (le_of_not_ge he)] at hh

private theorem round_sound (p m e : Nat) :
    Contains (Bound.round p false m e, Bound.round p true m e) (m * 2 ^ e) := by
  simp only [Contains, Bound.round, value]
  split
  · exact ⟨le_rfl, le_rfl⟩
  · simp only [Bool.false_eq_true, ↓reduceIte, add_zero, Nat.shiftRight_eq_div_pow, pow_add]
    rw [mul_comm (2 ^ e), ← mul_assoc, ← mul_assoc]
    refine ⟨Nat.mul_le_mul_right _ (Nat.div_mul_le_self ..), Nat.mul_le_mul_right _ ?_⟩
    rw [mul_comm]
    exact (Nat.lt_mul_div_succ m (Nat.two_pow_pos _)).le

private theorem point_sound (a : Nat) : Contains (point a) a := by
  simp [Contains, point, value]

private theorem mul_sound {x y : Box} {a b : Nat} (p : Nat) (hx : Contains x a) (hy : Contains y b) :
    Contains (mul p x y) (a * b) := by
  have encloses (u v : Bound) :
      Contains (Bound.round p false (u.m * v.m) (u.e + v.e), Bound.round p true (u.m * v.m) (u.e + v.e))
        (value u * value v) := by
    rw [value, value, mul_mul_mul_comm, ← pow_add]
    exact round_sound ..
  exact ⟨(encloses x.1 y.1).1.trans (Nat.mul_le_mul hx.1 hy.1),
    (Nat.mul_le_mul hx.2 hy.2).trans (encloses x.2 y.2).2⟩

private theorem power_sound (p x n : Nat) : Contains (power p x n) (x ^ n) := by
  induction n using Nat.strong_induction_on with
  | h n ih =>
    rw [power]
    split
    · subst n
      simpa using point_sound 1
    split
    · subst n
      simpa using round_sound p x 0
    have h := ih (n / 2) (by omega)
    have hs := mul_sound p h h
    rw [← pow_add] at hs
    split
    · rwa [show n / 2 + n / 2 = n by omega] at hs
    · have h' := mul_sound p hs (point_sound x)
      rwa [← pow_succ, show n / 2 + n / 2 + 1 = n by omega] at h'

private def total : List Factor → Nat
  | [] => 1
  | (x, n) :: xs => x ^ n * total xs

private theorem enclose_sound (p : Nat) (xs : List Factor) : Contains (enclose p xs) (total xs) := by
  induction xs with
  | nil => exact point_sound 1
  | cons x xs ih => exact mul_sound p (power_sound ..) ih

private theorem extract_sound (b : Nat) (xs : List Factor) :
    total xs = b ^ (extract b xs).1 * total (extract b xs).2 := by
  induction xs with
  | nil => simp [total, extract]
  | cons x xs ih =>
    rcases x with ⟨x, n⟩
    simp only [extract, total]
    split
    · rename_i h
      conv_lhs => rw [h]
      rw [total, ih, mul_pow, pow_add, pow_mul]
      ac_rfl
    · rw [total, ih]
      ac_rfl

private theorem units {xs : List Factor} (h : xs.all (·.1 == 1) = true) : total xs = 1 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.all_cons, Bool.and_eq_true, beq_iff_eq] at h
    simp [total, h.1, ih h.2]

private theorem tie_sound {bs : List Nat} {xs ys : List Factor} (h : tie bs xs ys = true) :
    total xs = total ys := by
  induction bs generalizing xs ys with
  | nil =>
    simp only [tie, Bool.and_eq_true] at h
    exact (units h.1).trans (units h.2).symm
  | cons b bs ih =>
    simp only [tie, Bool.and_eq_true, beq_iff_eq] at h
    rw [extract_sound b xs, extract_sound b ys, h.1, ih h.2]

private def Answer (s : Int) (xs ys : List Factor) :=
  s = 1 ∧ total ys < total xs ∨ s = 0 ∧ total xs = total ys ∨ s = -1 ∧ total xs < total ys

private theorem compare_sound {p : Nat} {xs ys : List Factor} {s : Int} (h : compareAt p xs ys = some s) :
    Answer s xs ys := by
  have hx := enclose_sound p xs
  have hy := enclose_sound p ys
  simp only [compareAt] at h
  split at h
  · rename_i hb
    exact .inl ⟨(Option.some.inj h).symm, hy.2.trans_lt ((below_sound hb).trans_le hx.1)⟩
  split at h
  · rename_i hb
    exact .inr (.inr ⟨(Option.some.inj h).symm, hx.2.trans_lt ((below_sound hb).trans_le hy.1)⟩)
  · contradiction

private theorem search_sound {p fuel : Nat} {xs ys : List Factor} {s : Int} (h : search xs ys p fuel = .ok s) :
    Answer s xs ys := by
  induction fuel generalizing p with
  | zero => contradiction
  | succ fuel ih =>
    rw [search] at h
    split at h
    · cases h
      exact compare_sound ‹_›
    · split at h
      · rename_i ht
        simp only [Bool.and_eq_true] at ht
        exact .inr (.inl ⟨(Except.ok.inj h).symm, tie_sound ht.2⟩)
      · exact ih h

private theorem common_pos (ts : List (Rat × Rat)) : 0 < common ts := by
  induction ts with
  | nil => exact Nat.one_pos
  | cons t ts ih => exact Nat.lcm_pos t.2.den_pos ih

private theorem common_dvd {ts : List (Rat × Rat)} {t : Rat × Rat} (h : t ∈ ts) : t.2.den ∣ common ts := by
  induction ts with
  | nil => contradiction
  | cons u us ih =>
    rcases List.mem_cons.mp h with rfl | h
    · exact Nat.dvd_lcm_left ..
    · exact dvd_trans (ih h) (Nat.dvd_lcm_right ..)

private theorem cleared {q : Rat} {d : Nat} (hd : q.den ∣ d) :
    (q : ℝ) * d = (q.num : ℝ) * ↑(d / q.den) := by
  have hn : (q.den : ℝ) ≠ 0 := by exact_mod_cast q.den_ne_zero
  conv_lhs => rw [Rat.cast_def, ← Nat.mul_div_cancel' hd, Nat.cast_mul, ← mul_assoc, div_mul_cancel₀ _ hn]

private theorem factor_sound {t : Rat × Rat} {d : Nat} (hr : 0 < t.1) (hd : t.2.den ∣ d) :
    ((t.1 : ℝ) ^ (t.2 : ℝ)) ^ d =
      ((factor d true t).1 : ℝ) ^ (factor d true t).2 / ((factor d false t).1 : ℝ) ^ (factor d false t).2 := by
  have h : (0 : ℝ) < t.1 := by exact_mod_cast hr
  have hr' : (t.1 : ℝ) = t.1.num.natAbs / (t.1.den : ℝ) := by
    rw [Rat.cast_def, Nat.cast_natAbs, abs_of_nonneg (by exact_mod_cast (Rat.num_pos.mpr hr).le)]
  rw [← Real.rpow_mul_natCast h.le, cleared hd]
  by_cases hn : t.2.num ≥ 0
  · have he : (t.2.num : ℝ) = t.2.num.natAbs := by
      rw [Nat.cast_natAbs, abs_of_nonneg (by exact_mod_cast hn)]
    rw [he, ← Nat.cast_mul, Real.rpow_natCast, hr', div_pow]
    simp [factor, hn]
  · have he : (t.2.num : ℝ) = -(t.2.num.natAbs : ℝ) := by
      rw [Nat.cast_natAbs, abs_of_neg (by exact_mod_cast lt_of_not_ge hn), Int.cast_neg, neg_neg]
    rw [he, neg_mul, ← Nat.cast_mul, Real.rpow_neg h.le, Real.rpow_natCast, hr', div_pow, inv_div]
    simp [factor, hn]

private theorem total_pos {ts : List (Rat × Rat)} (hr : ∀ t ∈ ts, 0 < t.1) (d : Nat) :
    0 < total (ts.map (factor d false)) := by
  induction ts with
  | nil => exact Nat.one_pos
  | cons t ts ih =>
    rw [List.map_cons, total]
    refine Nat.mul_pos (Nat.pow_pos ?_) (ih (fun u hu => hr u (List.mem_cons_of_mem _ hu)))
    have := Rat.num_pos.mpr (hr t (by simp))
    simp only [factor]
    split
    · omega
    · exact t.1.den_pos

private theorem product_eq {ts : List (Rat × Rat)} {d : Nat} (hr : ∀ t ∈ ts, 0 < t.1)
    (hd : ∀ t ∈ ts, t.2.den ∣ d) :
    (ts.map fun t => (t.1 : ℝ) ^ (t.2 : ℝ)).prod ^ d =
      (total (ts.map (factor d true)) : ℝ) / total (ts.map (factor d false)) := by
  induction ts with
  | nil => simp [total]
  | cons t ts ih =>
    have h := ih (fun u hu => hr u (List.mem_cons_of_mem _ hu)) (fun u hu => hd u (List.mem_cons_of_mem _ hu))
    simp only [List.map_cons, List.prod_cons, total, Nat.cast_mul, Nat.cast_pow]
    rw [mul_pow, factor_sound (hr t (by simp)) (hd t (by simp)), h, div_mul_div_comm]

end TensorEngine.Core.SignLog

namespace TensorEngine.Core

open SignLog

/-- A successful comparison has positive bases and gives exactly the side of one of their real product. -/
theorem signLog_sound {ts : List (Rat × Rat)} {s : Int} (h : signLog ts = .ok s) :
    (∀ t ∈ ts, 0 < t.1) ∧
      (s = 1 ∧ 1 < (ts.map fun t => (t.1 : ℝ) ^ (t.2 : ℝ)).prod ∨
       s = 0 ∧ (ts.map fun t => (t.1 : ℝ) ^ (t.2 : ℝ)).prod = 1 ∨
       s = -1 ∧ (ts.map fun t => (t.1 : ℝ) ^ (t.2 : ℝ)).prod < 1) := by
  simp only [signLog] at h
  split at h
  · rename_i hr
    simp only [List.all_eq_true, decide_eq_true_eq] at hr
    refine ⟨hr, ?_⟩
    split at h
    · contradiction
    have hp : 0 ≤ (ts.map fun t => (t.1 : ℝ) ^ (t.2 : ℝ)).prod := by
      apply List.prod_nonneg
      intro x hx
      obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hx
      exact Real.rpow_nonneg (by exact_mod_cast (hr t ht).le) _
    have hd := (common_pos ts).ne'
    have hb : (0 : ℝ) < total (ts.map (factor (common ts) false)) := by exact_mod_cast total_pos hr _
    rw [← one_lt_pow_iff_of_nonneg hp hd, ← pow_eq_one_iff_of_nonneg hp hd, ← pow_lt_one_iff_of_nonneg hp hd,
      product_eq hr (fun _ ht => common_dvd ht), one_lt_div hb, div_eq_one_iff_eq hb.ne', div_lt_one hb]
    exact_mod_cast search_sound h
  · contradiction

end TensorEngine.Core
