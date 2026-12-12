/- Scalar transfer obligations, for arbitrary entries. Kernel arithmetic is real except
   for literal conversion, possible underflow to zero, and the centring residue below. -/
import Mathlib.Data.Nat.Find
import Mathlib.Algebra.Group.Nat.Even
import Mathlib.Algebra.Order.BigOperators.Group.List
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import TensorEngine.Core.Scalar

namespace TensorEngine.Core.Scalar

structure Holds (s : Sign) (x : ℝ) : Prop where
  nn : s.nn → 0 ≤ x
  np : s.np → x ≤ 0
  pos : s.pos → 0 < x
  neg : s.neg → x < 0

theorem Holds.nonzero {s : Sign} {x : ℝ} (h : Holds s x) (ok : s.nonzero) : x ≠ 0 := by
  rcases Bool.or_eq_true_iff.mp ok with p | n
  · exact (h.pos p).ne'
  · exact (h.neg n).ne

theorem literal_sound {p : Precision} {q : ℚ} {x : ℝ}
    (rounded : (0 ≤ q → 0 ≤ x) ∧ (q ≤ 0 → x ≤ 0) ∧
      (p.halfUlp < q → 0 < x) ∧ (q < -p.halfUlp → x < 0)) :
    Holds (literal p q) x := by
  constructor <;> simp only [literal, decide_eq_true_eq]
  · exact rounded.1
  · exact rounded.2.1
  · exact rounded.2.2.1
  · exact rounded.2.2.2

variable {a b : Sign} {x y : ℝ}

theorem Holds.flip (h : Holds a x) : Holds a.flip (-x) := by
  exact ⟨fun p => neg_nonneg.mpr (h.np p), fun p => neg_nonpos.mpr (h.nn p),
    fun p => neg_pos.mpr (h.neg p), fun p => neg_neg_of_pos (h.pos p)⟩

theorem Holds.add (h : Holds a x) (g : Holds b y) : Holds (a.add b) (x + y) := by
  constructor <;> simp only [Sign.add, Bool.or_eq_true, Bool.and_eq_true]
  · exact fun p => add_nonneg (h.nn p.1) (g.nn p.2)
  · exact fun p => add_nonpos (h.np p.1) (g.np p.2)
  · rintro (p | p)
    · exact add_pos_of_pos_of_nonneg (h.pos p.1) (g.nn p.2)
    · exact add_pos_of_nonneg_of_pos (h.nn p.2) (g.pos p.1)
  · rintro (p | p)
    · exact add_neg_of_neg_of_nonpos (h.neg p.1) (g.np p.2)
    · exact add_neg_of_nonpos_of_neg (h.np p.2) (g.neg p.1)

theorem Holds.mul (h : Holds a x) (g : Holds b y) {r : ℝ}
    (rounded : (0 ≤ x * y → 0 ≤ r) ∧ (x * y ≤ 0 → r ≤ 0)) : Holds (a.mul b) r := by
  constructor <;> simp only [Sign.mul, Bool.or_eq_true, Bool.and_eq_true, Bool.false_eq_true, false_implies]
  · rintro (p | p)
    · exact rounded.1 (mul_nonneg (h.nn p.1) (g.nn p.2))
    · exact rounded.1 (mul_nonneg_of_nonpos_of_nonpos (h.np p.1) (g.np p.2))
  · rintro (p | p)
    · exact rounded.2 (mul_nonpos_of_nonneg_of_nonpos (h.nn p.1) (g.np p.2))
    · exact rounded.2 (mul_nonpos_of_nonpos_of_nonneg (h.np p.1) (g.nn p.2))

theorem sum_sound (xs : List ℝ) (ne : xs ≠ []) (h : ∀ t ∈ xs, Holds a t) : Holds a xs.sum := by
  induction xs with
  | nil => contradiction
  | cons u us ih =>
    have hu := h u (by simp)
    by_cases empty : us = []
    · simpa [empty] using hu
    have hv := ih empty (fun t ht => h t (List.mem_cons_of_mem _ ht))
    rw [List.sum_cons]
    exact ⟨fun p => add_nonneg (hu.nn p) (hv.nn p), fun p => add_nonpos (hu.np p) (hv.np p),
      fun p => add_pos (hu.pos p) (hv.pos p), fun p => add_neg (hu.neg p) (hv.neg p)⟩

/-- Sums over selected entries require at least one selection. A rounded-away eps is
    nonnegative but cannot certify a zero score row. -/
theorem denominator_sound {p : Precision} {eps : ℚ} {e : ℝ} (xs : List ℝ)
    (ne : xs ≠ []) (h : ∀ t ∈ xs, Holds a t)
    (rounded : (0 ≤ eps → 0 ≤ e) ∧ (eps ≤ 0 → e ≤ 0) ∧
      (p.halfUlp < eps → 0 < e) ∧ (eps < -p.halfUlp → e < 0))
    (ok : (a.add (literal p eps)).nonzero) : xs.sum + e ≠ 0 :=
  ((sum_sound xs ne h).add (literal_sound rounded)).nonzero ok

/-- The measured statistic includes square underflow. The executed statistic is assumed
    nonnegative and within the named absolute residue of the measurement. -/
theorem statistic_sound {m r : ℚ} (nn : 0 ≤ x) (residue : (m : ℝ) - r ≤ x) :
    Holds (statisticSign m r) x := by
  unfold statisticSign
  split
  · rename_i h
    have hr : r < m := (by simpa using h : 0 < m ∧ r < m).2
    have lt : (r : ℝ) < m := by exact_mod_cast hr
    exact ⟨fun _ => nn, by simp [positive], fun _ => by linarith, by simp [positive]⟩
  · exact ⟨fun _ => nn, by simp, by simp, by simp⟩

theorem rowSign_sound {lo hi : ℚ} {x : ℝ} (low : lo ≤ x) (high : x ≤ hi) :
    Holds (rowSign lo hi) x := by
  constructor <;> simp only [rowSign, decide_eq_true_eq] <;> intro h
  · exact le_trans (by exact_mod_cast h) low
  · exact le_trans high (by exact_mod_cast h)
  · exact lt_of_lt_of_le (by exact_mod_cast h) low
  · exact lt_of_le_of_lt high (by exact_mod_cast h)

theorem divide_sound {u v : Fact} {y : ℝ} (h : Holds v.sign y) (ok : (divide u v).safe) : y ≠ 0 :=
  h.nonzero (Bool.and_eq_true_iff.mp ok).2

theorem rsqrt_sound {u : Fact} {b : Bool} {x : ℝ}
    (h : Holds u.sign x) (ok : (reciprocalRoot u b).safe) : 0 < x := by
  apply h.pos
  unfold reciprocalRoot at ok
  simp only [Bool.and_eq_true] at ok
  exact ok.2

/-- Python groups leaves by tensor identity only across pure products with
    matching physical coordinates. Rounding can annihilate the product but not
    reverse its sign. The same multiplicities drive the repeated-factor test. -/
theorem multiplicities_sound (ns : List Nat) :
    ((multiplicities ns).1 ↔ ∃ n ∈ ns, 1 < n) ∧
    ((multiplicities ns).2 ↔ ∀ n ∈ ns, n % 2 = 0) ∧
    ((multiplicities ns).2 → ∀ values : List (ℝ × Nat), values.map Prod.snd = ns →
      0 ≤ (values.map fun p => p.1 ^ p.2).prod) := by
  simp only [multiplicities, List.any_eq_true, List.all_eq_true, decide_eq_true_eq, beq_iff_eq]
  refine ⟨trivial, trivial, ?_⟩
  rintro h values rfl
  induction values with
  | nil => simp
  | cons p rest ih =>
    simp only [List.map_cons, List.forall_mem_cons] at h
    rw [List.map_cons, List.prod_cons]
    obtain ⟨m, hm⟩ := Nat.even_iff.mpr h.1
    rw [hm, pow_add]
    exact mul_nonneg (mul_self_nonneg _) (ih h.2)

/-- The wrapper binds the row, the fixed coefficient's sign, and the certified
    exponent comparison: along all rays the gain times the count stays above c.
    The input's positive lower bound m therefore yields one common bound c*m. -/
theorem scaledFloor_sound {s : Sign} {fixed positiveGain stable : Bool}
    (xs : List ℝ) (gain m c : ℝ)
    (inputs : ∀ x ∈ xs, Holds s x)
    (lower : s.pos → 0 < m ∧ ∀ x ∈ xs, m ≤ x)
    (sign : fixed → positiveGain → 0 < gain)
    (covers : stable → 0 < c ∧ c ≤ gain * (xs.length : ℝ)) :
    let r := scaledFloor s fixed positiveGain stable
    (r.nn → 0 ≤ gain * xs.sum) ∧ (r.pos → 0 < c*m ∧ c*m ≤ gain * xs.sum) := by
  simp only [scaledFloor, Bool.and_eq_true]
  constructor
  · rintro ⟨⟨hf,hg⟩,nn⟩
    exact mul_nonneg (sign hf hg).le (List.sum_nonneg fun x hx => (inputs x hx).nn nn)
  · rintro ⟨⟨⟨hf,hg⟩,hs⟩,pos⟩
    obtain ⟨hm,hx⟩ := lower pos
    obtain ⟨hc,le⟩ := covers hs
    have row : (xs.length : ℝ) * m ≤ xs.sum := by
      clear inputs lower le covers
      induction xs with
      | nil => simp
      | cons x tail ih =>
        rw [List.length_cons, Nat.cast_add, Nat.cast_one, add_mul, one_mul, List.sum_cons, add_comm]
        exact add_le_add (hx _ (by simp)) (ih fun y hy => hx _ (List.mem_cons_of_mem _ hy))
    refine ⟨mul_pos hc hm, ?_⟩
    apply le_trans (mul_le_mul_of_nonneg_right le hm.le)
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left row (sign hf hg).le

/-- Python binds the tap geometry from the affine index and an extent lower bound.
    The window stops before its start would be wholly in the right padding. -/
theorem taps_sound {p d k bound : Nat} (ok : taps p d k bound) {n start : Nat}
    (size : bound ≤ n) (last : start < p + n) :
    ∃ j < k, p ≤ start + j*d ∧ start + j*d < p + n := by
  simp only [taps, decide_eq_true_eq] at ok
  obtain ⟨_,hk,right,step⟩ := ok
  have someTap : ∃ j : Nat, p ≤ start + j*d := ⟨k-1, by omega⟩
  let j := Nat.find someTap
  have limit : j ≤ k - 1 := Nat.find_min' someTap (by omega)
  refine ⟨j, by omega, Nat.find_spec someTap, ?_⟩
  by_cases zero : j = 0
  · simpa [zero] using last
  have before : ¬ p ≤ start + (j-1)*d := Nat.find_min someTap (show j-1 < j by omega)
  have succ : j*d = (j-1)*d + d := by
    conv =>
      lhs
      lhs
      rw [show j = (j-1)+1 by omega]
    rw [Nat.add_mul, Nat.one_mul]
  omega

/-- Adaptive bins are half-open intervals in units of 1/m. -/
theorem bin_witness {i m n : Nat} (hi : i < m) (positive : 0 < n) :
    ∃ j < n, i*n < (j+1)*m ∧ j*m < (i+1)*n := by
  have hm : 0 < m := by omega
  refine ⟨i*n/m, (Nat.div_lt_iff_lt_mul hm).mpr ?_, (Nat.div_lt_iff_lt_mul hm).mp (by omega), ?_⟩
  · rw [Nat.mul_comm n]
    exact Nat.mul_lt_mul_of_pos_right hi positive
  · apply lt_of_le_of_lt (Nat.div_mul_le_self _ _)
    rw [Nat.add_mul, Nat.one_mul]
    omega

end TensorEngine.Core.Scalar
