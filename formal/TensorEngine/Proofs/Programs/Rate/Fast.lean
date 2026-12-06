/- Superpolynomial rates: bad-event probabilities that are O(n⁻ˢ) for every s (P76 Theorem A at every polynomial
   order, gap G5a). They are closed under domination, sums and finite sums, contain the indicator of n < N, and give
   the rate n⁻². -/
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import TensorEngine.Proofs.Programs.Rate.Defs

open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

/-- Rate n⁻ˢ for every s. -/
def FastRate (a : ℕ → ℝ≥0∞) : Prop :=
  ∀ s : ℕ, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n : ℕ, 1 ≤ n → a n ≤ C / (n : ℝ≥0∞) ^ s

namespace FastRate

variable {a b : ℕ → ℝ≥0∞}

lemma mono (h : ∀ n, 1 ≤ n → a n ≤ b n) (hb : FastRate b) : FastRate a := fun s =>
  (hb s).imp fun _ ⟨hC, hb⟩ => ⟨hC, fun n hn => (h n hn).trans (hb n hn)⟩

lemma add (ha : FastRate a) (hb : FastRate b) : FastRate fun n => a n + b n := fun s => by
  obtain ⟨C, hC, h⟩ := ha s
  obtain ⟨D, hD, h'⟩ := hb s
  exact ⟨C + D, ENNReal.add_ne_top.2 ⟨hC, hD⟩, fun n hn =>
    (add_le_add (h n hn) (h' n hn)).trans_eq ENNReal.add_div.symm⟩

lemma zero : FastRate fun _ => 0 := fun _ => ⟨0, ENNReal.zero_ne_top, fun _ _ => bot_le⟩

lemma finset_sum {ι : Type*} {a : ι → ℕ → ℝ≥0∞} (S : Finset ι) (h : ∀ i ∈ S, FastRate (a i)) :
    FastRate fun n => ∑ i ∈ S, a i n := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using zero
  | insert j S hj ih =>
    simp only [Finset.sum_insert hj]
    exact (h j (Finset.mem_insert_self j S)).add (ih fun i hi => h i (Finset.mem_insert_of_mem hi))

/-- The indicator of n < N is O(n⁻ˢ) for every s. -/
lemma below (N : ℕ) : FastRate fun n => if n < N then 1 else 0 := fun s => by
  refine ⟨(N : ℝ≥0∞) ^ s, ENNReal.pow_ne_top (ENNReal.natCast_ne_top N), fun n hn => ?_⟩
  dsimp only
  split_ifs with h
  · have hn0 : (n : ℝ≥0∞) ^ s ≠ 0 := pow_ne_zero _ (by exact_mod_cast (show n ≠ 0 by omega))
    rw [ENNReal.le_div_iff_mul_le (Or.inl hn0) (Or.inl (ENNReal.pow_ne_top (ENNReal.natCast_ne_top n))),
      one_mul]
    exact pow_le_pow_left₀ bot_le (by exact_mod_cast h.le) s
  · exact bot_le

lemma invSqRate (h : FastRate a) : InvSqRate a := h 2

end FastRate

/-- `Rate.ofReal_div_sq` at every power. -/
lemma ofReal_div_pow (C : ℝ) {m : ℕ} (hm : m ≠ 0) (s : ℕ) :
    ENNReal.ofReal (C / (m : ℝ) ^ s) = ENNReal.ofReal C / (m : ℝ≥0∞) ^ s := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast Nat.pos_of_ne_zero hm
  rw [ENNReal.ofReal_div_of_pos (by positivity), ENNReal.ofReal_pow hm'.le, ENNReal.ofReal_natCast]

end TensorEngine.Rate
