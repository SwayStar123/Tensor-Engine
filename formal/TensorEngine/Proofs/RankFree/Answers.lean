import Mathlib.Data.Nat.Factorial.DoubleFactorial
import TensorEngine.Proofs.RankFree.Program
import TensorEngine.Proofs.StableDegree.Moments.Alg

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

/-- Deterministic ceiling from T2.1, with zero-based answer index. -/
def answerBound (s r : ℕ) : ℝ := ((s : ℝ) + 1) ^ (2 * r - 1) *
  ((Nat.doubleFactorial (2 * r - 1) : ℝ) + s + 1)

/-- Width-independent tail constant from T2.1. -/
def answerTail (s r p : ℕ) : ℝ≥0∞ :=
  if p = 0 then 1 else
    (p : ℝ≥0∞) ^ (2 * p + 1) * 2 ^ (2 * p) * (Nat.doubleFactorial (4 * p * r - 1) : ℝ≥0∞) +
      2 * s * 2 ^ (p * r) * (Nat.factorial (p * r) : ℝ≥0∞)

variable {M n K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)

/-- Projected innovation before masking out a zero residual. -/
def unmaskedAnswer (s : ℕ) (E : Fin n → Row K) : Row n :=
  let G := GenX.resGen mat tr X s (fun i j => eg (E i) j)
  GenX.projOut mat tr X G (oppClass mat tr s) s (GenX.colOf E s)

/-- Realized column tail on the matrix draw. -/
def answerEvent (s r : ℕ) : Set (Draw M n) :=
  {W | answerBound s r < mom (2 * r) (GenX.colOf (GenX.ansR mat tr X K W) s)}

/-- Unmasked column tail on the independent-innovation draw. -/
def unmaskedEvent (s r : ℕ) : Set (Fin n → Row K) :=
  {E | answerBound s r < mom (2 * r) (unmaskedAnswer mat tr X s E)}

lemma answer_masked_le (hX : GenX.Meas X) {s : ℕ} (hs : s < K) (r : ℕ) :
    matsLaw M n (answerEvent (K := K) mat tr X s r) ≤
      Limits.weightLaw n K (unmaskedEvent mat tr X s r) := by
  sorry

lemma innovation_moment_tail {s r : ℕ} (hs : s < K) (hr : 0 < r) (hn : 0 < n) (p : ℕ) :
    Limits.weightLaw n K {E | (Nat.doubleFactorial (2 * r - 1) : ℝ) + 1 <
      mom (2 * r) (GenX.colOf E s)} ≤
    (if p = 0 then 1 else (p : ℝ≥0∞) ^ (2 * p + 1) * 2 ^ (2 * p) *
      (Nat.doubleFactorial (4 * p * r - 1) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p := by
  sorry

lemma projection_coefficient_tail (hX : GenX.Meas X) {s t r : ℕ} (ht : t < s) (hs : s < K)
    (hr : 0 < r) (hn : 0 < n) (p : ℕ) :
    Limits.weightLaw n K {E |
      (n : ℝ) < |dot (GenX.qd (cls mat tr) X
        (GenX.resGen mat tr X s (fun i j => eg (E i) j)) t) (GenX.colOf E s)| ^ (2 * r)} ≤
      (2 * 2 ^ (p * r) * (Nat.factorial (p * r) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p := by
  sorry

lemma unmasked_answer_tail (hX : GenX.Meas X) {s r : ℕ} (hs : s < K) (hr : 0 < r) (hn : 0 < n) (p : ℕ)
    (hLLN : ∀ j < K, Limits.weightLaw n K {E | (Nat.doubleFactorial (2 * r - 1) : ℝ) + 1 <
      mom (2 * r) (GenX.colOf E j)} ≤
      (if p = 0 then 1 else (p : ℝ≥0∞) ^ (2 * p + 1) * 2 ^ (2 * p) *
        (Nat.doubleFactorial (4 * p * r - 1) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p)
    (hProj : ∀ t < s, Limits.weightLaw n K {E |
      (n : ℝ) < |dot (GenX.qd (cls mat tr) X
        (GenX.resGen mat tr X s (fun i j => eg (E i) j)) t) (GenX.colOf E s)| ^ (2 * r)} ≤
      (2 * 2 ^ (p * r) * (Nat.factorial (p * r) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p) :
    Limits.weightLaw n K (unmaskedEvent mat tr X s r) ≤ answerTail s r p / (n : ℝ≥0∞) ^ p := by
  sorry

lemma unit_direction_spike {q : Row n} (hq : ip q q ≤ 1) (hn : 0 < n) {r : ℕ} (hr : 0 < r) :
    ‖q‖ ≤ √(n : ℝ) ∧ mom (2 * r) q ≤ (n : ℝ) ^ (r - 1) ∧
      (mom (2 * r) q) ^ ((2 * (r : ℝ))⁻¹) ≤ (n : ℝ) ^ (1 / 2 - 1 / (2 * (r : ℝ))) ∧
      (mom (2 * r) q) / (n : ℝ) ^ r ≤ 1 / n := by
  sorry

/-- P449 T2.1, with zero-based answer index and tails compared across the two exact realizations. -/
theorem answer_moment_bound (hX : GenX.Meas X) {s r : ℕ} (hs : s < K) (hr : 0 < r) (hn : 0 < n) (p : ℕ) :
    matsLaw M n (answerEvent (K := K) mat tr X s r) ≤
        Limits.weightLaw n K (unmaskedEvent mat tr X s r) ∧
      Limits.weightLaw n K (unmaskedEvent mat tr X s r) ≤ answerTail s r p / (n : ℝ≥0∞) ^ p ∧
      ∀ q : Row n, ip q q ≤ 1 →
        ‖q‖ ≤ √(n : ℝ) ∧ mom (2 * r) q ≤ (n : ℝ) ^ (r - 1) ∧
        (mom (2 * r) q) ^ ((2 * (r : ℝ))⁻¹) ≤ (n : ℝ) ^ (1 / 2 - 1 / (2 * (r : ℝ))) ∧
        (mom (2 * r) q) / (n : ℝ) ^ r ≤ 1 / n :=
  ⟨answer_masked_le mat tr X hX hs r,
    unmasked_answer_tail mat tr X hX hs hr hn p
      (fun _ hj => innovation_moment_tail hj hr hn p)
      (fun _ ht => projection_coefficient_tail mat tr X hX ht hs hr hn p),
    fun _ hq => unit_direction_spike hq hn hr⟩

end TensorEngine.Programs.RankFree
