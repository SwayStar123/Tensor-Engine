/- Constants polynomial in a size ρ ≥ 1: the currency of the per-profile population invariants. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith

namespace TensorEngine.DyckTracking

variable {ι : Type} {ρ q r : ι → ℝ}

/-- A family of constants bounded by a fixed polynomial in the size. -/
def Ctl (ρ q : ι → ℝ) : Prop := ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ i, |q i| ≤ B * ρ i ^ c

lemma Ctl.const (ρ : ι → ℝ) (x : ℝ) : Ctl ρ fun _ => x :=
  ⟨|x|, 0, abs_nonneg _, fun _ => by simp⟩

lemma Ctl.size (ρ : ι → ℝ) (h : ∀ i, 0 ≤ ρ i) : Ctl ρ ρ :=
  ⟨1, 1, zero_le_one, fun i => by simp [abs_of_nonneg (h i)]⟩

lemma Ctl.mono (h : Ctl ρ q) (hr : ∀ i, |r i| ≤ |q i|) : Ctl ρ r := by
  obtain ⟨B, c, hB, hb⟩ := h
  exact ⟨B, c, hB, fun i => (hr i).trans (hb i)⟩

lemma Ctl.bdd {s : ℝ} (hs : ∀ i, ρ i ≤ s) (h1 : ∀ i, 1 ≤ ρ i) (h : Ctl ρ q) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ i, |q i| ≤ B := by
  obtain ⟨B, c, hB, hb⟩ := h
  exact ⟨B * max s 1 ^ c, by positivity, fun i => (hb i).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (zero_le_one.trans (h1 i)) ((hs i).trans (le_max_left _ _)) c) hB)⟩

section Closure

variable (h1 : ∀ i, 1 ≤ ρ i)
include h1

lemma Ctl.add (hq : Ctl ρ q) (hr : Ctl ρ r) : Ctl ρ fun i => q i + r i := by
  obtain ⟨B, c, hB, hb⟩ := hq
  obtain ⟨B', c', hB', hb'⟩ := hr
  refine ⟨B + B', max c c', by positivity, fun i => ?_⟩
  have h0 := h1 i
  refine (abs_add_le _ _).trans ?_
  rw [add_mul]
  exact add_le_add ((hb i).trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ h0 (le_max_left _ _)) hB))
    ((hb' i).trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ h0 (le_max_right _ _)) hB'))

lemma Ctl.mul (hq : Ctl ρ q) (hr : Ctl ρ r) : Ctl ρ fun i => q i * r i := by
  obtain ⟨B, c, hB, hb⟩ := hq
  obtain ⟨B', c', hB', hb'⟩ := hr
  refine ⟨B * B', c + c', by positivity, fun i => ?_⟩
  rw [abs_mul, pow_add]
  calc |q i| * |r i| ≤ B * ρ i ^ c * (B' * ρ i ^ c') :=
        mul_le_mul (hb i) (hb' i) (abs_nonneg _) (by have := h1 i; positivity)
    _ = B * B' * (ρ i ^ c * ρ i ^ c') := by ring

lemma Ctl.pow (hq : Ctl ρ q) (n : ℕ) : Ctl ρ fun i => q i ^ n := by
  induction n with
  | zero => simpa using Ctl.const ρ 1
  | succ n ih => simpa only [pow_succ] using ih.mul h1 hq

/-- Finitely many controlled constants have a controlled sum. -/
lemma Ctl.sum {κ : Type} (s : Finset κ) {f : κ → ι → ℝ} (hf : ∀ j ∈ s, Ctl ρ (f j)) :
    Ctl ρ fun i => ∑ j ∈ s, f j i := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using Ctl.const ρ 0
  | insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    exact (hf a (Finset.mem_insert_self _ _)).add h1 (ih fun j hj => hf j (Finset.mem_insert_of_mem hj))

/-- The square root of a nonnegative controlled constant is controlled. -/
lemma Ctl.sqrt (hq : Ctl ρ q) (hn : ∀ i, 0 ≤ q i) : Ctl ρ fun i => √(q i) :=
  ((Ctl.const ρ 1).add h1 hq).mono fun i => by
    rw [abs_of_nonneg (Real.sqrt_nonneg _), abs_of_nonneg (by have := hn i; positivity)]
    nlinarith [Real.sq_sqrt (hn i), sq_nonneg (√(q i) - 1)]

end Closure

/-- Finitely many polynomial bounds merge into one. -/
lemma exists_uniform (h1 : ∀ i, 1 ≤ ρ i) {k : ℕ} {P : ℕ → ι → ℝ → Prop}
    (hP : ∀ t i X X', X ≤ X' → P t i X → P t i X')
    (h : ∀ t < k, ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ i, P t i (B * ρ i ^ c)) :
    ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ t < k, ∀ i, P t i (B * ρ i ^ c) := by
  induction k with
  | zero => exact ⟨0, 0, le_rfl, fun t ht => absurd ht (Nat.not_lt_zero t)⟩
  | succ k ih =>
    obtain ⟨B, c, hB, hb⟩ := ih fun t ht => h t (ht.trans (Nat.lt_succ_self k))
    obtain ⟨B', c', hB', hb'⟩ := h k (Nat.lt_succ_self k)
    refine ⟨B + B', c + c', add_nonneg hB hB', fun t ht i => ?_⟩
    have hρ := zero_le_one.trans (h1 i)
    rcases Nat.lt_succ_iff_lt_or_eq.mp ht with ht | rfl
    · exact hP _ _ _ _ (mul_le_mul (by linarith) (pow_le_pow_right₀ (h1 i) (by omega)) (by positivity)
        (by linarith)) (hb t ht i)
    · exact hP _ _ _ _ (mul_le_mul (by linarith) (pow_le_pow_right₀ (h1 i) (by omega)) (by positivity)
        (by linarith)) (hb' i)

end TensorEngine.DyckTracking
