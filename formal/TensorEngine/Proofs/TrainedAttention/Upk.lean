/- Small scale lemmas (`Upper`, `Lower`, sizes) used to show the trained attention quantities' parameters have the
   model's scales. -/
import TensorEngine.Proofs.RuleCheck.ForwardBasic
import TensorEngine.Proofs.RuleCheck.Sizes
import TensorEngine.Rules.ExamplesBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

theorem upper_of_val {q : ℝ → ℝ} {e e' : Exp} (h : Upper A r q e) (hv : val A r e = val A r e') : Upper A r q e' := by
  obtain ⟨C, hC⟩ := h
  exact ⟨C, fun N hN => by rw [← hv]; exact hC N hN⟩

theorem upper_of_le {q q' : ℝ → ℝ} {e : Exp} (h : Upper A r q' e) (hle : ∀ N : ℝ, 1 ≤ N → q N ≤ q' N) :
    Upper A r q e := by
  obtain ⟨C, hC⟩ := h
  exact ⟨C, fun N hN => (hle N hN).trans (hC N hN)⟩

theorem bound_of_upper_one {q : ℝ → ℝ} (h : Upper A r q one) : ∃ C, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → q N ≤ C := by
  obtain ⟨C, hC⟩ := h
  refine ⟨max C 0, le_max_right _ _, fun N hN => ?_⟩
  have := hC N hN
  simp only [val_one, mul_zero, Real.rpow_zero, mul_one] at this
  exact this.trans (le_max_left _ _)

theorem upper_one_of_bound {q : ℝ → ℝ} (C : ℝ) (h : ∀ N : ℝ, 1 ≤ N → q N ≤ C) : Upper A r q one :=
  ⟨C, fun N hN => by simp only [val_one, mul_zero, Real.rpow_zero, mul_one]; exact h N hN⟩

theorem upper_add {q1 q2 : ℝ → ℝ} {e : Exp} (h1 : Upper A r q1 e) (h2 : Upper A r q2 e) :
    Upper A r (fun N => q1 N + q2 N) e := by
  obtain ⟨C1, hC1⟩ := h1
  obtain ⟨C2, hC2⟩ := h2
  exact ⟨C1 + C2, fun N hN => by have := hC1 N hN; have := hC2 N hN; nlinarith⟩

theorem lower_pos {q : ℝ → ℝ} {e : Exp} (h : Lower A r q e) : ∀ N : ℝ, 1 ≤ N → 0 < q N := by
  obtain ⟨c, hc, h⟩ := h
  exact fun N hN => lt_of_lt_of_le (mul_pos hc (Real.rpow_pos_of_pos (by linarith) _)) (h N hN)

theorem lower_one_bound {q : ℝ → ℝ} (h : Lower A r q one) : ∃ c, 0 < c ∧ ∀ N : ℝ, 1 ≤ N → c ≤ q N := by
  obtain ⟨c, hc, h⟩ := h
  exact ⟨c, hc, fun N hN => by have := h N hN; simpa using this⟩

theorem val_width (q : Rat) : val A r (Attn.width q) = q * val A r (Attn.width 1) := by
  unfold Exp.val Attn.width
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp only [get_cons, get_nil]
  split_ifs <;> simp

theorem val_seq (q : Rat) : val A r (Attn.seq q) = q * val A r (Attn.seq 1) := by
  unfold Exp.val Attn.seq
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp only [get_cons, get_nil]
  split_ifs <;> simp

/-- A size of order N^e: n ≤ c2 N^(val e) (c2 > 0). -/
theorem size_le {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) : ∃ c, 0 < c ∧ ∀ N : ℝ, 1 ≤ N → (n N : ℝ) ≤ c * N ^ val A r e :=
  let ⟨_, c2, _, hc2, h⟩ := h
  ⟨c2, hc2, fun N hN => (h N hN).2⟩

theorem size_ge {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) : ∃ c, 0 < c ∧ ∀ N : ℝ, 1 ≤ N → c * N ^ val A r e ≤ (n N : ℝ) :=
  let ⟨c1, _, hc1, _, h⟩ := h
  ⟨c1, hc1, fun N hN => (h N hN).1⟩

/-- The count N^(val e) as a quantity of scale e/2. -/
theorem upper_rpow (e : Exp) : Upper A r (fun N => N ^ val A r e) (e.smul (1 / 2)) :=
  ⟨1, fun N hN => by simp only [val_smul]; push_cast; ring_nf; exact le_refl _⟩

theorem upper_size {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) : Upper A r (fun N => (n N : ℝ)) (e.smul (1 / 2)) := by
  obtain ⟨c, hc, hn⟩ := size_le h
  exact ⟨c, fun N hN => by simp only [val_smul]; push_cast; ring_nf; ring_nf at hn; exact hn N hN⟩

theorem upper_size_sq {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) : Upper A r (fun N => (n N : ℝ) ^ 2) e := by
  obtain ⟨c, hc, hn⟩ := size_le h
  refine ⟨c ^ 2, fun N hN => ?_⟩
  have h1 := pow_le_pow_left₀ (Nat.cast_nonneg _) (hn N hN) 2
  have e2 : (N ^ val A r e) ^ 2 = N ^ (2 * val A r e) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]; norm_num [mul_comm]
  rw [mul_pow, e2] at h1
  exact h1

theorem upperSum_one {q : ℝ → ℝ} {e : Exp} (h : Upper A r q e) : UpperSum A r q [e] := by
  obtain ⟨C, hC⟩ := h
  exact ⟨C, fun N hN => by simpa using hC N hN⟩

theorem nonneg_sq (f : ℝ → ℝ) : Nonneg (fun N => f N ^ 2) := fun N _ => sq_nonneg _

end TensorEngine.Rules.TrainedAttn
