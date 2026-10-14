/- Why the per-head conditions are a hypothesis for a GROWING number of heads (formalization round 5, area
   TrainedAttention): the operator-norm event does not imply that a change of a projection's output is spread over the
   heads. For ANY number of heads H and head dimension D and ANY scale s there is a matrix W with the engine's operator
   norm bound |W v|² ≤ 64 s² (m + n) |v|² and a bounded input change dx (|dx_j| ≤ 1: an Adam-direction-shaped vector)
   whose image W dx lies entirely in head 0, so head 0 carries H times the average share D · ms(W dx) of the squared
   norm. With a bounded number of heads (H ≤ β) the share is at most β times the average (`headSup_of_heads_le`), which
   is why the head_dim-growing block needs no hypothesis. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.Final

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Ops

/-- The single-row matrix: row (head 0, coordinate 0) is s·(1, …, 1), every other row is 0. -/
noncomputable def oneRow {H D : ℕ} (hH : 0 < H) (hD : 0 < D) (s : ℝ) : Fin (H * D) → Fin (H * D) → ℝ :=
  fun i _ => if i = hc (⟨0, hH⟩ : Fin H) (⟨0, hD⟩ : Fin D) then s else 0

theorem oneRow_opB {H D : ℕ} (hH : 0 < H) (hD : 0 < D) (s : ℝ) :
    OpB (H * D) (H * D) (64 * s ^ 2) (oneRow hH hD s) := by
  intro w
  have hn : (0 : ℝ) < ((H * D : ℕ) : ℝ) := by exact_mod_cast Nat.mul_pos hH hD
  have e : ∀ i : Fin (H * D), ∑ j, oneRow hH hD s i j * w j
      = if i = hc (⟨0, hH⟩ : Fin H) (⟨0, hD⟩ : Fin D) then s * ∑ j, w j else 0 := by
    intro i
    unfold oneRow
    split_ifs
    · rw [Finset.mul_sum]
    · simp
  simp only [e]
  have hsum : ∑ i : Fin (H * D), (if i = hc (⟨0, hH⟩ : Fin H) (⟨0, hD⟩ : Fin D) then s * ∑ j, w j else 0) ^ 2
      = (s * ∑ j, w j) ^ 2 := by
    rw [Finset.sum_eq_single (hc (⟨0, hH⟩ : Fin H) (⟨0, hD⟩ : Fin D))]
    · simp
    · intro i _ hi; simp [hi]
    · simp
  rw [hsum]
  have h1 : (∑ j, w j) ^ 2 ≤ ((H * D : ℕ) : ℝ) * ∑ j, w j ^ 2 := by
    have := sq_sum_le_card_mul_sum_sq (s := (Finset.univ : Finset (Fin (H * D)))) (f := w)
    simpa using this
  have h2 : (s * ∑ j, w j) ^ 2 = s ^ 2 * (∑ j, w j) ^ 2 := by ring
  rw [h2]
  have hw : 0 ≤ ∑ j, w j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  calc s ^ 2 * (∑ j, w j) ^ 2 ≤ s ^ 2 * (((H * D : ℕ) : ℝ) * ∑ j, w j ^ 2) :=
        mul_le_mul_of_nonneg_left h1 (sq_nonneg s)
    _ ≤ 64 * s ^ 2 * (((H * D : ℕ) : ℝ) + ((H * D : ℕ) : ℝ)) * ∑ j, w j ^ 2 := by
        have : s ^ 2 * (((H * D : ℕ) : ℝ) * ∑ j, w j ^ 2) * 1 ≤ 64 * s ^ 2 * (2 * ((H * D : ℕ) : ℝ)) * ∑ j, w j ^ 2 := by
          nlinarith [mul_nonneg (sq_nonneg s) (mul_nonneg hn.le hw)]
        nlinarith [this, mul_nonneg (sq_nonneg s) (mul_nonneg hn.le hw)]

/-- **A change inside the operator-norm event can sit in one head**: for the matrix `oneRow` (operator norm bound with
    the engine's constant 64 s²) and the all-ones input change (entries bounded by 1), the output's head 0 carries H
    times the average share, `headSq (W dx) 0 = H · (D · ms(W dx))`, and ms(W dx) > 0 when s ≠ 0. So the per-head
    condition `HeadSup` (share ≤ β times the average) is NOT implied by the operator-norm event for β < H. -/
theorem heads_concentration {H D : ℕ} (hH : 0 < H) (hD : 0 < D) (s : ℝ) (hs : s ≠ 0) :
    OpB (H * D) (H * D) (64 * s ^ 2) (oneRow hH hD s) ∧
    headSq (linear 1 (oneRow hH hD s) (fun _ => (1 : ℝ))) (⟨0, hH⟩ : Fin H)
      = (H : ℝ) * ((D : ℝ) * meanSquare (H * D) (linear 1 (oneRow hH hD s) (fun _ => (1 : ℝ)))) ∧
    0 < meanSquare (H * D) (linear 1 (oneRow hH hD s) (fun _ => (1 : ℝ))) := by
  have hn : (0 : ℝ) < ((H * D : ℕ) : ℝ) := by exact_mod_cast Nat.mul_pos hH hD
  have hv : linear 1 (oneRow hH hD s) (fun _ => (1 : ℝ))
      = fun i => if i = hc (⟨0, hH⟩ : Fin H) (⟨0, hD⟩ : Fin D) then s * ((H * D : ℕ) : ℝ) else 0 := by
    funext i
    rw [linear_apply]
    unfold oneRow
    split_ifs
    · simp [mul_comm]
    · simp
  refine ⟨oneRow_opB hH hD s, ?_, ?_⟩
  · -- head 0 contains the coordinate (0, 0) only with a nonzero entry
    have h0 : headSq (linear 1 (oneRow hH hD s) (fun _ => (1 : ℝ))) (⟨0, hH⟩ : Fin H)
        = (s * ((H * D : ℕ) : ℝ)) ^ 2 := by
      rw [hv]
      unfold headSq
      rw [Finset.sum_eq_single (⟨0, hD⟩ : Fin D)]
      · simp
      · intro o _ ho
        have : hc (⟨0, hH⟩ : Fin H) o ≠ hc (⟨0, hH⟩ : Fin H) (⟨0, hD⟩ : Fin D) := by
          intro h
          apply ho
          have := finProdFinEquiv.injective h
          simpa using (Prod.mk.inj this).2
        simp [this]
      · simp
    have hms : meanSquare (H * D) (linear 1 (oneRow hH hD s) (fun _ => (1 : ℝ)))
        = (s * ((H * D : ℕ) : ℝ)) ^ 2 / ((H * D : ℕ) : ℝ) := by
      rw [meanSquare_eq, hv]
      congr 1
      rw [Finset.sum_eq_single (hc (⟨0, hH⟩ : Fin H) (⟨0, hD⟩ : Fin D))]
      · simp
      · intro i _ hi; simp [hi]
      · simp
    rw [h0, hms]
    push_cast
    field_simp
  · rw [meanSquare_eq, hv]
    apply div_pos _ hn
    have : ∑ i, (if i = hc (⟨0, hH⟩ : Fin H) (⟨0, hD⟩ : Fin D) then s * ((H * D : ℕ) : ℝ) else 0) ^ 2
        = (s * ((H * D : ℕ) : ℝ)) ^ 2 := by
      rw [Finset.sum_eq_single (hc (⟨0, hH⟩ : Fin H) (⟨0, hD⟩ : Fin D))]
      · simp
      · intro i _ hi; simp [hi]
      · simp
    rw [this]
    positivity

end TensorEngine.Rules.TrainedAttn
