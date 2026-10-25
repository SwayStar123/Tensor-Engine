/- Expanded batches: sample b < B of an expanded batch is a copy of the distinct sample σ b < B'. A batch-mean of
   per-sample terms linear in the loss derivative ℓ'_b is the distinct batch's batch-mean with the aggregated
   derivatives ℓ̃'_u = (B'/B) Σ_(σ b = u) ℓ'_b (`Agg`, `mean_agg`); equal multiplicities aggregate to the class's own
   derivative (`agg_rep`), multiplicities m_u to the weights B' m_u / B (`agg_fibers`). Shared by the SGD, Adam and
   Muon batch programs. -/
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Order.Interval.Finset.Nat

open Finset

namespace TensorEngine.Programs

/-- `dl'` (B' distinct samples) aggregates `dl` (B expanded samples) over the fibers of σ. -/
def Agg (B' B : ℕ) (σ : ℕ → ℕ) (dl dl' : ℕ → ℝ → ℝ) : Prop :=
  (∀ b < B, σ b < B') ∧ ∀ u < B', ∀ f, dl' u f = (B' : ℝ) / B * ∑ b ∈ (range B).filter (fun b => σ b = u), dl b f

/-- The batch-mean of terms dl_b(θ(σ b)) ψ(σ b): grouping by classes. -/
lemma mean_agg {B' B : ℕ} {σ : ℕ → ℕ} {dl dl' : ℕ → ℝ → ℝ} (hB : 0 < B') (hle : B' ≤ B) (h : Agg B' B σ dl dl')
    (θ ψ : ℕ → ℝ) :
    1 / (B : ℝ) * ∑ b : Fin B, dl b (θ (σ b)) * ψ (σ b) = 1 / (B' : ℝ) * ∑ u : Fin B', dl' u (θ u) * ψ u := by
  have hB' : (0 : ℝ) < B' := by exact_mod_cast hB
  have hBB : (0 : ℝ) < B := by exact_mod_cast lt_of_lt_of_le hB hle
  rw [Fin.sum_univ_eq_sum_range (fun b => dl b (θ (σ b)) * ψ (σ b)) B,
    Fin.sum_univ_eq_sum_range (fun u => dl' u (θ u) * ψ u) B',
    ← Finset.sum_fiberwise_of_maps_to (g := σ) (t := range B') (fun b hb => mem_range.2 (h.1 b (mem_range.1 hb)))]
  have e : ∀ u ∈ range B', ∑ b ∈ (range B).filter (fun b => σ b = u), dl b (θ (σ b)) * ψ (σ b)
      = (B : ℝ) / B' * (dl' u (θ u) * ψ u) := by
    intro u hu
    rw [h.2 u (mem_range.1 hu) (θ u), Finset.sum_congr rfl (fun b hb => by rw [(Finset.mem_filter.1 hb).2]),
      ← Finset.sum_mul]
    field_simp
  rw [Finset.sum_congr rfl e, ← Finset.mul_sum]
  field_simp

/-- The samples with σ b = u for σ b = b / m: the m consecutive indices u m, ..., u m + m − 1. -/
lemma card_fiber_div {m B' u : ℕ} (hm : 0 < m) (hu : u < B') :
    ((range (m * B')).filter (fun b => b / m = u)).card = m := by
  have : (range (m * B')).filter (fun b => b / m = u) = Finset.Ico (u * m) (u * m + m) := by
    ext b
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]
    have key : b / m = u ↔ u * m ≤ b ∧ b < u * m + m := by
      rw [le_antisymm_iff, Nat.le_div_iff_mul_le hm, ← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hm]
      rw [Nat.succ_mul]
      exact And.comm
    constructor
    · rintro ⟨_, h⟩
      exact key.1 h
    · rintro ⟨h1, h2⟩
      refine ⟨?_, key.2 ⟨h1, h2⟩⟩
      have : u * m + m ≤ B' * m := by
        have := Nat.mul_le_mul_right m (Nat.succ_le_of_lt hu)
        rwa [Nat.succ_mul] at this
      rw [mul_comm m B']
      omega
  rw [this, Nat.card_Ico, Nat.add_sub_cancel_left]

/-- The m-fold repetition with the loss derivatives of the classes aggregates to the classes' own. -/
lemma agg_rep {m B' : ℕ} (hm : 0 < m) (dl : ℕ → ℝ → ℝ) : Agg B' (m * B') (· / m) (fun b => dl (b / m)) dl := by
  refine ⟨fun b hb => (Nat.div_lt_iff_lt_mul hm).2 (by rw [mul_comm]; exact hb), fun u hu f => ?_⟩
  rw [Finset.sum_congr rfl (fun b hb => show dl (b / m) f = dl u f by
      rw [show b / m = u from (Finset.mem_filter.1 hb).2]),
    Finset.sum_const, nsmul_eq_mul, card_fiber_div hm hu]
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hB : (B' : ℝ) ≠ 0 := by exact_mod_cast (show B' ≠ 0 by omega)
  push_cast
  field_simp

/-- Every class has a sample: the distinct batch is no larger than the expanded one. -/
lemma le_of_fibers {B B' : ℕ} {σ mult : ℕ → ℕ}
    (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u).card = mult u) (hmult : ∀ u < B', 0 < mult u) :
    B' ≤ B := by
  have h := card_le_card_of_surjOn σ (s := range B) (t := range B') fun u hu => by
    have hu' := mem_range.1 hu
    obtain ⟨b, hb⟩ := card_pos.1 ((hfiber u hu').symm ▸ hmult u hu')
    exact ⟨b, (mem_filter.1 hb).1, (mem_filter.1 hb).2⟩
  simpa using h

/-- Class loss derivatives g weighted by the normalised multiplicities B' m_u / B aggregate the expanded batch's. -/
lemma agg_fibers {B B' : ℕ} {σ mult : ℕ → ℕ} (g : ℕ → ℝ → ℝ) (hmap : ∀ b < B, σ b < B')
    (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u).card = mult u) :
    Agg B' B σ (fun b => g (σ b)) (fun u f => (B' : ℝ) * mult u / B * g u f) := by
  refine ⟨hmap, fun u hu f => ?_⟩
  rw [Finset.sum_congr rfl (fun b hb => show g (σ b) f = g u f by rw [(Finset.mem_filter.1 hb).2]),
    Finset.sum_const, nsmul_eq_mul, hfiber u hu]
  ring

end TensorEngine.Programs
