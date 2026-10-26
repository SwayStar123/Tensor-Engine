/- Expanded batches: sample b < B of an expanded batch has the input s_b x'_(σ b) of the distinct sample σ b < B',
   with a sign s_b (1 for a copy, −1 for an antipodal copy, 0 for a zero input). A batch-mean of per-sample terms
   s_b ℓ'_b(s_b θ) ψ (what a per-sample gradient becomes for an odd act and even act', `BatchLimit.netGradW_smul`) is the
   distinct batch's batch-mean with the aggregated derivatives ℓ̃'_u(f) = (B'/B) Σ_(σ b = u) s_b ℓ'_b(s_b f) (`Agg`,
   `mean_agg`); equal multiplicities aggregate to the class's own derivative (`agg_rep`), signed fibers whose
   per-sample derivatives agree with a class derivative g_u up to the sign to the weights B' m_u / B, m_u the number of
   nonzero signs (`agg_fibers`). Shared by the SGD, Adam and Muon batch programs. -/
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Algebra.BigOperators.Fin

open Finset

namespace TensorEngine.Programs

/-- `dl'` (B' distinct samples) aggregates `dl` (B expanded samples, signs s) over the fibers of σ. -/
def Agg (B' B : ℕ) (σ : ℕ → ℕ) (s : ℕ → ℝ) (dl dl' : ℕ → ℝ → ℝ) : Prop :=
  (∀ b < B, σ b < B') ∧
    ∀ u < B', ∀ f, dl' u f = (B' : ℝ) / B * ∑ b ∈ (range B).filter (fun b => σ b = u), s b * dl b (s b * f)

/-- The batch-mean of terms s_b dl_b(s_b θ(σ b)) ψ(σ b): grouping by classes. -/
lemma mean_agg {B' B : ℕ} {σ : ℕ → ℕ} {s : ℕ → ℝ} {dl dl' : ℕ → ℝ → ℝ} (hB : 0 < B') (hB0 : 0 < B)
    (h : Agg B' B σ s dl dl') (θ ψ : ℕ → ℝ) :
    1 / (B : ℝ) * ∑ b : Fin B, s b * dl b (s b * θ (σ b)) * ψ (σ b)
      = 1 / (B' : ℝ) * ∑ u : Fin B', dl' u (θ u) * ψ u := by
  have hB' : (0 : ℝ) < B' := by exact_mod_cast hB
  have hBB : (0 : ℝ) < B := by exact_mod_cast hB0
  rw [Fin.sum_univ_eq_sum_range (fun b => s b * dl b (s b * θ (σ b)) * ψ (σ b)) B,
    Fin.sum_univ_eq_sum_range (fun u => dl' u (θ u) * ψ u) B',
    ← Finset.sum_fiberwise_of_maps_to (g := σ) (t := range B') (fun b hb => mem_range.2 (h.1 b (mem_range.1 hb)))]
  have e : ∀ u ∈ range B', ∑ b ∈ (range B).filter (fun b => σ b = u), s b * dl b (s b * θ (σ b)) * ψ (σ b)
      = (B : ℝ) / B' * (dl' u (θ u) * ψ u) := by
    intro u hu
    have hs : ∑ b ∈ (range B).filter (fun b => σ b = u), s b * dl b (s b * θ (σ b)) * ψ (σ b)
        = (∑ b ∈ (range B).filter (fun b => σ b = u), s b * dl b (s b * θ u)) * ψ u := by
      rw [Finset.sum_mul]
      exact Finset.sum_congr rfl fun b hb => by rw [(Finset.mem_filter.1 hb).2]
    have h1 : (B : ℝ) / B' * (B' / B) = 1 := by field_simp
    rw [hs, h.2 u (mem_range.1 hu) (θ u)]
    calc _ = (B : ℝ) / B' * (B' / B) * ((∑ b ∈ (range B).filter (fun b => σ b = u), s b * dl b (s b * θ u))
          * ψ u) := by rw [h1, one_mul]
      _ = _ := by ring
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
lemma agg_rep {m B' : ℕ} (hm : 0 < m) (dl : ℕ → ℝ → ℝ) :
    Agg B' (m * B') (· / m) (fun _ => 1) (fun b => dl (b / m)) dl := by
  refine ⟨fun b hb => (Nat.div_lt_iff_lt_mul hm).2 (by rw [mul_comm]; exact hb), fun u hu f => ?_⟩
  rw [Finset.sum_congr rfl (fun b hb => show 1 * dl (b / m) (1 * f) = dl u f by
      rw [show b / m = u from (Finset.mem_filter.1 hb).2, one_mul, one_mul]),
    Finset.sum_const, nsmul_eq_mul, card_fiber_div hm hu]
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hB : (B' : ℝ) ≠ 0 := by exact_mod_cast (show B' ≠ 0 by omega)
  push_cast
  field_simp

/-- Every class has a sample: the distinct batch is no larger than the expanded one. -/
lemma le_of_fibers {B B' : ℕ} {σ mult : ℕ → ℕ} {p : ℕ → Prop} [DecidablePred p]
    (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u ∧ p b).card = mult u) (hmult : ∀ u < B', 0 < mult u) :
    B' ≤ B := by
  have h := card_le_card_of_surjOn σ (s := range B) (t := range B') fun u hu => by
    have hu' := mem_range.1 hu
    obtain ⟨b, hb⟩ := card_pos.1 ((hfiber u hu').symm ▸ hmult u hu')
    exact ⟨b, (mem_filter.1 hb).1, (mem_filter.1 hb).2.1⟩
  simpa using h

/-- Signed fibers: if every sample with a nonzero sign has s_b dl_b(s_b f) = g_(σ b)(f) (for a copy, its class
    derivative; for an antipodal copy with an odd per-sample loss reflection, e.g. the logistic loss with label s_b y_b),
    the expanded batch aggregates to the class derivatives g_u weighted by B' m_u / B, m_u = #{b : σ b = u, s_b ≠ 0}. -/
lemma agg_fibers {B B' : ℕ} {σ mult : ℕ → ℕ} (s : ℕ → ℝ) (dl g : ℕ → ℝ → ℝ) (hmap : ∀ b < B, σ b < B')
    (hcls : ∀ b < B, s b ≠ 0 → ∀ f, s b * dl b (s b * f) = g (σ b) f)
    (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u) :
    Agg B' B σ s dl (fun u f => (B' : ℝ) * mult u / B * g u f) := by
  refine ⟨hmap, fun u hu f => ?_⟩
  have e : ∑ b ∈ (range B).filter (fun b => σ b = u), s b * dl b (s b * f)
      = ∑ b ∈ (range B).filter (fun b => σ b = u ∧ s b ≠ 0), g u f := by
    calc _ = ∑ b ∈ (range B).filter (fun b => σ b = u), if s b ≠ 0 then g u f else 0 := by
          refine Finset.sum_congr rfl fun b hb => ?_
          obtain ⟨hbB, hbu⟩ := Finset.mem_filter.1 hb
          by_cases h0 : s b = 0
          · simp [h0]
          · rw [if_pos h0, hcls b (mem_range.1 hbB) h0 f, hbu]
      _ = _ := by rw [← Finset.sum_filter, Finset.filter_filter]
  rw [e, Finset.sum_const, nsmul_eq_mul, hfiber u hu]
  ring

/-- A deviation ε of s_b times a quantity forces a deviation ε' > 0 of the quantity (ε / |s_b|; vacuous for s_b = 0):
    output limits transfer to signed samples. -/
lemma exists_eps_of_smul {ε : ℝ} (hε : 0 < ε) (s : ℝ) : ∃ ε' > 0, ∀ x, ε ≤ |s| * x → ε' ≤ x := by
  by_cases hs : s = 0
  · exact ⟨ε, hε, fun x hx => absurd hx (by rw [hs, abs_zero, zero_mul]; exact not_le.2 hε)⟩
  · have hp : 0 < |s| := abs_pos.2 hs
    exact ⟨ε / |s|, div_pos hε hp, fun x hx => by rw [div_le_iff₀ hp, mul_comm]; exact hx⟩

end TensorEngine.Programs
