import TensorEngine.Proofs.Programs.Degenerate.RankAny
import TensorEngine.Proofs.Programs.Degenerate.Special
import TensorEngine.Proofs.VardimRate.Resampling

open MeasureTheory

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

variable {C : Type} [Fintype C] [DecidableEq C] (S : Spec C) {T : ℕ} {L : ℝ} {p : ℕ}

/-- Deterministic weights for realizing the given history in the ordinary rowwise square program. -/
def liftWeights (n : C → ℕ) (W : WIdx S n → ℝ) (a : Idx S.M (outerWidth n)) : ℝ :=
  if hi : a.2.1.val < n (S.target a.1) then
    if hj : a.2.2.val < n (S.source a.1) then
      Real.sqrt (outerWidth n) * factor S n a.1 * W ⟨a.1, ⟨a.2.1.val, hi⟩, ⟨a.2.2.val, hj⟩⟩
    else 0
  else 0

/-- Zero extension realizes a rectangular execution at square width even off its output rows. -/
theorem lift_execution (P : PLProgram S T L p) (hf : S.Forward T) {k : ℕ} (hk : k ≤ T)
    (n : C → ℕ) (hn : ∀ c, 0 < n c) (W : WIdx S n → ℝ) (i : Fin (outerWidth n)) (t : Fin k) :
    gvarsR S.mat (fun _ => 1) (rowGate S T) (outerWidth n) k (liftWeights S n W) i t =
      execute S n W k t i := by
  sorry

/-- P72 Lemma 7, the class histories of every execution lie in the reference Gaussian support. -/
theorem executed_row_mem_range (P : PLProgram S T L p) (hf : S.Forward T) {k : ℕ} (hk : k ≤ T)
    (n : C → ℕ) (hn : ∀ c, 0 < n c) (W : WIdx S n → ℝ) (c : C) (i : Fin (n c)) :
    ∃ ξ : Fin k → ℝ, history S c (execute S n W k) i =
      fun t : Fin k => if S.outputClass t = c then mv (refFactor S T k) ξ t else 0 := by
  sorry

/-- P72 Lemma 7, (23)–(24), with the same deterministic coefficients at every width. -/
theorem forward_zero_pivot_identity (P : PLProgram S T L p) (hf : S.Forward T) {k : ℕ} (hk : k < T)
    (hz : cholRec S.mat (refGram S T k) k k = 0) :
    ∃ b : Fin k → ℝ,
      (∀ t : Fin k, S.mat t ≠ S.mat k ∨ cholRec S.mat (refGram S T k) t t = 0 → b t = 0) ∧
      ∀ (n : C → ℕ), (∀ c, 0 < n c) → ∀ W : WIdx S n → ℝ,
        (∀ i : Fin (n (S.inputClass k)), input S n (execute S n W k) i =
          ∑ t : Fin k, b t * input S n (execute S n W t) i) ∧
        (∀ i : Fin (n (S.outputClass k)), next S n W (execute S n W k) i =
          ∑ t : Fin k, b t * next S n W (execute S n W t) i) := by
  sorry

/-- The resampler inherits exact zero pivots even when a positive reference pivot collapses. -/
theorem ae_sample_zero_pivot (P : PLProgram S T L p) (hf : S.Forward T)
    {u k : ℕ} (hu : u < k) (hk : k ≤ T) (hz : cholRec S.mat (refGram S T k) u u = 0)
    (n : C → ℕ) (hn : ∀ c, 0 < n c) :
    ∀ᵐ E ∂Limits.weightLaw (outerWidth n) T, cholRec S.mat (sampleGram S n T k E) u u = 0 := by
  sorry

end TensorEngine.VardimReal.Forward
