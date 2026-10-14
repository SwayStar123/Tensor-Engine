/- From a truncated expectation bound to an in-probability bound on the unconditioned space: a random tensor X that
   agrees with X' on E, whose expected mean square has the scale e (`Upper`, as every `ChangeR` component of the
   trained network), has ms(X) <= t C N^(2 val e) except with probability at most 1/t + P(E^c). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.Cond
import TensorEngine.Proofs.RuleCheck.LinkMlp2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

theorem inProb_of_upper {n : ℝ → ℕ} (X X' : ∀ N, Ω N → Fin (n N) → ℝ) (E : ∀ N, Set (Ω N))
    (hag : ∀ N ω, ω ∈ E N → X N ω = X' N ω) (hX' : MsInt Ω n X') {e : Exp} (hU : Upper A r (EQ Ω n X') e) :
    ∃ C : ℝ, 0 < C ∧ ∀ t : ℝ, 0 < t → ∀ N : ℝ, 1 ≤ N →
      volume.real {ω | t * (C * N ^ (2 * val A r e)) ≤ Ops.meanSquare (n N) (X N ω)}
        ≤ 1 / t + volume.real (E N)ᶜ := by
  obtain ⟨C0, hC0⟩ := hU
  refine ⟨max C0 1, lt_of_lt_of_le one_pos (le_max_right _ _), fun t ht N hN => ?_⟩
  have hNpos : (0 : ℝ) < N ^ (2 * val A r e) := Real.rpow_pos_of_pos (by linarith) _
  have hB0 : 0 < max C0 1 * N ^ (2 * val A r e) := mul_pos (lt_of_lt_of_le one_pos (le_max_right _ _)) hNpos
  refine measure_ge_le_of_trunc (fun ω => Ops.meanSquare (n N) (X N ω)) (fun ω => Ops.meanSquare (n N) (X' N ω))
    (E N) (fun ω hω => by simp only [hag N ω hω]) (fun ω => Ops.meanSquare_nonneg _ _) (hX' N) _ t hB0 ht ?_
  calc ∫ ω, Ops.meanSquare (n N) (X' N ω) = EQ Ω n X' N := rfl
    _ ≤ C0 * N ^ (2 * val A r e) := hC0 N hN
    _ ≤ max C0 1 * N ^ (2 * val A r e) := mul_le_mul_of_nonneg_right (le_max_left _ _) hNpos.le

end TensorEngine.Rules.Trained
