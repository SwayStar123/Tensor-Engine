/- The part of `Proofs/TrainedRules/MuonMlp.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Ops.Updates
import TensorEngine.Proofs.RuleCheck.LinkNodeBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Muon

variable {m nn : ℝ → ℕ}

/-- The layer's update is Muon's: the step at count t ≥ 1 is ΔW = −η_t `Ops.orthogonalise ks eps d_t` of an arbitrary
    matrix d_t (the optimizer's Nesterov combination of gradient and momentum: any), the grown part the sum of the
    earlier steps, |η_s| ≤ ηm; with the rank scale rk = min(n, m), the flat entry scale (1.21 ηm)^2 rk / (m n) has
    the scales μ and gr. -/
def MuonLayer (L : LinLayer Ω m nn) (A : Finset String) (r : String → ℝ) (μ gr : Exp) : Prop :=
  ∃ (ks : ℕ) (eps : ℝ → ℝ) (d : ∀ N, Ω N → ℕ → Fin (m N) → Fin (nn N) → ℝ) (t : ℕ) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ),
    (∀ N, 0 ≤ eps N) ∧ 1 ≤ t ∧ (∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) ∧
    (∀ N ω i j, L.ΔW N ω i j = -(η t N) * Ops.orthogonalise ks (eps N) (d N ω t) i j) ∧
    (∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * Ops.orthogonalise ks (eps N) (d N ω s) i j) ∧
    (∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume) ∧
    (∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume) ∧
    Upper A r (fun N => (121 / 100 * ηm N) ^ 2 * min (nn N : ℝ) (m N) / (m N * nn N)) μ ∧
    Upper A r (fun N => (121 / 100 * ηm N) ^ 2 * min (nn N : ℝ) (m N) / (m N * nn N)) gr

end Muon

end TensorEngine.Rules.Trained
