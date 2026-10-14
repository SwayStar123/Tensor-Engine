/- The part of `Proofs/TrainedRules/AdamMlp.lean` with the results that evaluate the rule model, from proven claims. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.AdamMlpClaims
import TensorEngine.Proofs.TrainedRules.Mlp2Thm

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Base

variable {m nn : ℝ → ℕ}

end Base

section Mlp2

variable {d0 n1 n2 n3 : ℝ → ℕ}

/-- **The trained MLP with Adam: no gradient independence, no assumed actions.** The conclusion of
    `mlp2_relu_adam_trained` from `Mlp2TBase`, the operator-norm event, the vanishing off E and that each layer's
    step and grown part are Adam's. -/
theorem mlp2_relu_adam_trained_adam (hr : ∀ a, 0 ≤ r a) {E : ∀ N, Set (Ω N)} (M : Mlp2Net Ω d0 n1 n2 n3)
    (hop : Mlp2Hop M E) (hM : Mlp2TBase M A r) (hvan : ∀ N, ∀ ω, ω ∉ E N → Mlp2Vanish M N ω)
    (hAd : Mlp2Adam M A r) : ∀ i (hi : i < Mlp2.vals.length), ChangeR A r (M.q i) Mlp2.vals[i] := by
  have hDz0 : ∀ c N ω, ω ∉ E N → (noChange : Fin 3 → ∀ N, Ω N → Fin (d0 N) → ℝ) c N ω = 0 := fun _ _ _ _ => rfl
  refine mlp2_relu_adam_trained hr M hop ⟨hM.hx, ?_, ?_, ?_, hvan, hM.hB1, hM.hB2, hM.hB3, hM.hΔB1, hM.hΔB2,
    hM.hΔB3, hM.iB, hM.iY, hM.iD, hM.iRest⟩
  · exact TBase.toClaims hM.hL1
      (actionsHyp_of_adam_layer hM.hL1 hop.1 hDz0 hAd.1)
  · exact TBase.toClaims hM.hL2
      (actionsHyp_of_adam_layer hM.hL2 hop.2.1 (fun c N ω hω => mlp2_dh1_zero M (hvan N ω hω) c) hAd.2.1)
  · exact TBase.toClaims hM.hL3
      (actionsHyp_of_adam_layer hM.hL3 hop.2.2 (fun c N ω hω => mlp2_dh2_zero M (hvan N ω hω) c) hAd.2.2)

end Mlp2

end TensorEngine.Rules.Trained
