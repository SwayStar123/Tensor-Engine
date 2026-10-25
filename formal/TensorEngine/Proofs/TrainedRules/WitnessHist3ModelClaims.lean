/- The part of `Proofs/TrainedRules/WitnessHist3.lean` with the results that evaluate the rule model, from proven
   claims. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.Witness
import TensorEngine.Proofs.TrainedRules.WitnessHist3Claims

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp Claims TensorEngine.Rules

section Hyp

variable {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t) (c : ℝ)

include hb1 hb hb2 hε ht

/-- **`mlp2_relu_adam_trained_natural` has instances with a nonzero training history**: its conclusion for the Gaussian
    witness network after t ≥ 1 Adam steps on the backprop gradient (a nonconstant function of the init). -/
theorem witness_hist_adam :
    (∀ i (hi : i < Mlp2.vals.length),
      ChangeR A r ((mlp2Trunc (Mlp2Event Z1 Z2 Z3) (histAdamE b1 b2 ε t c)).q i) Mlp2.vals[i]) ∧
    (∀ N (ω : Om N), ω ∈ Mlp2Event Z1 Z2 Z3 N →
      Mlp2Agree (histAdamE b1 b2 ε t c) (mlp2Trunc (Mlp2Event Z1 Z2 Z3) (histAdamE b1 b2 ε t c)) N ω) ∧
    (∀ N, volume (Mlp2Event Z1 Z2 Z3 N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n1 N))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n1 N + n2 N)) + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n2 N + n3 N))) :=
  mlp2_relu_adam_trained_natural r_nonneg (histAdamE b1 b2 ε t c) Z1 Z2 Z3 measurable_Z1 measurable_Z2 measurable_Z3
    indep_Z1 hasLaw_Z1 indep_Z2 hasLaw_Z2 indep_Z3 hasLaw_Z3 (histAdamE_isGauss b1 b2 ε t c)
    (histAdamE_adam hb1 hb hb2 hε ht c) (histAdamE_tbase hb1 hb hb2 hε ht c)

end Hyp

end TensorEngine.Rules.Trained.Witness
