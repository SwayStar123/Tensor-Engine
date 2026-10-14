/- The part of `Proofs/TrainedRules/WitnessHist4.lean` with the results that evaluate the rule model, from proven
   claims. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.Witness
import TensorEngine.Proofs.TrainedRules.WitnessHist4

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp Claims TensorEngine.Rules

section Hyp

variable {ks : ℕ} {eps : ℝ → ℝ} (heps : ∀ N, 0 ≤ eps N) {t : ℕ} (ht : 1 ≤ t) (c : ℝ)

include heps ht

/-- **`mlp2_relu_muon_trained_natural` has instances with a nonzero training history**: its conclusion for the Gaussian
    witness network after t ≥ 1 Muon steps on the backprop gradient matrices. -/
theorem witness_hist_muon :
    (∀ i (hi : i < Mlp2.vals.length),
      ChangeR A r ((mlp2Trunc (Mlp2Event Z1 Z2 Z3) (histMuonE ks eps t c)).q i) Mlp2.vals[i]) ∧
    (∀ N (ω : Om N), ω ∈ Mlp2Event Z1 Z2 Z3 N →
      Mlp2Agree (histMuonE ks eps t c) (mlp2Trunc (Mlp2Event Z1 Z2 Z3) (histMuonE ks eps t c)) N ω) ∧
    (∀ N, volume (Mlp2Event Z1 Z2 Z3 N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n1 N))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n1 N + n2 N)) + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n2 N + n3 N))) :=
  mlp2_relu_muon_trained_natural r_nonneg (histMuonE ks eps t c) Z1 Z2 Z3 measurable_Z1 measurable_Z2 measurable_Z3
    indep_Z1 hasLaw_Z1 indep_Z2 hasLaw_Z2 indep_Z3 hasLaw_Z3 (histMuonE_isGauss ks eps t c)
    (histMuonE_muon heps ht c) (histMuonE_tbase heps ht c)

end Hyp

end TensorEngine.Rules.Trained.Witness
