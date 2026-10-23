/- The Gaussian attention witness, part 8: the trained attention theorem's instance with Gaussian init and nonzero attention
   weights, and the probability of its event. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedAttention.GaussFwdModelClaims
import TensorEngine.Proofs.TrainedAttention.NaturalModelClaims

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp Claims TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

/-- **The trained attention theorem has a Gaussian instance with nonzero attention weights on a growing ray**: the six init
    matrices are independent Gaussian arrays (embedding scale 1, hidden N^(-1/2), readout N^(-1)), every matrix and gain has a
    nonzero Adam history, and every hypothesis of `attnHd_adam_trained_natural` holds (the event is the operator-norm event
    of the six arrays intersected with the norm-input lower-bound event). -/
theorem witness_natural :
    ∃ M0 M1 : ℝ, Realised A r p V H D T net Ev (Cfg.Hn : ℝ) 1 M0 M1 ∧
      BaseFwd A r p V H D T net Ev (Cfg.Hn : ℝ) 1 1 M0 M1 ∧
      ∀ i (hi : i < AttnHd.vals.length),
        ChangeR A r (qAll A r p V H D T net Ev (Cfg.Hn : ℝ) 1 1 M0 M1 i) AttnHd.vals[i] :=
  attnHd_adam_trained_natural net r_nonneg scales struct adamNet gaussInit measurableSet_Ev (fun N ω hω => hω.2.1)
    baseOnly hH_le

end TensorEngine.Rules.TrainedAttn.Gw
