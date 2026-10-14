/- The part of `Proofs/TrainedAttention/Witness.lean` with the results that evaluate the rule model, from proven
   claims. -/
import Mathlib.Tactic.NormNum.RealSqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.FinalModelClaims
import TensorEngine.Proofs.TrainedAttention.Witness

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory

namespace TensorEngine.Rules.TrainedAttn.Witness

open Exp Claims TensorEngine.Rules Ops

/-! ### the event and the base point's claims -/

/-- **The trained attention theorem has instances on a growing ray**: every hypothesis of `attnHd_adam_trained`
    holds for the witness (and `Struct`, `AdamNet` of its natural form), hence its conclusion. -/
theorem witness_conclusion :
    ∃ M0 M1 : ℝ, Realised A r p V H D T net E 1 1 M0 M1 ∧ BaseFwd A r p V H D T net E 1 1 1 M0 M1 ∧
      ∀ i (hi : i < AttnHd.vals.length),
        ChangeR A r (qAll A r p V H D T net E 1 1 1 M0 M1 i) AttnHd.vals[i] :=
  attnHd_adam_trained r_nonneg scales randBase hH

end TensorEngine.Rules.TrainedAttn.Witness
