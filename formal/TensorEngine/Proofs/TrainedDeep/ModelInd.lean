/- Kernel computations for the pre-norm stack at the engine's independent end (`Rules/PreNormInd.lean`). -/
import TensorEngine.Proofs.RuleCheck.SweepConv
import TensorEngine.Proofs.TrainedDeep.ModelBasic
import TensorEngine.Rules.PreNormInd

namespace TensorEngine.Rules.PreNorm

open Exp

/-- What the evaluator computes at the independent end: every activation and change has exponent 0, as for the
    alpha = 1 stack read coherently. -/
abbrev valsInd : List ChangeVal := valsAligned

/-- The evaluation the differential test checks (`sweep_builtin prenorm_stack_ind_adam`). -/
theorem evaluates_ind : EvaluatesTo 1 opsInd valsInd :=
  evaluatesTo_of_run (S := [("stream", (some Exp.one, some Exp.one))]) (k := 2) (by decide +kernel)

/-- The same scales read with the default coherent own channels have no evaluation. -/
theorem evaluate_ind_aligned_eq :
    evaluateStreams true (opsWith "independent" (-1/2) (width (-1))) (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = none := by
  decide +kernel

end TensorEngine.Rules.PreNorm
