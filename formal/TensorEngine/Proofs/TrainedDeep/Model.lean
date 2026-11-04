/- Kernel computations for the pre-norm relu-MLP stack (`Rules/PreNormStack.lean`). The direct residual-delta checks
   below hold the forward inputs fixed and vary only the structural propagated-change policy. Kernel evaluation, no
   `native_decide`. -/
import TensorEngine.Proofs.RuleCheck.SweepConv
import TensorEngine.Proofs.TrainedDeep.ModelBasic
import TensorEngine.Proofs.TrainedDeep.ModelRule

namespace TensorEngine.Rules.PreNorm

open Exp

theorem evaluate_eq :
    evaluateStreams true (ops "independent") (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = some (vals, [("stream", (some (depth (-1/2)), some one))], true, 2) := by
  decide +kernel

theorem evaluate_half_eq :
    evaluateStreams true (opsHalf "independent") (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = some (valsHalf, [("stream", (some one, some one))], true, 2) := by
  decide +kernel

/-- The evaluations the differential test checks (`sweep_builtin prenorm_stack_adam` / `prenorm_stack_half_adam`). -/
theorem evaluates : EvaluatesTo 1 ops vals :=
  evaluatesTo_of_run (S := [("stream", (some (depth (-1/2)), some Exp.one))]) (k := 2) (by decide +kernel)

theorem evaluates_half : EvaluatesTo 1 opsHalf valsHalf :=
  evaluatesTo_of_run (S := [("stream", (some Exp.one, some Exp.one))]) (k := 2) (by decide +kernel)

/-- alpha = 1: the coherent prop reading gives the same evaluation but for the stream's change through the init maps,
    Theta(1) instead of depth^-1/2. -/
theorem evaluate_aligned_eq :
    evaluateStreams true (ops "aligned") (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = some (valsAligned, [("stream", (some one, some one))], true, 2) := by
  decide +kernel

/-- alpha = 1/2: selecting tied blocks violates the forward stability bound. -/
theorem evaluate_half_aligned_eq :
    evaluateStreams true (opsHalf "aligned") (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = none := by
  decide +kernel

/-- The alpha = 1/2 propagated delta with no incoming stream change and a unit-scale branch change. -/
def propDeltaHalf (coherence : String) :=
  match (delta propResidual [one, one] [none, some one] none
    { assumptions := assumptions coherence, channel := "prop", factor := some (depth (-1/2)) }).run {} with
  | .ok (terms, _) => some terms
  | .error _ => none

/-- Untied blocks use the independent square-root depth sum, cancelled by the depth^-1/2 multiplier. -/
theorem prop_delta_half_independent : propDeltaHalf "independent" = some [one] := by
  decide +kernel

/-- Tied blocks use the coherent depth sum, leaving a depth^1/2 propagated change. -/
theorem prop_delta_half_aligned : propDeltaHalf "aligned" = some [depth (1/2)] := by
  decide +kernel

end TensorEngine.Rules.PreNorm
