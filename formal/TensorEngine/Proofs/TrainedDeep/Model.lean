/- Kernel computations for the pre-norm relu-MLP stack (`Rules/PreNormStack.lean`). The direct residual-delta checks
   below hold the forward inputs fixed and vary only the structural propagated-change policy. Lean core only (no
   Mathlib): kernel evaluation, no `native_decide`. -/
import TensorEngine.Rules.PreNormStack

namespace TensorEngine.Rules.PreNorm

open Exp

/-- Decidable equality of evaluations (as `Proofs/RuleCheck/Concrete.lean`, local: this file is Lean core only). -/
instance pnDecEqOptExp : DecidableEq (Option Exp) := inferInstance
instance pnDecEqChangeVal : DecidableEq ChangeVal :=
  @instDecidableEqProd _ _ inferInstance
    (@instDecidableEqProd _ _ pnDecEqOptExp (@instDecidableEqProd _ _ pnDecEqOptExp pnDecEqOptExp))
instance pnDecEqStreams : DecidableEq Streams :=
  @instDecidableEqList _ (@instDecidableEqProd _ _ inferInstance pnDecEqOptExp)
instance pnDecEqEvaluation : DecidableEq (Option (List ChangeVal × Streams × Bool × Nat)) :=
  @Option.instDecidableEq _ (@instDecidableEqProd _ _ (@instDecidableEqList _ pnDecEqChangeVal)
    (@instDecidableEqProd _ _ pnDecEqStreams inferInstance))

/-- What the evaluator computes for the alpha = 1 stack (tensors x, W_e, stream, ln, W_a, act, W_b, res, ln_f,
    W_out): forward scale and change per channel (shared, local, prop). Every activation and change Theta(1), the stream
    and its accumulated change Theta(1), the readout width^-1/2 at init. -/
def vals : List ChangeVal :=
  [(one, none, none, none), (one, some one, none, none), (one, none, none, some one), (one, none, none, some one),
   (one, some one, none, some one), (one, some one, none, some one), (one, some one, some one, some one),
   (one, none, none, some one), (one, none, none, some one), (width (-1/2), some one, none, some one)]

/-- The alpha = 1/2 stack: the blocks' own changes (shared, local) depth^-1/2, everything else as at alpha = 1. -/
def valsHalf : List ChangeVal :=
  [(one, none, none, none), (one, some one, none, none), (one, none, none, some one), (one, none, none, some one),
   (one, some (depth (-1/2)), none, some one), (one, some (depth (-1/2)), none, some one),
   (one, some (depth (-1/2)), some (depth (-1/2)), some one),
   (one, none, none, some one), (one, none, none, some one), (width (-1/2), some one, none, some one)]

theorem evaluate_eq :
    evaluateStreams true (ops "independent") (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = some (vals, [("stream", some one)], true, 2) := by
  decide +kernel

theorem evaluate_half_eq :
    evaluateStreams true (opsHalf "independent") (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = some (valsHalf, [("stream", some one)], true, 2) := by
  decide +kernel

/-- alpha = 1: the coherent prop reading gives the same evaluation. -/
theorem evaluate_aligned_eq :
    evaluateStreams true (ops "aligned") (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = some (vals, [("stream", some one)], true, 2) := by
  decide +kernel

/-- alpha = 1/2: selecting tied blocks violates the forward stability bound. -/
theorem evaluate_half_aligned_eq :
    evaluateStreams true (opsHalf "aligned") (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = none := by
  decide +kernel

/-- The residual from the stack, isolated so the forward reading is identical in both policy checks. -/
def propResidual : OpInfo :=
  { kind := "residual", depth := some (depth 1), outputName := "res" }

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
