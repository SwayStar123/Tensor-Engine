/- The engine's evaluation of the pre-norm relu-MLP stack (`Rules/PreNormStack.lean`), computed by the kernel, and the
   alpha statement of `prop_depth_alignment`: at alpha = 1 reading the residual's prop channel coherently over depth
   ("aligned", the worst case, true for any trained stack) gives exactly the default ("independent") evaluation; at
   alpha = 1/2 it does not: the stream's accumulated change becomes depth^1/2, above the stream's own scale 1 (the
   stability condition the solver imposes fails, which is why `derive` finds no parameterization under it). Lean core
   only (no Mathlib): kernel evaluation, no `native_decide`. -/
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

/-- The alpha = 1/2 parameterization evaluated with the prop channel read coherently: the stream's accumulated change
    is depth^1/2 (stream and residual output), exceeding their forward scale 1. -/
def valsHalfAligned : List ChangeVal :=
  [(one, none, none, none), (one, some one, none, none), (one, none, none, some (depth (1/2))),
   (one, none, none, some one),
   (one, some (depth (-1/2)), none, some one), (one, some (depth (-1/2)), none, some one),
   (one, some (depth (-1/2)), some (depth (-1/2)), some one),
   (one, none, none, some (depth (1/2))), (one, none, none, some one), (width (-1/2), some one, none, some one)]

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

/-- alpha = 1/2: the coherent prop reading gives a stream change depth^1/2. -/
theorem evaluate_half_aligned_eq :
    evaluateStreams true (opsHalf "aligned") (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = some (valsHalfAligned, [("stream", some (depth (1/2)))], true, 2) := by
  decide +kernel

end TensorEngine.Rules.PreNorm
