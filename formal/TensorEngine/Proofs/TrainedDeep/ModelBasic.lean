/- The part of `Proofs/TrainedDeep/Model.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import TensorEngine.Rules.PreNormStack
import TensorEngine.Rules.Values

namespace TensorEngine.Rules.PreNorm

open Exp

/-- Decidable equality of evaluations (as `Proofs/RuleCheck/Concrete.lean`, local: this file is Lean core only). -/
instance pnDecEqOptExp : DecidableEq (Option Exp) := inferInstance
instance pnDecEqChangeVal : DecidableEq ChangeVal :=
  @instDecidableEqProd _ _ inferInstance
    (@instDecidableEqProd _ _ pnDecEqOptExp (@instDecidableEqProd _ _ pnDecEqOptExp
      (@instDecidableEqProd _ _ pnDecEqOptExp pnDecEqOptExp)))
instance pnDecEqStreams : DecidableEq Streams :=
  @instDecidableEqList _ (@instDecidableEqProd _ _ inferInstance (@instDecidableEqProd _ _ pnDecEqOptExp pnDecEqOptExp))
instance pnDecEqEvaluation : DecidableEq (Option (List ChangeVal × Streams × Bool × Nat)) :=
  @Option.instDecidableEq _ (@instDecidableEqProd _ _ (@instDecidableEqList _ pnDecEqChangeVal)
    (@instDecidableEqProd _ _ pnDecEqStreams inferInstance))

/-- What the evaluator computes for the alpha = 1 stack (tensors x, W_e, stream, ln, W_a, act, W_b, res, ln_f,
    W_out): forward scale and change per channel (shared, local, prop, prop_grown). Every activation and change has
    exponent 0 (the evaluator's reading; the theorems bound it above only) but the stream's change through the init
    maps, depth^-1/2 (the blocks' independent sum); the readout width^-1/2 at init. -/
def vals : List ChangeVal :=
  [(one, none, none, none, none), (one, some one, none, none, none), (one, none, none, some (depth (-1/2)), some one),
   (one, none, none, some (depth (-1/2)), some one), (one, some one, none, some one, some one),
   (one, some one, none, some one, some one), (one, some one, some one, some one, some one),
   (one, none, none, some (depth (-1/2)), some one), (one, none, none, some (depth (-1/2)), some one),
   (width (-1/2), some one, none, some one, some one)]

/-- The alpha = 1 stack read with the coherent prop policy: the stream's change through the init maps Theta(1), the
    rest as `vals`. -/
def valsAligned : List ChangeVal :=
  [(one, none, none, none, none), (one, some one, none, none, none), (one, none, none, some one, some one),
   (one, none, none, some one, some one), (one, some one, none, some one, some one),
   (one, some one, none, some one, some one), (one, some one, some one, some one, some one),
   (one, none, none, some one, some one), (one, none, none, some one, some one),
   (width (-1/2), some one, none, some one, some one)]

/-- The alpha = 1/2 stack: the blocks' own and grown-map changes depth^-1/2, the stream's change Theta(1) in both
    propagated channels. -/
def valsHalf : List ChangeVal :=
  [(one, none, none, none, none), (one, some one, none, none, none), (one, none, none, some one, some one),
   (one, none, none, some one, some one), (one, some (depth (-1/2)), none, some one, some (depth (-1/2))),
   (one, some (depth (-1/2)), none, some one, some (depth (-1/2))),
   (one, some (depth (-1/2)), some (depth (-1/2)), some one, some (depth (-1/2))),
   (one, none, none, some one, some one), (one, none, none, some one, some one),
   (width (-1/2), some one, none, some one, some one)]

end TensorEngine.Rules.PreNorm
