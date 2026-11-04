/- The part of `Proofs/TrainedAttention/ModelHd.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import TensorEngine.Proofs.RuleCheck.ConcreteAttnBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 8000000

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-- What the evaluator computes for `AttnHd.ops`: `Attn.vals` with the scores at width^-1/2 at init. -/
def AttnHd.vals : List ChangeVal :=
  [(one, none, none, none, none),
   (one, some one, none, none, none), (one, some one, none, none, none),
   (one, some one, some one, none, none), (one, some one, some one, none, none), (one, some one, some one, none, none),
   (Attn.width (-1/2), some one, some one, none, none),
   (Attn.seq (-1), some (Attn.seq (-1)), some (Attn.seq (-1)), none, none),
   (Attn.seq (-1/2), some one, some one, none, none), (Attn.seq (-1/2), some one, some one, none, none),
   (Attn.seq (-1/2), some one, some one, none, none),
   (one, some one, some one, none, none), (one, some one, some one, none, none),
   (Attn.width (-1/2), some one, some one, none, none)]

/-! ### the shared prefix: embed, ln, W_q, W_k, W_v -/

/-- Its evaluation: the first six values of `Attn.vals` (and of `AttnHd.vals`). -/
def AttnPre.vals : List ChangeVal := Attn.vals.take 6

end TensorEngine.Rules
