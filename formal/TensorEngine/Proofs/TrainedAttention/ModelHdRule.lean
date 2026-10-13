/- The part of `Proofs/TrainedAttention/ModelHd.lean` with the results about the rule model's records and helpers. -/
import Mathlib
import TensorEngine.Rules.Examples

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 8000000

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-! ### the shared prefix: embed, ln, W_q, W_k, W_v -/

/-- The first five ops of `Attn.ops` (equal to those of `AttnHd.ops`). -/
def AttnPre.ops : List GOp := Attn.ops.take 5

end TensorEngine.Rules
