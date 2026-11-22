/- The pre-norm stack of `Rules/PreNormStack.lean` at the engine's independent end: `solve.derive_for` with Adam under
   `Assumptions(depth_coherence=Coherence.INDEPENDENT)` derives the branch multiplier depth^-1/2 and leaves the blocks'
   steps at width^-1 (depth-free). The differential tests check the evaluation equal to solve's own (`rulecheck`'s
   `sweep_builtin name=prenorm_stack_ind_adam`; `tests/rulecheck_differential_shared.py`). Lean core only. -/
import TensorEngine.Rules.PreNormStack

namespace TensorEngine.Rules

namespace PreNorm

/-- An op read with the blocks' update-built changes adding independently over depth. -/
def independent (g : GOp) : GOp :=
  { g with ctx := { g.ctx with assumptions := { g.ctx.assumptions with depthCoherence := "independent" } } }

/-- The independent end (derived): branch multiplier depth^-1/2, the blocks' steps width^-1. -/
def opsInd : List GOp := (opsWith "independent" (-1/2) (width (-1))).map independent

end PreNorm

end TensorEngine.Rules
