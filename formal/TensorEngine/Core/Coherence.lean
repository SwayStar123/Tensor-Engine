/- Init coherence as a certificate's replay reads it (`Core/Linear.lean`'s `decided`). The engine's Python derives
   `Assumptions.init_coherent` (`ic`): the ops whose sums it reads coherent at init, each with the dims it reads them
   coherent along. The rules read it only through the op's own entry (`Rules/Read.lean`'s `coherentEntry`), so an op
   without one reads it exactly as the recipe's default does (`ic` unset: every sum incoherent), which rests on nothing
   the engine decided; an op with one rests on that decision. Soundness: `Proofs/Core/Coherence.lean`. Lean core only. -/
import TensorEngine.Rules.Lang

namespace TensorEngine.Rules

/-- Why the op's init coherence rests on the engine's derivation (`none`: it reads the recipe's default): the op has its
    own `Assumptions.init_coherent` entry. -/
def Env.coherenceDecided (env : Env) : Option String :=
  match env.ctx.assumptions.initCoherent with
  | some entries => if entries.any (·.1 == env.op.outputName) then
      some "init coherence (Assumptions.init_coherent)" else none
  | none => none

end TensorEngine.Rules
