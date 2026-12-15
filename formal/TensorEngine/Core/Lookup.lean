/- Lookup input as a certificate's replay reads it (the rules' flag `selects`): the op's input 0 is a graph input whose
   declared encoding a linear map reads by column lookup (`param_geometry.is_lookup_input`, claim `linear_lookup`).
   Decided here from the bound graph (`Core/CertData.lean`'s `op` lines: each op's inputs, output and its inputs' declared
   encodings, trusted as the traced graph), never read from the engine. Soundness: `Proofs/Core/Lookup.lean`. Lean
   core only. -/

namespace TensorEngine.Core.Lookup

/-- `param_geometry.LOOKUP_ENCODINGS`: the declared encodings whose data a linear map reads one column of. -/
def encodings : List String := ["one_hot", "position_index"]

/-- Input 0 of an op with inputs `ins` and declared encodings `encs` (`_`: none) is a graph input (`produced` false)
    of a lookup encoding. -/
def selects (produced : String → Bool) (ins encs : List String) : Bool :=
  match ins, encs with
  | t :: _, e :: _ => !produced t && encodings.contains e
  | _, _ => false

end TensorEngine.Core.Lookup
