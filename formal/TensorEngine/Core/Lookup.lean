/- Lookup input as a certificate's replay reads it (the rules' flag `selects`): the op's input 0 is a graph input whose
   declared encoding a linear map reads by column lookup (`param_geometry.is_lookup_input`, claim `linear_lookup`).
   Decided here from the bound graph (`Core/CertData.lean`'s `op` lines: each op's inputs, output and its inputs' declared
   encodings, trusted as the traced graph), never read from the engine. And the share of an example's uses a lookup's
   largest read row holds (the rules' `read_share`, claim `linear_lookup_rows`), from the op line's bound counts on the
   certificate's ray (one axis). Soundness: `Proofs/Core/Lookup.lean`. Lean core only. -/
import TensorEngine.Generated.Readings
import TensorEngine.Rules.Exp

namespace TensorEngine.Core.Lookup

open TensorEngine.Rules

/-- The declared encodings whose data a linear map reads one column of, each with whether two uses of one example
    never hold one id (generated from `param_geometry.LOOKUP_ENCODINGS`). -/
def laws : List (String × Bool) := Generated.lookupLaws

def encodings : List String := laws.map (·.1)

/-- Input 0 of an op with inputs `ins` and declared encodings `encs` (`_`: none) is a graph input (`produced` false)
    of a lookup encoding. -/
def selects (produced : String → Bool) (ins encs : List String) : Bool :=
  match ins, encs with
  | t :: _, e :: _ => !produced t && encodings.contains e
  | _, _ => false

/-- `vocabulary.read_share` on one axis (`Exp.max` is componentwise): the exponent of the largest share of an
    example's `uses` one read row holds, a lookup of encoding `enc` over `ids` ids (the contracted id space, both
    counts, so neither falls), its uses at `positions` positions. A row holds at most every use and, read, at least
    one; some row holds `1 / ids` (pigeonhole), so the largest holds `max(1 / ids, 1 / uses)`. Ids distinct within an
    example (a position index) hold one use each, `1 / uses`, only with no more uses than ids or positions (no
    broadcast copies). None: no lookup encoding, a falling count, or such ids with more uses. -/
def readShare (enc : String) (ids uses : Exp) (positions : Option Exp) : Option Exp :=
  if Exp.one.le ids && Exp.one.le uses then
    match laws.lookup enc with
    | some false => some (Exp.max ids.neg uses.neg)
    | some true => if uses.le ids && positions.any uses.le then some uses.neg else none
    | none => none
  else none

/-- Whether a `readShare` of `share` rests on the ids' law (`assumptions.UNIFORM_GROWTH`): shared ids whose share
    falls, below the bound 1 any law gives. -/
def needsLaw (enc : String) (share : Exp) : Bool := laws.lookup enc == some false && !Exp.one.le share

end TensorEngine.Core.Lookup
