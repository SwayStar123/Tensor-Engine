/- Whether a justified row's claims are Lean-credited for the side and conditions it reads them on: the credit table
   (`Generated/Credit.lean`, checked against each claim's `_holds` theorems by `#check_credits` in `TensorEngine.lean`).
   A claim the table lacks is undeclared; a one-sided claim backs rows of its side only; a claim's own conditions must
   be premises of the row (its `Generated.rests` premises are already, `unstated`). Lean core only. -/
import TensorEngine.Core.Lazy
import TensorEngine.Generated.Credit

namespace TensorEngine.Core.Cert

open TensorEngine.Generated

def _root_.TensorEngine.Generated.Side.name : Side → String
  | .exact => "exact"
  | .upper => "upper"
  | .lower => "lower"

/-- The side a row reads its claims on: an attained change's rows and a desideratum's bound below, the rest above. -/
def rowSide (c : Cert) : Why → Side
  | .rule var _ => if (c.vars[var]?).any (·.1.startsWith "A") then .lower else .upper
  | .desideratum _ => .lower
  | _ => .upper

/-- A condition is met by a premise of its name, or of its family at an op (`<family> at <op>`). -/
def meets (condition premise : String) : Bool :=
  premise == condition || premise.startsWith (condition ++ " at ")

/-- Why claim `name`, read on `side` by a row resting on `premises`, is not credited (`none`: it is). -/
def creditFault (side : Side) (premises : List String) (name : String) : Option String :=
  match credits.find? (·.claim == name) with
  | none => some "undeclared (no side its Lean statements are credited for)"
  | some cr =>
    if cr.side != .exact && cr.side != side then some s!"proved {cr.side.name} only, read in a {side.name}-bound row"
    else (cr.conditions.find? fun cond => !premises.any (meets cond)).map
      fun cond => s!"conditional on {cond}, not a premise of the row"

/-- The first claim of justified row `read` not credited for it, of family `credit <claim>` (what-ifs may accept it);
    a rule reading no claim carries (`Generated.readingsAt`) rests on its stated premise instead. -/
def uncredited (c : Cert) (w : Why) (read : Read) : Option Rejection :=
  read.1.findSome? fun name =>
    if readingsAt.any (·.1 == name) || c.accepts s!"credit {name}" then none
    else (creditFault (rowSide c w) read.2.1 name).map fun why => ⟨s!"credit {name}", s!"{name}: {why}"⟩

end TensorEngine.Core.Cert
