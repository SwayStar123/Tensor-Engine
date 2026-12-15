/- Whether a justified row's claims are Lean-credited for the side and conditions it reads them on: the credit table
   (`Generated/Credit.lean`; `#check_credits` in `TensorEngine.lean` checks its theorems, not its sides or conditions).
   A claim the table lacks is undeclared; a one-sided claim backs rows of its side only; a credit row's conditions must
   be premises of the row, stated (for the derivation or an op) and undecided, and any of a claim's rows suffices. Lean core only. -/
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

/-- Credit row `cr` fits a row reading on `side`: it is exact or of that side. -/
def _root_.TensorEngine.Generated.Credit.fits (side : Side) (cr : Credit) : Bool := cr.side == .exact || cr.side == side

/-- Why `cr`, read by a row resting on `premises`, is not credited (`none`: its conditions are all stated premises). -/
def conditionFault (c : Cert) (premises : List String) (cr : Credit) : Option String :=
  (cr.conditions.find? fun cond => !(premises.contains cond && statedSomewhere c cond)).map
    fun cond => s!"conditional on {cond}, not a stated premise of the row"

/-- Why claim `name`, read on `side` by a row resting on `premises`, is not credited (`none`: it is): some credit row
    of the claim fits the side with all its conditions stated. -/
def creditFault (c : Cert) (side : Side) (premises : List String) (name : String) : Option String :=
  match credits.find? fun cr => cr.claim == name && cr.fits side && (conditionFault c premises cr).isNone with
  | some _ => none
  | none =>
    match (credits.filter (·.claim == name)).find? (·.fits side) with
    | some cr => conditionFault c premises cr
    | none =>
      some (match credits.find? (·.claim == name) with
        | none => "undeclared (no side its Lean statements are credited for)"
        | some cr => s!"proved {cr.side.name} only, read in a {side.name}-bound row")

/-- The first claim of justified row `read` not credited for it, of family `credit <claim>` (what-ifs may accept it).
    A reading no claim carries (`Generated.readingsAt`) is exempt: `restsOn` and `floorPremised` check its premise. -/
def uncredited (c : Cert) (w : Why) (read : Read) : Option Rejection :=
  read.1.findSome? fun name =>
    if readingsAt.any (·.1 == name) || c.accepts s!"credit {name}" then none
    else (creditFault c (rowSide c w) read.2.1 name).map fun why => ⟨s!"credit {name}", s!"{name}: {why}"⟩

end TensorEngine.Core.Cert
