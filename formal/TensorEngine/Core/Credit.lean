/- Whether a justified row's claims are Lean-credited for the side and conditions it reads them on: the credit table
   (`Generated/Credit.lean`; `#check_credits` in `TensorEngine.lean` checks its theorems, not its sides or conditions).
   A claim the table lacks is undeclared; a one-sided claim backs rows of its side only; a credit row's conditions must
   be premises of the row, stated for its ops and undecided; any row of a claim suffices. Lean core only. -/
import TensorEngine.Core.Lazy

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

/-- The outputs of the ops whose calls justify row `w`; a desideratum row's op is not recorded: every op. -/
def rowOps (c : Cert) : Why → List String
  | .rule _ calls | .require calls => calls.filterMap fun k => (c.calls[k]?).bind fun call => (c.ops[call.op]?).map (·.out)
  | _ => c.ops.map (·.out)

/-- `cond` may be read at each of the row's ops (`Cert.premised`), and for a row of no op is decided nowhere. -/
def conditionStated (c : Cert) (ops : List String) (cond : String) : Bool :=
  ops.all (c.premised · cond) && (!ops.isEmpty || (c.decided.lookup cond).isNone)

/-- Why `cr`, read by a row of ops `ops` resting on `premises`, is not credited (`none`: all its conditions are). -/
def conditionFault (c : Cert) (ops premises : List String) (cr : Credit) : Option String :=
  (cr.conditions.find? fun cond => !(premises.contains cond && conditionStated c ops cond)).map
    fun cond => s!"conditional on {cond}, not a stated premise of the row"

/-- Why claim `name`, read on `side` by a row of ops `ops` resting on `premises`, is not credited (`none`: it is): some
    credit row of the claim fits the side with all its conditions stated for the row's ops. -/
def creditFault (c : Cert) (side : Side) (ops premises : List String) (name : String) : Option String :=
  match credits.find? fun cr => cr.claim == name && cr.fits side && (conditionFault c ops premises cr).isNone with
  | some _ => none
  | none =>
    match (credits.filter (·.claim == name)).find? (·.fits side) with
    | some cr => conditionFault c ops premises cr
    | none =>
      some (match credits.find? (·.claim == name) with
        | none => "undeclared (no side its Lean statements are credited for)"
        | some cr => s!"proved {cr.side.name} only, read in a {side.name}-bound row")

/-- (claim, condition) of each lower credit row: what a lower replay reading the claim also rests on. -/
def lowerConditions : List (String × String) :=
  (credits.filter (·.side == .lower)).flatMap fun cr => cr.conditions.map (cr.claim, ·)

/-- A reading no claim carries, so no credit is due (`Generated.readingsAt`, `Generated.claimlessReadings`): `restsOn`
    and `floorPremised` check its premise. -/
def claimless (name : String) : Bool := readingsAt.any (·.1 == name) || claimlessReadings.contains name

/-- The first claim of justified row `read` not credited for it, of family `credit <claim>` (what-ifs may accept it):
    on the side it is pinned to (`reread`), else the row's. A `claimless` reading is exempt. -/
def uncredited (c : Cert) (w : Why) (read : Read) : Option Rejection :=
  read.1.findSome? fun (name, pin) =>
    if claimless name || c.accepts s!"credit {name}" then none
    else (creditFault c (pin.getD (rowSide c w)) (rowOps c w) (read.2.1.map (·.premise)) name).map fun why =>
      ⟨s!"credit {name}", s!"{name}: {why}"⟩

-- the RMS norm's lower credit needs the share premise's remainder beyond the sample too (a row of no op)
#guard match parse "" with
  | .ok c => (creditFault c .lower [] ["bounded radial share", "bounded radial share beyond the sample"]
      "rms_norm_backward").isNone && creditFault c .lower [] ["bounded radial share"] "rms_norm_backward"
      == some "conditional on bounded radial share beyond the sample, not a stated premise of the row"
  | .error _ => false

end TensorEngine.Core.Cert
