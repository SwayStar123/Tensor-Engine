/- A norm statistic's room for a tangential gradient (`positivity.STRUCTURAL`'s `two entries`, `three centred
   entries`): a group that grows on some axis and shrinks on none (`Gradient.grows`), or a fixed group the core's
   `Premises.room` decides (`room_sound`) from its entries per statistic (`grpn`), or, where its only unknown is an
   undeclared fixed extent (`grpu`), from the stated, undecided `fixed norm group entries` at the op, which the reading
   then rests on; and its entries' scale (`unit mean-square entries`, `uncentred entries`) from its statistic. Trusted:
   `grpn` and `grpu` are the graph's declared extents (`normalise.room_fields`). Lean core only. -/
import TensorEngine.Core.CertData
import TensorEngine.Core.Gradient
import TensorEngine.Core.Premises

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

/-- The premise a fixed group of undeclared extent rests on (`assumptions.FIXED_NORM_GROUP_ENTRIES`). -/
def fixedGroupPremise : String := "fixed norm group entries"

/-- The entries per statistic op `g`'s fixed group declares (`grpn`; 0: not declared). -/
def declaredEntries (g : GOp) : Nat := (Protocol.str g.fields "grpn" "_").toNat?.getD 0

/-- Op `g`'s statistic has room for a tangential gradient (`centred`: three entries, else two), and the premises that
    rests on (`none`: not shown). -/
def normRoom (c : Cert) (g : GOp) (centred : Bool) : Option (List String) :=
  if g.group.any Gradient.grows then some []
  else if g.group != some [] then none
  else
    let entries := declaredEntries g
    let assumed := entries == 0 && Protocol.str g.fields "grpu" "0" == "1" && c.statedFor g.out fixedGroupPremise &&
      (c.decided.lookup fixedGroupPremise).isNone
    if Premises.room [] entries centred false then some []
    else if Premises.room [] entries centred assumed then some [fixedGroupPremise]
    else none

/-- Op `g`'s normalised entries have unit mean square above the floor: an rms statistic, or a layer one over a growing
    group (one entry centres to 0). Trusted: `norm_kind` is the op's statistic; `Proofs/Core/NormEntries.lean` proves
    what it gives. -/
def unitEntries (g : GOp) : Bool :=
  match Protocol.str g.fields "norm_kind" "-" with
  | "rms" => true
  | "layer" => g.group.any Gradient.grows
  | _ => false

/-- Op `g`'s entries on the floor are its input's own: an rms (uncentred) statistic. -/
def uncentredEntries (g : GOp) : Bool := Protocol.str g.fields "norm_kind" "-" == "rms"

/-- The structural condition `name` (`positivity.STRUCTURAL`) at op `g` and the premises it rests on (`none`: it does
    not hold); no other condition is decided. -/
def structural (c : Cert) (g : GOp) : String → Option (List String)
  | "two entries" => normRoom c g false
  | "three centred entries" => normRoom c g true
  | "unit mean-square entries" => if unitEntries g then some [] else none
  | "uncentred entries" => if uncentredEntries g then some [] else none
  | _ => none

end TensorEngine.Core.Cert
