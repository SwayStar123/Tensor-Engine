/- A second *order* route for the two generated product pullbacks. No
   unconditional claim-table credit: the exact mixed-moment identity still
   needs GIA. Only StepCoef supplies the two max-plus replays. -/
import TensorEngine.Core.AdamSupport

namespace TensorEngine.Core.AdamCredit

open AdamCompile Cert TensorEngine.Rules

/-- Unfold inside data, before Lean eta-expands function-valued results.
    Otherwise the native closure rebuilds the buckets on every query. -/
def indexed {κ α : Type} [BEq κ] [Hashable κ] (xs : List (κ × α)) :
    {f : κ → Option α // f = nameIndex xs} := by
  unfold nameIndex
  exact ⟨_,rfl⟩

/-- Likewise for the compiler tables shared across the bank checks. -/
def bankTables (c : Cert.Cert) : {d : Tables // d = tables c} := by
  unfold tables nameIndex
  exact ⟨_,rfl⟩

/-- Recheck the compiler's gauge guard on the resulting layers. This
    pins every active bank, without trusting the lowering to copy the
    checked indices or materializing the padded tile array. -/
def bound (axis : String) (d : Tables) (l : Layer) : Bool :=
  (checkGroup axis d l.g l.op).toOption == some l.initPower

/-- The order theorem is for a whole edge, not any auxiliary claim
    hidden in it. Take the label from a singleton replay, never from
    the name of the theorem being applied. -/
def reading (out : String) (dy : Option (Option Rat)) (xs : List Exp)
    (gains : List Rat) (claims : List (String × String)) : Option String :=
  match claims with
  | [(name, src)] =>
    if src == out && dy == some (some (-1)) && xs == [Exp.one, Exp.one] && gains == [0] then
      some name
    else none
  | _ => none

/-- Require both slots, with the same readings at both scales. The
    labels of the two slots need not coincide. -/
def certified (train init : Option (String × String)) (out : String) : List (String × String) :=
  match train with
  | some (l,r) => if init == some (l,r) then [(l,out),(r,out)] else []
  | none => []

abbrev Pullbacks := Nat → String → Option (String × String)

/-- The typed constructor supplies the order proof. Return precisely
    the reads covered by it, before the step rules merge occurrences. -/
def orders {α : Type} (c : Cert.Cert) (read : α → Pullbacks) (train init : Thunk α) : List (String × String) :=
  if (c.assume.lookup "adRun").isNone || c.axis == "#g" || c.weights != [(c.axis, 1)] then [] else
  match compileSupported c with
  | .error _ => []
  | .ok b =>
    let p := b.plan
    let keys := List.finRange p.layers.size
    let d := (bankTables c).val
    if keys.all (fun i => bound c.axis d (p.layer i)) then
      keys.flatMap fun i =>
        let l := p.layer i
        if l.op == .mul then
          certified (read train.get i.val l.g.out) (read init.get i.val l.g.out) l.g.out
        else []
    else []

end TensorEngine.Core.AdamCredit
