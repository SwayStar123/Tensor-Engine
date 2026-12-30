/- A second *order* route for the two generated product pullbacks. No
   unconditional claim-table credit: the exact mixed-moment identity still
   needs GIA. Only StepCoef supplies the two max-plus replays.
   Trust: exact real AdamW, fixed horizon, one width axis, Gaussian initialization;
   the actual data fit the fixed batch or Windows and the trainer implements train. -/
import TensorEngine.Core.AdamOrder

namespace TensorEngine.Core.AdamCredit

open AdamCompile Cert TensorEngine.Rules

/-- Recheck the compiler's gauge guard on the resulting layers. This
    pins every active bank, without trusting the lowering to copy the
    checked indices or materializing the padded tile array. -/
def bound (axis : String) (d : Tables) (l : Layer) : Bool :=
  (checkGroup axis d l.g l.op).toOption == some l.initPower

/-- A linked factor leaf has to denote a nonzero coefficient, not just
    a finite power. Link.multiplier also returns zero on unused slots;
    those are not factors. A parameter use has a separate literal on
    top of its group scale, including when its power is zero. -/
def finiteFactors (l : Layer) : Bool :=
  l.group.multiplier != 0 && l.group.scale != 0 &&
    (!(headKind l).isSome || !l.g.factor.isSome || (Link.multiplier l).any (· != 0))

/-- The normalized group coefficient *before* fusion, and the actual
    traced literal. Neither is reconstructed from a power. -/
def renderedUse (g : GOp) : Option (Rat × Rat) := do
  let [(_,v)] := g.fields.filter (·.1 == "adGroup") | none
  let [a,_,_] := v.splitOn ":" | none
  return (← TensorEngine.Rules.parseRat a, ← useLiteral g)

/-- The op line belongs to the digest, unlike the proposed coef lines.
    Check the actual parameter and fields at the compiled layer index. -/
def checkedLayer (axis : String) (d : Tables) (ops : Array GOp) (i : Nat) (l : Layer) : Bool :=
  bound axis d l && finiteFactors l &&
    ops[i]?.any (fun g => g.param == l.g.param && g.fields == l.g.fields &&
      (g.param.isNone || renderedUse g == some (l.group.baseScale, l.group.literal)))

inductive Approval (c : Cert.Cert) where
  | fixed (b : Supported c)
  | indexed (b : Stream.Seal c.axis) (origin : compileOrderBound c = .ok b)
      (checked : b.family.checkSupport (Stream.Seal.origin origin))

def Approval.plan {c : Cert.Cert} : Approval c → Plan
  | .fixed b => b.plan
  | .indexed b _ _ => b.family.layout

/-- The selected data source determines the trajectory. Never fall
    back to a fixed data panel if a stream fails. -/
def approve (c : Cert.Cert) : Except String (Approval c) :=
  if Rules.Protocol.str c.assume "adBatch" == "-" then
    Approval.fixed <$> compileSupported c
  else
    match h : compileOrderBound c with
    | .error e => .error e
    | .ok b =>
      if ok : b.family.checkSupport (Stream.Seal.origin h) then .ok (.indexed b h ok)
      else .error "unverified indexed Adam product support or wire gate"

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
  if (c.assume.lookup "adRun").isNone || c.weights != [(c.axis, 1)] then [] else
  match approve c with
  | .error _ => []
  | .ok b =>
    let p := b.plan
    let keys := List.finRange p.layers.size
    let d := tables c
    let ops := c.ops.toArray
    if keys.all (fun i => checkedLayer c.axis d ops i.val (p.layer i)) then
      keys.flatMap fun i =>
        let l := p.layer i
        if l.op == .mul then
          certified (read train.get i.val l.g.out) (read init.get i.val l.g.out) l.g.out
        else []
    else []

end TensorEngine.Core.AdamCredit
