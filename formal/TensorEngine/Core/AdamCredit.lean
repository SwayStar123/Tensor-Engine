/- A second *order* route for the two generated product pullbacks. No
   unconditional claim-table credit: the exact mixed-moment identity still
   needs GIA. Only StepCoef supplies the two max-plus replays. -/
import TensorEngine.Core.AdamOrder

namespace TensorEngine.Core.AdamCredit

open AdamCompile Cert TensorEngine.Rules

/-- Recheck the compiler's gauge guard on the resulting layers. This
    pins every active bank, without trusting the lowering to copy the
    checked indices or materializing the padded tile array. -/
def bound (axis : String) (d : Tables) (l : Layer) : Bool :=
  (checkGroup axis d l.g l.op).toOption == some l.initPower

inductive Approval (c : Cert.Cert) where
  | fixed (b : Supported c)
  | indexed (b : Stream.Closed) (origin : compileOrderOpen c = .ok b.family)
      (checked : b.family.checkSupport origin)

def Approval.plan {c : Cert.Cert} : Approval c → Plan
  | .fixed b => b.plan
  | .indexed b _ _ => b.family.layout

/-- The selected data source determines the trajectory. Never fall
    back to a fixed data panel if a stream fails. -/
def approve (c : Cert.Cert) : Except String (Approval c) :=
  if Rules.Protocol.str c.assume "adBatch" == "-" then
    Approval.fixed <$> compileSupported c
  else
    match h : compileOrderOpen c with
    | .error e => .error e
    | .ok b =>
      match hl : missingIn b.layers with
      | some i => .error (atOp i b.layers[i].g "unlinked fixed-bundle forward and VJP")
      | none =>
        if ok : b.checkSupport h then .ok (.indexed ⟨b,hl⟩ h ok)
        else .error "unverified indexed Adam product support or wire gate"

/-- Check support globally before checking the two sweeps. One failed
    occurrence cannot be hidden by deduplication at Derived.least. -/
def outputs (c : Cert.Cert) (replay : Nat → String → Bool) : List String :=
  if (c.assume.lookup "adRun").isNone || c.axis == "#g" || c.weights != [(c.axis, 1)] then [] else
  match approve c with
  | .error _ => []
  | .ok b =>
    let p := b.plan
    let keys := List.finRange p.layers.size
    let d := tables c
    if keys.all (fun i => bound c.axis d (p.layer i)) then
      keys.filterMap fun i =>
        let l := p.layer i
        if l.op == .mul && replay i.val l.g.out then some l.g.out else none
    else []

end TensorEngine.Core.AdamCredit
