/- A second *order* route for the two generated product pullbacks. No
   unconditional claim-table credit: the exact mixed-moment identity still
   needs GIA. Only StepCoef supplies the two max-plus replays. -/
import TensorEngine.Core.AdamSupport

namespace TensorEngine.Core.AdamCredit

open AdamCompile Cert TensorEngine.Rules

/-- Recheck the compiler's gauge guard on the resulting layers. This
    pins every active bank, without trusting the lowering to copy the
    checked indices or materializing the padded tile array. -/
def bound (axis : String) (d : Tables) (l : Layer) : Bool :=
  (checkGroup axis d l.g l.op).toOption == some l.initPower

/-- Check support globally before checking the two sweeps. One failed
    occurrence cannot be hidden by deduplication at Derived.least. -/
def outputs (c : Cert.Cert) (replay : Nat → String → Bool) : List String :=
  if (c.assume.lookup "adRun").isNone || c.axis == "#g" || c.weights != [(c.axis, 1)] then [] else
  match compileSupported c with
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
