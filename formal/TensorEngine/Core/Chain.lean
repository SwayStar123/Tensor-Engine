/- Checking a derivation in solve order: the row checker (`Core/Cert.lean`) and pin checker (`Core/Pins.lean`). -/
import TensorEngine.Core.Cert
import TensorEngine.Core.NetsorBackward
import TensorEngine.Core.NetsorLimit
import TensorEngine.Core.Pins

namespace TensorEngine.Core.Cert

def settle (prior : List Solved) (c : Cert) : Solved :=
  let errs := errors c
  let recipe := unmet c
  let steps := c.lp.steps.zipIdx.map fun (s, n) => (s.target, verdict c errs recipe (pinWhy prior c) n)
  ⟨c, errs, steps, c.lp.pins.map fun i => (i, justify prior c i)⟩

def chain (cs : List Cert) : List Solved :=
  cs.foldl (fun prior c => prior ++ [settle prior c]) []

def report (s : Solved) : List String :=
  let rs := replays s.cert
  let solve := if s.steps.any (·.2.isNone) then solvePremises s.cert rs else []
  s.lines (covered s.cert rs) (readsOf s.cert rs solve)

/-- One request for a derivation. Both directions separate consecutive solves with a `solve` line. -/
def answer (text : String) (whatIf : List String := []) : Except String String := do
  if let some f := whatIf.find? fun f => f.isEmpty || refusedFamilies.contains f then
    throw s!"cert-whatif: no what-if accepts family '{f}'"
  let cs ← (text.splitOn "\nsolve\n").mapM fun block => do
    let c := Netsor.withBwdLimit { (← parse block) with whatIf }
    pure (Netsor.withLimit { c with updated := attainedUpdates c })
  return "\nsolve\n".intercalate ((chain cs).map fun s => "\n".intercalate (report s))

end TensorEngine.Core.Cert
