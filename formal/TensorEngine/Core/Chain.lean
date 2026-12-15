/- Checking a derivation in solve order: the row checker (`Core/Cert.lean`) and pin checker (`Core/Pins.lean`). -/
import TensorEngine.Core.Cert
import TensorEngine.Core.NetsorLimit
import TensorEngine.Core.Pins

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

def settle (prior : List Solved) (c : Cert) (lift : Lift) : Solved :=
  let errs := errors c
  let recipe := unmet c
  let ds := splitsOf c (replays c)
  let steps := c.lp.steps.zipIdx.map fun (s, n) => (s.target, verdict c ds errs recipe (pinWhy prior c) n)
  let ubs := (List.range c.ubs.length).map (ubVerdict c ds errs recipe (pinWhy prior c))
  ⟨c, ds, errs, steps, ubs, c.lp.pins.map fun i => (i, justify prior c i), lift⟩

def chain (cs : List (Cert × Lift)) : List Solved :=
  cs.foldl (fun prior p => prior ++ [settle prior p.1 p.2]) []

/-- The report: each certified read's premises relabelled by the backward route (`relabel`). -/
def report (s : Solved) : List String :=
  let rs := replays s.cert
  let solve := if s.steps.any (·.2.isNone) || s.ubs.any (·.isNone) then solvePremises s.cert rs else []
  let gain := (s.lift.ub.map fun j => (readsOfUb s.cert rs solve j).2.1.map (·.premise)).getD []
  let relabelled := fun ((claims, ps, frag) : Read) =>
    (claims, relabel s.lift.limit.mask (limitPremise :: gain) ps, frag)
  s.lines (covered s.cert rs) (relabelled ∘ readsOf s.cert rs solve) (relabelled ∘ readsOfUb s.cert rs solve)

/-- The certificate a block's checks run on: its forward master-theorem mask (`withLimit`), then its attained updates. -/
def prepare (c : Cert) : Cert × Lift :=
  let w := Netsor.withLimit c
  ({ w.1 with updated := attainedUpdates w.1 }, w.2)

/-- The certificate of `prepare`. -/
def ready (c : Cert) : Cert := (prepare c).1

/-- One request for a derivation. Both directions separate consecutive solves with a `solve` line. -/
def answer (text : String) (whatIf : List String := []) : Except String String := do
  if let some f := whatIf.find? fun f => f.isEmpty || refusedFamilies.contains f then
    throw s!"cert-whatif: no what-if accepts family '{f}'"
  let cs ← (Text.splitOn text "\nsolve\n").mapM fun block => do
    pure (prepare { (← parse block) with whatIf })
  return "\nsolve\n".intercalate ((chain cs).map fun s => "\n".intercalate (report s))

/-- The overlap decision (`Core/Overlap.lean`) of a bound graph's `op`, `stream` and `var` lines: `<output> <P^1/2's
    exponent|_> <collision|_>` for each average it decides, `<output> <Gram's P^1/2|_> _` for each pairwise
    contraction whose first operand's Gram it decides. -/
def overlapAnswer (text : String) : Except String String := do
  let c ← parse text
  let render := fun (e : Option Exp) => (e.map Exp.toStr).getD "_"
  let row := fun (g : GOp) (value floor : Option Exp) => s!"{Protocol.pctEncode g.out} {render value} {render floor}"
  let averages := (c.ops.zip c.overlaps).filterMap fun (g, d) => d.map fun d => row g d.overlap d.collision
  let pairs := (c.ops.zip (Overlap.grams (c.ops.map (·.overlapOp c)) c.streams)).filterMap fun (g, e) =>
    e.map fun e => row g (some e) none
  pure ("\n".intercalate (averages ++ pairs))

/-- The product law decision (`Core/Product.lean`) of the same lines: the output of each op whose law the core decides,
    one per line. -/
def productAnswer (text : String) : Except String String := do
  let c ← parse text
  pure ("\n".intercalate ((c.ops.zip c.product).filterMap fun (g, d) => if d then some (Protocol.pctEncode g.out) else none))

end TensorEngine.Core.Cert
