/- Checking a derivation in solve order: the row checker (`Core/Cert.lean`) and pin checker (`Core/Pins.lean`). -/
import TensorEngine.Core.Cert
import TensorEngine.Core.Pins

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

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

/-- Per op, whether its average is read from both sides given the exact scales (`Cert.averageBoth`), the ones an anchored
    average rests on found before any replay reads it. -/
def scaledAverages (c : Cert) : List Bool :=
  let ex := exacts c
  (List.range c.ops.length).map fun j => (c.averageBoth ex j).isSome

/-- One request for a derivation. Both directions separate consecutive solves with a `solve` line. -/
def answer (text : String) (whatIf : List String := []) : Except String String := do
  if let some f := whatIf.find? fun f => f.isEmpty || refusedFamilies.contains f then
    throw s!"cert-whatif: no what-if accepts family '{f}'"
  let cs ← (text.splitOn "\nsolve\n").mapM fun block => do
    let c := { (← parse block) with whatIf }
    let c := { c with scaled := scaledAverages c }
    pure { c with updated := attainedUpdates c }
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
