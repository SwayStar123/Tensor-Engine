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

/-- The premises a solve's certified reads share (`solvePremises`), once any of its steps or bounds is certified. -/
def Solved.solve (s : Solved) (rs : List Replay) : List Source :=
  if s.steps.any (·.2.isNone) || s.ubs.any (·.isNone) then solvePremises s.cert rs else []

/-- The ops whose backward `bwdPremise` a read holding `pins` fixed relabels: those of `Solved.route`, where the read
    holds the bound's pins fixed (the bound covers just the points the read compares). -/
def Solved.liftMask (s : Solved) (pins : List Nat) : List Bool :=
  match s.route with
  | .ok (j, mask) => if (s.cert.ubPins s.splits j).all pins.contains then mask else []
  | .error _ => []

/-- The route's bound's reads (none without a route). -/
def Solved.gain (s : Solved) (rs : List Replay) (solve : List Source) : Read :=
  match s.lift.route with
  | some (j, _) => readsOfUb s.cert rs solve j s.splits
  | none => ([], [], true)

/-- A read holding `pins` fixed as reported, `gain` the route's bound's reads: where it `lifts`, `bwdPremise` gives way
    to `limitPremise` and the bound's premises, and the bound's claims join its own (`relabel`). -/
def Solved.relabelled (s : Solved) (gain : Read) (pins : List Nat) (r : Read) : List String × List String × Bool :=
  let mask := s.liftMask pins
  let lifted := Source.lifts mask r.2.1
  (if lifted then (r.1 ++ gain.1).eraseDups else r.1, relabel mask (limitPremise :: gain.2.1.map (·.premise)) r.2.1,
    r.2.2 && (!lifted || gain.2.2))

/-- Step `k`'s read as reported, `solve` the solve's premises and `gain` the route's bound's reads. -/
def Solved.stepRead (s : Solved) (rs : List Replay) (solve : List Source) (gain : Read) (k : Nat) :
    List String × List String × Bool :=
  s.relabelled gain (pinReads s.cert s.splits k) (readsOf s.cert rs solve k s.splits)

/-- The report: each certified read relabelled by the backward route (`Solved.relabelled`). -/
def report (s : Solved) : List String :=
  let rs := replays s.cert
  let solve := s.solve rs
  let gain := s.gain rs solve
  s.lines (covered s.cert rs) (s.stepRead rs solve gain)
    (fun j => s.relabelled gain (s.cert.ubPins s.splits j) (readsOfUb s.cert rs solve j s.splits))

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
  let cs ← (text.splitOn "\nsolve\n").mapM fun block => do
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

/-- The init coherence decision (`Coherence.readings`) of the same lines, for each op with a summed coordinate read
    CLT or zero: `<output> <all CLT 0|1> <premise>;..|_ <slot>.<axis>;..|-`, each CLT coordinate named by its first slot. -/
def coherenceAnswer (text : String) : Except String String := do
  let c ← parse text
  let list := fun (xs : List String) (none : String) => if xs.isEmpty then none else ";".intercalate xs
  pure ("\n".intercalate ((c.ops.zip (Coherence.readings (c.ops.map (·.node c)) c.streams)).filterMap fun (g, r, ps) =>
    let named := (g.sums.zip r.comps).filterMap fun (slots, b) => if b then slots.head?.map fun (i, ax) => s!"{i}.{ax}"
      else none
    if r.clt || r.zero || !named.isEmpty then
      some s!"{Protocol.pctEncode g.out} {if r.clt || r.zero then 1 else 0} {list (ps.map Protocol.pctEncode) "_"} \
        {list named "-"}"
    else none))

/-- The moment premises the certificate would discharge on the same bound graph. -/
def momentAnswer (text : String) : Except String String := do
  let c ← parse text
  pure ("\n".intercalate (c.ops.zipIdx.filterMap fun (g, j) =>
    (c.moment j).map fun p => s!"{Protocol.pctEncode g.out} {Protocol.pctEncode p}"))

/-- The product law decision (`Core/Product.lean`) of the same lines: the output of each op whose law the core decides,
    one per line. -/
def productAnswer (text : String) : Except String String := do
  let c ← parse text
  pure ("\n".intercalate ((c.ops.zip c.product).filterMap fun (g, d) => if d then some (Protocol.pctEncode g.out) else none))

/-- The pass-through decision (`GOp.passes`) of the same lines: `<output> <input>` for each op it decides. -/
def passesAnswer (text : String) : Except String String := do
  let c ← parse text
  pure ("\n".intercalate (c.ops.filterMap fun g => g.passes.map fun i => s!"{Protocol.pctEncode g.out} {i}"))

end TensorEngine.Core.Cert
