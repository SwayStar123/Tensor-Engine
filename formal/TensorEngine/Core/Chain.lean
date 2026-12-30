/- Checking a derivation in solve order: the row checker (`Core/Cert.lean`) and pin checker (`Core/Pins.lean`). -/
import TensorEngine.Core.NetsorLimit
import TensorEngine.Core.StepCoef

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

/-- Never propagate a pin from an unchecked point, even as a factor on a later ray. -/
def checkedPin (fault : Option Rejection) (pin : Checked String) : Checked String :=
  pin.bind fun how => match fault with
    | none => .ok how
    | some e => .error e

/-- A bound ranges over the full LP even when its point only needed forward
    variables. Check the full inventory once, not once per bound. -/
def boundGap (c : Cert) (rs : List Replay) : Option Rejection :=
  if c.ubs.isEmpty || !frozenPoint c then none
  else (lacking c false ++ absent c rs false).find? fun why => !c.accepts why.family

/-- A zero fused use kills its own parameter gradient even if that
    gradient does not need the trained product exception. The sweeps
    track powers, not exact zeros: require every use to have a finite
    power before reporting step coefficients. Scan once per solve. -/
def useFault (c : Cert) : Option Rejection :=
  (c.ops.find? fun g =>
    g.param.isSome && !(AdamCompile.useLiteral g).any (· != 0)).map fun g =>
      ⟨"step reading", s!"{g.out}: missing, duplicate, invalid or zero parameter-use scalar (adUse)"⟩

def settle (prior : List Solved) (c : Cert) (lift : Lift) : Solved :=
  let rs := replays c
  let t := lazyThunk c rs
  let errs := errors c rs t
  let recipe := unmet c rs
  let ds := splitsOf c rs t
  -- each step's own verdict and the lex order once: `verdict` at every step (`chain_sound`)
  let own := (List.range c.lp.steps.length).map (stepVerdict c ds errs recipe (pinWhy prior c))
  let objective := c.objective (heldPins c (pinWhy prior c))
  let steps := c.lp.steps.zipIdx.map fun (s, n) => (s.target, prefixVerdict objective c.lp.order (pinWhy prior c) own n)
  let gap := boundGap c rs
  let ubs := (List.range c.ubs.length).map fun j =>
    (ubVerdict c ds errs recipe (pinWhy prior c) j).orElse fun _ => gap
  ⟨c, ds, errs, steps, ubs, c.lp.pins.map fun i => (i, checkedPin recipe (justify prior c i)),
    recipe.orElse (fun _ => useFault c), lift⟩

def chain (cs : List (Cert × Lift)) : List Solved :=
  cs.foldl (fun prior p => prior ++ [settle prior p.1 p.2]) []

/-- Premises shared by certified reads, including a step at a point settled by pins alone. -/
def Solved.solve (s : Solved) (rs : List Replay) : List Source :=
  if s.steps.any (·.2.isNone) || s.ubs.any (·.isNone) || (!s.cert.coefs.isEmpty && s.pointFault.isNone) then
    solvePremises s.cert rs
  else []

/-- The ops whose backward `bwdPremise` a read holding `pins` fixed relabels: those of `Solved.route`, where the read
    holds the bound's pins fixed (the bound covers just the points the read compares). -/
def Solved.liftMask (s : Solved) (pins : List Nat) : List Bool :=
  match s.route with
  | .ok (j, mask) => if (s.cert.ubPins s.splits j).all pins.contains then mask else []
  | .error _ => []

/-- The route's bound's reads (none without a route); `t` as in `checkRow`. -/
def Solved.gain (s : Solved) (rs : List Replay) (solve : List Source) (t := lazyThunk s.cert rs) : Read :=
  match s.lift.route with
  | some (j, _) => readsOfUb s.cert rs solve j s.splits t
  | none => ([], [], true)

/-- A read holding `pins` fixed as reported, `gain` the route's bound's reads: where it `lifts`, `bwdPremise` gives way
    to `limitPremise` and the bound's premises, and the bound's claims join its own (`relabel`). -/
def Solved.relabelled (s : Solved) (gain : Read) (pins : List Nat) (r : Read) : List String × List String × Bool :=
  let mask := s.liftMask pins
  let lifted := Source.lifts mask r.2.1
  (((if lifted then r.1 ++ gain.1 else r.1).map (·.1)).eraseDups, relabel mask (limitPremise :: gain.2.1.map (·.premise)) r.2.1,
    r.2.2 && (!lifted || gain.2.2))

/-- Step `k`'s read as reported, `solve` the solve's premises and `gain` the route's bound's reads. -/
def Solved.stepRead (s : Solved) (rs : List Replay) (solve : List Source) (gain : Read) (k : Nat)
    (t := lazyThunk s.cert rs) : List String × List String × Bool :=
  s.relabelled gain (pinReads s.cert s.splits k) (readsOf s.cert rs solve k s.splits t)

/-- The report: each certified read relabelled by the backward route (`Solved.relabelled`), then the step coefficients
    (`stepLines`). -/
def report (s : Solved) : List String :=
  let rs := replays s.cert
  let t := lazyThunk s.cert rs
  let solve := s.solve rs
  let gain := s.gain rs solve t
  s.lines (covered s.cert rs) (fun k => s.stepRead rs solve gain k t)
    (fun j => s.relabelled gain (s.cert.ubPins s.splits j) (readsOfUb s.cert rs solve j s.splits t)) ++
    stepLines s solve

/-- The certificate a block's checks run on: its forward master-theorem mask (`withLimit`), then its attained updates. -/
def prepare (c : Cert) : Cert × Lift :=
  let w := Netsor.withLimit c
  ({ w.1 with updated := attainedUpdates w.1 }, w.2)

/-- The certificate of `prepare`. -/
def ready (c : Cert) : Cert := (prepare c).1

/-- Bind scopes even between solves that do not use product pins. -/
def checkedChain (cs : List (Cert × Lift)) : Except String (List Solved) :=
  if !cs.all (fun p => validRecords p.1) then .error "invalid member record"
  else if cs.head?.all fun first => cs.all (fun p => obligations p.1 == obligations first.1) then
    .ok (chain cs)
  else .error "different premise records across solves"

/-- One request for a derivation. Both directions separate consecutive solves with a `solve` line. -/
def answer (text : String) (whatIf : List String := []) : Except String String := do
  if let some f := whatIf.find? fun f => f.isEmpty || refusedFamilies.contains f then
    throw s!"cert-whatif: no what-if accepts family '{f}'"
  let cs ← (text.splitOn "\nsolve\n").mapM fun block => do
    pure (prepare { (← parse block) with whatIf })
  return "\nsolve\n".intercalate ((← checkedChain cs).map fun s => "\n".intercalate (report s))

/-- Per solve (separated as in `answer`), its `relaxedRows`: `<bound> <form> <why>` in the certificate's spelling. -/
def relaxedAnswer (text : String) : Except String String := do
  let nats := fun (ks : List Nat) => if ks.isEmpty then "-" else ",".intercalate (ks.map toString)
  let blocks ← (text.splitOn "\nsolve\n").mapM fun block => do
    let c := ready (← parse block)
    pure ("\n".intercalate ((relaxedRows c).filterMap fun (r, w) =>
      let form := if r.form.isEmpty then "-" else ",".intercalate (r.form.map fun (i, q) => s!"{i}:{q}")
      match w with
      | .rule var calls => some s!"{r.bound} {form} rule {var} {nats calls}"
      | .require calls => some s!"{r.bound} {form} require {nats calls}"
      | _ => Option.none))
  return "\nsolve\n".intercalate blocks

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

/-- Op `g`'s parameter where, in the analysis `a` of the lines, it is a fresh draw for the op: read unmapped (its
    draw's own entries), a draw at every use, no use's output decided zero, and no input of the op depends on it
    across layers (`Dependence.Analysis.fresh`, `Dependence.dependents`; `fresh_sound`). -/
def Cert.fresh (c : Cert) (a : Dependence.Analysis) (g : GOp) : Option String :=
  g.param.filter fun p => !g.mapped && a.fresh (g.node c) p

/-- The fresh-draw decision (`Cert.fresh`) of the same lines: `<output> <parameter>` for each op it decides. -/
def freshAnswer (text : String) : Except String String := do
  let c ← parse text
  let a := Dependence.analyse (c.ops.map (·.node c)) c.streams
  pure ("\n".intercalate (c.ops.filterMap fun g =>
    (c.fresh a g).map fun p => s!"{Protocol.pctEncode g.out} {Protocol.pctEncode p}"))

end TensorEngine.Core.Cert
