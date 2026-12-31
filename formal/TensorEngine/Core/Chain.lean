/- Checking a derivation in solve order: the row checker (`Core/Cert.lean`) and pin checker (`Core/Pins.lean`). -/
import TensorEngine.Core.NetsorLimit
import TensorEngine.Core.StepCoef
import TensorEngine.Core.TermBind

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

/-- Every coefficient of the solve uncertified by `why` (`Cert.trust`), with every row rejected and no use read
    independent or through the master theorem. -/
def Solved.blocked (s : Solved) (why : Rejection) : Solved :=
  { s with cert := { s.cert with indep := [], limit := { why := why.text, gradWhy := why.text } },
           rejected := s.rejected.map fun _ => some why, lift := { why := why.text },
           steps := s.steps.map fun (t, _) => (t, some why), ubs := s.ubs.map fun _ => some why,
           pins := s.pins.map fun (i, _) => (i, .error why), pointFault := some why }

/-- The solve, every coefficient uncertified where it carries a no-safe trusted value (`Cert.trust`). -/
def Solved.guarded (s : Solved) : Solved := match s.cert.trust with
  | some why => s.blocked why
  | none => s

/-- The step coefficients' lines (`stepLines`), each rejected by `Cert.trust` where the solve carries one. -/
def coefReport (s : Solved) (solve : List Source) : List String :=
  match s.cert.trust with
  | some why => s.cert.coefs.flatMap fun (kind, p, _) => rejectedLines kind p why
  | none => stepLines s solve

/-- The report: each certified read relabelled by the backward route (`Solved.relabelled`), then the step coefficients'
    lines (`coefReport`, then `coefs`) and the optimizer bindings (`Optim.bindLines`). -/
def report (s : Solved) (coefs : List String → List String := id) : List String :=
  let s := s.guarded
  let rs := replays s.cert
  let t := lazyThunk s.cert rs
  let solve := s.solve rs
  let gain := s.gain rs solve t
  s.lines (if s.cert.trust.isSome then [] else covered s.cert rs) (fun k => s.stepRead rs solve gain k t)
    (fun j => s.relabelled gain (s.cert.ubPins s.splits j) (readsOfUb s.cert rs solve j s.splits t)) ++
    coefs (coefReport s solve) ++ Optim.bindLines s.cert

/-- Each coefficient's lines: a certified one's line, or a rejected one's two (`rejectedLines`). -/
private def coefGroups : List String → List (List String)
  | l :: b :: rest => if b.startsWith "cblocker " then [l, b] :: coefGroups rest else [l] :: coefGroups (b :: rest)
  | ls => ls.map ([·])

/-- `s`'s report with each coefficient it leaves uncertified read off `w`, the same solve with the substituted values
    read as sent (`Cert.substitution`): uncertified by `why` where `w` certifies it (it rests on a substituted value),
    else by `w`'s rejection (the one left with every value as sent). -/
def substituted (s w : Solved) (why : Rejection) : List String :=
  let w := w.guarded
  let lost := fun (e f : Option Rejection) => if e.isNone then e else f.elim (some why) some
  let s := { s with steps := (s.steps.zip w.steps).map (fun ((t, e), (_, f)) => (t, lost e f)),
                    ubs := (s.ubs.zip w.ubs).map fun (e, f) => lost e f,
                    pins := (s.pins.zip w.pins).map fun ((i, e), (_, f)) => (i, match e, f with
                      | .error _, .ok _ => .error why
                      | .error _, .error g => .error g
                      | .ok h, _ => .ok h) }
  report s fun own => ((s.cert.coefs.zip (coefGroups own)).zip (coefGroups (coefReport w []))).flatMap
    fun (((kind, p, _), mine), theirs) =>
      if mine.length == 1 then mine else if theirs.length == 1 then rejectedLines kind p why else theirs

/-- The certificate a block's checks run on: its forward master-theorem mask (`withLimit`), then its attained updates. -/
def prepare (c : Cert) : Cert × Lift :=
  let w := Netsor.withLimit c
  ({ w.1 with updated := attainedUpdates w.1 }, w.2)

/-- `c` with its optimizer bindings computed once (`Optim.bindings`, read through `Cert.optim`). -/
def Cert.withOptim (c : Cert) : Cert := { c with optim := Optim.bindings c }

/-- The certificate of `prepare`, with its optimizer bindings. -/
def ready (c : Cert) : Cert := (prepare c).1.withOptim

/-- The keys the wire's solve `c` binds by a check on witness data (`Trust.Reading.bound`), with its optimizer
    bindings: each op's `vt` and `prog` its kernel's witness binds (`TermBind`; its own `wit` lines, else `shared`'s,
    an earlier solve of the derivation with the same ops: `TermBind.sharing`), at its output; each parameter's `xf`
    (at its descriptor's `st` token) where its optimizer witness binds the descriptor, and its `sx` where the step
    reading is also the bound step's (`Optim.bindings`, `readingFault`). -/
def witnessBound (c : Cert) (shared : Option Cert := none) :
    List (String × String) × List (String × Option String × Option String) :=
  let t := TermBind.sharing c shared
  let ops := fun (key : String) (bs : List (Nat × Option String)) => bs.filterMap fun (i, why) =>
    if why.isNone then c.ops[i]?.map (·.out, key) else none
  let optim := Optim.bindings c
  (ops "vt" (TermBind.vtBinding t) ++ ops "prog" (TermBind.progBinding t) ++ optim.flatMap fun (p, xf, sx) =>
    (if xf.isNone then (Optim.descToken c p).toList.map (·, "xf") else []) ++ (if sx.isNone then [(p, "sx")] else []),
   optim)

/-- Block `text` read as sent, then strictly (`Trust.Reading`) with what its witnesses bind (`witnessBound`, reading
    `shared`'s where it has none) read as sent too; both with the optimizer bindings. -/
def readings (text : String) (whatIf : List String) (shared : Option Cert := none) : Except String (Cert × Cert) := do
  let w ← parse text ⟨false, whatIf, []⟩
  let (bound, optim) := witnessBound w shared
  pure ({ w with whatIf, optim }, { (← parse text ⟨true, whatIf, bound⟩) with whatIf, optim })

/-- One request for a derivation. Both directions separate consecutive solves with a `solve` line; the first holds the
    derivation's witnesses (`readings`' `shared`). The strict solves (`readings`) read each trusted or unbound key at
    its safe value; where that changed one, the solves read as sent name it at each coefficient only the wire's values
    certify (`substituted`). -/
def answer (text : String) (whatIf : List String := []) : Except String String := do
  if let some f := whatIf.find? fun f => f.isEmpty || refusedFamilies.contains f then
    throw s!"cert-whatif: no what-if accepts family '{f}'"
  let reads ← match text.splitOn "\nsolve\n" with
    | [] => pure []
    | first :: rest => do
      let r ← readings first whatIf
      pure (r :: (← rest.mapM (readings · whatIf (some r.1))))
  let strict := chain (reads.map (prepare ·.2))
  let reports := if strict.all (·.cert.substituted.isEmpty) then strict.map (report ·) else
    (strict.zip (chain (reads.map (prepare ·.1)))).map fun (s, w) => match s.cert.substitution with
      | some why => substituted s w why
      | none => report s
  return "\nsolve\n".intercalate (reports.map ("\n".intercalate ·))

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

/-! The engine's hint requests read the wire as sent (`Trust.Reading`'s default): their replies only choose which
    premises the engine states, and a check decides each discharge again on its own reading (`Cert.discharged`), so
    none feeds a verdict. -/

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

/-- The gradient flow the core decides on the same lines (`decideLives`), read as sent or (`strict`) as the strict check
    reads them (`readings`): per op `<output> <sends> <live> <attSends> <attLive>`, a bit each (`;` per input, `-`:
    none). A diagnostic: no verdict reads the reply. -/
def livesAnswer (text : String) (strict : Bool) : Except String String := do
  let (wire, read) ← readings text []
  let bit := fun (b : Bool) => if b then "1" else "0"
  let bits := fun (bs : List Bool) => if bs.isEmpty then "-" else ";".intercalate (bs.map bit)
  pure ("\n".intercalate ((if strict then read else wire).ops.map fun g =>
    s!"{Protocol.pctEncode g.out} {bits g.sends} {bit g.live} {bits g.attSends} {bit g.attLive}"))

/-- The pass-through decision (`GOp.passes`) of the same lines: `<output> <input>` for each op it decides. -/
def passesAnswer (text : String) : Except String String := do
  let c ← parse text
  pure ("\n".intercalate (c.ops.filterMap fun g => g.passes.map fun i => s!"{Protocol.pctEncode g.out} {i}"))

/-- The core's cuts (`Cert.decideCuts`) of a certificate read as sent: `<output> <split><csum><osum>` per op. -/
def cutsAnswer (text : String) : Except String String := do
  let c ← parse text
  let bit := fun (b : Bool) => if b then "1" else "0"
  pure ("\n".intercalate (c.cuts.map fun (o, k) => s!"{Protocol.pctEncode o} {bit k.split}{bit k.csum}{bit k.osum}"))

end TensorEngine.Core.Cert
