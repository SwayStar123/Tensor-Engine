/- Minimum and divisor rows for derivation certificates. The checker supplies the lower replay of a call
   and the terms read by `Core/Lazy.lean`. Soundness: `Proofs/Core/Divisor.lean`. -/
import TensorEngine.Core.Lazy
import TensorEngine.Generated.Readings

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Solver

/-- Why a replay's terms bound no lower-bound row (an attained change, a non-lazy row, an exact scale): they read a
    propagation share at its bound 1 or a floored divisor's branch above its limit, which the core covers in
    upper-bound rows only (`Proofs/Core/Share.lean`, `Proofs/Core/Floor.lean`). -/
def boundRead (c : Cert) (rp : Replayed) : Option Rejection :=
  (rp.over.find? (!c.acceptsDecided ·)).map fun l =>
    ⟨l, s!"reads {l} (over-stated, not dropped, in a lower-bound row), decided by the engine: no core fact checker"⟩

abbrev Lower := Nat → Call → Replay
variable (lowerCall : Lower)

/-! ### Divisor reads -/

/-- Negative reads of forward variables (not the variable bounded). -/
def divisor (c : Cert) (own : Option Nat) (e : Nat × Rat) : Bool :=
  e.2 < 0 && some e.1 != own && (c.vars[e.1]?).any (·.1 == "F")

def divisors (c : Cert) (own : Option Nat) (r : Row) : Form := (clean r.form).filter (divisor c own)

/-- Upper-bound uses only: read divisors at their cap. -/
def relax (c : Cert) (own : Option Nat) (r : Row) : Row :=
  { r with form := (clean r.form).filter (!divisor c own ·) }

/-- `a - b` is nonpositive on capped points. Both operands here already read divisors at the cap. -/
def belowOther (c : Cert) (a b : Row) : Bool :=
  b.bound ≤ a.bound && (clean (a.form ++ b.form.map fun e => (e.1, -e.2))).all fun (v, q) =>
    0 ≤ q && (c.vars[v]?).any (capped ·.1)

/-- The recipe requires the smaller residual to be nonpositive. -/
structure Demand where
  what : String
  rp : Replayed
  own : Option Nat
  pass : Pass           -- a bound of a forward scale: its call reads the init forward row (`.forward`), else `.change`
  left : Row
  right : Row
  path : List Source
  /-- Read as a fact (`matching`): false for an attained change whose update the core does not show attained, a row
      the solved point must still meet (`required`) but no listed row may rest on. -/
  fact : Bool

def matchesDemand (c : Cert) (r : Row) (d : Demand) : Bool :=
  let a := relax c d.own d.left
  let b := relax c d.own d.right
  (sameRow r a && belowOther c a b) || (sameRow r b && belowOther c b a)

def operandRows (c : Cert) (sub : Form) (p : Exp × Exp) : Option (Row × Row) := do
  pure (← termRow c.axis p.1 sub, ← termRow c.axis p.2 sub)

/-- The op and an input call `k` reads absent though it changes in the call's channel: the dropped roles of a lower
    replay, which rest on `Generated.noncancellingChange` as `lowerReplay`'s do. -/
def droppedChange (c : Cert) (k : Nat) : Option (Nat × String) := do
  let call ← c.calls[k]?
  let g ← c.ops[call.op]?
  let channel := Protocol.str call.fields "channel" "shared"
  let (_, t) ← ((changeVars c k).zip g.ins).find? fun (d, t) => d.isNone && (changeVar c channel t).isSome
  pure (call.op, t)

/-- Neither replay of a call (the ordinary `upper`, the lower `rp`) has an own term or an emission in `kind`'s
    channels. -/
def unprojected (kind : String) (upper : Replay) (rp : Replayed) : Bool :=
  (inChannels (channelsOf kind) rp).isEmpty && upper.toOption.any fun u => (inChannels (channelsOf kind) u).isEmpty

/-- The replay whose terms call `k` gives a `kind` variable's rows: the lower one for an attained kind. -/
def termReplay (c : Cert) (rs : List Replay) (kind : String) (k : Nat) : Replay :=
  if kind.startsWith "A" then (c.calls[k]?).elim (.error (.other s!"no call {k}")) (lowerCall k)
  else rs.getD k (.error (.other s!"no call {k}"))

/-- Terms of a recipe call, and its requires. An attained change takes its terms from the lower replay, its upper
    claims shown attained (their witnesses' premises then read), its requires from the ordinary one; where the core
    does not show its update attained, they are no facts (`Demand.fact`). -/
def demands (c : Cert) (rs : List Replay) (i : Nat) (kind : String) (k : Nat) : List (Checked Demand) :=
  let upper := rs.getD k (.error (.other s!"no call {k}"))
  let lower := kind.startsWith "A"
  let dropped := if lower then droppedChange c k else Option.none
  let premise := Generated.noncancellingChange
  let path := (if lower then updatePath c k else some []).map (· ++ dropped.toList.map fun _ => { premise := premise })
  let fact := path.isSome || c.acceptsDecided "update attained"
  if let some e := dropped.bind fun (op, t) => unstated c op [(s!"the absent change of {t}", premise)] then
    [.error (e.prefixed s!"call {k}: ")]
  else
    let make := fun what (rp : Replayed) own pass sub p => match operandRows c sub p with
      | some (l, g) =>
        let upperPs := if lower then (rp.upperOn.toOption.getD []).map fun premise => { premise := premise } else []
        Except.ok (Demand.mk what rp own pass l g (path.getD [] ++ upperPs) fact)
      | Option.none => .error (.other s!"{what} is not along {c.axis}")
    let bounds := match termReplay lowerCall c rs kind k with
      | .error e => [.error (e.prefixed s!"call {k}: ")]
      -- a lower replay bounds an attained change only where the upper claims it reads are shown attained; a call
      -- putting no term in the kind's channels in either replay bounds nothing there (else refused: `demands_refused`)
      | .ok rp => match lower, rp.upperOn with
        | true, .error why =>
          if unprojected kind upper rp then [] else [.error (.other s!"call {k}: {why}")]
        | _, _ => (inChannels (channelsOf kind) rp).map
          (make s!"a term of call {k} bounding variable {i}" rp (some i) (if kind == "F" then .forward else .change) [(i, -1)])
    let requires := match upper with
      | .error e => [.error (e.prefixed s!"call {k}: ")]
      | .ok rp => rp.effects.requires.map fun (e, b) =>
        let t := e.sub b
        make s!"a require of call {k}" rp Option.none .change [] (t, t)
    bounds ++ requires

/-- The recipe slot a listed call can justify. -/
def feeds (c : Cert) (i k : Nat) : Option String := do
  let (kind, _) ← c.vars[i]?
  let call ← c.calls[k]?
  let g ← c.ops[call.op]?
  guard (capped kind && ownedBy c g i &&
    (callChannels kind).any fun ch => recipeCall c kind call.op ch k)
  pure kind

/-- A require may come from any variable's recipe. -/
def candidates (c : Cert) (rs : List Replay) (own : Option Nat) (k : Nat) : List (Checked Demand) :=
  let vars := own.elim (List.range c.vars.size) fun i => [i]
  vars.flatMap fun i => match feeds c i k with
    | some kind => demands lowerCall c rs i kind k
    | Option.none => []

/-- Match a listed row only to the relaxation of a recipe operand below both at the caps. -/
def matching (c : Cert) (rs : List Replay) (r : Row) (own : Option Nat) (calls : List Nat) : Checked Read :=
  let tried := calls.flatMap fun k => (candidates lowerCall c rs own k).map (k, ·)
  let found := tried.find? fun (_, out) => match out with
    | .ok d => d.fact && d.own == own && matchesDemand c r d
    | .error _ => false
  match found with
  | some (k, .ok d) =>
    let rp := d.rp
    let rests := restsOn c rp.op d.pass rp.used
    match unstated c rp.op rests with
    | some e => .error (e.prefixed s!"call {k}: ")
    | Option.none => .ok (reread c rp.op d.pass rp.used, (rests.map fun (_, premise) => { premise := premise }) ++ d.path, rp.frag)
  | _ =>
    -- An unrelated exact-input or attained call cannot explain a mismatch of a replayed recipe term.
    let mismatch := Rejection.other s!"no replayed term of calls {calls} in the variable's channels justifies the row"
    let failure := tried.findSome? fun (k, out) => match out with
      | .error e => some e
      | .ok d => if d.own == own && matchesDemand c r d then some ⟨"update attained", s!"call {k} {attainedUpdate}"⟩
        else Option.none
    if !tried.isEmpty then .error (failure.getD mismatch) else
      let why := calls.findSome? fun k => do
        let call ← c.calls[k]?
        let g ← c.ops[call.op]?
        guard (own.all (ownedBy c g))
        match rs.getD k (.error (.other s!"no call {k}")) with
        | .error e => some (e.prefixed s!"call {k}: ")
        | .ok _ => (incomplete c k).map Rejection.other
      .error (why.getD mismatch)

/-- The rows `matching` can accept for `own` from `calls`: each demand's cap-relaxed operand below the other. -/
def relaxedOperands (c : Cert) (rs : List Replay) (own : Option Nat) (calls : List Nat) : List Row :=
  (calls.flatMap fun k => (candidates lowerCall c rs own k).filterMap Except.toOption).flatMap fun d =>
    let a := relax c d.own d.left
    let b := relax c d.own d.right
    if d.own != own then [] else (if belowOther c a b then [a] else []) ++ if belowOther c b a then [b] else []

/-- Row `r` against its justification: what it read, else why it is rejected. -/
def rowCheck (lazyRead : LazyRead) (c : Cert) (replays : List Replay) (r : Row) : Why → Checked Read
  | .rule var calls => do
    let some (kind, _) := c.vars[var]? | throw (Rejection.other s!"no variable {var}")
    if !capped kind then throw (Rejection.other s!"variable {var} ({kind}) bounds no channel's terms")
    matching lowerCall c replays r (some var) calls
  | .require calls => matching lowerCall c replays r Option.none calls
  | .bound var => do
    let some (kind, _) := c.vars[var]? | throw (Rejection.other s!"no variable {var}")
    if !capped kind then
      throw (Rejection.other s!"a bound on variable {var} of kind {kind}, which the recipe does not cap")
    if sameRow r ⟨[(var, 1)], 0⟩ then pure ([], [], true) else throw (Rejection.other "not a bound `x ≤ 0`")
  | .desideratum family => lazyCheck lazyRead c replays r family
  | .none reason => throw reason

/-- The kinds the LP solves with no rows of their own: parameter scales, free multipliers and an exact minimum `M` (the
    engine's saturated change at its inputs' exact scales). The core never reads `M`: `fieldsOf` refuses a call field
    naming it (so no replay term, desideratum or recipe row holds it) and `checkRow` refuses a listed row reading it,
    so the masked LP never has it. Not imposed: the engine's own rows `M ≤ pieces` at exact scales, a tightening the
    recipe at arbitrary divisor scales does not imply; the claim is optimality over the relaxation without them. The
    recipe's minimum itself is imposed by its demand's pair rows (`Meets` on competitors, `entry` on x*). The core
    trusts the certificate's `var` kinds (a relabelled capped variable is caught only by the digest). -/
def free (kind : String) : Bool := ["sigma", "mu", "grown", "alpha", "M"].contains kind

abbrev Scales := List (String × Checked Rat)

/-- An op output's exact scale (`Cert.exacts`): the largest of a few attained affine forms, and its transitive
    premises. Missing evidence is not a model error. -/
abbrev Exact := Checked (Option (List Exp × List String))

/-- Every claim behind the forward scale, plus its own attainment premise where needed: the divisor premise, unless
    the op's exact scale decides it (`decided`, `exactScale`). -/
def forwardRests (c : Cert) (g : GOp) (rp : Replayed) (decided := false) : List (String × String) :=
  if !rp.attained || (g.node c).zero then
    restsOn c rp.op .forward ((if decided then [] else ["divisor"]) ++ rp.claims)
  else rp.premises.map (g.out, ·) ++ restsOn c rp.op .forward rp.claims

/-- All recipe terms of a forward scale. An unattained reading needs the solve-level premise unless `decided`. -/
def forwardTerms (c : Cert) (rs : List Replay) (j : Nat) (g : GOp) (decided := false) :
    Checked (List (Row × Row)) := do
  if (c.cut g.out).split then throw (Rejection.mk "split reads" s!"{g.out}'s forward reads are split")
  let ks := recipeCalls c "F" j "forward"
  if ks.isEmpty then throw (Rejection.other s!"no forward call of {g.out} reads its inputs at their forward scales")
  ks.flatMapM fun k => do
    let rp ← rs.getD k (.error (.other s!"no call {k}"))
    if let some why := boundRead c rp then throw (why.prefixed s!"call {k} ")
    if let some why := unstated c j (forwardRests c g rp decided) then throw (why.prefixed s!"call {k}: ")
    (inChannels ["forward"] rp).mapM fun p =>
      (operandRows c [] p).elim (throw (Rejection.other s!"a term of call {k} is not along {c.axis}")) pure

/-- Read `F` variables at their owner's entry, all others at `x*`. -/
def scaleRead (c : Cert) (ss : Scales) (v : Nat) : Checked Rat :=
  match c.vars[v]? with
  | some ("F", t) => (ss.lookup t).getD (.error (.other s!"no forward scale for {t}"))
  | _ => .ok (c.lp.at v)

/-- Totalize for `Solver.eval` only after `checkReads` has ruled out errors on the form. -/
def scalePoint (c : Cert) (ss : Scales) (v : Nat) : Rat := (scaleRead c ss v).toOption.getD 0

def checkReads (c : Cert) (ss : Scales) (f : Form) : Checked Unit :=
  match f.findSome? fun (i, _) => match scaleRead c ss i with
    | .error e => some e
    | .ok _ => Option.none with
  | some e => .error e
  | Option.none => .ok ()

def residual (r : Row) (x : Nat → Rat) : Rat := Solver.eval r.form x - r.bound

def valueAt (x : Nat → Rat) (p : Row × Row) : Rat := min (residual p.1 x) (residual p.2 x)

/-- Forward variable `v`'s scale is in `ss` (any other variable is read at `x*`). -/
def known (c : Cert) (ss : Scales) (v : Nat) : Bool := (scaleRead c ss v).toOption.isSome

/-- Per op output whose scale is known or bounded (`upperOf`), a value at least its scale. -/
abbrev Uppers := List (String × Rat)

/-- What `F` variable `v` is read at: its owner's scale where known, else its owner's bound in `ups`; every other
    variable at `x*`. -/
def upperRead (c : Cert) (ss : Scales) (ups : Uppers) (v : Nat) : Option Rat :=
  match scaleRead c ss v with
  | .ok q => some q
  | .error _ => match c.vars[v]? with
    | some ("F", t) => ups.lookup t
    | _ => Option.none

def upperPoint (c : Cert) (ss : Scales) (ups : Uppers) (v : Nat) : Rat := (upperRead c ss ups v).getD 0

/-- A term reads only known scales. -/
def knownTerm (c : Cert) (ss : Scales) (p : Row × Row) : Bool := (p.1.form ++ p.2.form).all (known c ss ·.1)

/-- A term reads each scale known, or bounded with a nonnegative coefficient: at the upper point it is at least the
    term at the true scales. -/
def monotone (c : Cert) (ss : Scales) (ups : Uppers) (p : Row × Row) : Bool :=
  (p.1.form ++ p.2.form).all fun e => (upperRead c ss ups e.1).isSome && (known c ss e.1 || 0 ≤ e.2)

/-- The largest of op `g`'s forward terms at `ss` and `x*`, over its
    terms reading known scales only. A term reading an unknown scale (an alternative the engine does not read attained,
    `solve._unattained_divisors`) must be `monotone` and at most that largest at the upper point. -/
def termsPeak (c : Cert) (ss : Scales) (ups : Uppers) (g : GOp) (terms : List (Row × Row)) : Checked Rat := do
  let reads := fun (ps : List (Row × Row)) => checkReads c ss (ps.flatMap fun p => p.1.form ++ p.2.form)
  let some q := ((terms.filter (knownTerm c ss)).map (valueAt (scalePoint c ss))).max? | do
    reads terms
    throw (Rejection.other s!"no forward term of {g.out}")
  reads (terms.filter fun p => !monotone c ss ups p || q < valueAt (upperPoint c ss ups) p)
  pure q

def termsValue (c : Cert) (rs : List Replay) (ss : Scales) (ups : Uppers) (j : Nat) (g : GOp) (decided : Bool) :
    Checked Rat := do
  let terms ← forwardTerms c rs j g decided
  termsPeak c ss ups g terms

/-- A bound on op `g`'s unknown scale: its forward reading rests on its premises but attainment (the divisor
    premise), each stated and undecided, and its terms are `monotone`; their largest at the upper point. -/
def upperOf (c : Cert) (rs : List Replay) (ss : Scales) (ups : Uppers) (j : Nat) (g : GOp) : Option Rat := do
  let terms ← (forwardTerms c rs j g true).toOption
  guard (terms.all (monotone c ss ups))
  (terms.map (valueAt (upperPoint c ss ups))).max?

/-- The largest of exact forms at `x*`, where none reads a forward scale. -/
def formsValue (c : Cert) (forms : List Exp) : Option Rat := do
  let rows ← forms.mapM (termRow c.axis · [])
  guard (rows.all fun r => r.form.all fun e => !(c.vars[e.1]?).any (·.1 == "F"))
  (rows.map (residual · c.lp.at)).max?

/-- A divisor the core decides attained: op `g`'s forward terms, read without the divisor premise, peak at its exact
    scale (`ex`, `Cert.exacts`) at the point; attainment rests on `Cert.exactOf`'s trust. The value and the exact
    scale's premises. -/
def formScale (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (ss : Scales) (ups : Uppers) (j : Nat)
    (g : GOp) : Option (Rat × List String) := do
  let some (.ok (some (forms, ps))) := ex.lookup g.out | Option.none
  let e ← formsValue c forms
  let q ← (termsValue c rs ss ups j g true).toOption
  guard (q == e)
  pure (q, ps)

/-- A two-sided average can lack an affine form through a repeated input. At the point,
    compare the replay peak with its values' attained input scale, not a feasible F.
    Require that input in the terms themselves so the scale derivation covers it. -/
def averageScale (c : Cert) (rs : List Replay) (ss : Scales) (ups : Uppers) (j : Nat)
    (g : GOp) : Option (Rat × List String) := do
  let v ← g.overlap.valueInput g.ins
  guard (c.divisorAverage j == some true && !(c.cut g.out).split && !(g.node c).zero)
  let terms ← (forwardTerms c rs j g true).toOption
  guard (terms.any fun p => (p.1.form ++ p.2.form).any fun e => c.vars[e.1]? == some ("F", v))
  let q ← (termsPeak c ss ups g terms).toOption
  guard (((ss.lookup v).bind Except.toOption) == some q)
  return (q, [])

/-- Either an exact form, or the value input of a two-sided average, reaches the replay peak. -/
def exactScale (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (ss : Scales) (ups : Uppers) (j : Nat)
    (g : GOp) : Option (Rat × List String) :=
  formScale c rs ex ss ups j g <|> averageScale c rs ss ups j g

def scaleOf (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (ss : Scales) (ups : Uppers) (j : Nat)
    (g : GOp) : Checked Rat := do
  match exactScale c rs ex ss ups j g with
  | some (q, _) => pure q
  | Option.none => termsValue c rs ss ups j g false

/-- Op `j`'s scale and its bound, after those of the ops before it. -/
def scaleStep (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (acc : Scales × Uppers) (j : Nat) :
    Scales × Uppers :=
  match c.ops[j]? with
  | some g =>
    let q := scaleOf c rs ex acc.1 acc.2 j g
    let up := q.toOption <|> upperOf c rs acc.1 acc.2 j g
    (acc.1 ++ [(g.out, q)], acc.2 ++ up.toList.map (g.out, ·))
  | Option.none => acc

/-- Exact divisor scales at `x*`, and bounds (`Uppers`), in graph order. A failure propagates only to reads
    of that scale. -/
def scalesUppers (c : Cert) (rs : List Replay) (ex : List (String × Exact)) : Scales × Uppers :=
  (List.range c.ops.length).foldl (scaleStep c rs ex) ([], [])

def scales (c : Cert) (rs : List Replay) (ex : List (String × Exact)) : Scales := (scalesUppers c rs ex).1

/-- The tensors `outs` and every tensor they descend from. -/
def Cert.needed (c : Cert) (outs : List String) : List String :=
  c.ops.foldr (init := outs) fun g needed => if needed.contains g.out then g.ins ++ needed else needed

/-- First occurrence by name, matching list lookup even with repeated names or hash collisions.
    The native core links Init only. -/
def nameIndex {κ α : Type} [BEq κ] [Hashable κ] (xs : List (κ × α)) : κ → Option α :=
  let n := xs.length + 1
  let slot := fun s : κ => (hash s).toNat % n
  let bins := xs.foldr (fun p a => a.modify (slot p.1) (p :: ·)) (Array.replicate n [])
  fun s => (bins[slot s]?).bind (List.lookup s)

/-- The actual scalar on the Fold's write, on this solve's ray. A free scalar
    must have its multiplier coordinate (readVars includes alpha of each needed op). -/
def writeFactor (c : Cert) (g : GOp) : Option Rat := do
  match ← g.factor with
  | some x => return x.get c.axis
  | none => return c.lp.at (← varOf c "alpha" g.out)

/-- Requirements of this op's actual forward replays, not the rows supplied by the
    emitter. Non-stream inputs must enter monotonically; a Fold's incoming state
    may be subtracted (its depth inequality is also checked explicitly below). -/
def depthRequires (c : Cert) (rs : List Replay) (ups : Uppers) (j : Nat) (g : GOp) : Bool :=
  (recipeCalls c "F" j "forward").all fun k =>
    ((rs[k]?).bind Except.toOption).any fun rp =>
      rp.effects.requires.all fun (a, b) => (termRow c.axis (a.sub b) []).any fun r =>
        (r.form.all fun (i, v) => match c.vars[i]? with
          | some ("F", t) => (ups.lookup t).isSome && (g.stream.isSome || 0 ≤ v)
          | some (kind, t) => free kind && !c.minimum i && (t == g.out || some t == g.param)
          | none => false) && residual r (upperPoint c [] ups) ≤ 0

/-- Reconstruct an upper bound without relying on *any* average's lower side.
    The residual row only returns the incoming scale. Check its separate depth
    obligation against a recursively bounded branch, including when all pins are given. -/
def depthStep (c : Cert) (rs : List Replay) (ups : Uppers) (j : Nat) (g : GOp) : Option Rat := do
  let q ← upperOf c rs [] ups j g
  guard (depthRequires c rs ups j g)
  if let some s := g.stream then
    let (i, update) ← g.overlap.fold
    let prev ← ups.lookup (← g.ins[i]?)
    guard (prev == q)
    match update with
    | none => guard (g.out == s)
    | some k =>
      guard (DepthRead.decide c.assume (c.ops.map GOp.depthEntry) g.depthEntry)
      let depth ← (Protocol.parseMono g.depthEntry.depth).toOption
      let w ← ups.lookup (← g.ins[k]?)
      let f ← writeFactor c g
      guard (w + f + depth.get c.axis / 2 ≤ q)
  return q

/-- Only use ops already in the premise and variable closure of the read. -/
def depthBounds (c : Cert) (rs : List Replay) (needed : List String) : Uppers :=
  let used := Overlap.members needed
  c.ops.zipIdx.foldl (init := []) fun ups (g, j) =>
    if !used g.out then ups else
    match depthStep c rs ups j g with
    | some q => (g.out, q) :: ups
    | none => ups

/-- The sparse support of the lead table, in graph order. -/
def Cert.leadIndices (c : Cert) : List Nat :=
  c.leads.toList.zipIdx.filterMap fun (lead, j) => lead.map fun _ => j

/-- All data for one lead, shared by validation and reporting for every parameter. -/
structure Lead where
  out : Option String
  root : String
  active : Bool
  powers : List (Option Rat)
  vars : List Nat

/-- The same candidate test as divisorAverage, with graph and point reads indexed once. -/
def Cert.leadTable (c : Cert) : List Lead :=
  let ops := nameIndex (c.ops.map fun g => (g.out, g))
  let coords := nameIndex c.vars.toList.zipIdx
  let slot := fun k o => coords (k, o)
  let pt := c.lp.point.toArray
  let point := fun i : Nat => pt[i]?.getD 0
  let outs := c.ops.toArray
  c.leadIndices.map fun j =>
    let (x, los) := (c.leads.getD j none).getD ("", [])
    let powers := los.map fun o => (ops o).bind (scaleFrom c.axis slot point)
    -- With a lead present either assessed polarity can supply a divisor candidate.
    let active := (c.averages.getD j none).isSome && (slot "F" x).any fun f => reaches powers (point f)
    let vars := los.flatMap fun o =>
      ((ops o).bind (·.param) |>.bind (slot "sigma")).toList ++ (slot "alpha" o).toList
    ⟨(outs[j]?).map (·.out), x, active, powers, vars⟩

def ledSums (table : List Lead) : List String := (table.filter (·.active)).map (·.root)

/-- Check every active lead, including terminal carries outside the local backward ancestry.
    A missing sum cannot pass as a graph input. -/
def leadFailure (c : Cert) (rs : List Replay) (table : List Lead) (ss : Scales) : Option Rejection :=
  let scales := nameIndex ss
  let bounds := if c.streams.isEmpty then [] else depthBounds c rs (c.needed (ledSums table))
  table.findSome? fun l =>
    if !l.active then none else
    let x := l.root
    let out := l.out.getD x
    match scales x with
    | none => some (.other s!"the lookup share of {out}: no forward scale of {x}")
    | some (.error e) => some (e.prefixed s!"the lookup share of {out}: ")
    | some (.ok q) =>
      if c.streams.any (·.output == x) && !(bounds.lookup x).any (· ≤ q) then
        some (.other s!"the lookup share of {out}: no depth-summed upper bound at {x}'s replayed scale")
      else if reaches l.powers q then none
      else some ⟨"lookup share", s!"no lookup of {out}'s average reaches {x}'s replayed forward scale"⟩

def ledFault (c : Cert) (rs : List Replay) (ss : Scales) : Option Rejection := leadFailure c rs c.leadTable ss

/-- Only the forward calls behind the scales the solve uses; a decided one's exact scale's premises. -/
def scalePremises (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (roots : List String) : List String :=
  let (ss, ups) := scalesUppers c rs ex
  let (_, used) := (List.range c.ops.length).foldr (init := (roots.eraseDups, [])) fun j (needed, used) =>
    match c.ops[j]? with
    | some g =>
      if !needed.contains g.out then (needed, used) else
        let calls := (recipeCalls c "F" j "forward").filterMap fun k => (rs[k]?).bind Except.toOption
        let rests := match exactScale c rs ex (ss.take j) ups j g with
          | some (_, ps) => ps ++ (calls.flatMap (forwardRests c g · true)).map (·.2)
          | Option.none => (calls.flatMap (forwardRests c g)).map (·.2)
        (g.ins ++ needed, rests ++ used)
    | Option.none => (needed, used)
  (used.filter c.statedAny).eraseDups

/-- The solve depends on the forward calls behind every divisor, even when its dual does not, and on its facts'
    paths (`Demand.fact`). -/
def divisorPremises (c : Cert) (rs : List Replay) (ex : List (String × Exact)) : List Source :=
  let used := (List.range c.calls.size).flatMap fun k =>
    (candidates lowerCall c rs Option.none k).filterMap Except.toOption
  let roots := used.flatMap fun d =>
    (divisors c d.own d.left ++ divisors c d.own d.right).filterMap fun e => (c.vars[e.1]?).map (·.2)
  ((scalePremises c rs ex roots).map fun premise => { premise := premise }) ++ (used.filter (·.fact)).flatMap (·.path)

/-- Move a divisor's contribution to the bound. -/
def substitute (c : Cert) (ss : Scales) (own : Option Nat) (r : Row) : Row :=
  { relax c own r with bound := r.bound - Solver.eval (divisors c own r) (scalePoint c ss) }

/-- The smaller residual at `x*` after substituting exact divisors in both. -/
def entry (c : Cert) (ss : Scales) (d : Demand) : Entry := do
  checkReads c ss (divisors c d.own d.left ++ divisors c d.own d.right)
  let l := substitute c ss d.own d.left
  let g := substitute c ss d.own d.right
  pure (d.what, if residual l c.lp.at ≤ residual g c.lp.at then l else g)

/-- Call `k`'s recipe rows, dropping refusals only where a what-if accepts them. -/
def callRows (c : Cert) (rs : List Replay) (ss : Scales) (i : Nat) (kind : String) (k : Nat) : List Entry :=
  ((demands lowerCall c rs i kind k).map (·.bind (entry c ss))).filter fun e => match e with
    | .error why => !c.accepts why.family
    | .ok _ => true

/-- Op `j`'s rows in `channel` for variable `i` of `kind`: its recipe calls' rows there, refused where it has none. -/
def slotEntries (c : Cert) (rs : List Replay) (ss : Scales) (i : Nat) (kind : String) (j : Nat)
    (channel : String) : List Entry :=
  match recipeCalls c kind j channel with
  | [] => [.error (.other s!"no call of op {j} in channel {channel} reads its inputs as variable {i}'s rows do")]
  | ks => ks.flatMap (callRows lowerCall c rs ss i kind)

/-- Capped variable `i`'s rows: its bound, and each owning op's rows from its calls in each of `callChannels`. -/
def varEntries (c : Cert) (rs : List Replay) (ss : Scales) (i : Nat) (kind : String) : List Entry :=
  .ok (s!"the bound of variable {i}", ⟨[(i, 1)], 0⟩) :: c.ops.zipIdx.flatMap fun (g, j) =>
    if ownedBy c g i then (callChannels kind).flatMap (slotEntries lowerCall c rs ss i kind j) else []

/-- Why op `j` rightly has no variable of capped `kind` is not shown (`none`: it has one, or its one recipe call in each
    of the kind's channels replays to no term of it: `solve._bound_var` makes none). -/
def absentKind (c : Cert) (rs : List Replay) (j : Nat) (g : GOp) (kind : String) : Option Rejection :=
  if (varOf c kind g.out).isSome then Option.none else
    (callChannels kind).findSome? fun channel => match recipeCalls c kind j channel with
      | [] => some ⟨"missing variable",
          s!"{g.out} has no variable {kind}, and no call of op {j} in channel {channel} shows it has no term"⟩
      | ks => ks.findSome? fun k => match rs.getD k (.error (.other s!"no call {k}")) with
        | .ok rp => if (inChannels (channelsOf kind) rp).isEmpty then Option.none else
            some ⟨"missing variable", s!"call {k} has a term of {kind}[{g.out}], which is no variable"⟩
        | .error e => some (e.prefixed s!"{g.out} has no variable {kind}; call {k}: ")

/-- A fixed initialization has no change sources or change coordinates and
    claims no LP optimum. An optional bound is not a change source; only
    the bound itself must still check the full variable inventory. -/
def frozenPoint (c : Cert) : Bool :=
  c.lp.steps.isEmpty &&
    c.ops.all (fun g => g.noise.isNone && (g.param.isNone || !g.trainable)) &&
    c.vars.all fun v => ["F", "sigma", "alpha"].contains v.1

/-- The variables the op lines alone show the certificate lacks: a parameter exponent (`Cert.unnumbered`), a noise
    source's draw and the trained scales, a stream's two changes. A missing variable is a term the rows never bound, or
    an exponent read as frozen or zero. -/
def lacking (c : Cert) (forwardOnly := frozenPoint c) : List Rejection :=
  (c.unnumbered.eraseDups.map fun v => ⟨"missing variable", s!"the graph's exponent {v} is no variable"⟩) ++
  -- a noise source: its channel's rows are not rebuilt, and its draw and every trained scale are variables
  (c.ops.flatMap fun g => g.noise.elim [] fun ch =>
    ⟨"noise channel", s!"{g.out} injects {ch}, whose rows the checker does not rebuild"⟩ ::
      ((("N" ++ ch, g.stream.getD g.out) :: c.ops.map fun o => ("T", o.out)).filter fun (k, o) =>
        (varOf c k o).isNone).map fun (k, o) => ⟨"missing variable", s!"the graph's exponent {k}[{o}] is no variable"⟩) ++
  if forwardOnly then [] else c.ops.flatMap fun g => ["Sprop", "S"].filterMap fun kind =>
    if g.stream.all fun s => (varOf c kind s).isSome then Option.none
    else some ⟨"missing variable", s!"the stream of {g.out} has no variable {kind}"⟩

/-- The forward scales and changes (outside a stream) the certificate lacks, by its calls (`absentKind`). -/
def absent (c : Cert) (rs : List Replay) (forwardOnly := frozenPoint c) : List Rejection :=
  if forwardOnly then
    let index := nameIndex c.vars.toList.zipIdx
    c.ops.filterMap fun g => if (index ("F", g.out)).isSome then none
      else some ⟨"missing variable", s!"no forward bound for {g.out}"⟩
  else c.ops.zipIdx.flatMap fun (g, j) =>
    ("F" :: if g.stream.isSome then [] else ["Dshared", "Dlocal", "Dprop", "Dprop_grown"]).filterMap
      (absentKind c rs j g)

/-- A mapped parameter's step bound `mu ≤ 0` (none for a frozen one). -/
def mappedEntries (c : Cert) (g : GOp) : List Entry :=
  g.param.toList.flatMap fun p =>
    ((varOf c "mu" p).map fun i => .ok (s!"the step bound of mapped {p}", ⟨[(i, 1)], 0⟩)).toList

/-- Why op `g`'s rows are not rebuilt (`none`: they are). -/
def refusedOp (c : Cert) (g : GOp) : Option Rejection :=
  if g.unit && !c.accepts "unit tensor" then
    some ⟨"unit tensor",
      s!"{g.out} is exactly unit at init: its rows read its exact scale, not rebuilt by the checker"⟩
  else if (c.cut g.out).split && !c.accepts "split reads" then
    some ⟨"split reads",
      s!"{g.out}'s forward reads are split (own rows, write means): not rebuilt by the checker"⟩
  else if !c.acceptsDecided "copy deviations" && Protocol.str g.fields "copy_axis" "-" != "-" then
    some ⟨"copy deviations",
      s!"{g.out}'s copy deviations are decided by the engine (solve's flows): no core fact checker"⟩
  else Option.none

end TensorEngine.Core.Cert
