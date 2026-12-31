/- A derivation certificate's checker (`tensor_engine/certificate.py` emits it, `Core/CertData.lean` binds its lines,
   `Core/Attained.lean` reads its claims' attainment, `Core/Verdict.lean` decides each coefficient).

   The bound graph, assumptions and generated rules are trusted. Replays justify listed rows; the core also
   rebuilds the recipe rows and checks feasibility. `Proofs/Core/Cert.lean` proves maximality holding justified pins;
   the replay link to substitution (`Proofs/Core/Replay.lean`) is not proved, nor that the parts a lower replay drops
   (`Expr.dropOver`, `Expr.dropRoles`) are summands of the change it reads (`Proofs/Core/Carries.lean` proves what the
   x* comparison gives). Lean core only. -/
import TensorEngine.Core.Attained
import TensorEngine.Core.Carries
import TensorEngine.Core.Credit
import TensorEngine.Core.Divisor
import TensorEngine.Core.Verdict
import TensorEngine.Generated.Desiderata
import TensorEngine.Rules.Model

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Solver

/-! ### Replay -/

def regime : Expr → Bool
  | .regime .. => true
  | _ => false

/-- The regime reads on the rule's effect spine. Reject any untracked read. -/
def spineRegimes : Expr → Option (List (Expr × Expr × Bool × String))
  | .seq a b => do pure ((← spineRegimes a) ++ (← spineRegimes b))
  | .regime x g s w => if x.has regime || g.has regime then none else some [(x, g, s, w)]
  | e => if e.has regime then none else some []

private def coverage (why : String) : Rejection := ⟨"desideratum coverage", why⟩

/-- Resolve concrete and named operands alike, before substituting exact scales. -/
def regimeSlot (op : OpInfo) : Expr → Checked (String × Option Nat)
  | .input i => pure (toString i, some i)
  | .item .input (some n) => do
    let some i := op.slots.findIdx? (· == n) | throw (Rejection.other s!"no input {n}")
    pure (n, some i)
  | .var .sigma | .var .grown => pure ("param", Option.none)
  | _ => throw (coverage "a regime read of neither an input nor a parameter")

def enforcedRead (op : OpInfo) (key : String) (saturates : Bool) : Bool :=
  saturates || Generated.desideratumReads.contains (op.kind, key)

/-- Only saturating or explicitly required reads count. -/
def regimeReads (axis : String) (env : Env) (e : Expr) : Checked (List RegimeRead) := do
  let some reads := spineRegimes e | throw (coverage "a regime read off its rule's effect spine")
  let reads : List (Option RegimeRead) ← reads.mapM fun (x, g, saturates, what) => do
    let (key, input) ← regimeSlot env.op x
    if !enforcedRead env.op key saturates then return Option.none
    let [t] ← ((eval env g).run' {}).mapError .other | throw (coverage "a regime gain is not one term")
    let some r := termRow axis t [] | throw (Rejection.other s!"a regime gain is not along {axis}")
    if !r.form.isEmpty then throw (coverage "a regime gain reads an unknown")
    pure (some (⟨input, -r.bound, what⟩ : RegimeRead))
  pure (reads.filterMap id)

/-- `e` over-states a read and emits nothing: a `cat` part `Expr.dropOver` drops. -/
def overPart (env : Env) (own : Own) (e : Expr) : Bool :=
  !(e.minimumReads.overstated env own).isEmpty && !e.has Expr.routes

/-- `e` with each over-stated `cat` part dropped (`overPart`), through monotone positions only (the result, a `let`
    body, a `cat`; `eval` of a `cat` appends): what is left gives a sublist of `e`'s terms (trusted, unproved), so a
    lower-bound row may read them. A part elsewhere is not dropped, and its replay is refused (`boundRead`). -/
def _root_.TensorEngine.Rules.Expr.dropOver (env : Env) (own : Own) : Expr → Expr
  | .letE n a b => .letE n a (b.dropOver env own)
  | .cat a b =>
    .cat (if overPart env own a then .none else a.dropOver env own)
      (if overPart env own b then .none else b.dropOver env own)
  | e => e

/-- There are routes, all of them in `gone`. -/
def allGone (gone rs : List String) : Bool := !rs.isEmpty && rs.all gone.contains

/-- `e` has routes, all of them in `gone`. -/
def Routing.covers (rt : Routing) (gone : List String) (lets : List (String × List String)) (e : Expr) : Bool :=
  allGone gone (directRoutes rt lets e)

/-- Parts `i` on of an acting rule, each dropped (`none`) whose routes are all in `gone`. -/
def dropParts (rt : Routing) (gone : List String) (lets : List (String × List String)) (init grown : List Nat)
    (toInit toGrown : Option String) (i : Nat) : Parts → Parts
  | .nil => .nil
  | .cons e rest =>
    .cons (if allGone gone (routeTo (partTarget init grown toInit toGrown i) (directRoutes rt lets e)) then .none else e)
      (dropParts rt gone lets init grown toInit toGrown (i + 1) rest)

/-- A claim read with arguments without the terms whose roles, times `mult` (what it is multiplied by), are all in
    `gone`; through a `sum`, each side times the other's roles (trusted, unproved, as `dropOver`'s). -/
def _root_.TensorEngine.Rules.Expr.dropSlots (rt : Routing) (gone : List String)
    (lets : List (String × List String)) (mult : List String) : Expr → Expr
  | .claim c args present =>
    let slots := claimSlots c (argRoutes rt lets args) present
    let gone? := fun i => (slots.filter (·.1 == i)).any fun (_, rs) =>
      allGone gone (rs.flatMap fun x => mult.map (joinRoles x))
    .claim { c with terms := (c.terms.zipIdx.filter fun (_, i) => !gone? i).map (·.1) } args present
  | .sum a b =>
    let cross := fun (e : Expr) => (directRoutes rt lets e).flatMap fun x => mult.map (joinRoles x)
    .sum (a.dropSlots rt gone lets (cross b)) (b.dropSlots rt gone lets (cross a))
  | e => e

/-- `e` with each part whose routes are all in `gone` (`Routing.gains`: the roles the attainment table names) dropped,
    through the positions where the rule's result is the sum of its terms (the result, a `let` body, a `cat`, an
    acting rule's parts, an emission ahead of it; a claim's terms in a `sum`, `Expr.dropSlots`): a lower replay of a
    change reads what is left, where the dropped terms are summands of it (trusted, unproved, as `dropOver`'s). -/
def _root_.TensorEngine.Rules.Expr.dropRoles (rt : Routing) (gone : List String) :
    List (String × List String) → Expr → Expr
  | lets, .letE n a b => .letE n a (b.dropRoles rt gone ((n, directRoutes rt lets a) :: lets))
  | lets, .seq (.emit ch a) b =>
    .seq (if rt.covers gone lets (.emit ch a) then .none else .emit ch a) (b.dropRoles rt gone lets)
  | lets, .seq a b => .seq a (b.dropRoles rt gone lets)
  | lets, .cat a b =>
    .cat (if rt.covers gone lets a then .none else a.dropRoles rt gone lets)
      (if rt.covers gone lets b then .none else b.dropRoles rt gone lets)
  | lets, .acting parts init grown dec =>
    let (toInit, toGrown) := actingRoutes rt.channel dec
    .acting (dropParts rt gone lets init grown toInit toGrown 0 parts) init grown dec
  | lets, e@(.sum ..) => e.dropSlots rt gone lets ["1"]
  | lets, e@(.claim ..) => e.dropSlots rt gone lets ["1"]
  | _, e => e

/-- Every route of `e` is known and none is in `gone`. -/
def Expr.avoids (rt : Routing) (gone : List String) (e : Expr) : Bool :=
  (directRoutes rt [] e).all fun r => !r.contains '?' && !gone.contains r

/-- The value of `x` at the certificate's point (`none`: not along the axis). -/
def Cert.valueAt (c : Cert) (x : Exp) : Option Rat :=
  (termRow c.axis x []).map fun r => Solver.eval r.form c.lp.at - r.bound

/-- Each term's value at x*, the lesser of its pair, tagged with its channel. -/
def Cert.taggedValues (c : Cert) (ts : List (String × (Exp × Exp))) : Option (List (String × Rat)) :=
  ts.mapM fun (ch, (a, b)) => do
    let (x, y) := (← c.valueAt a, ← c.valueAt b)
    pure (ch, if x ≤ y then x else y)

/-- A grown part's emissions also count as forward terms (`Rules.withEmits`). -/
def pairedRuns (runs : List (Env × Expr)) : Except String (List (Exp × Exp)) :=
  runs.zipIdx.flatMapM fun ((env, e), i) => do
    let (ts, eff) ← (pairedTerms env e).run {}
    pure (if i == 0 then ts else ts ++ eff.emits.map fun (_, t) => (t, t))

/-- The init scales at x* of tables that must tie (`Overlap.Decision.tied`), each `name scale`, none where they are all
    equal. -/
def untied (c : Cert) (tables : List String) : Option (List String) :=
  let xs := tables.map fun p => (varOf c "sigma" p).map c.lp.at
  let equal := match xs with
    | some x :: rest => rest.all (· == some x)
    | _ => tables.isEmpty
  if equal then none else some (tables.zip xs |>.map fun (p, x) => s!"{p} {(x.map toString).getD "missing"}")

/-- A lower change replay's reading on its attained roles only: the expressions with the parts of the roles no attained
    row covers dropped (`Expr.dropRoles`), those roles, and the terms and effects left. It reads the change terms as
    not anticorrelated (so the change is at least each kept term, stated for the op, not decided), needs every route of
    what is left known (`Expr.avoids`) and the kept terms in the full replay, nonempty, carrying the peak of each
    channel they have a term in (`carries`). `kept` is a single run: a delta call has one, whose emissions are
    re-read from it. -/
def lowerReplay (c : Cert) (g : GOp) (rt : Routing) (channel : String) (kept : List (Env × Expr)) (read : List String)
    (terms : List (Exp × Exp)) (eff : Effects) :
    Option (List (Env × Expr) × List String × List (Exp × Exp) × Effects) := do
  guard (c.premised g.out Generated.noncancellingChange)
  let gone ← unattainedRoles c g "delta" read Option.none rt.unchanged
  guard (!gone.isEmpty)
  let rg := { rt with gains := true }
  let es := kept.map fun (env, e) => (env, e.dropRoles rg gone [])
  let table ← read.eraseDups.mapM fun cl => do
    pure (cl, ((← attainment c g "delta" cl Option.none rt.unchanged).1.map (·.role)))
  guard (es.all fun (_, e) => Expr.avoids { rg with attained := some table } gone e)
  let [(env, e)] := es | Option.none
  let (ts', eff') ← ((pairedTerms env e).run {}).toOption
  let tag := fun (ts : List (Exp × Exp)) (eff : Effects) =>
    ts.map (channel, ·) ++ eff.emits.map fun (ch, t) => (ch, (t, t))
  guard (carries (← c.taggedValues (tag terms eff)) (← c.taggedValues (tag ts' eff')))
  pure (es, gone, ts', eff')

/-- The first of a lower replay's `conditions` (`lowerConditions`) not stated for op `g` (`none`: all are). -/
def lowerUnmet (c : Cert) (g : GOp) (conditions : List String) : Option String :=
  conditions.find? (!conditionStated c [g.out] ·)

def pairMoments : String := "contraction forward moments"

/-- The joined feature volume, not the size of the parity classes. -/
def pairVolume (d : Overlap.Data) : Option Exp := do
  let [some (.queries qa), some (.keys ka)] := d.roles | none
  guard (!qa.isEmpty && qa == ka)
  let sizes ← qa.mapM (d.sizes[·]?)
  return sizes.foldl (· + ·) Exp.one

/-- Block flips alone allow cancellation. A conditional isotropic moment **after**
    the transforms, and the core's product law, give both sides for the forward
    dot product. Check the actual term and that this reading keeps that premise;
    no change witness, alternative moment law or backward coherence follows. -/
def pairWitness (c : Cert) (j : Nat) (g : GOp) (claims : List String)
    (xs : List Exp) (factor : Option Exp) (ts : List (Exp × Exp)) : Bool :=
  match xs, factor, pairVolume g.overlap with
  | [x,y], some f, some d =>
    let e := f + x + y + d.smul (1/2)
    ts == [(e,e)] && c.product.getD j false && c.premised g.out pairMoments &&
      (restsOn c j .forward claims).any fun (cl, p) =>
        p == pairMoments && (claimRests c j claims).contains (cl, productPremise)
  | _, _, _ => false

def blocksWitness (c : Cert) (k : Nat) (call : Call) (g : GOp) (claims : List String)
    (xs : List Exp) (factor : Option Exp) (ts : List (Exp × Exp)) (ordinary : Bool) : Bool :=
  c.coreUpperOnly call.op && !(ordinary && call.fn == "forward" && (c.coreAverage call.op).isNone &&
    recipeCall c "F" call.op "forward" k && pairWitness c call.op g claims xs factor ts)

/-- Call `k`'s replay; with `exact`, rerun at those input scales (its inputs' exact forms) in place of its own; with
    `lower`, at the op's share none (`Own.lower`): its terms then bound a lower-bound row (`Proofs/Core/Share.lean`,
    `lower_share_le`), so it refuses an over-stated read (`boundRead`). -/
def replay (c : Cert) (k : Nat) (call : Call) (exact : Option (List Exp) := Option.none) (lower : Bool := false) :
    Replay := do
  let (g, f, own) ← fieldsOf c k call
  let own := { own with lower }
  if let some why ← (unboundKey c g call.fn f).mapError .other then throw (Rejection.other why)
  let f := (exact.map (withInputs f)).getD f
  if let some (key, how) := decidedFields.find? fun (key, _) =>
      !c.acceptsDecided key && (call.fields.lookup key).any (· != "-")
  then throw (Rejection.mk key s!"call {k} sets {key} ({how}), decided by the engine: no core fact checker")
  let op ← (Protocol.opInfo f).mapError .other
  let ctx ← (Protocol.context f).mapError .other
  let a := c.withRanks (c.withStructures ctx.assumptions)
  let a := if lower then { a with propagation.shares := (op.outputName, Option.none) :: a.propagation.shares } else a
  -- an op whose init coherence the core decides reads its sums CLT: an empty entry ahead of the engine's
  let a := if own.coherent then { a with initCoherent := a.initCoherent.map ((op.outputName, []) :: ·) } else a
  -- an op whose score-value overlap the core decides reads the core's value in place of the engine's, where a sum's
  -- tables share one init scale
  if let some scales := (c.coreOverlap call.op).bind fun d => untied c d.tied then
    throw (Rejection.mk "across overlap"
      s!"the summed lookups' init scales ({", ".intercalate scales}) differ at x*, so their shares are not all Theta(1)")
  let (op, a) : OpInfo × Assumptions := match c.coreOverlap call.op with
    | some d => ({ op with meanCollision := d.collision },
        { a with acrossOverlaps :=
            a.acrossOverlaps.filter (·.1 != op.outputName) ++ d.overlap.toList.map (op.outputName, ·) })
    | Option.none => (op, a)
  -- the moment law the core shows here (`Cert.moment`) picks the forward of a sum or product (`defn.rules._moment_read`)
  let ctx := { ctx with assumptions := a, moment := (c.moment call.op).getD "" }
  let own := { own with averaged := c.averagePremised g a }
  let xs ← (Protocol.list f "xs").mapError .other
  let p ← (Protocol.params f).mapError .other
  let missing := s!"no {call.fn} rule for {op.kind}"
  -- what runs: the executor (`forward` / `delta`), and the rule expressions it evaluates in their environments
  -- (`RuleSet.runForward` / `runDelta`; a pretrained weight's forward also runs its grown part's delta, `grownRun`)
  let (run, runs) : RuleM (List Exp) × List (Env × Expr) ← match call.fn with
    | "forward" => do
      let rs ← (Gen.forwardRules op.kind).elim (throw (Rejection.other missing)) pure
      let grown := match grownRun p ctx, Gen.deltaRules op.kind with
        | some (live, shared), some ds =>
          [(({ op, xs, dxs := xs.map fun _ => Option.none, p := some live, ctx := shared } : Env), ds.delta)]
        | _, _ => []
      pure (forward op xs p ctx, (({ op, xs, p, ctx } : Env), rs.forward) :: grown)
    | "delta" => do
      let rs ← (Gen.deltaRules op.kind).elim (throw (Rejection.other missing)) pure
      let dxs ← (Protocol.optList f "dxs").mapError .other
      pure (delta op xs dxs p ctx, [(({ op, xs, dxs, p, ctx } : Env), rs.delta)])
    | fn => throw (Rejection.other s!"unknown rule call '{fn}'")
  let spec := runs.mapM fun (r : Env × Expr) => r.2.specialize r.1 own []
  let result ← ((spec.run ([], [])).run.run' {}).mapError .other
  let (taken, chosen, branches) ← result.mapError (Rejection.mk "symbolic branch")
  if !taken.all (·.linear []) then
    throw (Rejection.mk "symbolic branch" s!"the {call.fn} rule of {op.kind} compares an unknown (a symbolic branch)")
  -- a rule's result is its terms: a monotone position (`Expr.decided`)
  let reads := chosen ++ (runs.zip taken).flatMap fun ((env, _), e) => e.minimumReads.decided env own true
  if let some item := reads.find? fun item => !c.acceptsDecided (label item) then
    throw (Rejection.mk (label item)
      s!"the {call.fn} rule of {op.kind} reads {item}, decided by the engine: no core fact checker")
  -- a branch read above its limit on its stated premise rests on it (`Cert.floorPremised`)
  let floor := if own.floorPremised && taken.any (·.has Expr.isFloorRead) then [floorReading op.floorBound] else []
  let body := (runs.zip taken).flatMap fun ((env, _), e) => e.claims.map (env, ·)
  let unresolved := Rejection.other s!"call {k} cannot resolve a gain helper's claims"
  let some names := replayClaims (body ++ branches) | throw unresolved
  -- a depth reading rests on its premise (`Core/DepthTie.lean`)
  let depth := DepthTie.readings ((runs.zip taken).map fun ((env, _), e) => (env, e))
  let claims := (names ++ floor ++ depth ++ if own.averaged then [averagedReading] else []).eraseDups
  let some used := (runs.zip taken).flatMapM (fun ((env, _), e) => (usedExpr env [] e).all) | throw unresolved
  -- the lower reading (share none) under-states: not an over-statement
  let over := { own with lower := false }
  -- a `lower` replay with an over-stated part keeps only the terms of its parts that over-state nothing (`dropOver`)
  let drops := lower && (runs.zip taken).any fun ((env, _), e) =>
    !(e.minimumReads.overstated env over).isEmpty
  let kept := (runs.zip taken).map fun ((env, _), e) => (env, if drops then e.dropOver env over else e)
  match run.run {} with
  | .ok (ts, eff) =>
    let terms ← if drops || taken.any (·.has fun | .saturate .. => true | _ => false) then
        (pairedRuns kept).mapError .other
      else pure (ts.map fun t => (t, t))
    let blocked := blocksWitness c k call g claims xs ctx.factor terms
      (exact.isNone && !lower && eff.emits.isEmpty)
    -- an operand with no change in this call has none of the terms that read it
    let rt : Routing :=
      { g, channel := ctx.channel,
        unchanged := if call.fn == "delta" then
          let dxs := (Protocol.optList f "dxs").toOption.getD []
          (List.range dxs.length).filter fun i => (dxs[i]?).any (·.isNone)
        else [] }
    let read := (branchClaims branches ++ used).eraseDups
    let channel := if call.fn == "forward" then "forward" else ctx.channel
    let full := if blocked then Option.none else witnesses c rt call.fn taken read
    -- a lower change replay the full reading does not attain reads its attained roles only (`lowerReplay`)
    let lowered := if lower && call.fn == "delta" && !blocked && full.isNone then
        lowerReplay c g rt channel kept read terms eff else Option.none
    let (exprs, skip, terms, eff) : List Expr × List String × List (Exp × Exp) × Effects := match lowered with
      | some (es, gone, ts', eff') => (es.map (·.2), gone, ts', eff')
      | Option.none => (taken, [], terms, eff)
    let read ← match lowered with
      | some (es, _, _, _) =>
        let some low := es.flatMapM (fun (env, e) => (usedExpr env [] e).all) | throw unresolved
        pure (branchClaims branches ++ low).eraseDups
      | Option.none => pure read
    -- a lower replay's reads rest on the conditions of the lower credit rows of the claims it reads, each stated for
    -- this op (`lowerConditions`); a replay missing one is unattained
    let conditions := if lower then ((lowerConditions.filter (read.contains ·.1)).map (·.2)).eraseDups else []
    let unmet := lowerUnmet c g conditions
    let stated := unmet.isNone
    let conditions := if stated then conditions else []
    let extra := if lowered.isSome then (Generated.noncancellingChange :: conditions).eraseDups else conditions
    let witness := (if lowered.isNone then full else (witnesses c rt call.fn exprs read Option.none skip)).bind fun ps =>
      if stated then some (ps ++ extra) else Option.none
    let regimes ← (runs.zip taken).flatMapM fun ((env, _), e) => regimeReads c.axis env e
    let used := (read ++ floor ++ depth ++ if own.averaged then [averagedReading] else []).eraseDups
    let rp : Replayed :=
      { op := call.op, channel, terms,
        effects := eff, claims, used, frag := runs.all (·.2.substFrag),
        attained := witness.isSome, premises := witness.getD [],
        -- the upper claims a lower replay reads are shown attained only on its lower conditions, as its witness
        upperOn := if blocked then Except.error "a CLT reading over blocks is an upper bound only"
          else if let some cond := unmet then Except.error s!"the lower condition {cond} is not stated" else do
          let direct ← (directPremises c rt call.fn Option.none exprs).mapError
            (s!"{·}'s reading is not shown attained")
          let claims ← read.flatMapM fun cl =>
            (attainedAt c g call.fn cl Option.none rt.unchanged skip).elim
              (Except.error s!"{cl}'s reading is not shown attained") Except.ok
          pure (direct ++ claims ++ extra).eraseDups,
        regimes,
        over := (kept.flatMap fun (env, e) => e.minimumReads.overstated env over).eraseDups,
        dropped := drops || lowered.isSome }
    -- a `lower` replay's terms bound a lower-bound row: an over-stated read not dropped is refused unless accepted
    if let some why := if lower then boundRead c rp else Option.none then throw (why.prefixed s!"call {k} ")
    pure rp
  | .error e => throw (Rejection.other s!"the rule model refused the call: {e}")

/-! ### Desideratum coverage

A covered non-lazy op imposes one full alternative for each forward term. A miss at an
uncovered op needs the tensor's premise. Regime reads require forward witnesses or their own premises. -/

/-- A member contributes imposed rows, or uses its own premise. Roots are attained forward witnesses. -/
structure Assessment where
  rows : List Entry := []
  assumed : List Source := []
  roots : List String := []

def fallback (c : Cert) (name : String) (rows : List Entry) (used : List String := []) : Assessment :=
  let ps := if rows.any (·.toOption.isSome) then used.map fun premise => { premise } else []
  if rows.any (·.toOption.isNone) && statedMember c name then
    { rows := rows.filter (·.toOption.isSome), assumed := { premise := name } :: ps }
  else
    { assumed := ps, rows := rows.map fun r => r.mapError fun e =>
        { e with text := s!"{e.text}; needs {name}, not stated or decided" } }

def exactInput (known : List (String × Exact)) (t : String) : Exact :=
  (known.lookup t).getD (pure (some ([Exp.one], [])))

/-- Every choice of one form per input: at each point the inputs' scales are one of these. -/
def choices : List (List Exp) → List (List Exp)
  | [] => [[]]
  | xs :: rest => xs.flatMap fun x => (choices rest).map (x :: ·)

/-- When all operands have exact scales, each choice of their forms and the evidence needed to substitute them. -/
def inputExacts (known : List (String × Exact)) (g : GOp) : Checked (Option (List (List Exp) × List String)) := do
  let some inputs := (← g.ins.mapM (exactInput known)).mapM id | return Option.none
  pure (some (choices (inputs.map (·.1)), (inputs.flatMap (·.2)).eraseDups))

/-- The exact-input reruns must themselves be attained, never just a divisor assumption. One form at every choice
    of an op that adds nothing; an average the core decides from both sides (`Cert.coreAverage`), its values' scale; or
    a sum of uncorrelated addends (`Cert.uncorrelatedSum`), whose square is its terms' squares summed, so its scale is
    their largest (each term grows with its input, so a choice below the true one adds no larger term). Trusted: the
    average's Gram law and that input 1 is its values (`Core/Overlap.lean`). -/
def exactOf (c : Cert) (known : List (String × Exact)) (j : Nat) (g : GOp) : Exact := do
  if let some i := g.passes then
    -- it equals its input at init (`GOp.passes`): the input's exact scale, no replay; its parameter has no init scale
    if !g.zero && !g.split && g.param.any (fun p => !c.vars.contains ("sigma", p)) then
      return ← (g.ins[i]?).elim (pure Option.none) (exactInput known)
  -- an average decided from both sides has its values' scale (`Overlap.averageAt`): the values' exact scale, no replay
  if c.coreAverage j == some true && !g.split && !(g.node c).zero then
    return ← (g.overlap.valueInput g.ins).elim (pure Option.none) (exactInput known)
  let some (choices, ps) ← inputExacts known g | return Option.none
  if g.split || (g.node c).zero then return Option.none
  let some k := (recipeCalls c "F" j "forward").head? |
    throw (Rejection.other s!"no forward call of {g.out} reads its inputs at their forward scales")
  let some call := c.calls[k]? | throw (Rejection.other s!"no call {k}")
  let outs ← choices.mapM fun xs => do
    let rp ← (replay c k call (some xs)).mapError (·.prefixed s!"call {k} at its inputs' exact scales: ")
    if (boundRead c rp).isSome || !rp.attained then return Option.none
    let rests := forwardRests c g rp
    if (unstated c j rests).isSome then return Option.none
    pure (some ((← affine rp.terms).eraseDups, rests.map (·.2)))
  let some outs := outs.mapM id | return Option.none
  let terms := (outs.flatMap (·.1)).eraseDups
  -- a sum's terms may cancel (x - x) unless its addends are uncorrelated
  if terms.isEmpty || ((g.joins || terms.length > 1) && !c.uncorrelatedSum j g) then return Option.none
  pure (some (terms, (ps ++ outs.flatMap (·.2)).eraseDups))

/-- Each op output's exact scale, in graph order. -/
def exacts (c : Cert) : List (String × Exact) :=
  (List.range c.ops.length).foldl (init := []) fun known j => match c.ops[j]? with
    | some g => known ++ [(g.out, exactOf c known j g)]
    | Option.none => known

/-- Op `j`'s terms in `channels` from its recipe calls in each change channel, each rerun at its inputs' exact scales
    `xs` where given (a remaining divisor read is refused); with `lower`, each replayed at its
    op's share none (`replay`'s `lower`: terms at most the ones at any share); a replay that dropped a part is kept
    with the reruns (`uncovered` refuses it). -/
def changeTerms (c : Cert) (rs : List Replay) (j : Nat) (g : GOp) (channels : List String) (xs : Option (List Exp))
    (lower : Bool) : Checked (List (Exp × Exp) × List Replayed) := do
  let terms ← (callChannels "D").mapM fun ch => do
    let ks := recipeCalls c ("D" ++ ch) j ch
    if ks.isEmpty && (varOf c ("D" ++ ch) g.out).isSome then
      throw (Rejection.other s!"no call of {g.out} in channel {ch} reads its inputs as its change rows do")
    (·.flatten) <$> ks.mapM fun k => do
      let some call := c.calls[k]? | throw (Rejection.other s!"no call {k}")
      let rp ← match (if lower then replay c k call Option.none true else rs.getD k (.error (.other ""))) with
        | .ok rp => pure rp
        | .error e => throw (e.prefixed s!"call {k}: ")
      let raw := inChannels channels rp
      if !lower then return [(raw, [])]
      let rr ← match xs with
        | some xs => (replay c k call (some xs) true).mapError (·.prefixed s!"call {k} at its inputs' exact scales: ")
        | Option.none => pure rp
      let kept := inChannels channels rr
      if kept.any (fun (l, b) => (negativeF c l).isSome || (negativeF c b).isSome ||
          (l != b && (unknowns (l ++ b)).any fun v => (c.vars[v]?).any (·.1 == "F"))) then
        throw (Rejection.mk "desideratum coverage"
          s!"the non-lazy desideratum covers {g.out} through call {k} without exact divisor inputs")
      pure [(kept, if xs.isSome || rr.dropped then [rr] else [])]
  let runs := terms.flatten
  pure ((runs.flatMap (·.1)).eraseDups, runs.flatMap (·.2))

/-- What the non-laziness desideratum reads of op `j` (`ex`: the exact scales), one per choice of its inputs' forms:
    the true scales are one choice at each point, so every choice's rows are imposed. -/
def lazyData (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (j : Nat) (g : GOp) : Checked (List Lazy) := do
  let inputs ← inputExacts ex g
  -- every call of the op at its inputs' forward variables (those at other points are the reruns' to rebuild)
  let calls := (List.range c.calls.size).filter fun k => (c.calls[k]?).any fun call => call.op == j &&
    match fieldsOf c k call with
    | .ok (g, f, _) => match unboundKey c g call.fn f with
      | .ok none => true
      | _ => false
    | .error _ => true
  let exact ← exactInput ex g.out
  let (forward, sources) ← match exact with
    | some (es, _) => pure ([es], [])
    | Option.none => List.unzip <$> (recipeCalls c "F" j "forward").mapM fun k =>
        match rs.getD k (.error (.other s!"no call {k}")) with
        | .ok rp => do
          let ts ← affine rp.terms
          if let some v := ts.findSome? (negativeF c) then
            throw (Rejection.mk "negative read"
              s!"call {k} reads variable {v} negatively (the engine reads its divisor)")
          pure (ts, (k, rp))
        | .error e => throw (e.prefixed s!"call {k}: ")
  let forward := forward.flatten
  if forward.isEmpty then throw (Rejection.other s!"{g.out} has no forward term")
  let xss := (inputs.map fun (cs, _) => cs.map some).getD [Option.none]
  xss.mapM fun xs => do
    let exactRuns ← match xs with
      | some xs => if g.split then pure [] else (recipeCalls c "F" j "forward").mapM fun k => match c.calls[k]? with
        | some call => (replay c k call (some xs)).map (k, ·) |>.mapError
          fun e => e.prefixed s!"call {k} at its inputs' exact scales: "
        | Option.none => throw (Rejection.other s!"no call {k}")
      | Option.none => pure []
    -- the row bounds the own change below by the forward terms: none may over-state (`boundRead`)
    if let some (k, why) := (exactRuns ++ sources).findSome? fun (k, rp) => (boundRead c rp).map (k, ·) then
      throw (why.prefixed s!"call {k} ")
    let (own, reruns) ← changeTerms c rs j g ["shared", "local"] xs true
    let exactPremises := if own.isEmpty then [] else
      (exact.map (·.2)).getD ((inputs.map (·.2)).getD [])
    pure { forward := forward.eraseDups, own, calls, reruns := exactRuns.map (·.2) ++ reruns, exactPremises }

/-- No own change and no inherited or potentially carried change. -/
def noChange (c : Cert) (rs : List Replay) (j : Nat) (g : GOp) (l : Lazy) : Checked Unit := do
  let (inherited, _) ← changeTerms c rs j g ["prop", "prop_grown"] Option.none false
  if !inherited.isEmpty || c.ops.any (·.stream.isSome) then
    throw (Rejection.mk "desideratum coverage"
      s!"the non-lazy desideratum covers {g.out} through its inherited change only (inherited and carried terms)")
  pure ()

def lazyOf (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (j : Nat) (g : GOp) :
    Checked (List Lazy) := do
  if failedHere c (nonLazyPremise g) then throw (Rejection.mk "recipe row" s!"{nonLazyPremise g} failed on this solve")
  let ls ← lazyData c rs ex j g
  for l in ls do
    -- an empty change with a dropped part is a lower bound, not no change: `uncovered` leaves the op a gap
    if l.own.isEmpty && !l.reruns.any (·.dropped) then noChange c rs j g l
  pure ls

/-- Each op's `lazyOf`, by index. -/
def lazyTable (c : Cert) (rs : List Replay) (ex : List (String × Exact)) : Array (Checked (List Lazy)) :=
  (c.ops.mapIdx (lazyOf c rs ex)).toArray

/-- The table at the exact scales, built on its first lazy read; a settle and a report each share one. -/
def lazyThunk (c : Cert) (rs : List Replay) : Thunk (Array (Checked (List Lazy))) :=
  Thunk.mk fun _ => lazyTable c rs (exacts c)

/-- `lazyOf c rs (exacts c)` read from its table `t` at an op (`tableRead_eq`: the same at every op). -/
def tableRead (c : Cert) (rs : List Replay) (t : Thunk (Array (Checked (List Lazy)))) : LazyRead :=
  fun _ j g => match t.get[j]? with
    | some ls => ls
    | Option.none => lazyOf c rs (exacts c) j g

/-- The op outputs shown covered by the non-laziness desideratum, where the derivation enables it. -/
def covered (c : Cert) (rs : List Replay) : List String :=
  let ex := exacts c
  if !((Protocol.str c.assume "ds" "-").splitOn "|").contains "non_lazy" then [] else
    (List.range c.ops.length).filterMap fun j => (c.ops[j]?).bind fun g => match lazyOf c rs ex j g with
      | .ok ls => if ls.all fun l => (uncovered c rs g l).isNone then some g.out else Option.none
      | .error _ => Option.none

/-- An uncovered member may assume a gap, never a missed row of a covered op. -/
def lazyAssessment (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (j : Nat) (g : GOp) : Assessment :=
  match lazyOf c rs ex j g with
  | .error e => fallback c (nonLazyPremise g) [.error (e.prefixed s!"{g.out}'s non-lazy row: ")]
  | .ok ls =>
    let why := ls.findSome? (uncovered c rs g)
    let rows := ls.flatMap fun l => (lazyRows c g l).flatMap (lazyChoice c g why (l.reruns.any (·.dropped)))
    let exactPremises := (ls.flatMap (·.exactPremises)).eraseDups
    if why.isNone then
      { rows, assumed := (exactPremises.map fun premise => { premise }) ++
          (ls.flatMap fun l => (ownPaths c l).getD []).eraseDups }
    else fallback c (nonLazyPremise g) rows exactPremises

/-- No forward scale used here may depend on a divisor attainment premise, even transitively. -/
def witnessed (c : Cert) (rs : List Replay) : List Replay :=
  rs.map fun r => do
    let rp ← r
    if !rp.attained || (c.ops[rp.op]?).all (fun g => (g.node c).zero) then
      throw (Rejection.mk "desideratum coverage" "forward scale not attained without a divisor premise")
    pure rp

def RegimeRead.tensor (g : GOp) (r : RegimeRead) : Option String :=
  match r.input with
  | some i => g.ins[i]?
  | none => g.param

def regimePremise (g : GOp) (r : RegimeRead) (t : String) : String :=
  let slot := r.input.elim "parameter" fun i => s!"input {i}"
  memberName "nondegenerate" s!"{Protocol.pctEncode t} ({slot}, {Protocol.pctEncode r.what}) at {g.out}"

def regimeScale (c : Cert) (ss : Scales) (r : RegimeRead) (t : String) : Option Rat :=
  if r.input.isNone then (varOf c "sigma" t).map c.lp.at
  else if produced c t then (ss.lookup t).bind Except.toOption
  else some 0

def producerOf (c : Cert) (t : String) : Option (Nat × GOp) :=
  (List.range c.ops.length).findSome? fun j => (c.ops[j]?).bind fun g =>
    if g.out == t then some (j, g) else Option.none

/-- What lower-bounds `t`'s trained scale beside its init forms (accounted structurally, with no semantic lower-bound
    theorem): its producer's attained own change, where the op has
    one choice of input forms and the non-laziness desideratum covers it (`uncovered`); with the premises it rests on. -/
def changeWitness (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (t : String) : List Exp × List String :=
  match producerOf c t with
  | some (j, g) => match lazyData c rs ex j g with
    | .ok [l] => match uncovered c rs g l, affine l.own, ownPaths c l with
      | Option.none, .ok own, some paths => (own, l.exactPremises ++ paths.map (·.premise))
      | _, _, _ => ([], [])
    | _ => ([], [])
  | Option.none => ([], [])

/-- A forward read at a bare operand has that operand's exact forms and its trained change's. Delta reads use the
    point check. -/
def regimeExact (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (rp : Replayed) (r : RegimeRead)
    (t : String) : Exact :=
  if rp.channel != "forward" then pure none
  else if r.input.isSome then do
    let (own, qs) := changeWitness c rs ex t
    pure ((← exactInput ex t).map fun (xs, ps) => (xs ++ own, (ps ++ qs).eraseDups))
  else pure ((varOf c "sigma" t).map fun i => ([[(s!"${i}", 1)]], []))

def nondegenerateRow (c : Cert) (r : RegimeRead) (x : Exp) : Option Row :=
  termRow c.axis (Exp.one.sub (x.add [(c.axis, r.gain)])) []

/-- A trained read can have an exact *init* and a replayed own term but no certified
    gradient path. On the read's own premise, match every rebuilt arm against a
    certificate disjunction and impose a met change row. This does not establish
    search provenance, attainment or permission to split a dual on this choice. -/
def conditionalRow (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (r : RegimeRead)
    (t name : String) (xs : List Exp) (row : Row) : Option Row := do
  guard (decide (row.bound < Solver.eval row.form c.lp.at) && r.input.isSome && statedMember c name)
  let (j, g) ← producerOf c t
  let .ok [l] := lazyData c rs ex j g | none
  guard ((ownPaths c l).isNone && (uncovered c rs g l false).isNone)
  let own ← (affine l.own).toOption
  let initial ← xs.mapM (nondegenerateRow c r)
  let changes ← own.mapM (nondegenerateRow c r)
  guard (changes.all fun a => a.form.all fun (i, _) => c.vars[i]?.any fun (kind, _) => free kind && kind != "M")
  guard (c.disjs.contains (initial ++ changes))
  changes.find? fun a => decide (Solver.eval a.form c.lp.at ≤ a.bound)

/-- Impose a rebuilt arm for an exact read. Otherwise require an attained value at x* or the member premise. -/
def regimeAssessment (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (ss : Scales) (g : GOp)
    (rp : Replayed) (r : RegimeRead) : Assessment :=
  match r.tensor g with
  | none => { rows := [.error (.other s!"missing regime operand at {g.out}")] }
  | some t =>
    if failedHere c (regimePremise g r t) then
      { rows := [.error ⟨"recipe row", s!"{regimePremise g r t} failed on this solve"⟩] }
    else
    let what := s!"the nondegenerate read of {t} at {g.out}"
    match regimeExact c rs ex rp r t with
    | .error e => { rows := [.error (e.prefixed s!"{what}: ")] }
    | .ok (some ([], _)) => { rows := [.error (.other s!"{what}: no exact form")] }
    -- a lower bound on the scale: its largest form at x* (each form is one; the checker's point picks the row)
    | .ok (some (xs, ps)) =>
      let valueAt := fun (x : Exp) => (c.valueAt x).getD 0
      let x := xs.foldl (fun m x => if valueAt x > valueAt m then x else m) (xs.headD Exp.one)
      match nondegenerateRow c r x with
      | some row =>
        let name := regimePremise g r t
        match conditionalRow c rs ex r t name xs row with
        | some alt => { rows := [.ok (what, alt)], assumed := (name :: ps).map fun premise => { premise } }
        | none => { rows := [.ok (what, row)], assumed := ps.map fun premise => { premise } }
      | none => { rows := [.error (.other s!"{what} is not along {c.axis}")] }
    | .ok none =>
      if (regimeScale c ss r t).any (fun q => 0 ≤ q + r.gain) then
        { roots := if r.input.isSome then [t] else [] }
      else fallback c (regimePremise g r t)
        [.error (coverage s!"no attained forward witness for {t} at {g.out} with gain {r.gain}")]

/-- Every recipe forward call, plus the change calls of a rule that declares regime reads there. -/
def regimeCalls (c : Cert) (j : Nat) (g : GOp) : List Nat :=
  recipeCalls c "F" j "forward" ++
    if (Gen.deltaRules (Protocol.str g.fields "kind" "")).any (·.delta.has regime) then
      (callChannels "D").flatMap fun ch => recipeCalls c ("D" ++ ch) j ch
    else []

/-- A declaration may be behind an unresolved branch (e.g. a choice of parameter scales).
    This binds the member's key only. Credit still requires replay at the actual call. -/
def declaresRead (g : GOp) (op : OpInfo) (name : String) : Expr → Bool
  | .regime x _ saturates what => x.has fun leaf =>
    (regimeSlot op leaf).toOption.any fun (key, input) =>
      let r : RegimeRead := ⟨input, 0, what⟩
      enforcedRead op key saturates && (r.tensor g).any fun t => name == regimePremise g r t
  | _ => false

/-- Bind scoped keys to the graph, independently of whether a member needs fallback. -/
def scopedMember (c : Cert) (name : String) : Bool :=
  let ds := (Protocol.str c.assume "ds" "-").splitOn "|"
  c.ops.any fun g =>
    (ds.contains "non_lazy" && g.stream.isNone && name == nonLazyPremise g) ||
      (ds.contains "nondegenerate" && name.endsWith s!" at {g.out}" &&
        (Protocol.opInfo g.fields).toOption.any fun op =>
          (Gen.forwardRules op.kind).any (·.forward.has (declaresRead g op name)) ||
          (Gen.deltaRules op.kind).any (·.delta.has (declaresRead g op name)))

/-- Check both sides, including orphan permits and failures on unused names. -/
def scopedNames (c : Cert) : List String :=
  c.statedOn.map (·.1) ++ c.decided.filterMap fun (n, how) =>
    if how.startsWith "failed:" then some n else none

def memberNames (c : Cert) : List String :=
  (c.stated ++ c.statedAt.map (·.1)).filter fun n =>
    n.startsWith (memberName "non_lazy" "") || n.startsWith (memberName "nondegenerate" "")

def validRecords (c : Cert) : Bool :=
  (memberNames c).all (singleMode c) && (scopedNames c).all fun n =>
    singleMode c n && (scopedRecord c n).isSome && scopedMember c n

def nondegenerateRows (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (ss : Scales)
    (j : Nat) (g : GOp) : List Assessment :=
  if (recipeCalls c "F" j "forward").isEmpty then
    [{ rows := [.error (.other s!"no recipe forward call for {g.out}'s regime reads")] }]
  else (regimeCalls c j g).flatMap fun k => match rs.getD k (.error (.other s!"no call {k}")) with
    | .error e => [{ rows := [.error (e.prefixed s!"nondegenerate reads of call {k}: ")] }]
    | .ok rp => rp.regimes.map (regimeAssessment c rs ex ss g rp)

/-- Desiderata the derivation enables, one decision per member. -/
def assessments (c : Cert) (rs : List Replay) : List Assessment :=
  let ex := exacts c
  let ss := scales c (witnessed c rs) ex
  ((Protocol.str c.assume "ds" "-").splitOn "|").flatMap fun family =>
    if family == "-" then []
    else if family == "non_lazy" then (List.range c.ops.length).flatMap fun j => match c.ops[j]? with
      | some g => if g.stream.isNone then [lazyAssessment c rs ex j g] else []
      | none => []
    else if family == "nondegenerate" then (List.range c.ops.length).flatMap fun j => match c.ops[j]? with
      | some g => nondegenerateRows c rs ex ss j g
      | none => []
    else [{ rows := [.error ⟨"desideratum coverage", s!"unknown desideratum {family}"⟩] }]

def desideratumEntries (c : Cert) (rs : List Replay) : List Entry := (assessments c rs).flatMap (·.rows)

/-- A partial input with no attained part has a full D call and a rerun with no
    input changes (`solve._attained_change`). For a terminal A slot only, check that
    the latter replays to precisely the non-D terms and these are exactly its LP
    rows. D still checks the full call. Keep *all* the original witness obligations. -/
def projectedTerms (c : Cert) (k : Nat) (call : Call) (rp : Replayed) : Option (List (Exp × Exp)) := do
  let ds := (changeVars c k).filterMap id
  guard (!ds.isEmpty && ds.all fun i => c.vars[i]?.any (·.1.startsWith "D"))
  let g ← c.ops[call.op]?
  let i ← varOf c ("A" ++ rp.channel) g.out
  guard (rp.effects.emits.isEmpty && c.statedFor g.out Generated.noncancellingChange &&
    (c.decided.lookup Generated.noncancellingChange).isNone &&
    rp.upperOn.toOption.any (·.contains Generated.noncancellingChange))
  let kept := rp.terms.filter fun (a, b) => !(unknowns (a ++ b)).any ds.contains
  guard (!kept.isEmpty && kept != rp.terms)
  let fields := fun (x : Call) => x.fields.filter (·.1 != "dxs")
  let some (_, j) := c.calls.toList.zipIdx.find? fun (x, j) =>
    x.op == call.op && x.fn == call.fn && fields x == fields call &&
    changeVars c j == g.ins.map (fun _ => Option.none) | none
  let other ← c.calls[j]?
  let sparse ← (replay c j other Option.none true).toOption
  guard (sparse.terms == kept && sparse.effects.emits.isEmpty)
  let rows ← kept.mapM fun (a, b) => do
    guard (a == b)
    termRow c.axis a [(i, -1)]
  let reads := fun (f : Form) => f.any (·.1 == i)
  let listed := c.lp.rows.filter fun r => reads r.form
  let rebuilt := Row.mk [(i, 1)] 0 :: rows
  guard (rebuilt.all (fun r => listed.any (sameRow r)) && listed.all (fun r => rebuilt.any (sameRow r)))
  guard (!c.lp.pins.contains i && !c.lp.steps.any (·.target == i) && !c.ubs.any (reads ·.1) &&
    !c.disjs.any (fun d => d.any (reads ·.form)) &&
    !(List.range c.calls.size).any fun j => (changeVars c j).contains (some i))
  return kept

def lowerCall (c : Cert) : Lower := fun k call => do
  let rp ← replay c k call Option.none true
  return { rp with terms := (projectedTerms c k call rp).getD rp.terms }

/-- Row `r`'s check; `t` is `lazyThunk c rs`, which a caller checking many rows shares. -/
def checkRow (c : Cert) (rs : List Replay) (r : Row) (w : Why) (t := lazyThunk c rs) : Checked Read :=
  if readsMinimum c r.form then throw (Rejection.other "a row reads an exact minimum, which no justification may")
  else rowCheck (lowerCall c) (tableRead c rs t) c rs r w

/-- Row `r`'s rejection (`none`: justified with Lean-credited claims, or of a family the what-if accepts); `t` as in
    `checkRow`. -/
def rowError (c : Cert) (replays : List Replay) (r : Row) (w : Why) (t := lazyThunk c replays) :
    Option Rejection :=
  match checkRow c replays r w t with
  | .ok read => uncredited c w read
  | .error e => if c.accepts e.family then Option.none else some e

/-! ### The recipe's rows

`required` rebuilds the rows the recipe imposes on the bound graph, so a certificate leaving one out is caught. For each
variable of a capped kind: its bound `x ≤ 0` and, for each op owning it, the terms in its kind's channels (own and
emitted) and the requires of the op's calls reading every input as the recipe does (`recipeCall`), in every channel its
kind's rows are built from (`callChannels`). The graph fixes such a call but for what the engine decides (an attained
update): the certificate's calls supply that; where the core does not show the update attained, its rows bind x* only
and the strict check refuses each row resting on them (`Demand.fact`). Also: a mapped parameter's step bound, and a refusal of each variable
the graph has and the certificate lacks (`lacking`, `absent`). Not rebuilt, so refused: a variable of another kind than these and the free ones (a trained stream read `T`; an exact minimum `M` is read by
no replay, as `fieldsOf` refuses a call field naming one), an exactly
unit tensor, an op whose forward reads are split, and in the strict check an op with a copy axis (its deviations are
decided). -/

/-- The rows the recipe imposes on the bound graph, and a refusal for each family it does not rebuild. -/
def entries (c : Cert) (rs : List Replay) : List Entry :=
  let desiderata := (desideratumEntries c rs).filter fun e => match e with
    | .error why => !c.accepts why.family
    | .ok _ => true
  -- what the op lines alone show missing leads, so it is the reason named
  let lacking := ((lacking c).filter fun why => !c.accepts why.family).map .error
  let absent := ((absent c rs).filter fun why => !c.accepts why.family).map .error
  let refused := c.ops.filterMap fun g => (refusedOp c g).map .error
  let ss := scales c rs (exacts c)
  let byVar := (List.range c.vars.size).flatMap fun i => match c.vars[i]? with
    | some (kind, _) =>
      if capped kind then varEntries (lowerCall c) c rs ss i kind
      else if free kind || c.accepts s!"kind {kind}" then []
      else [.error ⟨s!"kind {kind}", s!"variable {i} is of kind {kind}, whose rows the checker does not rebuild"⟩]
    | Option.none => []
  lacking ++ desiderata ++ absent ++ refused ++ byVar ++ c.ops.flatMap fun g => if g.mapped then mappedEntries c g else []

/-- The rows the recipe imposes on the bound graph, each with what it is; or the first reason one is not rebuilt. -/
def required (c : Cert) (rs : List Replay) : Checked (List (String × Row)) := (entries c rs).mapM id

/-! ### The report -/

def replays (c : Cert) : List Replay := (List.range c.calls.size).zipWith (replay c) c.calls.toList

/-- Why `x*` is not shown to satisfy every row the recipe imposes (`none`: it is), or a lookup-led average active
    for the divisor is not shown so at the replayed scales (`ledFault`); `rs` is `replays c`. -/
def unmet (c : Cert) (rs := replays c) : Option Rejection :=
  match required c rs with
  | .error e => some (e.prefixed "the recipe's rows are not rebuilt: ")
  | .ok rows => (ledFault c rs (scales c rs (exacts c))).orElse fun _ =>
    (rows.find? fun (_, r) => !decide (Solver.eval r.form c.lp.at ≤ r.bound)).map fun (what, _) =>
      ⟨"recipe row", s!"x* violates a row the recipe imposes ({what})"⟩

/-- Each row's rejection (`none`: justified); `rs` is `replays c`, `t` as in `checkRow`. -/
def errors (c : Cert) (rs := replays c) (t := lazyThunk c rs) : List (Option Rejection) :=
  (c.lp.rows.zip c.whys).map fun (r, w) => rowError c rs r w t

/-- For each rejected rule or require row, the rows its calls' demands justify in its place (`relaxedOperands`) that
    check, `x*` meets and no listed row repeats, with its justification: untrusted proposals a certificate may list. -/
def relaxedRows (c : Cert) (rs := replays c) (t := lazyThunk c rs) : List (Row × Why) :=
  let fresh := fun (r : Row) (w : Why) => (rowError c rs r w t).isNone &&
    decide (Solver.eval r.form c.lp.at ≤ r.bound) && !c.lp.rows.any (sameRow r)
  let proposed := ((c.lp.rows.zip c.whys).zip (errors c rs t)).flatMap fun ((_, w), e) =>
    let own := match w with
      | .rule var calls => some (some var, calls)
      | .require calls => some (Option.none, calls)
      | _ => Option.none
    match e, own with
    | some _, some (own, calls) => ((relaxedOperands (lowerCall c) c rs own calls).filter (fresh · w)).map (·, w)
    | _, _ => []
  proposed.foldl (fun kept p => if kept.any (sameRow p.1 ·.1) then kept else kept ++ [p]) []

def solvePremises (c : Cert) (rs : List Replay) : List Source :=
  let members := assessments c rs
  let ex := exacts c
  let scaled := (scalePremises c rs ex (members.flatMap (·.roots) ++ ledSums c.leadTable)).map fun premise => ({ premise } : Source)
  (members.flatMap (·.assumed) ++ scaled ++ divisorPremises (lowerCall c) c rs ex).eraseDups

/-- The disjunctions a proof may split on (`splits`); `t` as in `checkRow`. -/
def splitsOf (c : Cert) (rs : List Replay) (t := lazyThunk c rs) : List (List Row) := splits (tableRead c rs t) c rs

/-- The claims the rows `rows` read (with the disjunctions `used` their proofs split on) and the stated premises they
rest on; `t` as in `checkRow`. -/
def readsFrom (c : Cert) (rs : List Replay) (solve : List Source) (rows used : List Nat) (t := lazyThunk c rs) :
    Read :=
  let read := rows.filterMap fun i => match c.lp.rows[i]?, c.whys[i]? with
    | some r, some w => (checkRow c rs r w t).toOption
    | _, _ => Option.none
  let unions := if used.isEmpty then [] else
    let ms := matched (tableRead c rs t) c rs
    used.eraseDups.filterMap fun d => (ms.getD d Option.none).map (·.2)
  let read := read ++ unions
  ((read.flatMap (·.1)).eraseDups, (solve ++ read.flatMap (·.2.1)).eraseDups, read.all (·.2.2))

/-- Coefficient `k`'s reads: those of the rows its steps' duals weigh and the disjunctions its proofs split on. -/
def readsOf (c : Cert) (rs : List Replay) (solve : List Source) (k : Nat) (ds := splitsOf c rs)
    (t := lazyThunk c rs) : Read :=
  let steps := closure c ds k
  readsFrom c rs solve (steps.flatMap (c.stepRows ds))
    (steps.flatMap fun j => (c.proofAt j).elim [] (·.used (ds.length + 2))) t

/-- Bound `j`'s reads: those of the rows its multipliers weigh and the disjunctions its proof splits on. -/
def readsOfUb (c : Cert) (rs : List Replay) (solve : List Source) (j : Nat) (ds := splitsOf c rs)
    (t := lazyThunk c rs) : Read :=
  readsFrom c rs solve (c.ubRows ds j) (((c.ubs[j]?).map fun (_, p) => p.used (ds.length + 2)).getD []) t

end TensorEngine.Core.Cert
