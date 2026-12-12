/- A derivation certificate's checker (`tensor_engine/certificate.py` emits it, `Core/CertData.lean` binds its lines,
   `Core/Attained.lean` reads its claims' attainment, `Core/Verdict.lean` decides each coefficient;
   `docs/research/derivation_certificates.md`).

   The bound graph, assumptions and generated rules are trusted. Replays justify listed rows; the core also
   rebuilds the recipe rows and checks feasibility. `Proofs/Core/Cert.lean` proves maximality holding justified pins;
   the replay link to substitution (`Proofs/Core/Replay.lean`) is not proved. Lean core only. -/
import TensorEngine.Core.Attained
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

/-- The regime reads on `e`'s effect spine (its `.seq` effects, where the engine's rules declare them: operand, gain,
    saturates); none where one sits elsewhere. -/
def spineRegimes : Expr → Option (List (Expr × Expr × Bool))
  | .seq a b => do pure ((← spineRegimes a) ++ (← spineRegimes b))
  | .regime x g s => if x.has regime || g.has regime then Option.none else some [(x, g, s)]
  | e => if e.has regime then Option.none else some []

private def coverage (why : String) : Rejection := ⟨"desideratum coverage", why⟩

/-- The regime reads of a rule expression taken in `env`, each operand and gain one term there. -/
def regimeReads (env : Env) (e : Expr) : Checked (List RegimeRead) := do
  let some reads := spineRegimes e | throw (coverage "a regime read off its rule's effect spine")
  reads.mapM fun (x, g, s) => do
    let one := fun (what : String) (y : Expr) => match (eval env y).run' {} with
      | .ok [t] => pure t
      | .ok ts => throw (coverage s!"a regime {what} of {ts.length} terms")
      | .error e => throw (Rejection.other s!"a regime {what}: {e}")
    pure ⟨x, ← one "operand" x, ← one "gain" g, s⟩

/-- `e` over-states a read and emits nothing: a `cat` part `Expr.dropOver` drops. -/
def overPart (env : Env) (own : Own) (e : Expr) : Bool :=
  !(e.minimumReads.overstated env own).isEmpty && !e.has fun | .emit .. => true | _ => false

/-- `e` with each over-stated `cat` part dropped (`overPart`), through monotone positions only (the result, a `let`
    body, a `cat`; `eval` of a `cat` appends): what is left gives a sublist of `e`'s terms (trusted, unproved), so a
    lower-bound row may read them. A part elsewhere is not dropped, and its replay is refused (`boundRead`). -/
def _root_.TensorEngine.Rules.Expr.dropOver (env : Env) (own : Own) : Expr → Expr
  | .letE n a b => .letE n a (b.dropOver env own)
  | .cat a b =>
    .cat (if overPart env own a then .none else a.dropOver env own)
      (if overPart env own b then .none else b.dropOver env own)
  | e => e

/-- A grown part's emissions also count as forward terms (`Rules.withEmits`). -/
def pairedRuns (runs : List (Env × Expr)) : Except String (List (Exp × Exp)) :=
  runs.zipIdx.flatMapM fun ((env, e), i) => do
    let (ts, eff) ← (pairedTerms env e).run {}
    pure (if i == 0 then ts else ts ++ eff.emits.map fun (_, t) => (t, t))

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
  let ctx := { ctx with assumptions := a }
  let own := { own with averaged := averagedPremised a op.outputName !g.sums.isEmpty }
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
  let claims := (names ++ floor ++ if own.averaged then [averagedReading] else []).eraseDups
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
    let witness := witnesses c g call.fn taken (branchClaims branches ++ used)
    let rp : Replayed :=
      { op := call.op, channel := if call.fn == "forward" then "forward" else ctx.channel, terms,
        effects := eff, claims, frag := runs.all (·.2.substFrag),
        attained := witness.isSome, premises := witness.getD [],
        regimes := (runs.zip taken).flatMapM fun ((env, _), e) => regimeReads env e,
        over := (kept.flatMap fun (env, e) => e.minimumReads.overstated env over).eraseDups, dropped := drops }
    -- a `lower` replay's terms bound a lower-bound row: an over-stated read not dropped is refused unless accepted
    if let some why := if lower then boundRead c rp else Option.none then throw (why.prefixed s!"call {k} ")
    pure rp
  | .error e => throw (Rejection.other s!"the rule model refused the call: {e}")

/-! ### Desideratum coverage

The non-laziness desideratum (`solve`'s `learns`): an op outside a stream whose forward and delta claim readings are
attained and whose own change (its shared and local terms) is not empty has, per forward term `f` (its exact scale where
it has one), the row `f - budget - o ≤ 0` met by one of its own terms `o` (each at its inputs' exact scales where they
all have one). `required` rebuilds this row for every op outside a stream: a row `x*` meets holds whether or not the op
is covered, so only a violated one needs the coverage decision, and is refused unless its op is shown covered
(`uncovered`). A `desideratum non_lazy` row is justified only for an op shown covered. -/

/-- A tensor's exact forward scale (`solve`'s `exact`): `none` where it has none, an error where it is not rebuilt. -/
abbrev Exact := Checked (Option Exp)

/-- The exact scales of op `g`'s inputs, from those of the ops before it (`known`; a graph input's is 1). -/
def inputExacts (known : List (String × Exact)) (g : GOp) : Checked (List (Option Exp)) :=
  g.ins.mapM fun t => (known.lookup t).getD (pure (some Exp.one))

/-- Op `j`'s exact scale: its forward call's one distinct term, rerun at its inputs' exact scales where they all have
    one and its forward reads are not split; else none. -/
def exactOf (c : Cert) (known : List (String × Exact)) (j : Nat) (g : GOp) : Exact := do
  let some xs := (← inputExacts known g).mapM id | return Option.none
  if g.split then return Option.none
  let some k := (recipeCalls c "F" j "forward").head? |
    throw (Rejection.other s!"no forward call of {g.out} reads its inputs at their forward scales")
  let some call := c.calls[k]? | throw (Rejection.other s!"no call {k}")
  match replay c k call (some xs) with
  | .ok rp =>
    if let some why := boundRead c rp then throw (why.prefixed s!"call {k} at its inputs' exact scales ")
    pure (match (← affine rp.terms).eraseDups with
      | [t] => some t
      | _ => Option.none)
  | .error e => throw (e.prefixed s!"call {k} at its inputs' exact scales: ")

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
        throw (coverage
          s!"the non-lazy desideratum covers {g.out} through call {k} without exact divisor inputs")
      pure [(kept, if xs.isSome || rr.dropped then [rr] else [])]
  let runs := terms.flatten
  pure ((runs.flatMap (·.1)).eraseDups, runs.flatMap (·.2))

/-- What the non-laziness desideratum reads of op `j` (`ex`: the exact scales). -/
def lazyOf (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (j : Nat) (g : GOp) : Checked Lazy := do
  let xs := (← inputExacts ex g).mapM id
  -- every call of the op at its inputs' forward variables (those at other points are the reruns' to rebuild)
  let calls := (List.range c.calls.length).filter fun k => (c.calls[k]?).any fun call => call.op == j &&
    match fieldsOf c k call with
    | .ok (g, f, _) => match unboundKey c g call.fn f with
      | .ok none => true
      | _ => false
    | .error _ => true
  let exactRuns ← match xs with
    | some xs => if g.split then pure [] else (recipeCalls c "F" j "forward").mapM fun k => match c.calls[k]? with
      | some call => (replay c k call (some xs)).map (k, ·) |>.mapError
        fun e => e.prefixed s!"call {k} at its inputs' exact scales: "
      | Option.none => throw (Rejection.other s!"no call {k}")
    | Option.none => pure []
  let (forward, sources) ← match ← (ex.lookup g.out).getD (pure Option.none) with
    | some e => pure ([[e]], [])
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
  -- the row bounds the own change below by the forward terms: none may over-state (`boundRead`)
  if let some (k, why) := (exactRuns ++ sources).findSome? fun (k, rp) => (boundRead c rp).map (k, ·) then
    throw (why.prefixed s!"call {k} ")
  let (own, reruns) ← changeTerms c rs j g ["shared", "local"] xs true
  if forward.isEmpty then throw (Rejection.other s!"{g.out} has no forward term")
  if own.isEmpty then
    if reruns.any (·.dropped) then
      throw (coverage s!"the non-lazy desideratum covers {g.out} only through dropped terms")
    let (inherited, _) ← changeTerms c rs j g ["prop", "prop_grown"] Option.none false
    if !inherited.isEmpty || c.ops.any (·.stream.isSome) then
      throw (coverage
        s!"the non-lazy desideratum covers {g.out} through its inherited change only (inherited and carried \
          terms): not rebuilt by the checker")
  pure { forward := forward.eraseDups, own, calls, reruns := exactRuns.map (·.2) ++ reruns }

/-- Op `j`'s non-lazy rows as recipe rows: per forward term, the alternative `x*` meets; where it meets none, the first,
    if the op is shown covered, else refused. -/
def lazyEntries (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (j : Nat) (g : GOp) : List Entry :=
  match lazyOf c rs ex j g with
  | .error e => [.error (e.prefixed s!"{g.out}'s non-lazy row: ")]
  | .ok l => (lazyRows c g l).flatMap (lazyChoice c g (uncovered c rs g l))

/-- The op outputs shown covered by the non-laziness desideratum, where the derivation enables it. -/
def covered (c : Cert) (rs : List Replay) : List String :=
  let ex := exacts c
  if !((Protocol.str c.assume "ds" "-").splitOn "|").contains "non_lazy" then [] else
    (List.range c.ops.length).filterMap fun j => (c.ops[j]?).bind fun g => match lazyOf c rs ex j g with
      | .ok l => if (uncovered c rs g l).isNone then some g.out else Option.none
      | .error _ => Option.none

/-- A regime operand's key in `Generated.desideratumReads` (the input's index or name, `param` the parameter) and
    whether its value is one of the engine's witnessed alternatives: an input (at its exact scale in an exact rerun) or
    the parameter's init scale. -/
def operandKey : Expr → String × Bool
  | .input i => (toString i, true)
  | .item .input (some s) => (s, true)
  | .var .sigma => ("param", true)
  | .var .grown => ("param", false)
  | _ => ("", false)

/-- Op `j`'s nondegenerate rows (`solve`'s `nondegenerate` desiderata): per regime read the engine enforces
    (saturating, or a `Generated.desideratumReads` one), `operand + gain ≥ 0` at the operand's exact scale (its forward
    call rerun at its inputs' exact scales), the engine's forward alternative (`forward_typed` is the exact scale).
    Trusted: an op's reads are alike wherever its rules run (`semantics.regime_reads`). -/
def nondegenerateRows (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (j : Nat) (g : GOp) :
    Checked (List (String × Row)) := do
  let kind := Protocol.str g.fields "kind" ""
  let some k := (recipeCalls c "F" j "forward").head? |
    throw (Rejection.other "no forward call reads its inputs at their forward scales")
  let some call := c.calls[k]? | throw (Rejection.other s!"no call {k}")
  let main ← (rs.getD k (.error (.other s!"no call {k}"))).mapError (·.prefixed s!"call {k}: ")
  let enforced := fun (r : RegimeRead) =>
    r.saturates || Generated.desideratumReads.contains (kind, (operandKey r.operand).1)
  let declared ← main.regimes
  if !declared.any enforced then return []
  let inputs ← inputExacts ex g
  let some xs := inputs.mapM id | throw (coverage "an input's exact scale is unknown")
  if g.split then throw (Rejection.mk "split reads" "its forward reads are split")
  let rerun ← (replay c k call (some xs)).mapError (·.prefixed s!"call {k} at its inputs' exact scales: ")
  let reads ← rerun.regimes
  if reads.map (fun r => (r.gain, r.saturates)) != declared.map (fun r => (r.gain, r.saturates)) then
    throw (coverage "its regime reads differ at its inputs' exact scales")
  (reads.filter enforced).mapM fun r => do
    let (key, witnessed) := operandKey r.operand
    if !witnessed then throw (coverage "a regime read of neither an input nor the parameter's init scale")
    let some row := termRow c.axis (Exp.one.sub (r.value.add r.gain)) [] |
      throw (Rejection.other "a regime read of a key neither the axis nor an unknown")
    pure (s!"the nondegenerate read of {g.out}'s {key}", row)

/-- Op `j`'s nondegenerate rows, or why they are not rebuilt. -/
def nondegenerateEntries (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (j : Nat) (g : GOp) : List Entry :=
  let kind := Protocol.str g.fields "kind" ""
  let refuse := fun (why : Rejection) =>
    [(.error (why.prefixed s!"the nondegenerate desideratum covers {g.out}'s regime reads: ") : Entry)]
  if (Gen.deltaRules kind).any (·.delta.has regime) then
    refuse (coverage "its delta rule reads one, not rebuilt by the checker")
  else match Gen.forwardRules kind with
    | Option.none => refuse (Rejection.other "its forward rule is not in the rule model")
    | some r => if !r.forward.has regime then [] else match nondegenerateRows c rs ex j g with
      | .ok rows => rows.map .ok
      | .error e => refuse e

/-- The rows of the desiderata the derivation enables (`assume ds`). -/
def desideratumEntries (c : Cert) (rs : List Replay) : List Entry :=
  let ex := exacts c
  ((Protocol.str c.assume "ds" "-").splitOn "|").flatMap fun family =>
    if family == "-" then []
    else if family == "non_lazy" then (List.range c.ops.length).flatMap fun j => match c.ops[j]? with
      | some g => if g.stream.isNone then lazyEntries c rs ex j g else []
      | Option.none => []
    else if family == "nondegenerate" then (List.range c.ops.length).flatMap fun j => match c.ops[j]? with
      | some g => nondegenerateEntries c rs ex j g
      | Option.none => []
    else [.error (coverage s!"which tensors the {family} desideratum covers: not rebuilt by the checker")]

def lowerCall (c : Cert) : Lower := fun k call => replay c k call Option.none true

def checkRow (c : Cert) (rs : List Replay) : Row → Why → Checked Read :=
  rowCheck (lowerCall c) (fun _ => lazyOf c rs (exacts c)) c rs

/-- Row `r`'s rejection (`none`: justified, or of a family the what-if accepts). -/
def rowError (c : Cert) (replays : List Replay) (r : Row) (w : Why) : Option Rejection :=
  match checkRow c replays r w with
  | .ok _ => Option.none
  | .error e => if c.accepts e.family then Option.none else some e

/-! ### The recipe's rows

`required` rebuilds the rows the recipe imposes on the bound graph, so a certificate leaving one out is caught. For each
variable of a capped kind: its bound `x ≤ 0` and, for each op owning it, the terms in its kind's channels (own and
emitted) and the requires of the op's calls reading every input as the recipe does (`recipeCall`), in every channel its
kind's rows are built from (`callChannels`). The graph fixes such a call but for what the engine decides (an attained
update): the certificate's calls supply that, the strict check refuses it. Also: a mapped parameter's step bound. Not
rebuilt, so refused: a variable of another kind than these and the free ones (an exact minimum `M`, a trained stream
read `T`), an exactly unit tensor, an op whose forward reads are split, and in the strict check an op with a
copy axis (its deviations are decided). -/

/-- The rows the recipe imposes on the bound graph, and a refusal for each family it does not rebuild. -/
def entries (c : Cert) (rs : List Replay) : List Entry :=
  let desiderata := (desideratumEntries c rs).filter fun e => match e with
    | .error why => !c.accepts why.family
    | .ok _ => true
  let refused := c.ops.filterMap fun g => (refusedOp c g).map .error
  let ss := scales c rs
  let byVar := (List.range c.vars.length).flatMap fun i => match c.vars[i]? with
    | some (kind, _) =>
      if capped kind then varEntries (lowerCall c) c rs ss i kind
      else if free kind || c.accepts s!"kind {kind}" then []
      else [.error ⟨s!"kind {kind}", s!"variable {i} is of kind {kind}, whose rows the checker does not rebuild"⟩]
    | Option.none => []
  desiderata ++ refused ++ byVar ++ c.ops.flatMap fun g => if g.mapped then mappedEntries c g else []

/-- The rows the recipe imposes on the bound graph, each with what it is; or the first reason one is not rebuilt. -/
def required (c : Cert) (rs : List Replay) : Checked (List (String × Row)) := (entries c rs).mapM id

/-! ### The report -/

def replays (c : Cert) : List Replay := (List.range c.calls.length).zipWith (replay c) c.calls

/-- Why `x*` is not shown to satisfy every row the recipe imposes (`none`: it is). -/
def unmet (c : Cert) : Option Rejection :=
  match required c (replays c) with
  | .error e => some (e.prefixed "the recipe's rows are not rebuilt: ")
  | .ok rows => (rows.find? fun (_, r) => !decide (Solver.eval r.form c.lp.at ≤ r.bound)).map fun (what, _) =>
    ⟨"recipe row", s!"x* violates a row the recipe imposes ({what})"⟩

/-- Each row's rejection (`none`: justified). -/
def errors (c : Cert) : List (Option Rejection) :=
  let rs := replays c
  (c.lp.rows.zip c.whys).map fun (r, w) => rowError c rs r w

/-- The claims coefficient `k`'s rows read (those its steps' duals weigh) and the stated premises they rest on. -/
def readsOf (c : Cert) (rs : List Replay) (solve : List String) (k : Nat) : List String × List String × Bool :=
  let rows := (closure c.lp k).flatMap fun j => ((c.lp.steps[j]?).map fun s => s.dual.filterMap fun (i, y) =>
    if y != 0 then some i else Option.none).getD []
  let read := rows.filterMap fun i => match c.lp.rows[i]?, c.whys[i]? with
    | some r, some w => (checkRow c rs r w).toOption
    | _, _ => Option.none
  ((read.flatMap (·.1)).eraseDups, (solve ++ read.flatMap (·.2.1)).eraseDups, read.all (·.2.2))

end TensorEngine.Core.Cert
