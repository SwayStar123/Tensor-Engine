/- A derivation certificate's checker (`tensor_engine/certificate.py` emits it, `Core/CertData.lean` binds its lines,
   `Core/Attained.lean` reads its claims' attainment, `Core/Divisor.lean` checks minimum and divisor rows,
   `Core/Verdict.lean` decides each coefficient;
   `docs/research/derivation_certificates.md`).

   One lexicographic LP solve over the derivation's bound lines: the graph IR (`op`, `stream`, `var`), the axis,
   the assumptions (`assume`), each parameter's transform descriptor (`xf`), the lex order (`order`), the pins, the
   stated and decided premises. The core reports their SHA-256; that they are the traced model's and the derivation's
   is trusted (`reads`, `zero`, `budget`, `unit`, `mapped` and `split` are Python analyses; an `xf` descriptor is
   trusted to be the parameter's transform, only descriptor to structure and rank is verified, `Core/Structure.lean`,
   `Core/Rank.lean`; the `axis` line's ray rates, which a rank cap is read along, are the solve's; for a propagation
   share, `Proofs/Core/Share.lean`: its true value at most 1 and claims.PROPAGATION_SPLIT, and on a contraction the
   parsed `pr`/`prd` and the covered positions' monotonicity), as are
   the generated rule sets (`Rules/Gen.lean`) and claim premises (`Generated/Rests.lean`, per-op ones by family).

   A row is justified when its justification checks: a relaxed term of a recipe call in the variable's channels (the
   variable its op's; for an attained-change `A` variable, the call reading its inputs' attained parts); a `require_le`
   of a recipe call; a recipe bound on a capped kind; an enabled non-laziness desideratum rebuilt from its op's forward
   term, its budget and its single own-change term. A call must be its op's (fields, factor, parameter scales, every
   input's change in its channel); a replay (`Rules/Model.lean` on the branches the call takes, `Linear.specialize`,
   under `Core/Linear.lean`'s guard) is refused where it reads what the engine's Python decided (`Linear.decided`, an
   exact point, a copy deviation, an attained update, the desiderata's coverage) or a claim resting on a premise not
   stated. The rows the recipe imposes on the bound graph are rebuilt (`required`), so a row the certificate leaves
   out is not trusted away: `x*` must satisfy every one. `attained divisors` is reported solve-wide when stated.

   Coefficient `k` is certified when `x*` satisfies every row and every rebuilt recipe row, and `check` accepts the
   masked LP restricted to step `k` and the steps it reads; `Proofs/Core/Cert.lean`: `x*` is then lexicographically
   maximal over the listed and the recipe's rows in the bound order. The report says whether every replay its rows
   read stays in `Expr.substFrag`, where `Proofs/Core/Replay.lean` proves replay commutes with substitution; the link
   from a checked replay to that lemma is not proved. Lean core only. -/
import TensorEngine.Core.Change
import TensorEngine.Core.Sha256
import TensorEngine.Core.Verdict
import TensorEngine.Rules.Model

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Solver

/-! ### Replay -/

def regime : Expr → Bool
  | .regime .. => true
  | _ => false

/-- Bare operands of the specialized rule. A named input uses the same slot lookup as `eval`. -/
def operand (env : Env) : Expr → Except String (Option Nat)
  | .input i => pure (some i)
  | .item .input (some n) => (env.op.slots.findIdx? (· == n)).elim (throw s!"no input {n}") (pure ∘ some)
  | .var .sigma | .var .grown => pure Option.none
  | _ => throw "a regime operand is not a bare input or parameter scale"

/-- The reads in the specialized expression. Refuse an untracked context rather than lose a read. -/
def regimeReads (axis : String) (env : Env) : Expr → Except String (List Regime)
  | .regime x gain sat => do
    if gain.has regime then throw "nested regime gain"
    let [t] ← (eval env gain).run' {} | throw "a regime gain is not one term"
    let some r := termRow axis t [] | throw s!"a regime gain is not along {axis}"
    if !r.form.isEmpty then throw "a regime gain reads an unknown"
    pure [⟨← operand env x, -r.bound, sat⟩]
  | .seq a b | .sum a b | .cat a b => return (← regimeReads axis env a) ++ (← regimeReads axis env b)
  | .letE n a b => do
    let some inner := binding env n a | throw "a regime binding does not evaluate"
    return (← regimeReads axis env a) ++ (← regimeReads axis inner b)
  | .ite (.flag .floorBound) a b =>
    if env.flag .floorBound then regimeReads axis env a else regimeReads axis env b
  | e => if e.has regime then throw "a regime read in an unsupported position" else pure []

/-- `e` over-states a read and emits nothing: a `cat` part `Expr.dropOver` drops. -/
def overPart (env : Env) (own : Own) (e : Expr) : Bool :=
  !((e.projectMin .cat).overstated env own).isEmpty && !e.has fun | .emit .. => true | _ => false

/-- `e` with each over-stated `cat` part dropped (`overPart`), through monotone positions only (the result, a `let`
    body, a `cat`; `eval` of a `cat` appends): what is left gives a sublist of `e`'s terms (trusted, unproved), so a
    lower-bound row may read them. A part elsewhere is not dropped, and its replay is refused (`boundRead`). -/
def _root_.TensorEngine.Rules.Expr.dropOver (env : Env) (own : Own) : Expr → Expr
  | .letE n a b => .letE n a (b.dropOver env own)
  | .cat a b =>
    .cat (if overPart env own a then .none else a.dropOver env own)
      (if overPart env own b then .none else b.dropOver env own)
  | e => e

/-- Pair the two runs termwise, collecting a grown part's emissions just as `forward` does. -/
def pairedTerms (runs : List (Env × Expr)) : Except String (List (Exp × Exp)) :=
  runs.zipIdx.flatMapM fun ((env, e), i) => do
    let side := fun pick =>
      let m := eval env (e.projectMin pick)
      (if i == 0 then m else withEmits m).run' {}
    let left ← side fun a _ => a
    let right ← side fun _ b => b
    if left.length != right.length then throw "a minimum's operands do not align"
    pure (left.zip right)

/-- Call `k`'s replay; with `exact`, rerun at those input scales (its inputs' exact forms) in place of its own; with
    `lower`, at the op's share none (`Own.lower`): its terms then bound a lower-bound row (`Proofs/Core/Share.lean`,
    `lower_share_le`), so it refuses an over-stated read (`boundRead`). -/
def replay (c : Cert) (k : Nat) (call : Call) (exact : Option (List Exp) := Option.none) (lower : Bool := false) :
    Replay := do
  let (g, f, own) ← fieldsOf c k call
  let own := { own with lower }
  if let some why ← unboundKey c g call.fn f then throw why
  let f := (exact.map (withInputs f)).getD f
  if let some (key, how) := decidedFields.find? fun (key, _) =>
      !c.acceptsDecided key && (call.fields.lookup key).any (· != "-")
  then throw s!"call {k} sets {key} ({how}), decided by the engine: no core fact checker"
  let op ← Protocol.opInfo f
  let ctx ← Protocol.context f
  let a := c.withRanks (c.withStructures ctx.assumptions)
  let a := if lower then { a with propagation.shares := (op.outputName, Option.none) :: a.propagation.shares } else a
  -- an op whose init coherence the core decides reads its sums CLT: an empty entry ahead of the engine's
  let a := if own.coherent then { a with initCoherent := a.initCoherent.map ((op.outputName, []) :: ·) } else a
  let ctx := { ctx with assumptions := a }
  let xs ← Protocol.list f "xs"
  let p ← Protocol.params f
  let missing := s!"no {call.fn} rule for {op.kind}"
  -- what runs: the executor (`forward` / `delta`), and the rule expressions it evaluates in their environments
  -- (`RuleSet.runForward` / `runDelta`; a pretrained weight's forward also runs its grown part's delta, `grownRun`)
  let (run, runs) : RuleM (List Exp) × List (Env × Expr) ← match call.fn with
    | "forward" => do
      let rs ← (Gen.forwardRules op.kind).elim (throw missing) pure
      let grown := match grownRun p ctx, Gen.deltaRules op.kind with
        | some (live, shared), some ds =>
          [(({ op, xs, dxs := xs.map fun _ => Option.none, p := some live, ctx := shared } : Env), ds.delta)]
        | _, _ => []
      pure (forward op xs p ctx, (({ op, xs, p, ctx } : Env), rs.forward) :: grown)
    | "delta" => do
      let rs ← (Gen.deltaRules op.kind).elim (throw missing) pure
      let dxs ← Protocol.optList f "dxs"
      pure (delta op xs dxs p ctx, [(({ op, xs, dxs, p, ctx } : Env), rs.delta)])
    | fn => throw s!"unknown rule call '{fn}'"
  let (taken, chosen, condClaims) ←
    ((runs.mapM fun (r : Env × Expr) => r.2.specialize r.1 own []).run ([], [])).run' {}
  let taken := (runs.zip taken).map fun ((env, _), e) => (e.maxima []).unpruned env
  if !(runs.zip taken).all (fun ((env, _), e) => e.linear [] (some env)) then
    throw s!"the {call.fn} rule of {op.kind} compares an unknown (a symbolic branch)"
  -- a rule's result is its terms: a monotone position (`Expr.decided`)
  let reads := chosen ++ (runs.zip taken).flatMap fun ((env, _), e) => (e.projectMin .cat).decided env own true
  if let some item := reads.find? fun item => !c.acceptsDecided (label item) then
    throw s!"the {call.fn} rule of {op.kind} reads {item}, decided by the engine: no core fact checker"
  -- a branch read above its limit on its stated premise rests on it (`Cert.floorPremised`)
  let floor := if own.floorPremised && taken.any (·.has Expr.isFloorRead) then [floorReading op.floorBound] else []
  let claims := taken.flatMap Expr.claims ++ condClaims ++ floor
  let used := (runs.zip taken).mapM fun ((env, _), e) => (usedExpr env [] e).all
  -- the lower reading (share none) under-states: not an over-statement
  let over := { own with lower := false }
  -- a `lower` replay with an over-stated part keeps only the terms of its parts that over-state nothing (`dropOver`)
  let drops := lower && (runs.zip taken).any fun ((env, _), e) =>
    !((e.projectMin .cat).overstated env over).isEmpty
  let kept := (runs.zip taken).map fun ((env, _), e) => (env, if drops then e.dropOver env over else e)
  let rewrites := runs.any fun (_, e) => e.has fun | .prune _ | .maxOf _ => true | _ => false
  let run := if !rewrites then run else do
    let parts ← (runs.zip taken).zipIdx.mapM fun (((env, _), e), i) =>
      if i == 0 then eval env e else withEmits (eval env e)
    pure parts.flatten
  match run.run {} with
  | .ok (ts, eff) =>
    let terms ← if drops || taken.any (·.has fun | .saturate .. => true | _ => false) then pairedTerms kept
      else pure (ts.map fun t => (t, t))
    let regimes ← (runs.zip taken).flatMapM fun ((env, _), e) =>
      if e.has regime then regimeReads c.axis env e else pure []
    let rp : Replayed :=
      { op := call.op, channel := if call.fn == "forward" then "forward" else ctx.channel, terms,
        effects := eff, claims, frag := runs.all (·.2.substFrag),
        attained := used.any fun cs => (condClaims ++ cs.flatten).all (attainedAt c g call.fn),
        witnessClaims := (claims ++ (used.getD []).flatten).eraseDups, regimes,
        over := (kept.flatMap fun (env, e) => (e.projectMin .cat).overstated env over).eraseDups, dropped := drops }
    -- a `lower` replay's terms bound a lower-bound row: an over-stated read not dropped is refused unless accepted
    if let some why := if lower then boundRead c rp else Option.none then throw s!"call {k} {why}"
    pure rp
  | .error e => throw s!"the rule model refused the call: {e}"

/-! ### Desideratum coverage

The non-laziness desideratum (`solve`'s `learns`): an op outside a stream whose forward and delta claim readings are
attained and whose own change (its shared and local terms) is not empty has, per forward term `f` (its exact scale where
it has one), the row `f - budget - o ≤ 0` met by one of its own terms `o` (each at its inputs' exact scales where they
all have one). `required` rebuilds this row for every op outside a stream: a row `x*` meets holds whether or not the op
is covered, so only a violated one needs the coverage decision, and is refused unless its op is shown covered
(`uncovered`). A `desideratum non_lazy` row is justified only for an op shown covered. -/

/-- A tensor's exact forward scale (`solve`'s `exact`): `none` where it has none, an error where it is not rebuilt. -/
abbrev Exact := Except String (Option Exp)

/-- The exact scales of op `g`'s inputs, from those of the ops before it (`known`; a graph input's is 1). -/
def inputExacts (known : List (String × Exact)) (g : GOp) : Except String (List (Option Exp)) :=
  g.ins.mapM fun t => (known.lookup t).getD (pure (some Exp.one))

/-- Op `j`'s exact scale: its forward call's one distinct term, rerun at its inputs' exact scales where they all have
    one and its forward reads are not split; else none. -/
def exactOf (c : Cert) (known : List (String × Exact)) (j : Nat) (g : GOp) : Exact := do
  let some xs := (← inputExacts known g).mapM id | return Option.none
  if g.split then return Option.none
  let some k := (recipeCalls c "F" j "forward").head? |
    throw s!"no forward call of {g.out} reads its inputs at their forward scales"
  let some call := c.calls[k]? | throw s!"no call {k}"
  match replay c k call (some xs) with
  | .ok rp =>
    if let some why := boundRead c rp then throw s!"call {k} at its inputs' exact scales {why}"
    pure (match (← affine rp.terms).eraseDups with
      | [t] => some t
      | _ => Option.none)
  | .error e => throw s!"call {k} at its inputs' exact scales: {e}"

/-- Each op output's exact scale, in graph order. -/
def exacts (c : Cert) : List (String × Exact) :=
  (List.range c.ops.length).foldl (init := []) fun known j => match c.ops[j]? with
    | some g => known ++ [(g.out, exactOf c known j g)]
    | Option.none => known

/-- Op `j`'s terms in `channels` from its recipe calls in each change channel, each rerun at its inputs' exact scales
    `xs` (positive reads only: a negative one reads a divisor, refused) where given; with `lower`, each replayed at its
    op's share none (`replay`'s `lower`: terms at most the ones at any share); a replay that dropped a part is kept
    with the reruns (`uncovered` refuses it). -/
def changeTerms (c : Cert) (rs : List Replay) (j : Nat) (g : GOp) (channels : List String) (xs : Option (List Exp))
    (lower : Bool) : Except String (List Exp × List Replayed) := do
  let terms ← (callChannels "D").mapM fun ch => do
    let ks := recipeCalls c ("D" ++ ch) j ch
    if ks.isEmpty && (varOf c ("D" ++ ch) g.out).isSome then
      throw s!"no call of {g.out} in channel {ch} reads its inputs as its change rows do"
    (·.flatten) <$> ks.mapM fun k => do
      let some call := c.calls[k]? | throw s!"no call {k}"
      let rp ← match (if lower then replay c k call Option.none true else rs.getD k (.error "")) with
        | .ok rp => pure rp
        | .error e => throw s!"call {k}: {e}"
      let (raw, rp) := lazyChanges channels rp
      if let some v := raw.findSome? (negativeF c) then
        throw s!"call {k} reads variable {v} negatively (the engine reads its divisor)"
      match xs with
      | some xs => match replay c k call (some xs) lower with
        | .ok rerun =>
          let (kept, rr) := lazyChanges channels rerun
          pure [(kept, [{ rr with dropped := rr.dropped || rp.dropped }])]
        | .error e => throw s!"call {k} at its inputs' exact scales: {e}"
      | Option.none => pure [(raw, if rp.dropped then [rp] else [])]
  let runs := terms.flatten
  pure ((runs.flatMap (·.1)).eraseDups, runs.flatMap (·.2))

/-- What the non-laziness desideratum reads of op `j` (`ex`: the exact scales). -/
def lazyOf (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (j : Nat) (g : GOp) : Except String Lazy := do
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
        fun e => s!"call {k} at its inputs' exact scales: {e}"
      | Option.none => throw s!"no call {k}"
    | Option.none => pure []
  let (forward, sources) ← match ← (ex.lookup g.out).getD (pure Option.none) with
    | some e => pure ([[e]], [])
    | Option.none => List.unzip <$> (recipeCalls c "F" j "forward").mapM fun k =>
        match rs.getD k (.error s!"no call {k}") with
        | .ok rp => do
          let ts ← affine rp.terms
          if let some v := ts.findSome? (negativeF c) then
            throw s!"call {k} reads variable {v} negatively (the engine reads its divisor)"
          pure (ts, (k, rp))
        | .error e => throw s!"call {k}: {e}"
  let forward := forward.flatten
  -- the row bounds the own change below by the forward terms: none may over-state (`boundRead`)
  if let some (k, why) := (exactRuns ++ sources).findSome? fun (k, rp) => (boundRead c rp).map (k, ·) then
    throw s!"call {k} {why}"
  let (own, reruns) ← changeTerms c rs j g ["shared", "local"] xs true
  if forward.isEmpty then throw s!"{g.out} has no forward term"
  if own.isEmpty then
    let (inherited, dropped) ← changeTerms c rs j g ["prop", "prop_grown"] Option.none false
    if !inherited.isEmpty || !dropped.isEmpty || c.ops.any (!·.stream.isEmpty) then
      throw s!"the non-lazy desideratum covers {g.out} through its inherited change only (inherited and carried \
        terms): not rebuilt by the checker"
  pure { forward := forward.eraseDups, own, calls, reruns := exactRuns.map (·.2) ++ reruns }

/-- Op `j`'s non-lazy rows as recipe rows: per forward term, the alternative `x*` meets; where it meets none, the first,
    if the op is shown covered, else refused. -/
def lazyEntries (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (j : Nat) (g : GOp) : List Entry :=
  match lazyOf c rs ex j g with
  | .error e => [.error s!"{g.out}'s non-lazy row: {e}"]
  | .ok l => (lazyRows c g l).filterMap fun alternatives =>
    let what := s!"the non-lazy row of {g.out}"
    match alternatives.mapM id with
    | Option.none => some (.error s!"{what} is not along {c.axis}")
    | some [] => Option.none
    | some (first :: rest) =>
      match (first :: rest).find? fun r => decide (Solver.eval r.form c.lp.at ≤ r.bound) with
      | some r => some (.ok (what, r))
      | Option.none => some (match uncovered c rs g l with
        | some why => .error s!"x* misses {what}, and {why}"
        | Option.none => .ok (what, first))

/-- The op outputs shown covered by the non-laziness desideratum, where the derivation enables it. -/
def covered (c : Cert) (rs : List Replay) : List String :=
  let ex := exacts c
  if !((Protocol.str c.assume "ds" "-").splitOn "|").contains "non_lazy" then [] else
    (List.range c.ops.length).filterMap fun j => (c.ops[j]?).bind fun g => match lazyOf c rs ex j g with
      | .ok l => if (uncovered c rs g l).isNone then some g.out else Option.none
      | .error _ => Option.none

def lowerCall (c : Cert) : Lower := fun k call => replay c k call Option.none true

/-- A lower witness cannot use the divisor premise, even transitively. -/
def unassisted (c : Cert) : Cert := { c with stated := c.stated.filter (· != divisorPremise) }

def statedReplay (c : Cert) (r : Replay) : Replay := do
  let rp ← r
  if let some why := unstated c (restsOn c rp.op rp.witnessClaims) then throw why
  pure rp

def attainedScales (c : Cert) (rs : List Replay) : Scales :=
  scales (unassisted c) (rs.map (statedReplay c))

/-- The parameter's own scale or a graph input's unit scale or a recursively attained output. -/
def regimeScale (c : Cert) (ss : Scales) (g : GOp) (r : Regime) : Except String Rat := do
  match r.input with
  | some i =>
    let some t := g.ins[i]? | throw s!"no input {i}"
    if !produced c t then return 0
    (ss.lookup t).getD (.error s!"no attained scale for {t}")
  | Option.none =>
    let some p := (g.node c).param | throw "no parameter"
    let some v := varOf c "sigma" p | throw s!"no sigma of {p}"
    pure (c.lp.at v)

/-- No coverage decision is needed for a lower bound met at the solved point. -/
def regimeError (c : Cert) (rs : List Replay) (ss : Scales) (g : GOp) (r : Regime) : Option String :=
  let missed := match regimeScale c ss g r with
    | .ok q => if 0 ≤ q + r.gain then Option.none else some s!"scale {q} plus gain {r.gain} is negative"
    | .error e => some e
  if missed.isNone || (regimeChanges (lowerCall c) c rs ss g r).any (fun q => 0 ≤ q + r.gain) then Option.none
  else missed.map (· ++ "; no attained own change reaches the threshold")

def nondegenerateEntries (c : Cert) (rs : List Replay) : List Entry :=
  let ss := attainedScales c rs
  (List.range c.ops.length).flatMap fun j => match c.ops[j]? with
    | Option.none => []
    | some g => (recipeCalls c "F" j "forward").flatMap fun k =>
      let what := s!"the nondegenerate desideratum covers the regime reads of call {k} ({g.out})"
      match rs.getD k (.error s!"no call {k}") with
      | .error e => [.error s!"{what}, but it does not replay: {e}"]
      | .ok rp => rp.regimes.filterMap fun r => (regimeError c rs ss g r).map fun why => .error s!"{what}: {why}"

/-- The rows of the desiderata the derivation enables (`assume ds`). -/
def desideratumEntries (c : Cert) (rs : List Replay) : List Entry :=
  let ex := exacts c
  ((Protocol.str c.assume "ds" "-").splitOn "|").flatMap fun family =>
    if family == "-" then []
    else if family == "non_lazy" then (List.range c.ops.length).flatMap fun j => match c.ops[j]? with
      | some g => if g.stream.isEmpty then lazyEntries c rs ex j g else []
      | Option.none => []
    else if family == "nondegenerate" then nondegenerateEntries c rs
    else [.error s!"which tensors the {family} desideratum covers: not rebuilt by the checker"]

def checkRow (c : Cert) (rs : List Replay) : Row → Why → Except String Read :=
  rowCheck (lowerCall c) (fun _ => lazyOf c rs (exacts c)) c rs

def rejection (c : Cert) : Except String Read → Option String
  | .ok _ => Option.none
  | .error e => if c.accepts (familyOf e) then Option.none else some e

/-- Row `r`'s rejection (`none`: justified, or of a family the what-if accepts). -/
def rowError (c : Cert) (replays : List Replay) (r : Row) (w : Why) : Option String :=
  rejection c (checkRow c replays r w)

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
    | .error why => !c.accepts (familyOf why)
    | .ok _ => true
  let refused := c.ops.filterMap fun g => (refusedOp c g).map .error
  let ss := scales c rs
  let byVar := (List.range c.vars.length).flatMap fun i => match c.vars[i]? with
    | some (kind, _) =>
      if capped kind then varEntries (lowerCall c) c rs ss i kind
      else if free kind || c.accepts s!"kind {kind}" then []
      else [.error s!"variable {i} is of kind {kind}, whose rows the checker does not rebuild"]
    | Option.none => []
  desiderata ++ refused ++ byVar ++ c.ops.flatMap fun g => if g.mapped then mappedEntries c g else []

/-- The rows the recipe imposes on the bound graph, each with what it is; or the first reason one is not rebuilt. -/
def required (c : Cert) (rs : List Replay) : Except String (List (String × Row)) := (entries c rs).mapM id

/-! ### The report -/

def replays (c : Cert) : List Replay := (List.range c.calls.length).zipWith (replay c) c.calls

/-- Why `x*` is not shown to satisfy every row the recipe imposes (`none`: it is). -/
def unmet (c : Cert) : Option String :=
  match required c (replays c) with
  | .error e => some s!"the recipe's rows are not rebuilt: {e}"
  | .ok rows => (rows.find? fun (_, r) => !decide (Solver.eval r.form c.lp.at ≤ r.bound)).map fun (what, _) =>
    s!"x* violates a row the recipe imposes ({what})"

def rowChecks (c : Cert) (rs : List Replay) : List (Except String Read) :=
  (c.lp.rows.zip c.whys).map fun (r, w) => checkRow c rs r w

/-- Each row's rejection (`none`: justified). -/
def errors (c : Cert) : List (Option String) := (rowChecks c (replays c)).map (rejection c)

/-- Solve-wide premises, including the stated premises of forward witnesses outside the dual. -/
def solvePremises (c : Cert) (rs : List Replay) : List String :=
  let divisors := if c.stated.contains divisorPremise then [divisorPremise] else []
  let lower := (List.range c.ops.length).flatMap fun j => (changeCalls c j).filterMap fun k =>
    (c.calls[k]?).map (lowerCall c k)
  let claims := (rs ++ lower).flatMap fun r => match statedReplay c r with
    | .ok rp => (restsOn c rp.op rp.witnessClaims).map (·.2)
    | .error _ => []
  let readings := Generated.readings.filterMap fun r => if r.premise.isEmpty then none else some r.premise
  (divisors ++ claims ++ ((cancellationPremise :: readings).eraseDups.filter (statedFact c))).eraseDups

/-- The claims coefficient `k`'s rows read (those its steps' duals weigh) and the stated premises they rest on. -/
def readsOf (c : Cert) (reads : List (Option Read)) (solve : List String) (k : Nat) :
    List String × List String × Bool :=
  let rows := (closure c.lp k).flatMap fun j => ((c.lp.steps[j]?).map fun s => s.dual.filterMap fun (i, y) =>
    if y != 0 then some i else Option.none).getD []
  let read := rows.filterMap fun i => reads.getD i Option.none
  ((read.flatMap (·.1)).eraseDups, (solve ++ read.flatMap (·.2.1)).eraseDups, read.all (·.2.2))

def encode (names : List String) : String :=
  if names.isEmpty then "-" else ",".intercalate (names.map Protocol.pctEncode)

/-- A blocker line: the family, and whether a what-if may accept it (`refusedFamilies`). -/
def blocker (target : Nat) (family : String) : String :=
  s!"blocker {target} {Protocol.pctEncode family} {if refusedFamilies.contains family then "refused" else "open"}"

/-- `rows <justified> <total> graph <sha256 of the bound lines>` (after `what-if (accepted <families>) ` in a what-if),
    the assumptions, the stated premises, `indep <the ops shown independent>`,
    `covered <the ops shown covered by the non-laziness desideratum>`, a line per
    rejected row: `rejected <row> <why>`, a line per step: `<step> <target> certified <x*> fragment|syntactic <claims>
    <premises>` or `uncertified: <verdict>`, and one per pin: `pin <target> uncertified: ...`; each uncertified one
    followed by its `blocker` line. -/
def report (c : Cert) : List String :=
  let rs := replays c
  let solve := solvePremises c rs
  let checks := rowChecks c rs
  let reads := checks.map Except.toOption
  let errs := checks.map (rejection c)
  let recipe := unmet c
  let rows := s!"rows {(errs.filter Option.isNone).length} {errs.length}"
  let head := (if c.whatIf.isEmpty then "" else s!"what-if (accepted {"|".intercalate c.whatIf}) ") ++
    s!"{rows} graph {Sha256.digest ("\n".intercalate c.graph)}"
  let assume := " ".intercalate (c.assume.map fun (k, v) => s!"{k}={v}")
  let steps := List.range c.lp.steps.length
  let indep := (c.ops.zip c.indep).filterMap fun (g, b) => if b then some g.out else none
  let rejected := (List.range errs.length).filterMap fun i => (errs.getD i none).map (s!"rejected {i} {·}")
  head :: s!"assume {assume}" :: c.stated.map (s!"stated {Protocol.pctEncode ·}") ++
    s!"indep {encode indep}" :: s!"covered {encode (covered c rs)}" :: rejected ++ (steps.flatMap fun k =>
    let target := (c.lp.steps[k]?.map (·.target)).getD 0
    match verdict c errs recipe k with
    | Option.none => let (claims, premises, frag) := readsOf c reads solve k
      let fragment := if frag then "fragment" else "syntactic"
      [s!"{k} {target} certified {c.lp.point.getD target 0} {fragment} {encode claims} {encode premises}"]
    | some why => [s!"{k} {target} uncertified: {why}", blocker target (familyOf why)]) ++
    c.lp.pins.flatMap fun t => [s!"pin {t} uncertified: pinned to a previous solve's value (no chained certificate)",
      blocker t "pinned"]

/-- The reply to a `cert` request (`whatIf`: the families a `cert-whatif` one accepts): its `report`'s lines. -/
def answer (text : String) (whatIf : List String := []) : Except String String := do
  if let some f := whatIf.find? fun f => f.isEmpty || refusedFamilies.contains f then
    throw s!"cert-whatif: no what-if accepts family '{f}'"
  let c ← parse text
  return "\n".intercalate (report { c with whatIf, updated := attainedUpdates c })

end TensorEngine.Core.Cert
