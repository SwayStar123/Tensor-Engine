/- A derivation certificate's checker (`tensor_engine/certificate.py` emits it, `Core/CertData.lean` binds its lines,
   `Core/Attained.lean` reads its claims' attainment, `Core/Verdict.lean` decides each coefficient;
   `docs/research/derivation_certificates.md`).

   A certificate is one lexicographic LP solve over the derivation's bound lines: the graph IR (`op`, `var`), the axis,
   the assumptions (`assume`), each parameter's transform descriptor (`xf`), the lex order (`order`), the pins, the
   stated premises (for the whole derivation, or for one op: `stated <premise> <op output>`) and decided ones. The core
   reports their SHA-256; that they are the traced model's and the derivation's is trusted (the op lines' `reads`,
   `budget`, `unit`, `mapped` and `split` are Python analyses; an `xf` descriptor is trusted to be the parameter's
   transform, only descriptor to structure and rank is verified, `Core/Structure.lean`, `Core/Rank.lean`; the `axis`
   line's ray rates, which a rank cap is read along, are the solve's; for a propagation share, `Proofs/Core/Share.lean`:
   its true value at most 1 and claims.PROPAGATION_SPLIT, and on a contraction's covered read the parsed `pr`/`prd` and
   the covered positions' monotonicity), as are the generated rule sets (`Rules/Gen.lean`) and claim premises
   (`Generated/Rests.lean`, per-op ones by family).

   A row is justified when its justification checks: a term of a named call in the bounded variable's channels (the
   variable its op's; for an attained-change `A` variable, the call reading its inputs' attained parts, its claim
   readings shown attained, `attainedAt`, whose rows' premises the row then rests on); a `require_le`
   of a named call; a recipe bound on a capped kind; an enabled non-laziness desideratum rebuilt from its op's forward
   term, its budget and its single own-change term. A call must be its op's (fields, factor, parameter scales, every
   input's change in its channel); a replay (`Rules/Model.lean` on the branches the call takes, `Linear.specialize`,
   under `Core/Linear.lean`'s guard) is refused where it reads what the engine's Python decided (`Linear.decided`, an
   exact point, a copy deviation, an attained update, the desiderata's coverage) or a claim resting on a premise not
   stated for the reading op. The rows the recipe imposes on the bound graph are rebuilt (`required`), so a row the
   certificate leaves out is not trusted away: `x*` must satisfy every one (a rebuilt row's premises and fragment are
   not reported).

   Coefficient `k` is certified when `x*` satisfies every row and every rebuilt recipe row, and `check` accepts the
   masked LP restricted to step `k` and the steps it reads; `Proofs/Core/Cert.lean`: `x*` is then lexicographically
   maximal over the listed and the recipe's rows in the bound order. The report says whether every replay its rows
   read stays in `Expr.substFrag`, where `Proofs/Core/Replay.lean` proves replay commutes with substitution; the link
   from a checked replay to that lemma is not proved. Lean core only. -/
import TensorEngine.Core.Attained
import TensorEngine.Core.Sha256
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

/-- The regime reads of a rule expression taken in `env`, each operand and gain one term there. -/
def regimeReads (env : Env) (e : Expr) : Except String (List RegimeRead) := do
  let some reads := spineRegimes e | throw "a regime read off its rule's effect spine"
  reads.mapM fun (x, g, s) => do
    let one := fun (what : String) (y : Expr) => match (eval env y).run' {} with
      | .ok [t] => pure t
      | .ok ts => throw s!"a regime {what} of {ts.length} terms"
      | .error e => throw s!"a regime {what}: {e}"
    pure ⟨x, ← one "operand" x, ← one "gain" g, s⟩

/-- Why a replay's terms bound no lower-bound row (an attained change, a non-lazy row, an exact scale): they read a
    propagation share at its bound 1 or a floored divisor's branch above its limit, which the core covers in
    upper-bound rows only (`Proofs/Core/Share.lean`, `Proofs/Core/Floor.lean`). -/
def boundRead (c : Cert) (rp : Replayed) : Option String :=
  (rp.over.find? (!c.acceptsDecided ·)).map fun l =>
    s!"reads {l} (over-stated, not dropped, in a lower-bound row), decided by the engine: no core fact checker"

/-- `e` over-states a read and emits nothing: a `cat` part `Expr.dropOver` drops. -/
def overPart (env : Env) (own : Own) (e : Expr) : Bool :=
  !(e.overstated env own).isEmpty && !e.has fun | .emit .. => true | _ => false

/-- `e` with each over-stated `cat` part dropped (`overPart`), through monotone positions only (the result, a `let`
    body, a `cat`; `eval` of a `cat` appends): what is left gives a sublist of `e`'s terms (trusted, unproved), so a
    lower-bound row may read them. A part elsewhere is not dropped, and its replay is refused (`boundRead`). -/
def _root_.TensorEngine.Rules.Expr.dropOver (env : Env) (own : Own) : Expr → Expr
  | .letE n a b => .letE n a (b.dropOver env own)
  | .cat a b =>
    .cat (if overPart env own a then .none else a.dropOver env own)
      (if overPart env own b then .none else b.dropOver env own)
  | e => e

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
  if !taken.all (·.linear []) then throw s!"the {call.fn} rule of {op.kind} compares an unknown (a symbolic branch)"
  -- a rule's result is its terms: a monotone position (`Expr.decided`)
  let reads := chosen ++ (runs.zip taken).flatMap fun ((env, _), e) => e.decided env own true
  if let some item := reads.find? fun item => !c.acceptsDecided (label item) then
    throw s!"the {call.fn} rule of {op.kind} reads {item}, decided by the engine: no core fact checker"
  -- a branch read above its limit on its stated premise rests on it (`Cert.floorPremised`)
  let floor := if own.floorPremised && taken.any (·.has Expr.isFloorRead) then [floorReading op.floorBound] else []
  -- the gain helpers' claims (`helperClaims`) are read in the call's environment: a helper whose arguments do not
  -- evaluate leaves its claims unknown, so the replay is refused
  let some used := (runs.zip taken).mapM fun ((env, _), e) => (usedExpr env [] e).all
    | throw s!"the {call.fn} rule of {op.kind} reads a gain helper whose arguments do not evaluate"
  let claims := (taken.flatMap Expr.claims ++ condClaims ++ floor ++ used.flatten).eraseDups
  -- the lower reading (share none) under-states: not an over-statement
  let over := { own with lower := false }
  -- a `lower` replay with an over-stated part keeps only the terms of its parts that over-state nothing (`dropOver`)
  let drops := lower && (runs.zip taken).any fun ((env, _), e) => e.has (overPart env over)
  let kept := (runs.zip taken).map fun ((env, _), e) => (env, if drops then e.dropOver env over else e)
  let keptTerms ← if !drops then pure [] else kept.flatMapM fun (env, e) => match (eval env e).run' {} with
    | .ok ts => pure ts
    | .error e => throw s!"the {call.fn} rule of {op.kind} without its over-stated parts: {e}"
  match run.run {} with
  | .ok (ts, eff) =>
    let rp : Replayed :=
      { op := call.op, channel := if call.fn == "forward" then "forward" else ctx.channel,
        terms := if drops then ts.filter keptTerms.contains else ts,
        effects := eff, claims, frag := runs.all (·.2.substFrag),
        attained := (condClaims ++ used.flatten).all (attainedAt c g call.fn),
        attainedOn := ((condClaims ++ used.flatten).flatMap (attainedPremises c g call.fn)).eraseDups,
        regimes := (runs.zip taken).flatMapM fun ((env, _), e) => regimeReads env e,
        over := (kept.flatMap fun (env, e) => e.overstated env over).eraseDups, dropped := drops }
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

/-- The premise the non-laziness desideratum rests on (`assumptions.non_lazy_tensors`). -/
def nonLazyPremise : String := "non-lazy tensors"

/-- A forward scale variable term `t` reads with a negative coefficient. -/
def negativeF (c : Cert) (t : Exp) : Option Nat :=
  t.findSome? fun (k, q) => match k.toList with
    | '$' :: ds => (parseNatChars ds).filter fun i => q < 0 && (c.vars[i]?).any (·.1 == "F")
    | _ => Option.none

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
    pure (match rp.terms.eraseDups with
      | [t] => some t
      | _ => Option.none)
  | .error e => throw s!"call {k} at its inputs' exact scales: {e}"

/-- Each op output's exact scale, in graph order. -/
def exacts (c : Cert) : List (String × Exact) :=
  (List.range c.ops.length).foldl (init := []) fun known j => match c.ops[j]? with
    | some g => known ++ [(g.out, exactOf c known j g)]
    | Option.none => known

/-- What the non-laziness desideratum reads of an op: its forward terms (its exact scale where it has one), its own
    change terms, its calls (every call of the op with its unknowns bound: the engine's attainment reads all it logs)
    and the reruns at its inputs' exact scales (the engine's calls at exact points). -/
structure Lazy where
  forward : List Exp
  own : List Exp
  calls : List Nat
  reruns : List Replayed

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
      let raw := inChannels channels rp
      if let some v := raw.findSome? (negativeF c) then
        throw s!"call {k} reads variable {v} negatively (the engine reads its divisor)"
      match xs with
      | some xs => match replay c k call (some xs) lower with
        | .ok rp => pure [(inChannels channels rp, [rp])]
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
        | .ok rp => match rp.terms.findSome? (negativeF c) with
          | some v => throw s!"call {k} reads variable {v} negatively (the engine reads its divisor)"
          | Option.none => pure (rp.terms, (k, rp))
        | .error e => throw s!"call {k}: {e}"
  let forward := forward.flatten
  -- the row bounds the own change below by the forward terms: none may over-state (`boundRead`)
  if let some (k, why) := (exactRuns ++ sources).findSome? fun (k, rp) => (boundRead c rp).map (k, ·) then
    throw s!"call {k} {why}"
  let (own, reruns) ← changeTerms c rs j g ["shared", "local"] xs true
  if forward.isEmpty then throw s!"{g.out} has no forward term"
  if own.isEmpty then
    let (inherited, _) ← changeTerms c rs j g ["prop", "prop_grown"] Option.none false
    if !inherited.isEmpty || c.ops.any (!·.stream.isEmpty) then
      throw s!"the non-lazy desideratum covers {g.out} through its inherited change only (inherited and carried \
        terms): not rebuilt by the checker"
  pure { forward := forward.eraseDups, own, calls, reruns := exactRuns.map (·.2) ++ reruns }

/-- Op `g`'s non-lazy rows: per forward term, one alternative per own term (`none`: not along the axis). -/
def lazyRows (c : Cert) (g : GOp) (l : Lazy) : List (List (Option Row)) :=
  l.forward.map fun f => l.own.map fun o => termRow c.axis ((f.sub g.budget).sub o) []

/-- Why op `g` is not shown covered by the non-laziness desideratum (`none`: it is). -/
def uncovered (c : Cert) (rs : List Replay) (g : GOp) (l : Lazy) : Option String :=
  let unread := l.calls.find? fun k => match rs.getD k (.error "") with
    | .ok rp => !rp.attained
    | .error _ => true
  if !g.stream.isEmpty then some s!"{g.out} is in stream {g.stream}, which the desideratum does not cover"
  else if l.own.isEmpty then some s!"{g.out}'s own change is empty"
  else if let some k := unread then
    some s!"the core does not show the desideratum covers {g.out}: call {k}'s claim readings are not shown attained"
  else if l.reruns.any (·.dropped) then
    some s!"the core does not show the desideratum covers {g.out}: its own change drops an over-stated part"
  else if l.reruns.any (!·.attained) then
    some s!"the core does not show the desideratum covers {g.out}: a rerun at its inputs' exact scales is not shown \
      attained"
  else if !c.acceptsDecided "update attained" && l.own.any (·.any fun (key, _) => match key.toList with
      | '$' :: ds => (parseNatChars ds).any fun i => (c.vars[i]?).any fun (k, o) => k == "mu" && !c.updated.contains o
      | _ => false) then
    some s!"{g.out}'s own change reads its update as attained (solve.unattained_gradients finds the weak ones): no \
      core fact checker"
  else Option.none

/-- A recipe row, with what it is, or why it is not rebuilt. -/
abbrev Entry := Except String (String × Row)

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
    Except String (List (String × Row)) := do
  let kind := Protocol.str g.fields "kind" ""
  let some k := (recipeCalls c "F" j "forward").head? | throw "no forward call reads its inputs at their forward scales"
  let some call := c.calls[k]? | throw s!"no call {k}"
  let main ← (rs.getD k (.error "")).mapError (s!"call {k}: " ++ ·)
  let enforced := fun (r : RegimeRead) =>
    r.saturates || Generated.desideratumReads.contains (kind, (operandKey r.operand).1)
  let declared ← main.regimes
  if !declared.any enforced then return []
  let some xs := (← inputExacts ex g).mapM id | throw "an input's exact scale is unknown"
  if g.split then throw "its forward reads are split"
  let rerun ← (replay c k call (some xs)).mapError (s!"call {k} at its inputs' exact scales: " ++ ·)
  let reads ← rerun.regimes
  if reads.map (fun r => (r.gain, r.saturates)) != declared.map (fun r => (r.gain, r.saturates)) then
    throw "its regime reads differ at its inputs' exact scales"
  (reads.filter enforced).mapM fun r => do
    let (key, witnessed) := operandKey r.operand
    if !witnessed then throw "a regime read of neither an input nor the parameter's init scale"
    let some row := termRow c.axis (Exp.one.sub (r.value.add r.gain)) [] |
      throw "a regime read of a key neither the axis nor an unknown"
    pure (s!"the nondegenerate read of {g.out}'s {key}", row)

/-- Op `j`'s nondegenerate rows, or why they are not rebuilt. -/
def nondegenerateEntries (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (j : Nat) (g : GOp) : List Entry :=
  let kind := Protocol.str g.fields "kind" ""
  let refuse := fun (why : String) => [(.error s!"the nondegenerate desideratum covers {g.out}'s regime reads: {why}" : Entry)]
  if (Gen.deltaRules kind).any (·.delta.has regime) then refuse "its delta rule reads one, not rebuilt by the checker"
  else match Gen.forwardRules kind with
    | Option.none => refuse "its forward rule is not in the rule model"
    | some r => if !r.forward.has regime then [] else match nondegenerateRows c rs ex j g with
      | .ok rows => rows.map .ok
      | .error e => refuse e

/-- The rows of the desiderata the derivation enables (`assume ds`). -/
def desideratumEntries (c : Cert) (rs : List Replay) : List Entry :=
  let ex := exacts c
  ((Protocol.str c.assume "ds" "-").splitOn "|").flatMap fun family =>
    if family == "-" then []
    else if family == "non_lazy" then (List.range c.ops.length).flatMap fun j => match c.ops[j]? with
      | some g => if g.stream.isEmpty then lazyEntries c rs ex j g else []
      | Option.none => []
    else if family == "nondegenerate" then (List.range c.ops.length).flatMap fun j => match c.ops[j]? with
      | some g => nondegenerateEntries c rs ex j g
      | Option.none => []
    else [.error s!"which tensors the {family} desideratum covers: not rebuilt by the checker"]

/-- What a justified row read: the claims, the premises they rest on, and whether every replay it read stays in
    `Expr.substFrag`. -/
abbrev Read := List String × List String × Bool

/-- Row `r` against its justification: what it read, else why it is rejected. -/
def rowCheck (c : Cert) (replays : List Replay) (r : Row) : Why → Except String Read
  | .rule var calls => do
    let some (kind, _) := c.vars[var]? | throw s!"no variable {var}"
    if !capped kind then throw s!"variable {var} ({kind}) bounds no channel's terms"
    let terms := fun (rp : Replayed) =>
      if (c.ops[rp.op]?).any (ownedBy c · var) then (inChannels (channelsOf kind) rp).map
        (termRow c.axis · [(var, -1)]) else []
    if !kind.startsWith "A" then return ← matching calls (incomplete c) terms
    -- an attained change: the delta rule re-run on the inputs' attained parts, the update live only if attained
    let attained := calls.filter (attainedInputs c (kind.drop 1).toString)
    if attained.isEmpty then
      let unread := "none of its calls reads its inputs at their attained parts (solve._attained_change)"
      return ← (matching calls (fun _ => Option.none) terms).bind fun _ => .error unread
    -- each attained term a lower bound: replayed at the op's share none (`replay`'s `lower`)
    matching attained (fun k => if !c.acceptsDecided "update attained" && liveUpdate c k then some attainedUpdate
      else Option.none) terms true
  | .require calls => matching calls (incomplete c) fun rp =>
    rp.effects.requires.map fun (e, b) => termRow c.axis (e.sub b) []
  | .bound var => do
    let some (kind, _) := c.vars[var]? | throw s!"no variable {var}"
    if !capped kind then throw s!"a bound on variable {var} of kind {kind}, which the recipe does not cap"
    if sameRow r ⟨[(var, 1)], 0⟩ then pure ([], [], true) else throw "not a bound `x ≤ 0`"
  | .desideratum family => do
    if !((Protocol.str c.assume "ds" "-").splitOn "|").contains family then
      throw s!"a {family} desideratum the derivation does not enable (assume ds)"
    if family != "non_lazy" then throw s!"a {family} desideratum: not rebuilt by the checker"
    if !c.stated.contains nonLazyPremise then throw s!"the desideratum rests on {nonLazyPremise}, not stated"
    let ex := exacts c
    let lazy := (List.range c.ops.length).filterMap fun j => (c.ops[j]?).map fun g => (j, g, lazyOf c replays ex j g)
    -- one own term: an alternative of several (a union piece) is not implied by the desideratum
    let found := lazy.findSome? fun (j, g, l) => l.toOption.bind fun l =>
      if l.own.length == 1 && (lazyRows c g l).any (·.any (·.any (sameRow r))) then some (j, g, l) else Option.none
    let unbuilt := lazy.findSome? fun (_, g, l) => match l with
      | .error e => some s!" ({g.out}'s is not rebuilt: {e})"
      | .ok _ => Option.none
    let some (j, g, l) := found |
      throw s!"no op's forward term and single own-change term (from its recipe calls) make the row{unbuilt.getD ""}"
    if let some why := uncovered c replays g l then throw why
    let read := l.calls.filterMap (fun k => (replays.getD k (.error "")).toOption) ++ l.reruns
    let claims := (read.flatMap (·.claims)).eraseDups
    if let some e := unstated c j (restsOn c j claims) then throw e
    pure (claims, ((restsOn c j claims).map (·.2) ++ read.flatMap (·.attainedOn)).eraseDups, read.all (·.frag))
  | .none reason => throw reason
where
  /-- The first of `calls` (none refused by `refuse`) whose replay (`lower`: at its op's share none, its claim
      readings shown attained) has a term making `r`, and what it read. -/
  matching (calls : List Nat) (refuse : Nat → Option String)
      (rows : Replayed → List (Option Row)) (lower : Bool := false) : Except String Read :=
    let tried : List (Nat × Replay) := calls.map fun k => (k, match refuse k, c.calls[k]? with
      | some e, _ => .error e
      | Option.none, some call => if lower then replay c k call Option.none true else replays.getD k (.error "")
      | Option.none, Option.none => .error s!"no call {k}")
    let makes := fun (v : Replayed) => (rows v).any fun row => row.any (sameRow r)
    -- a lower replay bounds an attained change only where its claim readings are shown attained
    let unattained := if lower then tried.findSome? fun (k, out) => match out with
        | .ok v => if makes v && !v.attained then some k else Option.none
        | .error _ => Option.none else Option.none
    match tried.find? fun (_, out) => match out with
        | .ok v => makes v && (!lower || v.attained)
        | .error _ => false, unattained with
    | some (k, .ok rp), _ => match unstated c rp.op (restsOn c rp.op rp.claims) with
      | some e => .error s!"call {k}: {e}"
      | Option.none => .ok (rp.claims, ((restsOn c rp.op rp.claims).map (·.2) ++ rp.attainedOn).eraseDups, rp.frag)
    | _, some k => .error s!"call {k}: its claim readings are not shown attained"
    | _, _ => .error (match tried.findSome? fun (k, out) => match out with
        | .error e => some s!"call {k}: {e}"
        | .ok _ => Option.none with
      | some e => e
      | Option.none => s!"no replayed term of calls {calls} in the variable's channels equals the row")

/-- Row `r`'s rejection (`none`: justified, or of a family the what-if accepts). -/
def rowError (c : Cert) (replays : List Replay) (r : Row) (w : Why) : Option String :=
  match rowCheck c replays r w with
  | .ok _ => Option.none
  | .error e => if c.accepts (familyOf e) then Option.none else some e

/-! ### The recipe's rows

`required` rebuilds the rows the recipe imposes on the bound graph, so a certificate leaving one out is caught. For each
variable of a capped kind: its bound `x ≤ 0` and, for each op owning it, the terms in its kind's channels (own and
emitted) and the requires of the op's calls reading every input as the recipe does (`recipeCall`), in every channel its
kind's rows are built from (`callChannels`). The graph fixes such a call but for what the engine decides (an attained
update): the certificate's calls supply that, the strict check refuses it. Also: a mapped parameter's step bound. Not
rebuilt, so refused: a variable of another kind than these and the free ones (an exact minimum `M`, a trained stream
read `T`), a row reading a forward scale negatively (the engine's row reads its exact or held form), an exactly unit
tensor, an op whose forward reads are split, and in the strict check an op with a copy axis (its deviations are
decided) and an enabled desideratum (which tensors it covers is decided); the what-if takes the certificate's
deviations and desideratum rows as those decisions. -/

/-- A forward scale other than variable `i` that row `r` reads negatively. -/
def negativeRead (c : Cert) (i : Option Nat) (r : Row) : Option Nat :=
  (r.form.find? fun (v, q) => q < 0 && some v != i && (c.vars[v]?).any (·.1 == "F")).map (·.1)

/-- The kinds the LP solves with no rows of their own: parameter scales and free multipliers. -/
def free (kind : String) : Bool := ["sigma", "mu", "grown", "alpha"].contains kind

/-- Call `k`'s rows as a recipe call of variable `i` of `kind`: its terms in the kind's channels minus the variable,
    and its requires; refused where one reads a forward scale negatively; a refusal of a family the what-if accepts
    dropped. -/
def callRows (c : Cert) (rs : List Replay) (i : Nat) (kind : String) (k : Nat) : List Entry :=
  let all : List Entry := if kind.startsWith "A" && !c.acceptsDecided "update attained" && liveUpdate c k then
      [.error s!"call {k} {attainedUpdate}"]
    else match (c.calls[k]?).elim (.error s!"no call {k}") fun call =>
        if kind.startsWith "A" then replay c k call Option.none true else rs.getD k (.error "") with
      | .error e => [.error s!"call {k}: {e}"]
      | .ok rp =>
          let entry := fun (what : String) (row : Option Row) (own : Option Nat) => (row.elim
            (.error s!"{what} is not along {c.axis}") fun r => match negativeRead c own r with
              | some v => .error s!"{what} reads variable {v} negatively (the engine reads its exact or held form)"
              | Option.none => .ok (what, r) : Entry)
          let terms := (inChannels (channelsOf kind) rp).map fun t =>
            entry s!"a term of call {k} bounding variable {i}" (termRow c.axis t [(i, -1)]) (some i)
          -- an attained-change row's terms are a lower replay's; its requires, upper bounds, the call's own replay's
          let requires : List Entry := match if kind.startsWith "A" then rs.getD k (.error "") else .ok rp with
            | .ok own => own.effects.requires.map fun (e, b) =>
              entry s!"a require of call {k}" (termRow c.axis (e.sub b) []) Option.none
            | .error e => [.error s!"call {k}: {e}"]
          terms ++ requires
  all.filter fun e => match e with
    | .error why => !c.accepts (familyOf why)
    | .ok _ => true

/-- Op `j`'s rows in `channel` for variable `i` of `kind`: its recipe calls' rows there, refused where it has none. -/
def slotEntries (c : Cert) (rs : List Replay) (i : Nat) (kind : String) (j : Nat) (channel : String) : List Entry :=
  match recipeCalls c kind j channel with
  | [] => [.error s!"no call of op {j} in channel {channel} reads its inputs as variable {i}'s rows do"]
  | ks => ks.flatMap (callRows c rs i kind)

/-- Capped variable `i`'s rows: its bound, and each owning op's rows from its calls in each of `callChannels`. -/
def varEntries (c : Cert) (rs : List Replay) (i : Nat) (kind : String) : List Entry :=
  .ok (s!"the bound of variable {i}", ⟨[(i, 1)], 0⟩) :: (List.range c.ops.length).flatMap fun j =>
    if (c.ops[j]?).any (ownedBy c · i) then (callChannels kind).flatMap (slotEntries c rs i kind j) else []

/-- A mapped parameter's step bound `mu ≤ 0` (none for a frozen one). -/
def mappedEntries (c : Cert) (g : GOp) : List Entry :=
  match Protocol.pctDecode (Protocol.str g.fields "pname" "_") with
  | .error e => [.error s!"the parameter of {g.out}: {e}"]
  | .ok p => ((varOf c "mu" p).map fun i => .ok (s!"the step bound of mapped {p}", ⟨[(i, 1)], 0⟩)).toList

/-- Why op `g`'s rows are not rebuilt (`none`: they are). -/
def refusedOp (c : Cert) (g : GOp) : Option String :=
  if g.unit && !c.accepts "unit tensor" then
    some s!"{g.out} is exactly unit at init: its rows read its exact scale, not rebuilt by the checker"
  else if g.split && !c.accepts "split reads" then
    some s!"{g.out}'s forward reads are split (own rows, write means): not rebuilt by the checker"
  else if !c.acceptsDecided "copy deviations" && Protocol.str g.fields "copy_axis" "-" != "-" then
    some s!"{g.out}'s copy deviations are decided by the engine (solve's flows): no core fact checker"
  else Option.none

/-- The rows the recipe imposes on the bound graph, and a refusal for each family it does not rebuild. -/
def entries (c : Cert) (rs : List Replay) : List Entry :=
  let desiderata := (desideratumEntries c rs).filter fun e => match e with
    | .error why => !c.accepts (familyOf why)
    | .ok _ => true
  let refused := c.ops.filterMap fun g => (refusedOp c g).map .error
  let byVar := (List.range c.vars.length).flatMap fun i => match c.vars[i]? with
    | some (kind, _) =>
      if capped kind then varEntries c rs i kind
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

/-- Each row's rejection (`none`: justified). -/
def errors (c : Cert) : List (Option String) :=
  let rs := replays c
  (c.lp.rows.zip c.whys).map fun (r, w) => rowError c rs r w

/-- The claims coefficient `k`'s rows read (those its steps' duals weigh) and the stated premises they rest on. -/
def readsOf (c : Cert) (rs : List Replay) (k : Nat) : List String × List String × Bool :=
  let rows := (closure c.lp k).flatMap fun j => ((c.lp.steps[j]?).map fun s => s.dual.filterMap fun (i, y) =>
    if y != 0 then some i else Option.none).getD []
  let read := rows.filterMap fun i => match c.lp.rows[i]?, c.whys[i]? with
    | some r, some w => (rowCheck c rs r w).toOption
    | _, _ => Option.none
  ((read.flatMap (·.1)).eraseDups, (read.flatMap (·.2.1)).eraseDups, read.all (·.2.2))

def encode (names : List String) : String :=
  if names.isEmpty then "-" else ",".intercalate (names.map Protocol.pctEncode)

/-- A blocker line: the family, and whether a what-if may accept it (`refusedFamilies`). -/
def blocker (target : Nat) (family : String) : String :=
  s!"blocker {target} {Protocol.pctEncode family} {if refusedFamilies.contains family then "refused" else "open"}"

/-- `rows <justified> <total> graph <sha256 of the bound lines>` (after `what-if (accepted <families>) ` in a what-if),
    the assumptions, the stated premises, `covered <the ops shown covered by the non-laziness desideratum>`, a line per
    rejected row: `rejected <row> <why>`, a line per step: `<step> <target> certified <x*> fragment|syntactic <claims>
    <premises>` or `uncertified: <verdict>`, and one per pin: `pin <target> uncertified: ...`; each uncertified one
    followed by its `blocker` line. -/
def report (c : Cert) : List String :=
  let rs := replays c
  let errs := errors c
  let recipe := unmet c
  let rows := s!"rows {(errs.filter Option.isNone).length} {errs.length}"
  let head := (if c.whatIf.isEmpty then "" else s!"what-if (accepted {"|".intercalate c.whatIf}) ") ++
    s!"{rows} graph {Sha256.digest ("\n".intercalate c.graph)}"
  let assume := " ".intercalate (c.assume.map fun (k, v) => s!"{k}={v}")
  let steps := List.range c.lp.steps.length
  let rejected := (List.range errs.length).filterMap fun i => (errs.getD i none).map (s!"rejected {i} {·}")
  head :: s!"assume {assume}" :: c.stated.map (s!"stated {Protocol.pctEncode ·}") ++
    c.statedAt.map (fun (p, out) => s!"stated {Protocol.pctEncode p} {Protocol.pctEncode out}") ++
    s!"covered {encode (covered c rs)}" :: rejected ++ (steps.flatMap fun k =>
    let target := (c.lp.steps[k]?.map (·.target)).getD 0
    match verdict c errs recipe k with
    | Option.none => let (claims, premises, frag) := readsOf c rs k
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
