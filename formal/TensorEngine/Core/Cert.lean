/- A derivation certificate's checker (`tensor_engine/certificate.py` emits it;
   `docs/research/derivation_certificates.md`).

   A certificate is one lexicographic LP solve over the derivation's bound lines: the graph IR (`op`, `var`), the axis,
   the assumptions (`assume`), the lex order (`order`), the pins, the stated and decided premises. The core reports
   their SHA-256; that they are the traced model's and the derivation's is trusted (the op lines' `reads`, `budget`,
   `unit`, `mapped` and `split` are Python analyses), as are the generated rule sets (`Rules/Gen.lean`) and claim
   premises (`Generated/Rests.lean`, per-op ones by family).

   A row is justified when its justification checks: a term of a named call in the bounded variable's channels (the
   variable its op's; for an attained-change `A` variable, the call reading its inputs' attained parts); a `require_le`
   of a named call; a recipe bound on a capped kind; an enabled non-laziness desideratum rebuilt from its op's forward
   term, its budget and its single own-change term. A call must be its op's (fields, factor, parameter scales, every
   input's change in its channel); a replay (`Rules/Model.lean` on the branches the call takes, `Linear.specialize`,
   under `Core/Linear.lean`'s guard) is refused where it reads what the engine's Python decided (`Linear.decided`, an
   exact point, a copy deviation, an attained update, the desiderata's coverage) or a claim resting on a premise not
   stated. The rows the recipe imposes on the bound graph are rebuilt (`required`), so a row the certificate leaves
   out is not trusted away: `x*` must satisfy every one (a rebuilt row's premises and fragment are not reported).

   Coefficient `k` is certified when `x*` satisfies every row and every rebuilt recipe row, and `check` accepts the
   masked LP restricted to step `k` and the steps it reads; `Proofs/Core/Cert.lean`: `x*` is then lexicographically
   maximal over the listed and the recipe's rows in the bound order. The report says whether every replay its rows
   read stays in `Expr.substFrag`, where `Proofs/Core/Replay.lean` proves replay commutes with substitution; the link
   from a checked replay to that lemma is not proved. Lean core only. -/
import TensorEngine.Core.Linear
import TensorEngine.Core.Lookup
import TensorEngine.Core.Lp
import TensorEngine.Core.Sha256
import TensorEngine.Generated.Rests
import TensorEngine.Rules.Fields
import TensorEngine.Rules.Model

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Solver

/-- How the certificate justifies one row. -/
inductive Why
  | rule (var : Nat) (calls : List Nat)   -- a term of a call's replay minus the variable `var` bounding it
  | require (calls : List Nat)            -- a call's `require_le(e, b)`: `e - b ≤ 0`
  | bound (var : Nat)                     -- the recipe's Θ(1) bound `var ≤ 0`
  | desideratum (family : String)        -- a recipe desideratum, rebuilt from one op's calls
  | none (reason : String)                -- the certificate holds no justification (the reason the emitter gives)

/-- One op of the graph IR. -/
structure GOp where
  ins : List String                       -- the tensors its rules read: its inputs, then its `reads` (`rules.operands`)
  encs : List String                      -- each input's declared encoding (`_`: none)
  out : String
  stream : String                         -- the residual stream the op is part of ("": none)
  factor : Option (Option Exp)            -- none: no factor; `some none`: a free one; `some (some e)`: fixed `e`
  budget : Exp                            -- how far below its natural scale its own change may be (`solve._own_budget`)
  unit : Bool                             -- its output is exactly unit at init (`Graph.unit_tensors`)
  mapped : Bool                           -- its parameter is read through a value-changing map (`Graph.fixed_inits`)
  split : Bool                            -- its forward reads are split (`solve.reads_own_row`, `solve._mean_parts`)
  fields : Protocol.Fields

structure Call where
  op : Nat
  fn : String
  fields : Protocol.Fields

structure Cert where
  graph : List String                     -- the bound lines, in order (the digest's input)
  ops : List GOp
  vars : List (String × String)           -- each variable's (kind, owner), by index
  axis : String
  order : List Nat                        -- the lex order of the unpinned solved variables (bound)
  lp : Certificate
  calls : List Call
  whys : List Why
  assume : Protocol.Fields                -- the derivation's assumptions (rulecheck fields, `aas` per op), echoed
  stated : List String
  decided : List (String × String)        -- (premise, how): decided by the engine's Python, not stated
  whatIf : List String := []              -- the blocker families a what-if accepts (`accepts`, `acceptsDecided`)

/-- Families no what-if accepts: a refutation, a dual failure, a premise not stated, a pin (no chained certificate),
    or an unclassified refusal. -/
def refusedFamilies : List String := ["recipe row", "infeasible", "LP", "other", "unstated premise", "pinned"]

/-- Whether a what-if (`cert-whatif`) names blocker `family` (`familyOf`); none does in the strict check. A refusal
    family accepts the rows it refuses unchecked (a row no rule justifies: `frozen`, `unemitted`, `union piece`,
    `relaxed desideratum`; a call that never replays: `noise channel`, `symbolic branch`), not just a premise. -/
def Cert.accepts (c : Cert) (family : String) : Bool := !refusedFamilies.contains family && c.whatIf.contains family

/-- `accepts`, or a what-if naming `decided`: every decision of the engine's Python (decided reads and call fields,
    attained updates, desideratum coverage, copy deviations). -/
def Cert.acceptsDecided (c : Cert) (family : String) : Bool := c.accepts family || c.whatIf.contains "decided"

/-- Whether `s` contains `part`. -/
def has (s part : String) : Bool := (s.splitOn part).length > 1

/-- The text of `s` after its first `pre`, up to the next `post`. -/
def between (s pre post : String) : Option String :=
  ((s.splitOn pre)[1]?).bind fun rest => (rest.splitOn post).head?

/-- A decided item's decider label (`Linear.decided`: the text before its parenthesis). -/
def label (item : String) : String := ((item.splitOn " (").head?).getD item

/-- The blocker family of a rejection, as a what-if names it: a decided read or call field by its decider label or
    key, a kind the rebuild refuses by its kind, else by what the checker refuses. -/
def familyOf (why : String) : String :=
  let table := [("frozen_reads", "frozen"), ("union piece", "union piece"), ("no rule emitted", "unemitted"),
    ("desideratum relaxed", "relaxed desideratum"), ("pinned", "pinned"), ("compares an unknown", "symbolic branch"),
    ("update as attained", "update attained"), ("covers (learning", "desideratum coverage"),
    ("desideratum covers", "desideratum coverage"), ("copy deviations are decided", "copy deviations"),
    ("exactly unit", "unit tensor"), ("forward reads are split", "split reads"),
    ("negatively (the engine", "negative read"), ("noise channel", "noise channel"), ("not stated", "unstated premise"),
    ("decided by the engine (", "decided premise"),
    ("a row the recipe imposes", "recipe row"), ("x* violates", "infeasible"), ("LP certificate", "LP")]
  if has why "decided by the engine: no core fact checker" then
    ((between why " reads " " (").orElse fun _ => between why " sets " " (").getD "decided"
  else if has why "whose rows the checker does not rebuild" then s!"kind {(between why "of kind " ",").getD "?"}"
  else ((table.find? fun (part, _) => has why part).map (·.2)).getD "other"

/-! ### Replay -/

/-- The keys a call sets (its inputs and context); `dollar`: those whose values may hold an unknown (the guard's
    tainted reads). The assumptions are the certificate's (`assume`). -/
def dollar : List String := ["xs", "dxs", "sigma", "mu", "grown", "deviations"]
def callKeys : List String := dollar ++ ["p", "channel", "deviation_axis", "exact", "tie"]

/-- The call fields whose values the engine's Python decides (`-` or absent: unset), and the decider. -/
def decidedFields : List (String × String) :=
  [("tie", "an exact tie, its update read whole: copies.ties"),
   ("exact", "an exact point: solve's desiderata and attained runs"), ("deviation_axis", "a copy axis: solve's flows"),
   ("deviations", "copy deviations: solve's flows")]

/-- The noise channels (`rules.NOISE_CHANNELS`): their calls run under `rules.noise_assumptions`, which the checker
    does not rebuild. -/
def noiseChannels : List String := ["noise", "example_noise"]

def hasDollar (s : String) : Bool := s.contains '$'

/-- The variable `$i` alone, coefficient 1. -/
def single : Exp → Option Nat
  | [(k, 1)] => match k.toList with
    | '$' :: ds => parseNatChars ds
    | _ => Option.none
  | _ => Option.none

/-- The `$i` indices of an exponent vector. -/
def unknowns (e : Exp) : List Nat :=
  e.filterMap fun (k, _) => match k.toList with
    | '$' :: ds => parseNatChars ds
    | _ => Option.none

def produced (c : Cert) (t : String) : Bool := c.ops.any (·.out == t)

def isVar (c : Cert) (i : Nat) (kind : String → Bool) (owner : String) : Bool :=
  match c.vars[i]? with
  | some (k, o) => kind k && o == owner
  | Option.none => false

/-- A stream's change variable of `channel`: `Sprop` (init map) or `S` (grown map). -/
def streamChange (channel k : String) : Bool :=
  (channel == "prop" && k == "Sprop") || (channel == "prop_grown" && k == "S")

/-- A change variable of `channel`: `D<channel>`, `A<channel>` or a stream's. -/
def changeIn (channel k : String) : Bool := k == "D" ++ channel || k == "A" ++ channel || streamChange channel k

/-- The variable of `kind` owned by `owner`, as a call writes it (`$i:1`; `_`: none). -/
def slot (c : Cert) (kind owner : String) : Option String :=
  ((List.range c.vars.length).find? (isVar c · (· == kind) owner)).map (s!"${·}:1")

/-- Input `t` read at `x` as the recipe reads it: at its forward variable, or `1` for a graph input. -/
def forwardRead (c : Cert) (x : Exp) (t : String) : Bool :=
  match single x with
  | some i => isVar c i (· == "F") t
  | Option.none => x.isEmpty && !produced c t

/-- The stream `t` is a view of, if any. -/
def streamOf (c : Cert) (t : String) : Option String :=
  (c.ops.find? (·.out == t)).bind fun g => if g.stream.isEmpty then Option.none else some g.stream

/-- Why the call's unknowns are not the graph's (`none`: each is a variable of the tensor or parameter it stands
    for). -/
def unboundKey (c : Cert) (g : GOp) (fn : String) (f : Protocol.Fields) : Except String (Option String) := do
  let xs ← Protocol.list f "xs"
  if xs.length != g.ins.length then return some s!"{xs.length} inputs for an op of {g.ins.length}"
  for (x, t) in xs.zip g.ins do
    if !forwardRead c x t then return some s!"input {t} is not read at its forward variable"
  let channel := Protocol.str f "channel" "shared"
  for (d, t) in (← Protocol.optList f "dxs").zip g.ins do
    if let some e := d then
      let ok := fun i => isVar c i (changeIn channel) t || (streamOf c t).any (isVar c i (streamChange channel))
      if !(single e).any ok then
        return some s!"the change of {t} is not its change variable in channel {channel}"
  let pname := Protocol.str f "pname" "_"
  let keys := ["sigma", "mu", "grown"]
  if pname == "_" then
    if Protocol.str f "p" "0" != "0" || f.any (keys.contains ·.1) then
      return some "parameter scales on an op without one"
  else
    let own := fn == "forward" || channel == "shared"
    let expected := [("p", some "1"), ("sigma", slot c "sigma" pname),
      ("mu", if own then slot c "mu" pname else Option.none),
      ("grown", (slot c "grown" pname).orElse fun _ => slot c "mu" pname)]
    for (key, want) in expected do
      if Protocol.str f key "absent" != want.getD "_" then
        return some s!"the parameter's {key} is not {want.getD "_"} (its variable in a {fn} call in channel {channel})"
  for (d, t) in (← Protocol.context f).deviations.zip g.ins do
    if let some (some e) := d then
      if !(unknowns e).all (isVar c · (fun _ => true) t) then return some s!"the deviation of {t} reads another tensor"
  return Option.none

/-- The fields of a call of op `g` with factor `factor` and activation alignment `aa`: whether its op selects
    (`Lookup.selects` on the graph), its op's (the graph's), the certificate's assumptions, its own, its factor and
    activation alignment. A field is read at its first entry: `selects` is the core's, whatever the rest set. -/
def callFields (c : Cert) (g : GOp) (call : Call) (factor aa : String) : Protocol.Fields :=
  ("selects", if Lookup.selects (produced c) g.ins g.encs then "1" else "0") ::
    g.fields ++ c.assume.filter (·.1 != "aa") ++ call.fields ++ [("factor", factor), ("aa", aa)]

/-- The call's op and fields (`callFields`: its factor the graph's, its activation alignment the op's own entry, else
    the global setting); and whether the op has an own entry. -/
def fieldsOf (c : Cert) (k : Nat) (call : Call) : Except String (GOp × Protocol.Fields × Bool) := do
  let g ← (c.ops[call.op]?).elim (throw s!"no op {call.op}") pure
  if let some (key, _) := call.fields.find? fun (key, _) => !callKeys.contains key then
    throw s!"call {k} sets {key}, a field of its op"
  if let some (key, _) := call.fields.find? fun (key, v) => !dollar.contains key && hasDollar v then
    throw s!"call {k}: an unknown in {key}, which the linearity guard reads as known"
  let some channel := call.fields.lookup "channel" | throw s!"call {k} names no channel"
  if noiseChannels.contains channel then
    throw s!"call {k} is in a noise channel: its assumptions (rules.noise_assumptions) are not rebuilt by the checker"
  let factor ← match g.factor with
    | Option.none => pure "_"
    | some (some e) => pure e.toStr
    | some Option.none => match (List.range c.vars.length).find? (isVar c · (· == "alpha") g.out) with
      | some i => pure s!"${i}:1"
      | Option.none => throw s!"no multiplier variable of {g.out}"
  let entries := (Protocol.str c.assume "aas" "-").splitOn "|"
  let own := entries.findSome? fun e => match e.splitOn ">" with
    | [n, v] => if n == g.out then some v else Option.none
    | _ => Option.none
  let some global := c.assume.lookup "aa" | throw "the assumptions name no activation alignment (aa)"
  let aa := own.getD global
  pure (g, callFields c g call factor aa, own.isSome)

/-- A replayed call: its op, the channel of its terms (`forward` for a forward call), its terms and effects, and the
    claims its taken branches read; or why it was refused. -/
abbrev Replay := Except String (Nat × String × List Exp × Effects × List String × Bool)

def replay (c : Cert) (k : Nat) (call : Call) : Replay := do
  let (g, f, aaEntry) ← fieldsOf c k call
  if let some why ← unboundKey c g call.fn f then throw why
  if let some (key, how) := decidedFields.find? fun (key, _) =>
      !c.acceptsDecided key && (call.fields.lookup key).any (· != "-")
  then throw s!"call {k} sets {key} ({how}), decided by the engine: no core fact checker"
  let op ← Protocol.opInfo f
  let ctx ← Protocol.context f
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
  let (taken, chosen, condClaims) ← ((runs.mapM fun (r : Env × Expr) => r.2.specialize r.1 aaEntry []).run ([], [])).run' {}
  if !taken.all (·.linear []) then throw s!"the {call.fn} rule of {op.kind} compares an unknown (a symbolic branch)"
  let reads := chosen ++ (runs.zip taken).flatMap fun ((env, _), e) => e.decided env aaEntry
  if let some item := reads.find? fun item => !c.acceptsDecided (label item) then
    throw s!"the {call.fn} rule of {op.kind} reads {item}, decided by the engine: no core fact checker"
  match run.run {} with
  | .ok (ts, eff) =>
    pure (call.op, if call.fn == "forward" then "forward" else ctx.channel, ts, eff,
      taken.flatMap Expr.claims ++ condClaims, runs.all (·.2.substFrag))
  | .error e => throw s!"the rule model refused the call: {e}"

/-! ### Rows -/

/-- `t` along `axis` as the row `t + sub ≤ 0` (`none`: `t` has a key that is neither the axis nor an unknown). -/
def termRow (axis : String) (t : Exp) (sub : Form) : Option Row :=
  t.foldlM (init := ({ form := sub, bound := 0 } : Row)) fun r (k, q) =>
    if k == axis then some { r with bound := r.bound - q }
    else match k.toList with
      | '$' :: ds => (parseNatChars ds).map fun i => { r with form := (i, q) :: r.form }
      | _ => Option.none

def sameRow (r s : Row) : Bool :=
  r.bound == s.bound && (clean (r.form ++ s.form.map fun e => (e.1, -e.2))).isEmpty

/-- The (claim, premise) pairs `claims`, read by a call of op `op`, rest on: the table's (`Generated.rests`), and each
    per-op family's premise at the op (`Generated.restsAt`: `<family> at <op's output>`). -/
def restsOn (c : Cert) (op : Nat) (claims : List String) : List (String × String) :=
  let out := ((c.ops[op]?).map (·.out)).getD ""
  (Generated.rests.filter (claims.contains ·.1)) ++
    Generated.restsAt.filterMap fun (claim, family) =>
      if claims.contains claim then some (claim, s!"{family} at {out}") else Option.none

/-- Why the (claim, premise) pairs a replay rests on are not all stated (`none`: they are). A premise the engine's
    Python decided is not stated, even if also listed stated: the core has no checker for that decision yet. -/
def unstated (c : Cert) (rests : List (String × String)) : Option String :=
  let missing := rests.find? fun (_, premise) => !c.stated.contains premise || (c.decided.lookup premise).isSome
  missing.map fun (claim, premise) =>
    match c.decided.lookup premise with
    | some how =>
      let also := if c.stated.contains premise then ", and listed stated" else ""
      s!"{claim} rests on {premise}, decided by the engine ({how}){also}: no core fact checker"
    | Option.none => s!"{claim} rests on {premise}, not stated"

/-- The channels whose terms a variable of this kind bounds: `F` a forward scale, `D<c>` / `A<c>` a change in `c`, a
    stream's `Sprop` its init-map change, `S` its grown-map and own changes (`solve`'s stream rows). -/
def channelsOf (kind : String) : List String :=
  match kind.toList with
  | ['F'] => ["forward"]
  | 'D' :: c | 'A' :: c => [String.ofList c]
  | _ => if kind == "Sprop" then ["prop"] else if kind == "S" then ["prop_grown", "shared", "local"] else []

/-- The kinds the recipe caps at Θ(1): forward scales, changes, the streams' changes. -/
def capped (kind : String) : Bool := !(channelsOf kind).isEmpty

/-- The variable bounds a term of op `g`: of its output, or for a stream kind of its stream. -/
def ownedBy (c : Cert) (g : GOp) (var : Nat) : Bool :=
  match c.vars[var]? with
  | some (k, o) => if k == "Sprop" || k == "S" then !g.stream.isEmpty && o == g.stream else o == g.out
  | Option.none => false

/-- The terms a replay puts in `channels`: its own when its channel is one, and what it emits to one. -/
def inChannels (channels : List String) : String × List Exp × Effects → List Exp
  | (own, ts, eff) =>
    (if channels.contains own then ts else []) ++ (eff.emits.filter (channels.contains ·.1)).map (·.2)

/-- Call `k`'s input changes, each `none` or a variable index. -/
def changeVars (c : Cert) (k : Nat) : List (Option Nat) :=
  match c.calls[k]? with
  | some call => match Protocol.optList call.fields "dxs" with
    | .ok ds => ds.map (·.bind single)
    | .error _ => []
  | Option.none => []

/-- The variable of `kind` that `t` owns. -/
def varOf (c : Cert) (kind t : String) : Option Nat := (List.range c.vars.length).find? (isVar c · (· == kind) t)

/-- Call `k` reads an attained change (`A<c>`): its terms are `solve._attained_change`'s, not a change bound's. -/
def readsAttained (c : Cert) (k : Nat) : Bool :=
  (changeVars c k).any fun d => d.any fun i => (c.vars[i]?).any (·.1.startsWith "A")

/-- Why call `k` is not one the derivation makes for a change bound or a require (`none`: it is): it reads an attained
    change, or leaves out an input's change in its channel (`_` where the input has a `D` variable there). -/
def incomplete (c : Cert) (k : Nat) : Option String := do
  let call ← c.calls[k]?
  let g ← c.ops[call.op]?
  if readsAttained c k then return s!"call {k} reads an attained change (its terms bound an attained variable)"
  guard (call.fn == "delta")
  let channel := Protocol.str call.fields "channel" "shared"
  let left := ((changeVars c k).zip g.ins).find? fun (d, t) => d.isNone && (varOf c ("D" ++ channel) t).isSome
  left.map fun (_, t) => s!"call {k} leaves out the change of {t} in channel {channel}"

/-- Call `k` reads each input's change as `solve._attained_change` does: at its attained part (`A<channel>`) where it
    has one, else at its change bound (`D<channel>`, `_` where none). -/
def attainedInputs (c : Cert) (channel : String) (k : Nat) : Bool :=
  match c.calls[k]? with
  | some call => match c.ops[call.op]? with
    | some g => Protocol.str call.fields "channel" "shared" == channel && (changeVars c k).length == g.ins.length &&
      ((changeVars c k).zip g.ins).all fun (d, t) =>
        d == (varOf c ("A" ++ channel) t).orElse fun _ => varOf c ("D" ++ channel) t
    | Option.none => false
  | Option.none => false

/-- Call `k` runs its parameter's update live (`mu` set): in an attained-change row, that the update is attained,
    which `solve.unattained_gradients` decides. -/
def liveUpdate (c : Cert) (k : Nat) : Bool :=
  (c.calls[k]?).any fun call => Protocol.str call.fields "mu" "_" != "_"

/-- Call `k` is op `op`'s complete delta call in `channel`: each input's change at its variable in the channel (`_`
    only for an input with none), no `exact` point. -/
def complete (c : Cert) (op : Nat) (channel : String) (k : Nat) : Bool :=
  match c.calls[k]?, c.ops[op]? with
  | some call, some g =>
    call.op == op && call.fn == "delta" && Protocol.str call.fields "channel" "shared" == channel &&
      (call.fields.lookup "exact").isNone && (changeVars c k).length == g.ins.length &&
      ((changeVars c k).zip g.ins).all fun (d, t) => d == varOf c ("D" ++ channel) t
  | _, _ => false

/-- Why a live update in an attained-change row, and a desideratum's coverage, are refused in the strict check. -/
def attainedUpdate : String :=
  "reads its update as attained, decided by the engine (solve.unattained_gradients): no core fact checker"
def coverage : String := "is decided by the engine (solve._decide_desiderata): no core fact checker"

/-- The premise the non-laziness desideratum rests on (`assumptions.non_lazy_tensors`). -/
def nonLazyPremise : String := "non-lazy tensors"

/-- What a justified row read: the claims, the premises they rest on, and whether every replay it read stays in
    `Expr.substFrag`. -/
abbrev Read := List String × List String × Bool

/-- Row `r` against its justification: what it read, else why it is rejected. -/
def rowCheck (c : Cert) (replays : List Replay) (r : Row) : Why → Except String Read
  | .rule var calls => do
    let some (kind, _) := c.vars[var]? | throw s!"no variable {var}"
    if !capped kind then throw s!"variable {var} ({kind}) bounds no channel's terms"
    let terms := fun ((op, own, ts, eff, _) : Nat × String × List Exp × Effects × List String × Bool) =>
      if (c.ops[op]?).any (ownedBy c · var) then (inChannels (channelsOf kind) (own, ts, eff)).map
        (termRow c.axis · [(var, -1)]) else []
    if !kind.startsWith "A" then return ← matching calls (incomplete c) terms
    -- an attained change: the delta rule re-run on the inputs' attained parts, the update live only if attained
    let attained := calls.filter (attainedInputs c (kind.drop 1).toString)
    if attained.isEmpty then
      let unread := "none of its calls reads its inputs at their attained parts (solve._attained_change)"
      return ← (matching calls (fun _ => Option.none) terms).bind fun _ => .error unread
    matching attained (fun k => if !c.acceptsDecided "update attained" && liveUpdate c k then some attainedUpdate
      else Option.none) terms
  | .require calls => matching calls (incomplete c) fun (_, _, _, eff, _) =>
    eff.requires.map fun (e, b) => termRow c.axis (e.sub b) []
  | .bound var => do
    let some (kind, _) := c.vars[var]? | throw s!"no variable {var}"
    if !capped kind then throw s!"a bound on variable {var} of kind {kind}, which the recipe does not cap"
    if sameRow r ⟨[(var, 1)], 0⟩ then pure ([], [], true) else throw "not a bound `x ≤ 0`"
  | .desideratum family => do
    if !((Protocol.str c.assume "ds" "-").splitOn "|").contains family then
      throw s!"a {family} desideratum the derivation does not enable (assume ds)"
    if family != "non_lazy" then throw s!"a {family} desideratum: not rebuilt by the checker"
    if !c.stated.contains nonLazyPremise then throw s!"the desideratum rests on {nonLazyPremise}, not stated"
    if !c.acceptsDecided "desideratum coverage" then
      throw s!"which tensors it covers (learning, not exempt, attained) {coverage}"
    -- `1 + f - budget - o ≤ 0` for a forward term `f` of an op whose own change has one term `o`: the shared and local
    -- terms of its complete calls (`complete`), in each channel it changes in
    let indexed := (List.range replays.length).zip replays
    let found := indexed.findSome? fun (_, out) => match out with
      | .ok (op, "forward", fs, _, fc, ff) =>
        let g := c.ops[op]?
        if g.any (!·.stream.isEmpty) then Option.none else
        let out := (g.map (·.out)).getD ""
        let budget := (g.map (·.budget)).getD Exp.one
        let channels := ["shared", "local"].filter fun ch => (varOf c ("D" ++ ch) out).isSome
        let full := channels.map fun ch => indexed.filter fun (k, _) => complete c op ch k
        if full.any (·.isEmpty) then Option.none else
        let own := (full.flatten.filterMap fun (_, r) => r.toOption).flatMap fun (_, ch, ts, eff, oc, of) =>
          (inChannels ["shared", "local"] (ch, ts, eff)).map (·, oc, of)
        match (own.map (·.1)).eraseDups, own with
        | [o], (_, oc, of) :: _ =>
          if fs.any fun f => (termRow c.axis ((f.sub budget).sub o) []).any (sameRow r) then
            some (restsOn c op (fc ++ oc), fc ++ oc, ff && of) else Option.none
        | _, _ => Option.none
      | _ => Option.none
    let some (rests, claims, frag) := found |
      throw "no op's forward term and single own-change term (complete calls, outside a stream) make the row"
    if let some e := unstated c rests then throw e
    pure (claims, rests.map (·.2), frag)
  | .none reason => throw reason
where
  /-- The first of `calls` (none refused by `refuse`) whose replay has a term making `r`, and what it read. -/
  matching (calls : List Nat) (refuse : Nat → Option String)
      (rows : Nat × String × List Exp × Effects × List String × Bool → List (Option Row)) : Except String Read :=
    let tried : List (Nat × Replay) := calls.map fun k => (k, match refuse k with
      | some e => .error e
      | Option.none => replays.getD k (.error s!"no call {k}"))
    match tried.find? fun (_, out) => match out with
        | .ok v => (rows v).any fun row => row.any (sameRow r)
        | .error _ => false with
    | some (k, .ok (op, _, _, _, claims, frag)) => match unstated c (restsOn c op claims) with
      | some e => .error s!"call {k}: {e}"
      | Option.none => .ok (claims, (restsOn c op claims).map (·.2), frag)
    | _ => .error (match tried.findSome? fun (k, out) => match out with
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

/-- Input `t`'s change variable in `channel`: its `D<channel>`, else, for a view of a stream, the stream's change
    there. -/
def changeVar (c : Cert) (channel t : String) : Option Nat :=
  (varOf c ("D" ++ channel) t).orElse fun _ => (streamOf c t).bind fun s =>
    (List.range c.vars.length).find? (isVar c · (streamChange channel) s)

/-- Call `k` is op `op`'s call in `channel` (`forward`: its forward call, in channel `shared`) as the rows of a `kind`
    variable read it: no exact point, each input at its forward variable and, in a change channel, each input's change
    at its attained part (`A<channel>`) for an attained kind where it has one, else at its change variable
    (`changeVar`, `_` where none). -/
def recipeCall (c : Cert) (kind : String) (op : Nat) (channel : String) (k : Nat) : Bool :=
  match c.calls[k]?, c.ops[op]? with
  | some call, some g =>
    let inputs := match Protocol.list call.fields "xs" with
      | .ok xs => xs.length == g.ins.length && (xs.zip g.ins).all fun (x, t) => forwardRead c x t
      | .error _ => false
    let read := if channel == "forward" then "shared" else channel
    let changes := Protocol.str call.fields "channel" "shared" == read && (channel == "forward" ||
      (changeVars c k).length == g.ins.length && ((changeVars c k).zip g.ins).all fun (d, t) =>
        d == if kind.startsWith "A" then (varOf c ("A" ++ channel) t).orElse fun _ => changeVar c channel t
          else changeVar c channel t)
    call.op == op && call.fn == (if channel == "forward" then "forward" else "delta") &&
      (call.fields.lookup "exact").isNone && inputs && changes
  | _, _ => false

/-- The channels whose calls a `kind` variable's rows are built from: its forward call for `F`, else the delta calls in
    every change channel (each emits into the others: `solve._delta_terms`). -/
def callChannels (kind : String) : List String :=
  if kind == "F" then ["forward"] else ["shared", "local", "prop", "prop_grown"]

/-- A forward scale other than variable `i` that row `r` reads negatively. -/
def negativeRead (c : Cert) (i : Option Nat) (r : Row) : Option Nat :=
  (r.form.find? fun (v, q) => q < 0 && some v != i && (c.vars[v]?).any (·.1 == "F")).map (·.1)

/-- The kinds the LP solves with no rows of their own: parameter scales and free multipliers. -/
def free (kind : String) : Bool := ["sigma", "mu", "grown", "alpha"].contains kind

/-- A recipe row, with what it is, or why it is not rebuilt. -/
abbrev Entry := Except String (String × Row)

/-- Call `k`'s rows as a recipe call of variable `i` of `kind`: its terms in the kind's channels minus the variable,
    and its requires; refused where one reads a forward scale negatively; a refusal of a family the what-if accepts
    dropped. -/
def callRows (c : Cert) (rs : List Replay) (i : Nat) (kind : String) (k : Nat) : List Entry :=
  let all : List Entry := if kind.startsWith "A" && !c.acceptsDecided "update attained" && liveUpdate c k then
      [.error s!"call {k} {attainedUpdate}"]
    else match rs.getD k (.error s!"no call {k}") with
      | .error e => [.error s!"call {k}: {e}"]
      | .ok (_, own, ts, eff, _, _) =>
        let terms := (inChannels (channelsOf kind) (own, ts, eff)).map fun t =>
          (s!"a term of call {k} bounding variable {i}", termRow c.axis t [(i, -1)], some i)
        let requires := eff.requires.map fun (e, b) =>
          (s!"a require of call {k}", termRow c.axis (e.sub b) [], (Option.none : Option Nat))
        (terms ++ requires).map fun (what, row, own) =>
          row.elim (.error s!"{what} is not along {c.axis}") fun r => match negativeRead c own r with
            | some v => .error s!"{what} reads variable {v} negatively (the engine reads its exact or held form)"
            | Option.none => .ok (what, r)
  all.filter fun e => match e with
    | .error why => !c.accepts (familyOf why)
    | .ok _ => true

/-- The calls of op `j` in `channel` that are recipe calls of a `kind` variable (`recipeCall`). -/
def recipeCalls (c : Cert) (kind : String) (j : Nat) (channel : String) : List Nat :=
  (List.range c.calls.length).filter (recipeCall c kind j channel)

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
  let decided := if c.acceptsDecided "desideratum coverage" then [] else
    ((Protocol.str c.assume "ds" "-").splitOn "|").filterMap fun family =>
    if family == "-" then Option.none else some (.error s!"which tensors the {family} desideratum covers {coverage}")
  let refused := c.ops.filterMap fun g => (refusedOp c g).map .error
  let byVar := (List.range c.vars.length).flatMap fun i => match c.vars[i]? with
    | some (kind, _) =>
      if capped kind then varEntries c rs i kind
      else if free kind || c.accepts s!"kind {kind}" then []
      else [.error s!"variable {i} is of kind {kind}, whose rows the checker does not rebuild"]
    | Option.none => []
  decided ++ refused ++ byVar ++ c.ops.flatMap fun g => if g.mapped then mappedEntries c g else []

/-- The rows the recipe imposes on the bound graph, each with what it is; or the first reason one is not rebuilt. -/
def required (c : Cert) (rs : List Replay) : Except String (List (String × Row)) := (entries c rs).mapM id

/-! ### Verdicts -/

/-- The steps whose targets step `j`'s duals read (a nonzero coefficient on a fixed variable). -/
def reads (lp : Certificate) (j : Nat) : List Nat :=
  match lp.steps[j]? with
  | some s => ((normalize (combine lp.rows s.dual)).filter fun e => e.2 != 0 && e.1 != s.target).filterMap
      fun e => lp.order.idxOf? e.1
  | Option.none => []

partial def reach (lp : Certificate) (todo seen : List Nat) : List Nat :=
  match todo with
  | [] => seen
  | j :: rest => if seen.contains j then reach lp rest seen else reach lp (reads lp j ++ rest) (j :: seen)

/-- Step `k` and the steps it reads, transitively (their indices, ascending). -/
def closure (lp : Certificate) (k : Nat) : List Nat := (reach lp [k] []).mergeSort (· ≤ ·)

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

/-- The rows with each rejected one replaced by `0 ≤ 0`. -/
def masked (rows : List Row) (errors : List (Option String)) : List Row :=
  (rows.zip errors).map fun (r, e) => if e.isSome then ⟨[], 0⟩ else r

/-- Coefficient `k`'s LP: the masked rows, step `k` and the steps it reads, no pins. -/
def sub (c : Cert) (rows : List Row) (k : Nat) : Certificate :=
  { c.lp with rows, pins := [], steps := (closure c.lp k).filterMap (c.lp.steps[·]?) }

/-- The first row `x*` violates. -/
def violated (lp : Certificate) : Option Nat :=
  lp.rows.findIdx? fun r => !decide (Solver.eval r.form lp.at ≤ r.bound)

/-- A pinned variable coefficient `k`'s steps read. -/
def pinRead (c : Cert) (k : Nat) : Option Nat :=
  (closure c.lp k).findSome? fun j => (c.lp.steps[j]?).bind fun s =>
    ((normalize (combine c.lp.rows s.dual)).find? fun e => e.2 != 0 && c.lp.pins.contains e.1).map (·.1)

/-- Why coefficient `k` is not certified (`none`: it is): a row `x*` violates, a pin its steps read, the first
    rejected row its LP's duals read, the LP, or `recipe` (`unmet c`, computed once per report). -/
def verdict (c : Cert) (errors : List (Option String)) (recipe : Option String) (k : Nat) : Option String :=
  match violated c.lp with
  | some i => some s!"x* violates row {i}"
  | Option.none =>
    let lp := sub c (masked c.lp.rows errors) k
    if check lp then recipe
    else match pinRead c k with
      | some v => some s!"reads pinned variable {v} (a previous solve's value: no chained certificate)"
      | Option.none =>
        let used := (lp.steps.flatMap (·.dual.map (·.1))).mergeSort (· ≤ ·)
        match used.find? (errors.getD · none |>.isSome) with
        | some i => some s!"row {i}: {(errors.getD i none).getD ""}"
        | Option.none => some "the LP certificate does not check"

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
    the assumptions, the stated premises, a line per rejected row: `rejected <row> <why>`, a line per step: `<step>
    <target> certified <x*> fragment|syntactic <claims> <premises>` or `uncertified: <verdict>`, and one per pin: `pin
    <target> uncertified: ...`; each uncertified one followed by its `blocker` line. -/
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
  head :: s!"assume {assume}" :: c.stated.map (s!"stated {Protocol.pctEncode ·}") ++ rejected ++ (steps.flatMap fun k =>
    let target := (c.lp.steps[k]?.map (·.target)).getD 0
    match verdict c errs recipe k with
    | Option.none => let (claims, premises, frag) := readsOf c rs k
      let fragment := if frag then "fragment" else "syntactic"
      [s!"{k} {target} certified {c.lp.point.getD target 0} {fragment} {encode claims} {encode premises}"]
    | some why => [s!"{k} {target} uncertified: {why}", blocker target (familyOf why)]) ++
    c.lp.pins.flatMap fun t => [s!"pin {t} uncertified: pinned to a previous solve's value (no chained certificate)",
      blocker t "pinned"]

/-! ### Parsing (`tensor_engine/certificate.py` writes it) -/

def rat (s : String) : Except String Rat :=
  (parseRat s).elim (throw s!"bad rational '{s}'") pure

def nat (s : String) : Except String Nat :=
  (parseNatChars s.toList).elim (throw s!"bad index '{s}'") pure

/-- `i:q,i:q` (`-`: empty). -/
def pairs (s : String) : Except String (List (Nat × Rat)) :=
  if s == "-" then pure [] else (s.splitOn ",").mapM fun item => match item.splitOn ":" with
    | [i, q] => do pure (← nat i, ← rat q)
    | _ => throw s!"bad entry '{item}'"

def nats (s : String) : Except String (List Nat) := if s == "-" then pure [] else (s.splitOn ",").mapM nat

def why : List String → Except String Why
  | ["rule", v, ks] => do pure (.rule (← nat v) (← nats ks))
  | ["require", ks] => do pure (.require (← nats ks))
  | ["bound", v] => do pure (.bound (← nat v))
  | ["desideratum", family] => pure (.desideratum family)
  | ["none", n] => do pure (.none (← Protocol.pctDecode n))
  | ts => throw s!"bad justification {ts}"

/-- An `op` line's tokens: `in=a;b reads=c|- enc=e;_ out=t stream=s|- factor=_|free|<mono> budget=<mono>
    unit=0|1 mapped=0|1 split=0|1` and its op fields, all free of unknowns; a `selects` field is dropped (`fieldsOf`
    decides it). -/
def gop (tokens : List String) : Except String GOp := do
  let f := Protocol.parseFields tokens
  if let some (key, _) := f.find? (hasDollar ·.2) then throw s!"an unknown in the graph's field {key}"
  let names (s : String) : Except String (List String) :=
    if s == "-" then pure [] else (s.splitOn ";").mapM Protocol.pctDecode
  let budget ← Protocol.parseMono (Protocol.str f "budget" "1")
  let factor ← match Protocol.str f "factor" "_" with
    | "_" => pure Option.none
    | "free" => pure (some Option.none)
    | m => do pure (some (some (← Protocol.parseMono m)))
  pure { ins := (← names (Protocol.str f "in" "-")) ++ (← names (Protocol.str f "reads" "-")),
         encs := ← names (Protocol.str f "enc" "-"),
         out := ← Protocol.pctDecode (Protocol.str f "out"),
         stream := ← match Protocol.str f "stream" "-" with
           | "-" => pure ""
           | s => Protocol.pctDecode s,
         factor, budget, unit := Protocol.str f "unit" "0" == "1", mapped := Protocol.str f "mapped" "0" == "1",
         split := Protocol.str f "split" "0" == "1",
         fields := f.filter fun (k, _) =>
           !["in", "reads", "enc", "out", "stream", "factor", "budget", "unit", "mapped", "split", "selects"].contains
             k }

def line (c : Cert) (l : String) : Except String Cert := do
  match (l.splitOn " ").filter (!·.isEmpty) with
  | [] => pure c
  | "op" :: i :: fs => do
    if (← nat i) != c.ops.length then throw s!"op {i} out of order"
    pure { c with graph := c.graph ++ [l], ops := c.ops ++ [← gop fs] }
  | ["var", i, k, o] => do
    if (← nat i) != c.vars.length then throw s!"variable {i} out of order"
    pure { c with graph := c.graph ++ [l], vars := c.vars ++ [(k, ← Protocol.pctDecode o)] }
  | ["axis", a] => pure { c with graph := c.graph ++ [l], axis := a }
  | ["order", ts] => pure { c with graph := c.graph ++ [l], order := ← nats ts }
  | ["row", b, f] => pure { c with lp.rows := c.lp.rows ++ [⟨← pairs f, ← rat b⟩] }
  | ["pin", i] => pure { c with graph := c.graph ++ [l], lp.pins := c.lp.pins ++ [← nat i] }
  | "point" :: qs => pure { c with lp.point := ← qs.mapM rat }
  | ["step", t, d] => pure { c with lp.steps := c.lp.steps ++ [⟨← nat t, ← pairs d⟩] }
  | "call" :: op :: fn :: fs => pure { c with calls := c.calls ++ [⟨← nat op, fn, Protocol.parseFields fs⟩] }
  | "why" :: w => pure { c with whys := c.whys ++ [← why w] }
  | "assume" :: fs => do
    let f := Protocol.parseFields fs
    if let some (key, _) := f.find? (hasDollar ·.2) then throw s!"an unknown in the assumption {key}"
    if let some (key, _) := f.find? ((callKeys ++ ["factor"]).contains ·.1) then
      throw s!"the assumptions set {key}, a field of a call or op"
    pure { c with graph := c.graph ++ [l], assume := f }
  | ["stated", n] => pure { c with graph := c.graph ++ [l], stated := c.stated ++ [← Protocol.pctDecode n] }
  | ["decided", n, how] =>
    let premise := (← Protocol.pctDecode n, ← Protocol.pctDecode how)
    pure { c with graph := c.graph ++ [l], decided := c.decided ++ [premise] }
  | ts => throw s!"bad certificate line {ts.take 3}"

def parse (text : String) : Except String Cert := do
  let empty : Cert := { graph := [], ops := [], vars := [], axis := "", order := [], lp := ⟨[], [], 0, [], [], [], [], [], []⟩,
                        calls := [], whys := [], assume := [], stated := [], decided := [] }
  let c ← (text.splitOn "\n").foldlM line empty
  if c.whys.length != c.lp.rows.length then throw s!"{c.whys.length} justifications for {c.lp.rows.length} rows"
  let targets := c.lp.steps.map (·.target)
  if targets != c.order then throw "the steps are not the bound lex order"
  if let some t := (targets ++ c.lp.pins).find? (· ≥ c.vars.length) then throw s!"no variable {t}"
  pure { c with lp.baseRowCount := c.lp.rows.length }

/-- The reply to a `cert` request (`whatIf`: the families a `cert-whatif` one accepts): its `report`'s lines. -/
def answer (text : String) (whatIf : List String := []) : Except String String := do
  if let some f := whatIf.find? fun f => f.isEmpty || refusedFamilies.contains f then
    throw s!"cert-whatif: no what-if accepts family '{f}'"
  return "\n".intercalate (report { ← parse text with whatIf })

end TensorEngine.Core.Cert
