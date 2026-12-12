/- A derivation certificate's lines and what they bind (`tensor_engine/certificate.py` emits them, `Core/Cert.lean`
   checks them): the graph IR's ops and variables, each rule call's fields (`fieldsOf`), the rows' justifications, the
   calls and channels a variable's rows read, and the parser. Free of the rule executor, which only the check replays.
   Lean core only. -/
import TensorEngine.Core.Coherence
import TensorEngine.Core.Linear
import TensorEngine.Core.Lookup
import TensorEngine.Core.Lp
import TensorEngine.Core.Rank
import TensorEngine.Generated.Rests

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
  stream : Option String                  -- the residual stream the op starts or updates
  param : Option String                   -- decoded parameter name (the rule fields keep its token)
  factor : Option (Option Exp)            -- none: no factor; `some none`: a free one; `some (some e)`: fixed `e`
  budget : Exp                            -- how far below its natural scale its own change may be (`solve._own_budget`)
  unit : Bool                             -- its output is exactly unit at init (`Graph.unit_tensors`)
  mapped : Bool                           -- its parameter is read through a value-changing map (`Graph.fixed_inits`)
  split : Bool                            -- its forward reads are split (`solve.reads_own_row`, `solve._mean_parts`)
  zero : Bool                             -- its output is exactly zero at init (onset.zero_at_init)
  draw : Bool                             -- its parameter is a sign-symmetric zero-mean draw (`sign_symmetric_draw`)
  psum : Bool                             -- every coordinate it sums over has a parameter axis (`rules.summed_links`)
  loss : Bool                             -- its output is a loss input (`Graph.loss_inputs`)
  sends : List Bool                       -- per input, it sends a gradient there (`backward_cuts`, `gradient_reach`)
  csum : Bool                             -- a bounded copy sum cuts its inputs' gradients (`solve.copy_cut_sites`)
  osum : Bool                             -- a bounded copy sum cuts its parameter's own gradient (likewise)
  live : Bool                             -- it passes its parameter a gradient (`gradient_reach`'s live uses)
  fields : Protocol.Fields
deriving BEq

structure Call where
  op : Nat
  fn : String
  fields : Protocol.Fields

structure Cert where
  graph : List String                     -- the bound lines, in order (the digest's input)
  ops : List GOp
  vars : List (String × String)           -- each variable's (kind, owner), by index
  axis : String
  weights : Exp := []                     -- the ray's rate per scaling axis (`axis`; a named axis: itself at rate 1)
  order : List Nat                        -- the lex order of the unpinned solved variables (bound)
  given : List (Nat × Rat) := []          -- exponents given to the derivation, not solved
  lp : Certificate
  calls : List Call
  whys : List Why
  assume : Protocol.Fields                -- the derivation's assumptions (rulecheck fields, `aas` per op), echoed
  stated : List String
  decided : List (String × String)        -- (premise, how): decided by the engine's Python, not stated
  xfs : List (String × Structure.Desc) := []  -- each parameter's transform descriptor (`xf`), by its `st` token
  whatIf : List String := []              -- the blocker families a what-if accepts (`accepts`, `acceptsDecided`)
  streams : List Dependence.Carry := []    -- the repeated blocks and their local parameters
  indep : List Bool := []                 -- per op, whether the core discharges the forward independence premises
  clt : List Bool := []                   -- per op, whether the core reads its sums CLT (`Coherence.decide`, `parse`)
  updated : List String := []             -- the parameters whose update the core shows attained (`attainedUpdates`)

/-- Families no what-if accepts: a refutation, a dual failure, a premise not stated, an unjustified pin,
    or an unclassified refusal. -/
def refusedFamilies : List String := ["recipe row", "infeasible", "LP", "other", "unstated premise", "pinned"]

/-- Whether a what-if (`cert-whatif`) names blocker `family` (`familyOf`); none does in the strict check. A refusal
    family accepts the rows it refuses unchecked (a row no rule justifies: `frozen`, `unemitted`, `union piece`,
    `relaxed desideratum`; a call that never replays: `noise channel`, `symbolic branch`), not just a premise. -/
def Cert.accepts (c : Cert) (family : String) : Bool := !refusedFamilies.contains family && c.whatIf.contains family

/-- `accepts`, or a what-if naming `decided`: every decision of the engine's Python (decided reads and call fields,
    attained updates, copy deviations). -/
def Cert.acceptsDecided (c : Cert) (family : String) : Bool := c.accepts family || c.whatIf.contains "decided"

/-- Whether `s` contains `part`. -/
def has (s part : String) : Bool := (s.splitOn part).length > 1

/-- The text of `s` after its first `pre`, up to the next `post`. -/
def between (s pre post : String) : Option String :=
  ((s.splitOn pre)[1]?).bind fun rest => (rest.splitOn post).head?

/-- The blocker family of a rejection, as a what-if names it: a decided read or call field by its decider label or
    key, a kind the rebuild refuses by its kind, else by what the checker refuses. -/
def familyOf (why : String) : String :=
  let table := [("frozen_reads", "frozen"), ("union piece", "union piece"), ("no rule emitted", "unemitted"),
    ("desideratum relaxed", "relaxed desideratum"), ("compares an unknown", "symbolic branch"),
    ("update as attained", "update attained"),
    ("desideratum covers", "desideratum coverage"), ("copy deviations are decided", "copy deviations"),
    ("exactly unit", "unit tensor"), ("forward reads are split", "split reads"),
    ("negatively (the engine", "negative read"), ("noise channel", "noise channel"), ("not stated", "unstated premise"),
    ("decided by the engine (", "decided premise"),
    ("a row the recipe imposes", "recipe row"), ("x* violates", "infeasible"), ("LP certificate", "LP"),
    ("pinned", "pinned")]
  if has why "decided by the engine: no core fact checker" then
    ((between why " reads " " (").orElse fun _ => between why " sets " " (").getD "decided"
  else if has why "whose rows the checker does not rebuild" then s!"kind {(between why "of kind " ",").getD "?"}"
  else ((table.find? fun (part, _) => has why part).map (·.2)).getD "other"

/-! ### Calls -/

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
  (c.ops.find? (·.out == t)).bind (·.stream)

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
  let keys := ["sigma", "mu", "grown"]
  match g.param with
  | none =>
    if Protocol.str f "p" "0" != "0" || f.any (keys.contains ·.1) then
      return some "parameter scales on an op without one"
  | some pname =>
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

/-- Parameter `n`'s transform descriptor: its last `xf` line's. -/
def Cert.xfOf (c : Cert) (n : String) : Option Structure.Desc := (c.xfs.reverse.find? (·.1 == n)).map (·.2)

/-- Whether the core decides parameter `n`'s update rank: it has an `xf` line whose rank is not exact (an exact rank's
    value is the `ur` entry's). -/
def Cert.coreRank (c : Cert) (n : String) : Bool := (c.xfOf n).any (·.rank != .exact)

/-- The op as read by both forward decisions. A zero-init parameter can grow even at a nonzero output. -/
def GOp.node (g : GOp) (c : Cert) : Dependence.Node :=
  { ins := g.ins, out := g.out, draw := g.draw, psum := g.psum, stream := g.stream, param := g.param,
    zero := g.zero || g.param.any fun p => !c.vars.contains ("sigma", p) }

/-- Whether the core decides op `j`'s init coherence: its sums CLT (`Core/Coherence.lean`). -/
def Cert.coreCoherent (c : Cert) (j : Nat) : Bool := c.clt.getD j false

/-- Whether op `g`'s floored-divisor branch (`floorReading` of its `floor_bound` field) rests on its per-op premise
    (`Generated.readingsAt`'s family for the reading, `<family> at <op>`), stated and not decided by the engine. -/
def Cert.floorPremised (c : Cert) (g : GOp) (f : Protocol.Fields) : Bool :=
  let reading := floorReading (Protocol.str f "floor_bound" "0" == "1")
  Generated.readingsAt.any fun (key, family) => key == reading &&
    let premise := s!"{family} at {g.out}"
    c.stated.contains premise && (c.decided.lookup premise).isNone

/-- The call's op and fields (`callFields`: its factor the graph's, its activation alignment the op's own entry, else
    the global setting); and whether the op has an own entry, its parameter an `xf` line and a rank the core decides,
    and its floored-divisor branch a stated premise. -/
def fieldsOf (c : Cert) (k : Nat) (call : Call) : Except String (GOp × Protocol.Fields × Own) := do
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
    | [n, v] => if n == Protocol.str g.fields "oname" then some v else Option.none
    | _ => Option.none
  let some global := c.assume.lookup "aa" | throw "the assumptions name no activation alignment (aa)"
  let f := callFields c g call factor (own.getD global)
  let n := Protocol.str f "pname" "_"
  pure (g, f, { aa := own.isSome, xf := c.xfs.any (·.1 == n), rank := c.coreRank n,
                coherent := c.coreCoherent call.op, floorPremised := c.floorPremised g f })

/-- A replayed call: its op, the channel of its terms (`forward` for a forward call), its terms and effects, the
    claims its taken branches read, whether every replay it ran stays in `Expr.substFrag`, whether every claim its
    results rest on (`usedExpr`) is shown attained (`attainedAt`), whether it reads a regime, and the decided reads it
    over-states (`over`, `Expr.overstated`). -/
structure Replayed where
  op : Nat
  channel : String
  terms : List Exp
  effects : Effects
  claims : List String
  frag : Bool
  attained : Bool
  regimes : Bool
  over : List String
  /-- An over-stated part was dropped (`Expr.dropOver`): its terms are a lower bound, not the change. -/
  dropped : Bool := false

abbrev Replay := Except String Replayed

/-- The assumptions with each `xf` line's parameter at the core's structure, read over its `st` entry (`structureOf`:
    the last entry wins). -/
def Cert.withStructures (c : Cert) (a : Assumptions) : Assumptions :=
  { a with structures := a.structures ++ c.xfs.map fun (n, d) => (n, d.decide.str) }

/-- The assumptions with each parameter whose rank the core decides at the core's rank on the certificate's ray, in
    place of its `ur` entries (`rankOf`: the last entry wins; none: no entry). -/
def Cert.withRanks (c : Cert) (a : Assumptions) : Assumptions :=
  { a with updateRanks := a.updateRanks.filter (!c.coreRank ·.1) ++ c.xfs.filterMap fun (n, _) =>
      if c.coreRank n then ((c.xfOf n).bind (·.rank.setting c.weights c.axis)).map (n, ·) else none }

/-- Fields `f` with the inputs' forward scales `xs`. -/
def withInputs (f : Protocol.Fields) (xs : List Exp) : Protocol.Fields :=
  let text := if xs.isEmpty then "-" else ";".intercalate (xs.map Exp.toStr)
  f.map fun (k, v) => (k, if k == "xs" then text else v)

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

/-- The premises discharged at a use with a fresh draw and no zero upstream. -/
def independentPremises : List String := ["random forward independence", "vanishing Z-dot"]

/-- The (claim, premise) pairs `claims`, read by a call of op `op`, rest on: the table's (`Generated.rests`), and each
    per-op family's premise at the op (`Generated.restsAt`, and `Generated.readingsAt` for a rule reading no claim
    carries: `<family> at <op's output>`). -/
def claimRests (c : Cert) (op : Nat) (claims : List String) : List (String × String) :=
  let out := ((c.ops[op]?).map (·.out)).getD ""
  (Generated.rests.filter (claims.contains ·.1)) ++
    (Generated.restsAt ++ Generated.readingsAt).filterMap fun (claim, family) =>
      if claims.contains claim then some (claim, s!"{family} at {out}") else Option.none

/-- Only the two forward premises can be discharged, and only at a use shown independent. -/
def restsOn (c : Cert) (op : Nat) (claims : List String) : List (String × String) :=
  (claimRests c op claims).filter fun (_, premise) =>
    !(c.indep.getD op false && independentPremises.contains premise)

/-- Why the (claim, premise) pairs a replay rests on are not all stated (`none`: they are). A premise the engine's
    Python decided is not stated, even if also listed stated, unless discharged at this use. -/
def unstated (c : Cert) (rests : List (String × String)) : Option String :=
  let missing := rests.find? fun (_, premise) => !c.stated.contains premise || (c.decided.lookup premise).isSome
  missing.map fun (claim, premise) =>
    match c.decided.lookup premise with
    | some how =>
      let also := if c.stated.contains premise then ", and listed stated" else ""
      let why := if independentPremises.contains premise then "not shown by the core at this use"
        else "no core fact checker"
      s!"{claim} rests on {premise}, decided by the engine ({how}){also}: {why}"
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
  | some (k, o) => if k == "Sprop" || k == "S" then some o == g.stream else o == g.out
  | Option.none => false

/-- The terms a replay puts in `channels`: its own when its channel is one, and what it emits to one. -/
def inChannels (channels : List String) (r : Replayed) : List Exp :=
  (if channels.contains r.channel then r.terms else []) ++ (r.effects.emits.filter (channels.contains ·.1)).map (·.2)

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

/-- Call `k` runs its parameter's update live (`mu` set) where the core does not show it attained (`updated`): in an
    attained-change row, it reads the update as attained, which `solve.unattained_gradients` decides. -/
def liveUpdate (c : Cert) (k : Nat) : Bool :=
  (c.calls[k]?).any fun call => Protocol.str call.fields "mu" "_" != "_" &&
    (c.ops[call.op]?).all fun g => g.param.all (!c.updated.contains ·)

/-- Why a live update the core does not show attained is refused in an attained-change row in the strict check. -/
def attainedUpdate : String :=
  "reads its update as attained, decided by the engine (solve.unattained_gradients): the core shows no attained \
    gradient path to it (Core/Gradient.lean)"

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

/-- The calls of op `j` in `channel` that are recipe calls of a `kind` variable (`recipeCall`). -/
def recipeCalls (c : Cert) (kind : String) (j : Nat) (channel : String) : List Nat :=
  (List.range c.calls.length).filter (recipeCall c kind j channel)

/-! ### Recipe checks on replayed data -/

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

/-- What the non-laziness desideratum reads of an op: its forward terms (its exact scale where it has one), its own
    change terms, its calls (every call of the op with its unknowns bound: the engine's attainment reads all it logs)
    and the reruns at its inputs' exact scales (the engine's calls at exact points). -/
structure Lazy where
  forward : List Exp
  own : List Exp
  calls : List Nat
  reruns : List Replayed

/-- Op `g`'s non-lazy rows: per forward term, one alternative per own term (`none`: not along the axis). -/
def lazyRows (c : Cert) (g : GOp) (l : Lazy) : List (List (Option Row)) :=
  l.forward.map fun f => l.own.map fun o => termRow c.axis ((f.sub g.budget).sub o) []

/-- Why op `g` is not shown covered by the non-laziness desideratum (`none`: it is). -/
def uncovered (c : Cert) (rs : List Replay) (g : GOp) (l : Lazy) : Option String :=
  let unread := l.calls.find? fun k => match rs.getD k (.error "") with
    | .ok rp => !rp.attained
    | .error _ => true
  if let some stream := g.stream then some s!"{g.out} is in stream {stream}, which the desideratum does not cover"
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

/-- A forward scale other than variable `i` that row `r` reads negatively. -/
def negativeRead (c : Cert) (i : Option Nat) (r : Row) : Option Nat :=
  (r.form.find? fun (v, q) => q < 0 && some v != i && (c.vars[v]?).any (·.1 == "F")).map (·.1)

/-- The kinds the LP solves with no rows of their own: parameter scales and free multipliers. -/
def free (kind : String) : Bool := ["sigma", "mu", "grown", "alpha"].contains kind

/-- A mapped parameter's step bound `mu ≤ 0` (none for a frozen one). -/
def mappedEntries (c : Cert) (g : GOp) : List Entry :=
  g.param.toList.flatMap fun p =>
    ((varOf c "mu" p).map fun i => .ok (s!"the step bound of mapped {p}", ⟨[(i, 1)], 0⟩)).toList

/-- Why op `g`'s rows are not rebuilt (`none`: they are). -/
def refusedOp (c : Cert) (g : GOp) : Option String :=
  if g.unit && !c.accepts "unit tensor" then
    some s!"{g.out} is exactly unit at init: its rows read its exact scale, not rebuilt by the checker"
  else if g.split && !c.accepts "split reads" then
    some s!"{g.out}'s forward reads are split (own rows, write means): not rebuilt by the checker"
  else if !c.acceptsDecided "copy deviations" && Protocol.str g.fields "copy_axis" "-" != "-" then
    some s!"{g.out}'s copy deviations are decided by the engine (solve's flows): no core fact checker"
  else Option.none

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

def names (s : String) : Except String (List String) :=
  if s == "-" then pure [] else (s.splitOn ";").mapM Protocol.pctDecode

/-- Compare the monomial slots of `Protocol.opInfo` and `Protocol.assumptions` modulo projection onto an axis.
    Names, flags, exact-rank markers and the structure of lists must still match. -/
def sameField (k v w : String) : Bool :=
  let mono := fun (x y : String) => x == y ||
    ((Protocol.parseMono x).toOption.isSome && (Protocol.parseMono y).toOption.isSome)
  let parts := fun (sep : String) (cmp : String → String → Bool) (x y : String) =>
    let xs := x.splitOn sep
    let ys := y.splitOn sep
    xs.length == ys.length && (xs.zip ys).all fun (a, b) => cmp a b
  let dim := fun (x y : String) => match x.splitOn "~", y.splitOn "~" with
    | [a, u], [b, t] => a == b && mono u t
    | _, _ => false
  let entry := fun (x y : String) => match x.splitOn ">", y.splitOn ">" with
    | [a, u, s], [b, t, r] => k == "bm" && a == b && s == r && mono u t
    | [a, u], [b, t] => a == b && match k with
      | "ic" => parts ";" dim u t
      | "ur" => u.startsWith "=" == t.startsWith "=" &&
        mono (u.dropPrefix "=").toString (t.dropPrefix "=").toString
      | "pr" | "ao" => mono u t
      | _ => false
    | _, _ => false
  v == w || match k with
    | "pr" | "ao" | "bm" | "ur" | "ic" => parts "|" entry v w
    | "insizes" | "infeat" => parts ";" mono v w
    | "pin" | "pout" | "over" | "outsize" | "positions" | "action_positions" | "backward_action_positions"
    | "keys" | "queries" | "depth" | "size" | "top" | "rows" | "block" | "stack_depth" | "read_share"
    | "mean_collision" | "hidden_diagonal" | "targets" | "kernel" | "group" | "support" | "support_over"
    | "memory" | "defect" | "copy_axis_size" | "routed_output" | "prd" => mono v w
    | _ => false

/-- An `op` line's tokens: `in=a;b reads=c|- enc=e;_ out=t stream=s|- factor=_|free|<mono> budget=<mono>
    unit=0|1 mapped=0|1 split=0|1 zero=0|1 draw=0|1 psum=0|1 loss=0|1 sends=0;1|- csum=0|1 osum=0|1 live=0|1` and its op
    fields, all free of unknowns; a `selects` field is dropped (`fieldsOf` decides it). -/
def gop (tokens : List String) : Except String GOp := do
  let f := Protocol.parseFields tokens
  if let some (key, _) := f.find? (hasDollar ·.2) then throw s!"an unknown in the graph's field {key}"
  let budget ← Protocol.parseMono (Protocol.str f "budget" "1")
  let factor ← match Protocol.str f "factor" "_" with
    | "_" => pure Option.none
    | "free" => pure (some Option.none)
    | m => do pure (some (some (← Protocol.parseMono m)))
  pure { ins := (← names (Protocol.str f "in" "-")) ++ (← names (Protocol.str f "reads" "-")),
         encs := ← names (Protocol.str f "enc" "-"),
         out := ← Protocol.pctDecode (Protocol.str f "out"),
         stream := ← match Protocol.str f "stream" "-" with
           | "-" => pure none
           | s => some <$> Protocol.pctDecode s,
         param := ← match Protocol.str f "pname" "_" with
           | "_" => pure none
           | s => some <$> Protocol.pctDecode s,
         factor, budget, unit := Protocol.str f "unit" "0" == "1", mapped := Protocol.str f "mapped" "0" == "1",
         split := Protocol.str f "split" "0" == "1", draw := Protocol.str f "draw" "0" == "1",
         zero := Protocol.str f "zero" "1" != "0",
         psum := Protocol.str f "psum" "0" == "1", loss := Protocol.str f "loss" "0" == "1",
         sends := (← names (Protocol.str f "sends" "-")).map (· == "1"), csum := Protocol.str f "csum" "0" == "1",
         osum := Protocol.str f "osum" "0" == "1", live := Protocol.str f "live" "0" == "1",
         fields := f.filter fun (k, _) => !["in", "reads", "enc", "out", "stream", "factor", "budget", "unit", "mapped",
           "split", "zero", "draw", "psum", "loss", "sends", "csum", "osum", "live", "selects"].contains k }

def line (c : Cert) (l : String) : Except String Cert := do
  match (l.splitOn " ").filter (!·.isEmpty) with
  | [] => pure c
  | "op" :: i :: fs => do
    if (← nat i) != c.ops.length then throw s!"op {i} out of order"
    pure { c with graph := c.graph ++ [l], ops := c.ops ++ [← gop fs] }
  | ["stream", start, output, own, block] => do
    let carry : Dependence.Carry :=
      ⟨← Protocol.pctDecode start, ← Protocol.pctDecode output, ← names own, ← names block⟩
    pure { c with graph := c.graph ++ [l], streams := c.streams ++ [carry] }
  | ["var", i, k, o] => do
    if (← nat i) != c.vars.length then throw s!"variable {i} out of order"
    pure { c with graph := c.graph ++ [l], vars := c.vars ++ [(k, ← Protocol.pctDecode o)] }
  | ["axis", a] => pure { c with graph := c.graph ++ [l], axis := a, weights := [(a, 1)] }
  | ["axis", a, w] => pure { c with graph := c.graph ++ [l], axis := a, weights := ← Protocol.parseMono w }
  | ["order", ts] => pure { c with graph := c.graph ++ [l], order := ← nats ts }
  | ["row", b, f] => pure { c with lp.rows := c.lp.rows ++ [⟨← pairs f, ← rat b⟩] }
  | ["given", i, q] => pure { c with graph := c.graph ++ [l], given := c.given ++ [(← nat i, ← rat q)] }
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
  | "xf" :: n :: d => do
    if n == "_" then throw "an xf line of no parameter (_)"
    if c.xfs.any (·.1 == n) then throw s!"two xf lines of {n}"
    pure { c with graph := c.graph ++ [l], xfs := c.xfs ++ [(n, ← Structure.Desc.parse d)] }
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
  let (clt, indep) := Coherence.decide (c.ops.map (·.node c)) c.streams
  pure { c with lp.baseRowCount := c.lp.rows.length, clt, indep }

end TensorEngine.Core.Cert
