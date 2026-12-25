/- The Proposal schema: the certificate's statement (`Problem`), the rows the recipe imposes on it by address (`Key`,
   `stated`, `emit`), and the checker of an untrusted proposal (`checkStep`). Lean core only; statements in
   `Proofs/Core/Proposal.lean`; note `docs/research/proposal_schema.md`. A design: read against master bbf02df and
   design A's files as merged at c329cd6, never compiled.

   Replaces, once built: `Cert.required` / `Cert.entries` (`Core/Cert.lean`), `Cert.verdict` (`Core/Verdict.lean`) and
   the proposer fields of `Cert` (`vars`, `order`, `lp`, `calls`, `whys`, `decided`, `whatIf`). It serves
   `tensor_engine.certificate.check`, which only `tools/` and tests call: shipped `derive` never asks the `cert` op,
   so `solve._build_rows` and `_LPContext` stay.
   Python it deletes (del_b.md, spans on master, production = `tensor_engine/`): ~194 lines of `certificate.py`
   (per-op premises 25; calls, whys, order / pin / var lines, redual, row counts and the value comparison 149;
   what-if ~20), against +155..230 added (reply parser, key duals, verdict kinds, conformance check): net
   -39..+36, about line-neutral. `roles.py`'s 15 stay: they go only with a depth decider, which the referee's F4
   withdraws. The value comparison (718-721) may already go with another task: then it is counted twice.
   `tools/cert_whatif.py` (159) goes with the what-if.

   SEAM. Declared by design A, namespace `TensorEngine.Rules`; used here, never redeclared. A's side of it is the
   `SEAM` block of `Core/Affine.lean`.
   `Core/Affine.lean`:
     abbrev Aff := Core.Affine                        -- `const : Core.Scale`, `coeffs : Exp`; unknown `i`: key `$i`
     Aff.var (i : Nat) : Aff
     Core.Affine.sub (a b : Core.Affine) : Core.Affine
     Core.Affine.ofExp (e : Exp) : Core.Affine        -- at `Exp.one`: the unit scale
     structure EffectsOf (S : Type) where requires : List (S × S) := []; emits : List (String × S) := []
     structure ExactMin where var : Nat; left : Aff; right : Aff
     structure AffEffects extends EffectsOf Aff where minimums : List ExactMin := []; reads : List String := []
                                                      -- `reads`: every claim read, in order, with repeats
     structure AffBind where capped : Nat → Bool; minVar : Nat → Option Nat
     abbrev AffM := ReaderT AffBind (StateT AffEffects (Except String))
     structure Emitted where terms : List Aff; effects : AffEffects
     runAff (b : AffBind) (x : AffM (List Aff)) : Except String Emitted
                                                      -- an error also where `minVar` binds no variable to a minimum
     Emitted.inChannels (channels : List String) (channel : String) (o : Emitted) : List Aff
     Aff.row (axis : String) (a : Aff) (sub : Solver.Form := []) : Option Solver.Row
                                                      -- `a + sub ≤ 0`; `none`: off the axis, a constant that is not
                                                      -- one monomial, a `coeffs` key that is not `$i`
     ExactMin.below (axis : String) (d : ExactMin) : Option (Solver.Row × Solver.Row)     -- `M ≤ left`, `M ≤ right`
     ExactMin.attained (axis : String) (d : ExactMin) : Option (List Solver.Row)          -- two alternatives, no x*
   `Rules/Generic/{Expr,Eval}.lean`:
     inductive RExpr                                  -- `RExpr.erase : RExpr → Expr`, master's `Rules.Expr`
     structure EnvG (S : Type)                        -- `xs : List S` (read by `instantiate_inputs` only)
     Generic.evalG {S : Type} {m : Type → Type} [ScaleAlg S] [RuleMonad S m] (env : EnvG S) : RExpr → m (List S)
   Read by the statements only (`Core/AffineGuard.lean`): `EnvG.data`, `Aff.mentions`, and what the fields of
   `structure Sound (axis : String) (b : AffBind) (env : EnvG Aff) (e : RExpr) (x : Nat → Rat) : Prop`
   (`Proofs/Core/AffineEval.lean`: `plain`, `along`, `gains`, `flag`, `capped`) and `hp` read: `EnvG.along`,
   `Expr.gainsKnown`, `flagFree`, `Expr.pruneTail`.
   `Aff.*` is applied prefix: a `Core.Affine` value does not resolve `.row`. -/
import TensorEngine.Core.Affine
import TensorEngine.Core.Cert
import TensorEngine.Rules.Generic.Eval

namespace TensorEngine.Core.Proposal

/-! ### The statement (trusted: built by the binder from the trace, never by the proposer) -/

/-- No variable list, order, pin, call, row or decided value has a field: each is derived or absent. The
    desiderata are `assume`'s `ds`, as on master. -/
structure Problem where
  ops : List Cert.GOp
  streams : List Dependence.Carry
  axis : String
  weights : Rules.Exp
  assume : Rules.Protocol.Fields
  stated : List (String × Option String)      -- (premise, op output it is stated for; `none`: every op)
  given : List (String × String × Rat)        -- (kind, owner, value): the user's exponents, by variable identity
  xfs : List (String × Structure.Desc)        -- each parameter's transform descriptor (`Cert.xfs`)

/-- TRUSTED, to write: the LP's variables (kind, owner). `sigma` / `mu` / `grown` per parameter, `F` per output with
    forward terms, `D<c>` / `A<c>` per output and channel with change terms, `S` / `Sprop` per stream, `alpha` per
    free factor, `M` per site and exact minimum of its run (owner `Site.tag:k`). `run` reads `bind`, which reads
    this list: a site's count of minimums is taken first, from its run under a provisional numbering (any
    injective, fresh, uncapped one: a run reads a minimum's variable through nothing else), then the `M`s are
    listed (`run_minVar`). -/
def vars (P : Problem) : List (String × String) := sorry

/-- TRUSTED, to write (`cl-cert-trust-boundary`): the recipe's lexicographic order of the solved variables. -/
def order (P : Problem) : Cert.Checked (List Nat) := sorry

/-- The variables held at their given values (`none`: a given names no variable). -/
def pins (P : Problem) : Option (List (Nat × Rat)) :=
  P.given.mapM fun (kind, owner, q) => ((vars P).idxOf? (kind, owner)).map (·, q)

/-- The Problem as master's deciders read it: a `Cert` with no proposer field, its ops' flags and per-op decisions
    recomputed as `Cert.parse` does (at build, one function shared with `parse`). -/
def Problem.cert (P : Problem) : Cert.Cert :=
  let c : Cert.Cert :=
    { graph := [], ops := P.ops, vars := vars P, axis := P.axis, weights := P.weights, order := [],
      lp := ⟨[], [], 0, [], [], [], [], [], []⟩, calls := [], whys := [], assume := P.assume,
      stated := P.stated.filterMap (fun (premise, out) => if out.isNone then some premise else none),
      statedAt := P.stated.filterMap (fun (premise, out) => out.map (premise, ·)),
      decided := [], xfs := P.xfs, streams := P.streams }
  let c : Cert.Cert := { c with ops := Cert.decideLives (Cert.decideZeros c.ops) }
  let c : Cert.Cert := { c with ops := c.ops.map fun g => (g.decideSums (Cert.produced c)).decideOdd }
  let (clt, exact, indep) := Coherence.decide (c.ops.map (·.node c)) c.streams
  { c with
    clt, exact, indep,
    uncorr := Coherence.uncorrelated (c.ops.map (·.node c)) c.streams,
    overlaps := Overlap.decide (c.ops.map (·.overlapOp c)) c.streams,
    averages := Overlap.averages (c.ops.map (·.overlapOp c)) c.streams,
    leads := Overlap.leads (c.ops.map (·.overlapOp c)) c.streams,
    freeCounts := Overlap.freeCounts (c.ops.map (·.overlapOp c)),
    product := Product.decide (c.ops.map (·.productOp c)) c.streams }

/-! ### Sites: where a generated rule runs -/

inductive Fn | forward | delta
deriving DecidableEq

def Fn.name : Fn → String
  | .forward => "forward"
  | .delta => "delta"

inductive Channel | shared | local_ | prop | propGrown
deriving DecidableEq

def Channel.name : Channel → String
  | .shared => "shared"
  | .local_ => "local"
  | .prop => "prop"
  | .propGrown => "prop_grown"

/-- Always at the block's representative layer (`Assumptions.earliest` unset). -/
structure Site where
  op : Nat
  fn : Fn
  channel : Channel
  attained : Bool := false          -- reads each input's `A<c>` change where it has one
  exact : Option Nat := none        -- rerun at this choice of its inputs' exact forms (`Cert.choices`)
  lower : Bool := false             -- at the op's share none: its terms bound a lower-bound row
deriving DecidableEq

def Site.tag (s : Site) : String :=
  s!"{s.op}:{s.fn.name}:{s.channel.name}:{s.attained}:{s.lower}:{s.exact.elim "-" toString}"

/-- The channel of a run's own terms (`Cert.replay`). -/
def Site.channelName (s : Site) : String :=
  if s.fn == .forward then "forward" else s.channel.name

/-- Why a key has no entry. Never a default reading. -/
inductive Gap
  | undecided (decider : String) (op : Nat)        -- a fact no core decider shows (coherence, overlap)
  | unstated (premise : String) (op : Nat)         -- read at this op, neither discharged nor stated for it
  | unattained (what : String)                     -- an update path or an upper claim's reading not shown attained
  | uncovered (op : Nat) (why : String)            -- a desideratum member the core does not show covered
  | unsupported (what : String)                    -- a refusal of the evaluator, a refused op, an unbuilt kind

/-- What the binder gives a run: the capped unknowns and the variable of its k-th exact minimum. -/
def bind (P : Problem) (site : Site) : Rules.AffBind where
  capped i := ((vars P)[i]?).any fun v => Cert.capped v.1
  minVar k := (vars P).idxOf? ("M", s!"{site.tag}:{k}")

/-- TRUSTED, to write: the runs the rule model makes at a site (a forward call of a pretrained weight also its grown
    part's delta), their inputs, changes and parameter scales at the variables (`Rules.Aff.var`), every size
    (each size `Var` and `Attr` of the op, read by the rule or not) projected on the axis, a `Site.exact` choice and
    a run's `exact` at the forms of `Cert.exactOf`. A refusal: an exactly unit tensor, split reads, a copy axis, a
    symbolic branch, and a run failing a premise design A checks (`instantiate_sound`). -/
def instantiate (P : Problem) (site : Site) : Cert.Checked (List (Rules.EnvG Rules.Aff × Rules.RExpr)) := sorry

/-- One site's Affine run. A later run's terms and emissions join the first's terms (`Rules.withEmits`,
    `Cert.pairedRuns`) and its minimums are numbered after the earlier ones. -/
def run (P : Problem) (site : Site) : Except Gap Rules.Emitted := do
  let b := bind P site
  let aff := fun (b : Rules.AffBind) (r : Rules.EnvG Rules.Aff × Rules.RExpr) =>
    (Rules.runAff b (Rules.Generic.evalG r.1 r.2 : Rules.AffM (List Rules.Aff))).mapError Gap.unsupported
  match ← (instantiate P site).mapError (fun e => Gap.unsupported e.text) with
  | [] => throw (.unsupported "no rule")
  | first :: grown =>
    let start ← aff b first
    grown.foldlM (init := start) fun acc r => do
      let o ← aff { b with minVar := fun k => b.minVar (acc.effects.minimums.length + k) } r
      pure ({ terms := acc.terms ++ o.terms ++ o.effects.emits.map (·.2),
              effects := { acc.effects with
                requires := acc.effects.requires ++ o.effects.requires,
                minimums := acc.effects.minimums ++ o.effects.minimums,
                reads := acc.effects.reads ++ o.effects.reads } } : Rules.Emitted)

/-- The terms of a run that a `kind` variable bounds (`Cert.inChannels`). -/
def termsOf (kind : String) (site : Site) (o : Rules.Emitted) : List Rules.Aff :=
  o.inChannels (Cert.channelsOf kind) site.channelName

/-! ### Keys: the recipe's statements by address -/

inductive MinPart | belowLeft | belowRight | attained
deriving DecidableEq

inductive Key
  | cap (var : Nat)                                -- `var ≤ 0`
  | updateCap (var : Nat)                          -- a mapped parameter's `mu ≤ 0`
  | op (op : Nat)                                  -- rows no rule call states (`Cert.refusedOp`): always a gap
  | term (var : Nat) (site : Site) (n : Nat)       -- term `n` of the site's run is at most `var`
  | require (site : Site) (n : Nat)
  | minimum (site : Site) (n : Nat) (part : MinPart)   -- the site's `n`-th exact minimum against its pieces
  | nonLazy (op : Nat) (n : Nat)
  | nondegenerate (site : Site) (read : Nat)
deriving DecidableEq

def Key.site? : Key → Option Site
  | .term _ s _ | .require s _ | .minimum s _ _ | .nondegenerate s _ => some s
  | _ => none

def Key.desideratum : Key → Bool
  | .nonLazy .. | .nondegenerate .. => true
  | _ => false

/-- The pass whose premises a key's rows rest on (`Divisor.demands`). -/
def Key.pass : Key → Cert.Pass
  | .term _ s _ => if s.fn == .forward then .forward else .change
  | _ => .change

/-- The sites a `kind` variable owned at op `j` reads, as (its terms', its requires'): `F` its forward call; another
    kind the delta call of every channel, an attained kind (`A<c>`) at the inputs' attained parts with its terms from
    the lower run (`Cert.callChannels`, `Cert.recipeCall`, `Divisor.demands`). -/
def recipeSites (kind : String) (j : Nat) : List (Site × Site) :=
  if kind == "F" then
    let s : Site := { op := j, fn := .forward, channel := .shared }
    [(s, s)]
  else [Channel.shared, .local_, .prop, .propGrown].map fun ch =>
    let up : Site := { op := j, fn := .delta, channel := ch, attained := kind.startsWith "A" }
    ({ up with lower := up.attained }, up)

/-- One slot's keys. A refused run leaves one key, whose statement is the refusal. -/
def siteKeys (P : Problem) (i : Nat) (kind : String) (sites : Site × Site) : List Key :=
  let (low, up) := sites
  let minimums := fun (site : Site) (o : Rules.Emitted) =>
    (List.range o.effects.minimums.length).flatMap fun n =>
      [MinPart.belowLeft, .belowRight, .attained].map (Key.minimum site n)
  let terms := match run P low with
    | .ok o => (List.range (termsOf kind low o).length).map (Key.term i low) ++ minimums low o
    | .error _ => [Key.term i low 0]
  let requires := match run P up with
    | .ok o => (List.range o.effects.requires.length).map (Key.require up) ++ minimums up o
    | .error _ => [Key.require up 0]
  terms ++ requires

/-- Every statement the recipe makes outside the desiderata: a key per variable that is not free, mapped
    parameter, refused op, and term, require and exact minimum of each capped variable's sites. -/
def callKeys (P : Problem) : List Key :=
  let c := P.cert
  let indexed := (List.range c.vars.length).filterMap fun i => (c.vars[i]?).map (i, ·.1)
  let caps := (indexed.filter fun (_, kind) => !Cert.free kind).map fun (i, _) => Key.cap i
  let updates := c.ops.flatMap fun g =>
    if g.mapped then ((g.param.bind fun p => c.vars.idxOf? ("mu", p)).map Key.updateCap).toList else []
  let refused := (List.range c.ops.length).filter fun j => ((c.ops[j]?).bind (Cert.refusedOp c)).isSome
  let calls := indexed.flatMap fun (i, kind) =>
    if Cert.capped kind then
      (List.range c.ops.length).flatMap fun j =>
        if (c.ops[j]?).any (Cert.ownedBy c · i) then (recipeSites kind j).flatMap (siteKeys P i kind) else []
    else []
  (caps ++ updates ++ refused.map Key.op ++ calls).eraseDups

/-- What a call key states, from the site's run alone: the variable its rows bound (never read as a divisor) and
    the alternatives, one of which a recipe point meets. An error: the rule model's statement is not a row here. -/
def stated (P : Problem) : Key → Except Gap (Option Nat × List Solver.Row)
  | .cap v => match (vars P)[v]? with
    | some (kind, _) =>
      if Cert.capped kind then pure (none, [⟨[(v, 1)], 0⟩]) else throw (.unsupported s!"kind {kind}")
    | none => throw (.unsupported s!"no variable {v}")
  | .updateCap v => pure (none, [⟨[(v, 1)], 0⟩])
  | .op j => match (P.cert.ops[j]?).bind (Cert.refusedOp P.cert) with
    | some e => throw (.unsupported e.text)
    | none => pure (none, [⟨[], 0⟩])
  | .term v site n => do
    let o ← run P site
    let some t := (termsOf (((vars P)[v]?).elim "" (·.1)) site o)[n]? | throw (.unsupported s!"no term {n}")
    let some r := Rules.Aff.row P.axis (Core.Affine.sub t (Rules.Aff.var v))
      | throw (.unsupported s!"a term is no row along {P.axis}")
    pure (some v, [r])
  | .require site n => do
    let o ← run P site
    let some (e, b) := o.effects.requires[n]? | throw (.unsupported s!"no require {n}")
    let some r := Rules.Aff.row P.axis (Core.Affine.sub e b)
      | throw (.unsupported s!"a require is no row along {P.axis}")
    pure (none, [r])
  | .minimum site n part => do
    let o ← run P site
    let some d := o.effects.minimums[n]? | throw (.unsupported s!"no minimum {n}")
    let off := Gap.unsupported s!"a minimum's piece is no row along {P.axis}"
    match part with
    | .belowLeft => (d.below P.axis).elim (throw off) fun (l, _) => pure (none, [l])
    | .belowRight => (d.below P.axis).elim (throw off) fun (_, g) => pure (none, [g])
    | .attained => (d.attained P.axis).elim (throw off) fun rs => pure (none, rs)
  | .nonLazy .. | .nondegenerate .. => throw (.unsupported "a desideratum: no rule call states it")

/-- An entry: a recipe point meets one of `alts`, its divisors read at the divisor scales. -/
structure Rows where
  alts : List Solver.Row
  own : Option Nat                  -- the variable the rows bound
  premises : List Nat               -- indices into `Problem.stated`: computed by the core, never sent
  givens : List Nat                 -- the given variables its rows read
  strict : Bool := false            -- `alts` imply the key's statement and are not implied by it (kept as bound only)

/-- Each alternative with its divisors at the cap: what a bound may weigh at any divisor scales. -/
def Rows.relaxed (P : Problem) (e : Rows) : List Solver.Row := e.alts.map (Cert.relax P.cert e.own)

/-- TRUSTED, to write: the desideratum members the derivation enables (`assume`'s `ds`; `Cert.assessments`), as
    `nonLazy` / `nondegenerate` keys. Not written here: a member is indexed by its op's choices of input forms
    (`Cert.choices`) and its runs' regime reads, which need the exact forms (Open 1, 2 of the Proofs header). -/
def desiderata (P : Problem) : List Key := sorry

/-- The emission: every call key and every key of `desiderata`, each with its entry or its gap. It does not read
    the point and never aborts. To write; its call keys' entries are `stated`'s rows or gaps. -/
def emit (P : Problem) : List (Key × Except Gap Rows) := sorry

/-- To write: each forward variable's exact scale at a point (`Cert.scales`). -/
def scalesAt (P : Problem) (x : Nat → Rat) : Nat → Rat := sorry

/-! ### The proposal (untrusted: exact rationals and keys only) and its check -/

/-- Multipliers by key and alternative: never a sent row. -/
abbrev Dual := List (Key × Nat × Rat)

/-- A bound on one target: multipliers, an inconsistency, or a case split on a key's alternatives. -/
inductive BoundProof
  | leaf (dual : Dual)
  | empty (dual : Dual)
  | split (key : Key) (children : List BoundProof)

structure Proposal where
  point : List Rat                  -- x*, one entry per `vars P`
  steps : List BoundProof           -- one per `order P`, in that order

def Proposal.at (p : Proposal) (i : Nat) : Rat := p.point.getD i 0

def entryAt (P : Problem) (key : Key) : Option Rows := ((emit P).lookup key).bind (·.toOption)

def fuel (P : Problem) : Nat := (emit P).length + 2

/-- A row's value with its divisors (`Cert.divisor`) read at `s`, the rest at `x`. -/
def readQ (P : Problem) (own : Option Nat) (s x : Nat → Rat) (r : Solver.Row) : Rat :=
  ((Solver.clean r.form).map fun e => e.2 * (if Cert.divisor P.cert own e then s e.1 else x e.1)).sum

def meets (P : Problem) (s x : Nat → Rat) (e : Rows) : Bool :=
  e.alts.any fun r => decide (readQ P e.own s x r ≤ r.bound)

/-- The relaxed rows a dual weighs, in its order: an entry's only alternative, or the one a split above chose. -/
def weighed (P : Problem) (chosen : List (Key × Nat)) (dual : Dual) : Option (List Solver.Row × List (Nat × Rat)) := do
  let rows ← dual.mapM fun (key, a, _) => do
    let e ← entryAt P key
    guard ((e.alts.length == 1 && a == 0) || chosen.contains (key, a))
    (e.relaxed P)[a]?
  pure (rows, dual.zipIdx.map fun ((_, _, q), i) => (i, q))

/-- `Solver.proofOk` over keys: the proof bounds `form` by its value at `x` over the points meeting an alternative of
    every entry and agreeing with `x` on `fixed`. -/
def boundChecks (P : Problem) (x : Nat → Rat) (fixed : List Nat) (form : Solver.Form) :
    Nat → List (Key × Nat) → BoundProof → Bool
  | 0, _, _ => false
  | _ + 1, chosen, .leaf dual =>
    (weighed P chosen dual).any fun (rows, d) => Solver.boundOk rows fixed x ⟨form, d⟩
  | _ + 1, chosen, .empty dual =>
    (weighed P chosen dual).any fun (rows, d) => Solver.emptyOk rows fixed x d
  | n + 1, chosen, .split key children =>
    match entryAt P key with
    | some e => children.length == e.alts.length &&
        (List.range children.length).all fun i => match children[i]? with
          | some child => boundChecks P x fixed form n ((key, i) :: chosen) child
          | none => false
    | none => false

/-- The keys a bound weighs or splits on. -/
def BoundProof.weighs : Nat → BoundProof → List Key
  | 0, _ => []
  | _ + 1, .leaf dual => dual.map (·.1)
  | _ + 1, .empty dual => dual.map (·.1)
  | n + 1, .split key children => key :: children.flatMap (·.weighs n)

/-- Step `j`'s bound checks with the pins and the earlier targets fixed. -/
def stepChecks (P : Problem) (p : Proposal) (pinned o : List Nat) (j : Nat) : Bool :=
  match o[j]?, p.steps[j]? with
  | some t, some b => boundChecks P p.at (pinned ++ o.take j) [(t, 1)] (fuel P) [] b
  | _, _ => false

/-- x* meets an alternative of every entry at its own exact scales, and those are capped. -/
def meetsAll (P : Problem) (p : Proposal) : Bool :=
  let s := scalesAt P p.at
  ((vars P).zipIdx.all fun ((kind, _), i) => kind != "F" || decide (s i ≤ 0)) &&
    (emit P).all fun (_, e) => (e.toOption).all (meets P s p.at)

/-- A step's verdict; each kind lists the stated premises and givens of the entries its prefix weighs. `certified`
    is relative to the enumeration, which is trusted: the recipe is the statements at `callKeys`, the desiderata
    are the entries at `desiderata`'s keys. -/
inductive Verdict
  | certified (premises givens : List Nat)         -- x* is a recipe point and the lexicographic maximum so far
  | sufficient (premises givens : List Nat)        -- x* is a recipe point; maximality open (a strict entry weighed)
  | bounded (premises givens : List Nat) (gaps : List (Key × Gap))
                                                   -- step 0 only: an upper bound; attainment open
  | rejected (why : Cert.Rejection)

/-- Step `k`'s verdict. Any gap leaves x*'s feasibility open, so no step is then certified: step 0 is `bounded` and
    a later step, which would rest on a prefix that is not certified, is rejected (referee F8). -/
def checkStep (P : Problem) (p : Proposal) (k : Nat) : Verdict :=
  match order P, pins P with
  | .error e, _ => .rejected e
  | .ok _, none => .rejected (.other "a given names no variable")
  | .ok o, some given =>
    if p.point.length != (vars P).length || p.steps.length != o.length || decide (o.length ≤ k) then
      .rejected (.other "the proposal's point or steps do not fit the problem")
    else if given.any (fun (i, q) => p.at i != q) then .rejected ⟨"pinned", "x* moves a given"⟩
    else if !meetsAll P p then .rejected ⟨"infeasible", "x* misses an entry at its exact scales"⟩
    else match (List.range (k + 1)).find? (fun j => !stepChecks P p (given.map (·.1)) o j) with
      | some j => .rejected ⟨"LP", s!"step {j}'s bound does not check"⟩
      | none =>
        let keys := (List.range (k + 1)).flatMap fun j => (p.steps[j]?).elim [] (·.weighs (fuel P))
        let read := keys.filterMap (entryAt P)
        let premises := (read.flatMap (·.premises)).eraseDups
        let givens := (read.flatMap (·.givens)).eraseDups
        let gaps := (emit P).filterMap fun (key, e) => match e with
          | .error gap => some (key, gap)
          | .ok _ => none
        match gaps.isEmpty, read.any (·.strict) with
        | true, false => .certified premises givens
        | true, true => .sufficient premises givens
        | false, false =>
          if k == 0 then .bounded premises givens gaps
          else .rejected ⟨"prefix", "step 0 is bounded, not certified: a later step has no certified prefix"⟩
        | false, true => .rejected ⟨"LP", "a gap and a strict entry: neither a recipe point nor an upper bound"⟩

end TensorEngine.Core.Proposal
