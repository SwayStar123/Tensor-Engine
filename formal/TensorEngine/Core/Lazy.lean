/- Non-laziness in a certificate: the covered ops, the disjunction of own changes for each forward term,
   and justification of listed rows. `Core/Cert.lean` supplies the exact-input reruns. -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Solver

/-- The same family and instance split as `assumptions.per_op`. -/
def memberName (key site : String) : String :=
  s!"{(Generated.readingsAt.lookup key).getD key} at {site}"

def nonLazyPremise (g : GOp) : String := memberName "non_lazy" g.out

/-- Compare directions up to positive rescaling, without rescaling the LP, its point or product pins. -/
def rayKey (w : Exp) : Exp :=
  w.map fun (a, q) => (a, q / (w.headD ("", 1)).2)

/-- A nonempty list of individually escaped vectors, never the default empty projection. -/
def scopeKeys (s : String) : Option (List Exp) := do
  let ks ← (s.splitOn "|").mapM fun token => do
    let rates ← (Protocol.pctDecode token).toOption
    guard (Protocol.pctEncode rates == token)
    return rayKey (← (parseWeights rates).toOption)
  guard (!ks.isEmpty)
  return ks

/-- Global, site disclosure, or per-ray permission. Only member records use this check. -/
def singleMode (c : Cert) (name : String) : Bool :=
  let site := c.statedAt.any (·.1 == name)
  let ray := c.statedOn.any (·.1 == name)
  !(c.stated.contains name && (site || ray) || site && ray)

/-- Validate the entire record independently of the current solve. A failed-only record
    (possibly with a site disclosure) permits no direction. -/
def scopedRecord (c : Cert) (name : String) : Option (List Exp × List Exp) := do
  let [(_, how)] := c.decided.filter (·.1 == name) | none
  guard (how.startsWith "failed:" && !c.stated.contains name)
  let failures ← scopeKeys (how.dropPrefix "failed:").toString
  let permits ← match c.statedOn.filter (·.1 == name) with
    | [] | [(_, "-")] => some []
    | [(_, rates)] => scopeKeys rates
    | _ => none
  guard (decide (failures ++ permits).Nodup)
  return (failures, permits)

/-- `none` blocks even an independent witness. Otherwise the bit permits a *premise*, not an
    attainment. A conditional statement must pair with a single well-formed failure record. -/
def memberStatus (c : Cert) (name : String) : Option Bool := do
  guard ((parseWeights c.weights.toStr).toOption == some c.weights && singleMode c name)
  if (c.decided.filter (·.1 == name)).isEmpty && (c.statedOn.filter (·.1 == name)).isEmpty then
    return c.stated.contains name
  let (failures, permits) ← scopedRecord c name
  guard (!failures.contains (rayKey c.weights))
  return permits.contains (rayKey c.weights)

def statedMember (c : Cert) (name : String) : Bool := memberStatus c name == some true

def failedHere (c : Cert) (name : String) : Bool := (memberStatus c name).isNone

/-- A forward scale variable term `t` reads with a negative coefficient. -/
def negativeF (c : Cert) (t : Exp) : Option Nat :=
  t.findSome? fun (k, q) => match k.toList with
    | '$' :: ds => (parseNatChars ds).filter fun i => q < 0 && (c.vars[i]?).any (·.1 == "F")
    | _ => Option.none

/-- Desiderata use affine terms, never one arm of a minimum. -/
def affine (ts : List (Exp × Exp)) : Checked (List Exp) :=
  if ts.all (fun (l, g) => l == g) then .ok (ts.map (·.1))
  else .error ⟨"desideratum coverage", "a non-lazy forward row reads a minimum: not rebuilt by the checker"⟩

/-- What the non-laziness desideratum reads of an op: its forward terms (its exact scale where it has one), its own
    change terms, its calls (every call of the op with its unknowns bound: the engine's attainment reads all it logs)
    and the reruns at its inputs' exact scales (the engine's calls at exact points). -/
structure Lazy where
  forward : List Exp
  own : List (Exp × Exp)
  calls : List Nat
  reruns : List Replayed
  exactPremises : List String

/-- Each forward term needs one own term. Both arms of its minimum must suffice. -/
def lazyRows (c : Cert) (g : GOp) (l : Lazy) : List (Option (List (List Row))) :=
  l.forward.map fun f => l.own.mapM fun (a, b) =>
    (if a == b then [a] else [a, b]).mapM fun o => termRow c.axis ((f.sub g.budget).sub o) []

/-- Each update used by an own term must have an attained gradient path. -/
def ownPaths (c : Cert) (l : Lazy) : Option (List Source) :=
  let vars := l.own.flatMap fun (a, b) => unknowns a ++ unknowns b
  vars.eraseDups.flatMapM fun i => match c.vars[i]? with
    | some ("mu", p) => c.updated.lookup p
    | _ => some []

/-- Why op `g` is not shown covered by the non-laziness desideratum (`none`: it is). -/
def uncovered (c : Cert) (rs : List Replay) (g : GOp) (l : Lazy) (checkPath := true) : Option Rejection :=
  let gap := fun reason => some (Rejection.mk "desideratum coverage"
    s!"the core does not show the desideratum covers {g.out}: {reason}")
  let unread := l.calls.find? fun k => match rs.getD k (.error (.other "")) with
    | .ok rp => !rp.attained
    | .error _ => true
  if !g.stream.isNone then
    some ⟨"other", s!"{g.out} is in stream {g.stream.getD ""}, which the desideratum does not cover"⟩
  else if l.own.isEmpty then some ⟨"other", s!"{g.out}'s own change is empty"⟩
  else if let some k := unread then gap s!"call {k}'s claim readings are not shown attained"
  else if l.reruns.any (·.dropped) then gap "its own change drops a part"
  else if l.reruns.any (!·.attained) then gap "a rerun at its inputs' exact scales is not shown attained"
  -- An assumed update does not establish that the engine imposed a lower bound.
  else if checkPath && (ownPaths c l).isNone then
    some ⟨"update attained",
      s!"{g.out}'s own change reads its update as attained (solve.unattained_gradients finds the weak ones): no \
      core fact checker"⟩
  else Option.none

/-- A recipe row, with what it is, or why it is not rebuilt. -/
abbrev Entry := Checked (String × Row)

/-- Select one complete alternative, including both rows of a minimum. -/
def lazyChoice (c : Cert) (g : GOp) (why : Option Rejection) (dropped : Bool) : Option (List (List Row)) → List Entry
  | none => [.error (.other s!"the non-lazy row of {g.out} is not along {c.axis}")]
  | some [] =>
    if dropped then [.error ⟨"desideratum coverage", s!"the lower replay dropped the change of {g.out}"⟩] else []
  | some (first :: rest) =>
    let what := s!"the non-lazy row of {g.out}"
    let entries := fun (rows : List Row) => rows.map fun r => Except.ok (what, r)
    match (first :: rest).find? fun rows => rows.all fun r => decide (Solver.eval r.form c.lp.at ≤ r.bound) with
    | some rows => entries rows
    | none => match why with
      | some e => [.error (e.prefixed s!"x* misses {what}, and ")]
      | none => entries first

/-- What a justified row read: the claims, each pinned to the side it is credited for or read on the row's (`reread`),
    their premises and the substitution fragment bit. -/
abbrev Read := List (String × Option Generated.Side) × List Source × Bool

abbrev LazyRead := Unit → Nat → GOp → Checked (List Lazy)

/-- What op `j`'s non-laziness reads when its choice of the inputs' forms is `l` among `ls`: the desideratum covers
    every choice (a covered op's row needs no member premise: `lazyAssessment`) and rests on the claims its calls
    used. -/
def lazyCovers (c : Cert) (replays : List Replay) (j : Nat) (g : GOp) (l : Lazy) (ls : List Lazy) : Checked Read := do
  -- the op's rows are imposed only when every choice is covered (`lazyAssessment`)
  if let some why := ls.findSome? (uncovered c replays g) then throw why
  let read := l.calls.filterMap (fun k => (replays.getD k (.error (.other ""))).toOption) ++ l.reruns
  let claims := (read.flatMap (·.used)).eraseDups
  if let some e := unstated c j (restsOn c j .change claims) then throw e
  let premises := (restsOn c j .change claims).map (·.2) ++ read.flatMap (·.premises)
  pure (reread c j .change claims, ((premises ++ l.exactPremises).map fun premise => { premise }) ++ (ownPaths c l).getD [],
    read.all (·.frag))

/-- A listed non-lazy row must be implied by every alternative: here we require just one alternative. -/
def lazyCheck (lazyRead : LazyRead) (c : Cert) (replays : List Replay) (r : Row) (family : String) :
    Checked Read := do
  if !((Protocol.str c.assume "ds" "-").splitOn "|").contains family then
    throw (Rejection.other s!"a {family} desideratum the derivation does not enable (assume ds)")
  if family != "non_lazy" then throw (Rejection.other s!"a {family} desideratum: not rebuilt by the checker")
  let atOp := lazyRead ()
  let lazy := (List.range c.ops.length).filterMap fun j => (c.ops[j]?).map fun g => (j, g, atOp j g)
  -- one own term: an alternative of several is not implied by the desideratum (`unions` gives those to proofs)
  -- every choice of the inputs' forms is imposed, so a row of any one is implied
  let found := lazy.findSome? fun (j, g, ls) => ls.toOption.bind fun ls => ls.findSome? fun l =>
    if (lazyRows c g l).any (fun | some [ts] => ts.any (sameRow r) | _ => false) then some (j, g, l, ls)
    else Option.none
  let unbuilt := lazy.findSome? fun (_, g, l) => match l with
    | .error e => some (g.out, e)
    | .ok _ => Option.none
  let some (j, g, l, ls) := found |
    let msg := "no op's forward term and single own-change term (from its recipe calls) make the row"
    throw (match unbuilt with
      | some (out, e) => { e with text := s!"{msg} ({out}'s is not rebuilt: {e})" }
      | Option.none => Rejection.other msg)
  lazyCovers c replays j g l ls

/-- The disjunction of each forward term's own-change alternatives (the first row of each, a weaker row where an
    alternative is a minimum's two), with what it reads. -/
def alternatives (c : Cert) (g : GOp) (l : Lazy) (read : Read) : List (List Row × Read) :=
  (lazyRows c g l).filterMap fun
    | some alts => if alts.isEmpty then Option.none else some (alts.map (·.headD ⟨[], 0⟩), read)
    | Option.none => Option.none

/-- The covered ops' `alternatives`, with what their coverage reads (a what-if takes a refusal of a family it
    accepts as given). One of them holds wherever the desideratum does (`Proofs/Core/Cert.lean`). -/
def unions (lazyRead : LazyRead) (c : Cert) (replays : List Replay) : List (List Row × Read) :=
  if !((Protocol.str c.assume "ds" "-").splitOn "|").contains "non_lazy" then [] else
  let atOp := lazyRead ()
  (List.range c.ops.length).flatMap fun j => match c.ops[j]? with
    | some g => match (if g.stream.isNone then atOp j g else .error (.other "")) with
      | .ok ls => ls.flatMap fun l =>
        match lazyCovers c replays j g l ls with
        | .ok read => alternatives c g l read
        | .error e => if c.accepts e.family then alternatives c g l ([], [], true) else []
      | .error _ => []
    | Option.none => []

/-- Each emitted disjunction's rebuilt alternatives and what they read: the first of `unions` with the same rows
    (`none`: not rebuilt). -/
def matched (lazyRead : LazyRead) (c : Cert) (replays : List Replay) : List (Option (List Row × Read)) :=
  let us := unions lazyRead c replays
  c.disjs.map fun d => us.find? fun (e, _) =>
    d.length == e.length && (d.zip e).all fun (a, b) => sameRow a b

/-- The disjunctions a proof may split on: the rebuilt ones, and for any other the valid row `0 ≤ 0`, on which a
    split proves nothing. -/
def splits (lazyRead : LazyRead) (c : Cert) (replays : List Replay) : List (List Row) :=
  (matched lazyRead c replays).map fun m => m.elim [⟨[], 0⟩] (·.1)

end TensorEngine.Core.Cert
