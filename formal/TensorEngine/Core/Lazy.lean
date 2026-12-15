/- Non-laziness in a certificate: the covered ops, the disjunction of own changes for each forward term,
   and justification of listed rows. `Core/Cert.lean` supplies the exact-input reruns. -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Solver

/-- The same family and instance split as `assumptions.per_op`. -/
def memberName (key site : String) : String :=
  s!"{(Generated.readingsAt.lookup key).getD key} at {site}"

def statedMember (c : Cert) (name : String) : Bool :=
  c.stated.contains name && (c.decided.lookup name).isNone

/-- Stated for the whole derivation or for some op, and not decided by the engine. -/
def statedSomewhere (c : Cert) (name : String) : Bool :=
  (c.stated.contains name || c.statedAt.any (·.1 == name)) && (c.decided.lookup name).isNone

def nonLazyPremise (g : GOp) : String := memberName "non_lazy" g.out

/-- Unqualified failure is structural. A malformed projection cannot excuse a failure. -/
def failedHere (c : Cert) (g : GOp) : Bool :=
  (c.decided.lookup (nonLazyPremise g)).any fun how =>
    how == "failed" || how.startsWith "failed:" && how != "failed:-" &&
      ((how.dropPrefix "failed:").toString.splitOn "|").any fun w =>
        match Protocol.pctDecode w with
        | .error _ => true
        | .ok rates => Protocol.pctEncode rates != w || (Protocol.parseMono rates).toOption.all (· == c.weights)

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
def ownPaths (c : Cert) (l : Lazy) : Option (List String) :=
  let vars := l.own.flatMap fun (a, b) => unknowns a ++ unknowns b
  vars.eraseDups.flatMapM fun i => match c.vars[i]? with
    | some ("mu", p) => c.updated.lookup p
    | _ => some []

/-- Why op `g` is not shown covered by the non-laziness desideratum (`none`: it is). -/
def uncovered (c : Cert) (rs : List Replay) (g : GOp) (l : Lazy) : Option Rejection :=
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
  else if (ownPaths c l).isNone then
    some ⟨"update attained",
      s!"{g.out}'s own change reads its update as attained (solve.unattained_gradients finds the weak ones): no \
      core fact checker"⟩
  else Option.none

/-- A recipe row, with what it is, or why it is not rebuilt. -/
abbrev Entry := Checked (String × Row)

/-- Select one complete alternative, including both rows of a minimum. -/
def lazyChoice (c : Cert) (g : GOp) (why : Option Rejection) : Option (List (List Row)) → List Entry
  | none => [.error (.other s!"the non-lazy row of {g.out} is not along {c.axis}")]
  | some [] => []
  | some (first :: rest) =>
    let what := s!"the non-lazy row of {g.out}"
    let entries := fun (rows : List Row) => rows.map fun r => Except.ok (what, r)
    match (first :: rest).find? fun rows => rows.all fun r => decide (Solver.eval r.form c.lp.at ≤ r.bound) with
    | some rows => entries rows
    | none => match why with
      | some e => [.error (e.prefixed s!"x* misses {what}, and ")]
      | none => entries first

/-- What a justified row read: the claims, their premises and the substitution fragment bit. -/
abbrev Read := List String × List String × Bool

abbrev LazyRead := Unit → Nat → GOp → Checked (List Lazy)

/-- A listed non-lazy row must be implied by every alternative: here we require just one alternative. -/
def lazyCheck (lazyRead : LazyRead) (c : Cert) (replays : List Replay) (r : Row) (family : String) :
    Checked Read := do
  if !((Protocol.str c.assume "ds" "-").splitOn "|").contains family then
    throw (Rejection.other s!"a {family} desideratum the derivation does not enable (assume ds)")
  if family != "non_lazy" then throw (Rejection.other s!"a {family} desideratum: not rebuilt by the checker")
  let atOp := lazyRead ()
  let lazy := (List.range c.ops.length).filterMap fun j => (c.ops[j]?).map fun g => (j, g, atOp j g)
  -- one own term: an alternative of several (a union piece) is not implied by the desideratum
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
  -- the op's rows are imposed only when every choice is covered (`lazyAssessment`)
  if let some why := ls.findSome? (uncovered c replays g) then throw why
  let premise := nonLazyPremise g
  if !statedMember c premise then
    throw (Rejection.mk "unstated premise" s!"the desideratum rests on {premise}, not stated or decided")
  let read := l.calls.filterMap (fun k => (replays.getD k (.error (.other ""))).toOption) ++ l.reruns
  let claims := (read.flatMap (·.claims)).eraseDups
  if let some e := unstated c j (restsOn c j .change claims) then throw e
  let premises := (restsOn c j .change claims).map (·.2) ++ read.flatMap (·.premises)
  pure (claims, premise :: premises ++ l.exactPremises ++ (ownPaths c l).getD [], read.all (·.frag))

end TensorEngine.Core.Cert
