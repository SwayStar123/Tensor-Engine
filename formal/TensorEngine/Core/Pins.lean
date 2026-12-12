/- A derivation's solves, in order. A solve can fix an exponent given to the derivation or the product on
   its ray of exponents settled by earlier single-axis solves. Soundness: `Proofs/Core/Chain.lean`. -/
import TensorEngine.Core.Sha256
import TensorEngine.Core.Verdict

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

/-- Compare field values up to monomials, keeping the structure of lists and named entries. -/
private def shape (value : String) : String :=
  ["|", ">", ";", "~", "="].foldr (fun sep inner s => sep.intercalate ((s.splitOn sep).map inner))
    (fun s => if (Protocol.parseMono s).toOption.isSome then "1" else s) value

private def sameFields (a b : Protocol.Fields) : Bool :=
  a.length == b.length && (a.zip b).all fun ((k, v), (l, w)) => k == l && (v == w || shape v == shape w)

private def sameOp (g h : GOp) : Bool :=
  let fixed := fun (o : GOp) =>
    { o with fields := [], budget := [], factor := o.factor.map (fun (x : Option Exp) => x.map fun _ => []) }
  fixed g == fixed h && sameFields g.fields h.fields

/-- The same bound graph and assumptions on two axes or rays, apart from projected exponents. -/
def sameGraph (c d : Cert) : Bool :=
  let streams := fun (t : Cert) => t.graph.filter (·.startsWith "stream ")
  c.vars == d.vars && (streams c == streams d && c.xfs == d.xfs && c.stated == d.stated && c.decided == d.decided &&
    c.ops.length == d.ops.length && (c.ops.zip d.ops).all (fun (g, h) => sameOp g h) && sameFields c.assume d.assume)

structure Solved where
  cert : Cert
  rejected : List (Option String)
  steps : List (Nat × Option String)     -- target and first rejection, in step order
  pins : List (Nat × Except String String)   -- index and justification or first rejection

def Solved.settled (s : Solved) : List Nat :=
  (s.steps.filter (·.2.isNone)).map (·.1) ++ (s.pins.filter (·.2.toOption.isSome)).map (·.1)

def Solved.refusal (s : Solved) (i : Nat) : String :=
  match s.steps.lookup i, s.pins.lookup i with
  | some (some why), _ | _, some (.error why) => why
  | _, _ => "pinned: no settled value"

/-- A single named axis at unit rate cannot itself read a product. -/
def singleAxis : Exp → Bool
  | [(_, 1)] => true
  | _ => false

def axes (prior : List Solved) (a : String) : List Solved :=
  prior.filter fun s => s.cert.weights == [(a, 1)]

/-- One factor of the product: the unique earlier solve on this axis must settle the same variable. -/
def part (prior : List Solved) (c : Cert) (i : Nat) (aw : String × Rat) : Except String Rat :=
  match axes prior aw.1 with
  | [s] =>
    if !sameGraph c s.cert then .error s!"pinned: different graph on {aw.1}"
    else if !s.settled.contains i then .error s!"on {aw.1}: {s.refusal i}"
    else .ok (aw.2 * s.cert.lp.at i)
  | _ => .error s!"pinned: expected exactly one earlier solve on {aw.1}"

/-- An input exponent, or the weighted sum of settled single-axis exponents. -/
def justify (prior : List Solved) (c : Cert) (i : Nat) : Except String String :=
  if (c.vars[i]?).any (fun v => v.1 == "sigma" || v.1 == "alpha") && c.given.contains (i, c.lp.at i) then
    .ok "given"
  else if singleAxis c.weights || c.weights.isEmpty || c.vars[i]?.isNone then
    .error "pinned: not given and not a joint ray"
  else match c.weights.mapM (part prior c i) with
    | .error e => .error e
    | .ok xs => if xs.sum == c.lp.at i then .ok "product" else .error s!"pinned: product is {xs.sum}, not {c.lp.at i}"

def pinWhy (prior : List Solved) (c : Cert) (i : Nat) : Option String :=
  match justify prior c i with
  | .ok _ => Option.none
  | .error e => some s!"depends on pin {i}: {e}"

def encode (names : List String) : String :=
  if names.isEmpty then "-" else ",".intercalate (names.map Protocol.pctEncode)

/-- A blocker line: the family, and whether a what-if may accept it (`refusedFamilies`). -/
def blocker (target : Nat) (family : String) : String :=
  s!"blocker {target} {Protocol.pctEncode family} {if refusedFamilies.contains family then "refused" else "open"}"

/-- A certified step lists its claims, premises and pins. A certified pin names its justification. -/
def Solved.lines (s : Solved) (covered : List String)
    (read : Nat → List String × List String × Bool) : List String :=
  let c := s.cert
  let errs := s.rejected
  let rows := s!"rows {(errs.filter Option.isNone).length} {errs.length}"
  let head := (if c.whatIf.isEmpty then "" else s!"what-if (accepted {"|".intercalate c.whatIf}) ") ++
    s!"{rows} graph {Sha256.digest ("\n".intercalate c.graph)}"
  let assume := " ".intercalate (c.assume.map fun (k, v) => s!"{k}={v}")
  let rejected := (List.range errs.length).filterMap fun i => (errs.getD i none).map (s!"rejected {i} {·}")
  let steps := s.steps.zipIdx.flatMap fun ((target, error), k) =>
    match error with
    | Option.none =>
      let (claims, premises, frag) := read k
      let fragment := if frag then "fragment" else "syntactic"
      let pins := encode ((pinReads c k).map toString)
      [s!"{k} {target} certified {c.lp.at target} {fragment} {encode claims} {encode premises} {pins}"]
    | some why => [s!"{k} {target} uncertified: {why}", blocker target (familyOf why)]
  let pins := s.pins.flatMap fun (i, result) =>
    match result with
    | .ok how => [s!"pin {i} certified {c.lp.at i} {how}"]
    | .error e => [s!"pin {i} uncertified: {e}", blocker i (familyOf e)]
  head :: s!"assume {assume}" :: c.stated.map (s!"stated {Protocol.pctEncode ·}") ++
    s!"covered {encode covered}" :: rejected ++ steps ++ pins

end TensorEngine.Core.Cert
