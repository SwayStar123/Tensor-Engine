/- A derivation's solves, in order. A solve can fix an exponent given to the derivation or the product on
   its ray of exponents settled by earlier single-axis solves. Soundness: `Proofs/Core/Chain.lean`. -/
import TensorEngine.Core.Sha256
import TensorEngine.Core.Verdict

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

private def sameFields (a b : Protocol.Fields) : Bool :=
  a.length == b.length && (a.zip b).all fun ((k, v), (l, w)) => k == l && sameField k v w

private def sameOp (g h : GOp) : Bool :=
  let fixed := fun (o : GOp) =>
    { o with fields := [], budget := [], factor := o.factor.map (fun (x : Option Exp) => x.map fun _ => []),
             overlap := { o.overlap with collision := o.overlap.collision.map (fun _ => []),
                                         sizes := o.overlap.sizes.map (fun _ => []),
                                         fixed := o.overlap.fixed.map (fun _ => false) } }
  fixed g == fixed h && sameFields g.fields h.fields

/-- The same bound graph and assumptions on two axes or rays, apart from projected exponents. -/
def sameGraph (c d : Cert) : Bool :=
  c.vars == d.vars && (c.streams == d.streams && c.xfs == d.xfs && c.stated == d.stated && c.statedAt == d.statedAt &&
    c.decided == d.decided && c.decidedOps == d.decidedOps &&
    c.ops.length == d.ops.length && (c.ops.zip d.ops).all (fun (g, h) => sameOp g h) && sameFields c.assume d.assume)

structure Solved where
  cert : Cert
  splits : List (List Solver.Row)           -- the disjunctions its proofs may split on (`splitsOf`)
  rejected : List (Option Rejection)
  steps : List (Nat × Option Rejection)     -- target and first rejection, in step order
  ubs : List (Option Rejection)             -- first rejection of each upper bound (`ub`)
  pins : List (Nat × Checked String)   -- index and justification or first rejection
  pointFault : Option Rejection            -- reconstructed recipe at the original point
  lift : Lift                               -- the backward route, decided after the solve (`Netsor.bwdLift`)

def Solved.settled (s : Solved) : List Nat :=
  (s.steps.filter (·.2.isNone)).map (·.1) ++ (s.pins.filter (·.2.toOption.isSome)).map (·.1)

def Solved.refusal (s : Solved) (i : Nat) : Rejection :=
  match s.steps.lookup i, s.pins.lookup i with
  | some (some why), _ | _, some (.error why) => why
  | _, _ => ⟨"pinned", "pinned: no settled value"⟩

/-- A single named axis at unit rate cannot itself read a product. -/
def singleAxis : Exp → Bool
  | [(_, 1)] => true
  | _ => false

def axes (prior : List Solved) (a : String) : List Solved :=
  prior.filter fun s => s.cert.weights == [(a, 1)]

/-- One factor of the product: the unique earlier solve on this axis must settle the same variable. -/
def part (prior : List Solved) (c : Cert) (i : Nat) (aw : String × Rat) : Checked Rat :=
  match axes prior aw.1 with
  | [s] =>
    if !sameGraph c s.cert then .error ⟨"pinned", s!"pinned: different graph on {aw.1}"⟩
    else if !s.settled.contains i then .error ((s.refusal i).prefixed s!"on {aw.1}: ")
    else .ok (aw.2 * s.cert.lp.at i)
  | _ => .error ⟨"pinned", s!"pinned: expected exactly one earlier solve on {aw.1}"⟩

/-- A pin the core refuses whatever its justification: listed twice, or also a step's target, whose value a dual then
bounds instead of the pin fixing it. -/
def pinFault (c : Cert) (i : Nat) : Option Rejection :=
  if 1 < c.lp.pins.count i then some ⟨"pinned", s!"pinned: {i} is pinned more than once"⟩
  else if c.lp.steps.any (·.target == i) then some ⟨"pinned", s!"pinned: {i} is also a step's target"⟩
  else Option.none

/-- An input exponent whose point meets every row, or the weighted sum of settled single-axis exponents. -/
def justify (prior : List Solved) (c : Cert) (i : Nat) : Checked String :=
  if let some why := pinFault c i then .error why
  else if (c.vars[i]?).any (fun v => v.1 == "sigma" || v.1 == "alpha") && c.given.contains (i, c.lp.at i) then
    if (violated c.lp).isNone then .ok "given" else .error ⟨"pinned", "pinned: the given point violates a row"⟩
  else if singleAxis c.weights || c.weights.isEmpty || c.vars[i]?.isNone then
    .error ⟨"pinned", "pinned: not given and not a joint ray"⟩
  else match c.weights.mapM (part prior c i) with
    | .error e => .error e
    | .ok xs => if xs.sum == c.lp.at i then .ok "product" else
      .error ⟨"pinned", s!"pinned: product is {xs.sum}, not {c.lp.at i}"⟩

def pinWhy (prior : List Solved) (c : Cert) (i : Nat) : Option Rejection :=
  match justify prior c i with
  | .ok _ => Option.none
  | .error e => some (e.prefixed s!"depends on pin {i}: ")

def encode (names : List String) : String :=
  if names.isEmpty then "-" else ",".intercalate (names.map Protocol.pctEncode)

/-- The outputs of the ops whose normalised row the core reads visible (`decideVisibles`): each rests on
    `finiteInputs`, echoed as a premise stated at it. -/
def Cert.visibleRows (c : Cert) : List String :=
  c.ops.filterMap fun g =>
    if g.hidden.isNone && g.term.any fun (p, _) => (Scalar.normalized p.nodes.toArray p.labels).isSome then some g.out
    else none

/-- A blocker line: the family, and whether a what-if may accept it (`refusedFamilies`). -/
def blocker (target : Nat) (family : String) : String :=
  s!"blocker {target} {Protocol.pctEncode family} {if refusedFamilies.contains family then "refused" else "open"}"

/-- The backward route where its bound is certified in the strict check: the bound's index and the ops it marks, or why
    there is none. A read relabels at those ops only if it holds the bound's pins fixed (`Solved.liftMask`). -/
def Solved.route (s : Solved) : Except String (Nat × List Bool) :=
  match s.lift.route with
  | some (j, mask) => match s.ubs[j]? with
    | some (some why) => .error s!"the route's bound ub {j} is uncertified: {why.text}"
    | some Option.none =>
      if s.cert.whatIf.isEmpty then .ok (j, mask)
      else .error s!"the route's bound ub {j} is certified only in a what-if check"
    | Option.none => .error s!"the route's bound ub {j} is not in the solve"
  | Option.none => .error s.lift.why

/-- The given exponents among `pins` with their values (`i:value`): inputs a verdict rests on, never derived. -/
def Solved.givens (s : Solved) (pins : List Nat) : String :=
  let given := pins.filter fun i => match s.pins.lookup i with
    | some (.ok how) => how == "given"
    | _ => false
  if given.isEmpty then "-" else ",".intercalate (given.map fun i => s!"{i}:{s.cert.lp.at i}")

/-- A certified step lists its claims, premises, pins and the given exponents among them; a certified bound also its
value at `x*`. A certified pin names its justification. The declared values the solve rests on are stated premises. -/
def Solved.lines (s : Solved) (covered : List String)
    (read readUb : Nat → List String × List String × Bool) : List String :=
  let c := s.cert
  let errs := s.rejected
  let rows := s!"rows {(errs.filter Option.isNone).length} {errs.length}"
  let families := "|".intercalate (c.whatIf.map Protocol.pctEncode)
  let head := (if c.whatIf.isEmpty then "" else s!"what-if (accepted {families}) ") ++
    s!"{rows} graph {Sha256.digest ("\n".intercalate c.graph)}"
  let assume := " ".intercalate (c.assume.map fun (k, v) => s!"{k}={v}")
  let indep := (c.ops.zip c.indep).filterMap fun (g, b) => if b then some g.out else none
  let outs (mask : List Bool) := (c.ops.zip mask).filterMap fun (g, b) => if b then some g.out else none
  let refused (why : String) := s!"- {Protocol.pctEncode why}"
  let forward := if (outs c.limit.mask).isEmpty then refused c.limit.why else encode (outs c.limit.mask)
  -- the route's ops and bound (`Solved.route`); a read relabels only if it holds the bound's pins fixed
  let backward := match s.route with
    | .ok (j, mask) => if (outs mask).isEmpty then refused s.lift.why else s!"{encode (outs mask)} {j}"
    | .error why => refused why
  let gradient := s!"{encode (outs c.limit.grad)} {Protocol.pctEncode c.limit.gradWhy}"
  let limits := [s!"limit forward {forward}", s!"limit backward {backward}", s!"limit gradient {gradient}"]
  let rejected := (List.range errs.length).filterMap fun i =>
    (errs.getD i none).map fun why => s!"rejected {i} {Protocol.pctEncode why.text}"
  let steps := s.steps.zipIdx.flatMap fun ((target, error), k) =>
    match error with
    | Option.none =>
      let (claims, premises, frag) := read k
      let fragment := if frag then "fragment" else "syntactic"
      let pins := pinReads c s.splits k
      [s!"{k} {target} certified {c.lp.at target} {fragment} {encode claims} {encode premises} " ++
        s!"{encode (pins.map toString)} {s.givens pins}"]
    | some why => [s!"{k} {target} uncertified: {Protocol.pctEncode why.text}", blocker target why.family]
  let ubs := s.ubs.zipIdx.flatMap fun (error, j) =>
    match error, c.ubs[j]? with
    | Option.none, some (form, _) =>
      let (claims, premises, frag) := readUb j
      let pins := c.ubPins s.splits j
      [s!"ub {j} certified {Solver.eval form c.lp.at} {if frag then "fragment" else "syntactic"} {encode claims} " ++
        s!"{encode premises} {encode (pins.map toString)} {s.givens pins}"]
    | some why, _ => [s!"ub {j} uncertified: {Protocol.pctEncode why.text}"]
    | Option.none, Option.none => []
  let pins := s.pins.flatMap fun (i, result) =>
    match result with
    | .ok how => [s!"pin {i} certified {c.lp.at i} {how}"]
    | .error e => [s!"pin {i} uncertified: {Protocol.pctEncode e.text}", blocker i e.family]
  head :: s!"assume {Protocol.pctEncode assume}" :: c.stated.map (s!"stated {Protocol.pctEncode ·}") ++
    (c.statedAt ++ c.visibleRows.map (finiteInputs, ·)).map (fun (p, out) =>
      s!"stated {Protocol.pctEncode p} {Protocol.pctEncode out}") ++
    c.declared.map (s!"stated {Protocol.pctEncode ·}") ++ s!"indep {encode indep}" :: limits ++
    s!"covered {encode covered}" :: rejected ++ steps ++ ubs ++ pins

end TensorEngine.Core.Cert
