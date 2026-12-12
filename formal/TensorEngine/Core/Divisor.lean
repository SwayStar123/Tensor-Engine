/- Minimum and divisor rows for derivation certificates. The checker supplies the lower replay of a call
   and the non-lazy terms at an op (`Core/Cert.lean`). Soundness: `Proofs/Core/Divisor.lean`. -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Solver

/-- Why a replay's terms bound no lower-bound row (an attained change, a non-lazy row, an exact scale): they read a
    propagation share at its bound 1 or a floored divisor's branch above its limit, which the core covers in
    upper-bound rows only (`Proofs/Core/Share.lean`, `Proofs/Core/Floor.lean`). -/
def boundRead (c : Cert) (rp : Replayed) : Option String :=
  (rp.over.find? (!c.acceptsDecided ·)).map fun l =>
    s!"reads {l} (over-stated, not dropped, in a lower-bound row), decided by the engine: no core fact checker"

/-- The premise the non-laziness desideratum rests on (`assumptions.non_lazy_tensors`). -/
def nonLazyPremise : String := "non-lazy tensors"

/-- A forward scale variable term `t` reads with a negative coefficient. -/
def negativeF (c : Cert) (t : Exp) : Option Nat :=
  t.findSome? fun (k, q) => match k.toList with
    | '$' :: ds => (parseNatChars ds).filter fun i => q < 0 && (c.vars[i]?).any (·.1 == "F")
    | _ => Option.none

/-- Desiderata use affine terms, never one arm of a minimum. -/
def affine (ts : List (Exp × Exp)) : Except String (List Exp) :=
  if ts.all (fun (l, g) => l == g) then .ok (ts.map (·.1))
  else .error "a non-lazy row reads a minimum: not rebuilt by the checker"

/-- The non-lazy lower bound uses only affine changes. Drop a minimum whole, marking coverage incomplete. -/
def lazyChanges (channels : List String) (rp : Replayed) : List Exp × Replayed :=
  let ts := inChannels channels rp
  let kept := ts.filterMap fun (l, g) => if l == g then some l else Option.none
  (kept, { rp with dropped := rp.dropped || kept.length != ts.length })

/-- What the non-laziness desideratum reads of an op: its forward terms (its exact scale where it has one), its own
    change terms, its calls (every call of the op with its unknowns bound: the engine's attainment reads all it logs)
    and the reruns at its inputs' exact scales (the engine's calls at exact points). -/
structure Lazy where
  forward : List Exp
  own : List Exp
  inherited : Bool                      -- no own terms: check attained inherited alternatives at x*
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
  if !g.stream.isEmpty then some s!"{g.out} is in stream {g.stream}, which the desideratum does not cover"
  else if l.own.isEmpty then some s!"{g.out}'s own change is empty"
  else if let some k := unread then
    some s!"the core does not show the desideratum covers {g.out}: call {k}'s claim readings are not shown attained"
  else if l.reruns.any (·.dropped) then
    some s!"the core does not show the desideratum covers {g.out}: its own change drops a part"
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

abbrev Lower := Nat → Call → Replay
abbrev LazyRead := Unit → Nat → GOp → Except String Lazy

variable (lowerCall : Lower)

/-! ### Divisor reads -/

/-- Negative reads of forward variables (not the variable bounded). -/
def divisor (c : Cert) (own : Option Nat) (e : Nat × Rat) : Bool :=
  e.2 < 0 && some e.1 != own && (c.vars[e.1]?).any (·.1 == "F")

def divisors (c : Cert) (own : Option Nat) (r : Row) : Form := (clean r.form).filter (divisor c own)

/-- Upper-bound uses only: read divisors at their cap. -/
def relax (c : Cert) (own : Option Nat) (r : Row) : Row :=
  { r with form := (clean r.form).filter (!divisor c own ·) }

/-- `a - b` is nonpositive on capped points. Both operands here already read divisors at the cap. -/
def belowOther (c : Cert) (a b : Row) : Bool :=
  b.bound ≤ a.bound && (clean (a.form ++ b.form.map fun e => (e.1, -e.2))).all fun (v, q) =>
    0 ≤ q && (c.vars[v]?).any (capped ·.1)

/-- The recipe requires the smaller residual to be nonpositive. -/
structure Demand where
  what : String
  rp : Replayed
  own : Option Nat
  left : Row
  right : Row

def matchesDemand (c : Cert) (r : Row) (d : Demand) : Bool :=
  let a := relax c d.own d.left
  let b := relax c d.own d.right
  (sameRow r a && belowOther c a b) || (sameRow r b && belowOther c b a)

def operandRows (c : Cert) (sub : Form) (p : Exp × Exp) : Option (Row × Row) := do
  pure (← termRow c.axis p.1 sub, ← termRow c.axis p.2 sub)

/-- Terms of a recipe call, and its requires. An attained change takes its terms from the lower replay,
    its requires from the ordinary one. -/
def demands (c : Cert) (rs : List Replay) (i : Nat) (kind : String) (k : Nat) : List (Except String Demand) :=
  let upper := rs.getD k (.error s!"no call {k}")
  let lower := kind.startsWith "A"
  if lower && !c.acceptsDecided "update attained" && liveUpdate c k then [.error s!"call {k} {attainedUpdate}"]
  else
    let terms := if lower then (c.calls[k]?).elim (.error s!"no call {k}") (lowerCall k) else upper
    let make := fun what rp own sub p => match operandRows c sub p with
      | some (l, g) => Except.ok (Demand.mk what rp own l g)
      | Option.none => .error s!"{what} is not along {c.axis}"
    let bounds := match terms with
      | .error e => [.error s!"call {k}: {e}"]
      | .ok rp => (inChannels (channelsOf kind) rp).map
        (make s!"a term of call {k} bounding variable {i}" rp (some i) [(i, -1)])
    let requires := match upper with
      | .error e => [.error s!"call {k}: {e}"]
      | .ok rp => rp.effects.requires.map fun (e, b) =>
        let t := e.sub b
        make s!"a require of call {k}" rp Option.none [] (t, t)
    bounds ++ requires

/-- The recipe slot a listed call can justify. -/
def feeds (c : Cert) (i k : Nat) : Option String := do
  let (kind, _) ← c.vars[i]?
  let call ← c.calls[k]?
  let g ← c.ops[call.op]?
  guard (capped kind && ownedBy c g i &&
    (callChannels kind).any fun ch => recipeCall c kind call.op ch k)
  pure kind

/-- A require may come from any variable's recipe. -/
def candidates (c : Cert) (rs : List Replay) (own : Option Nat) (k : Nat) : List (Except String Demand) :=
  let vars := own.elim (List.range c.vars.length) fun i => [i]
  vars.flatMap fun i => match feeds c i k with
    | some kind => demands lowerCall c rs i kind k
    | Option.none => []

/-- What a justified row read: the claims, their premises and the substitution fragment bit. -/
abbrev Read := List String × List String × Bool

/-- A require listed at a substituted input, not the recipe's forward variable. Diagnostic only. -/
def substitutedRequire (c : Cert) (r : Row) (calls : List Nat) : Option String :=
  calls.findSome? fun k => do
    let call ← c.calls[k]?
    guard (call.fn == "forward" && !recipeCall c "F" call.op "forward" k)
    let xs ← (Protocol.list call.fields "xs").toOption
    let g ← c.ops[call.op]?
    let (_, t) ← (xs.zip g.ins).find? fun (x, t) =>
      !forwardRead c x t && (termRow c.axis x []).any (sameRow r)
    return s!"the require on {t} at call {k}'s substituted scale is not a recipe require at its forward variable"

/-- Match a listed row only to the relaxation of a recipe operand below both at the caps. -/
def matching (c : Cert) (rs : List Replay) (r : Row) (own : Option Nat) (calls : List Nat) : Except String Read :=
  let tried := calls.flatMap fun k => (candidates lowerCall c rs own k).map (k, ·)
  let found := tried.find? fun (_, out) => match out with
    | .ok d => d.own == own && matchesDemand c r d
    | .error _ => false
  match found with
  | some (k, .ok d) =>
    let rp := d.rp
    let rests := restsOn c rp.op rp.claims
    match unstated c rests with
    | some e => .error s!"call {k}: {e}"
    | Option.none => .ok (rp.claims, rests.map (·.2), rp.frag)
  | _ =>
    let failed := tried.findSome? fun (_, out) => match out with
      | .error e => some e
      | .ok _ => Option.none
    let substituted := if own.isNone then substitutedRequire c r calls else Option.none
    let why := (failed.orElse fun _ => substituted).orElse fun _ => calls.findSome? fun k =>
      match rs.getD k (.error s!"no call {k}") with
      | .error e => some s!"call {k}: {e}"
      | .ok _ => incomplete c k
    .error (why.getD s!"no replayed term of calls {calls} in the variable's channels justifies the row")

/-- Row `r` against its justification: what it read, else why it is rejected. -/
def rowCheck (lazyRead : LazyRead) (c : Cert) (replays : List Replay) (r : Row) : Why → Except String Read
  | .rule var calls => matching lowerCall c replays r (some var) calls
  | .require calls => matching lowerCall c replays r Option.none calls
  | .bound var => do
    let some (kind, _) := c.vars[var]? | throw s!"no variable {var}"
    if !capped kind then throw s!"a bound on variable {var} of kind {kind}, which the recipe does not cap"
    if sameRow r ⟨[(var, 1)], 0⟩ then pure ([], [], true) else throw "not a bound `x ≤ 0`"
  | .desideratum family => do
    if !((Protocol.str c.assume "ds" "-").splitOn "|").contains family then
      throw s!"a {family} desideratum the derivation does not enable (assume ds)"
    if family != "non_lazy" then throw s!"a {family} desideratum: not rebuilt by the checker"
    if !c.stated.contains nonLazyPremise then throw s!"the desideratum rests on {nonLazyPremise}, not stated"
    let atOp := lazyRead ()
    let lazy := (List.range c.ops.length).filterMap fun j => (c.ops[j]?).map fun g => (j, g, atOp j g)
    -- one own term: an alternative of several (a union piece) is not implied by the desideratum
    let found := lazy.findSome? fun (j, g, l) => l.toOption.bind fun l =>
      if (lazyRows c g l).any (fun | [some t] => sameRow r t | _ => false) then some (j, g, l) else Option.none
    let unbuilt := lazy.findSome? fun (_, g, l) => match l with
      | .error e => some s!" ({g.out}'s is not rebuilt: {e})"
      | .ok _ => Option.none
    let some (j, g, l) := found |
      throw s!"no op's forward term and single own-change term (from its recipe calls) make the row{unbuilt.getD ""}"
    if let some why := uncovered c replays g l then throw why
    let read := l.calls.filterMap (fun k => (replays.getD k (.error "")).toOption) ++ l.reruns
    let claims := (read.flatMap (·.claims)).eraseDups
    if let some e := unstated c (restsOn c j claims) then throw e
    pure (claims, (restsOn c j claims).map (·.2), read.all (·.frag))
  | .none reason => throw reason

/-- The kinds the LP solves with no rows of their own: parameter scales and free multipliers. -/
def free (kind : String) : Bool := ["sigma", "mu", "grown", "alpha"].contains kind

abbrev Scales := List (String × Except String Rat)

def divisorPremise : String := "attained divisors"

/-- Zero at init, including a parameter read at its grown scale. -/
def zeroInit (c : Cert) (g : GOp) : Bool :=
  (g.node c).zero

/-- All recipe terms of a forward scale. An unattained reading needs the solve-level premise. -/
def forwardTerms (c : Cert) (rs : List Replay) (j : Nat) (g : GOp) : Except String (List (Row × Row)) := do
  if g.split then throw s!"{g.out}'s forward reads are split"
  let ks := recipeCalls c "F" j "forward"
  if ks.isEmpty then throw s!"no forward call of {g.out} reads its inputs at their forward scales"
  ks.flatMapM fun k => do
    let rp ← rs.getD k (.error s!"no call {k}")
    if let some why := boundRead c rp then throw why
    if !rp.attained || zeroInit c g then
      if let some why := unstated c [(g.out, divisorPremise)] then throw why
    (inChannels ["forward"] rp).mapM fun p =>
      (operandRows c [] p).elim (throw s!"a term of call {k} is not along {c.axis}") pure

/-- Read `F` variables at their owner's entry, all others at `x*`. -/
def scaleRead (c : Cert) (ss : Scales) (v : Nat) : Except String Rat :=
  match c.vars[v]? with
  | some ("F", t) => (ss.lookup t).getD (.error s!"no forward scale for {t}")
  | _ => .ok (c.lp.at v)

/-- Totalize for `Solver.eval` only after `checkReads` has ruled out errors on the form. -/
def scalePoint (c : Cert) (ss : Scales) (v : Nat) : Rat := (scaleRead c ss v).toOption.getD 0

def checkReads (c : Cert) (ss : Scales) (f : Form) : Except String Unit :=
  match f.findSome? fun (i, _) => match scaleRead c ss i with
    | .error e => some e
    | .ok _ => Option.none with
  | some e => .error e
  | Option.none => .ok ()

def residual (r : Row) (x : Nat → Rat) : Rat := Solver.eval r.form x - r.bound

def valueAt (x : Nat → Rat) (p : Row × Row) : Rat := min (residual p.1 x) (residual p.2 x)

def scaleOf (c : Cert) (rs : List Replay) (ss : Scales) (j : Nat) (g : GOp) : Except String Rat := do
  if let some e := g.ins.findSome? fun t => match ss.lookup t with
      | some (.error e) => some e
      | _ => Option.none then throw e
  let terms ← forwardTerms c rs j g
  checkReads c ss (terms.flatMap fun p => p.1.form ++ p.2.form)
  ((terms.map (valueAt (scalePoint c ss))).max?).elim (throw s!"no forward term of {g.out}") pure

/-- Exact divisor scales at `x*`, in graph order. A failure propagates only to reads of that scale. -/
def scales (c : Cert) (rs : List Replay) : Scales :=
  (List.range c.ops.length).foldl (init := []) fun known j => match c.ops[j]? with
    | some g => known ++ [(g.out, scaleOf c rs known j g)]
    | Option.none => known

/-- Move a divisor's contribution to the bound. -/
def substitute (c : Cert) (ss : Scales) (own : Option Nat) (r : Row) : Row :=
  { relax c own r with bound := r.bound - Solver.eval (divisors c own r) (scalePoint c ss) }

/-- The smaller residual at `x*` after substituting exact divisors in both. -/
def entry (c : Cert) (ss : Scales) (d : Demand) : Entry := do
  checkReads c ss (divisors c d.own d.left ++ divisors c d.own d.right)
  let l := substitute c ss d.own d.left
  let g := substitute c ss d.own d.right
  pure (d.what, if residual l c.lp.at ≤ residual g c.lp.at then l else g)

/-- Call `k`'s recipe rows, dropping refusals only where a what-if accepts them. -/
def callRows (c : Cert) (rs : List Replay) (ss : Scales) (i : Nat) (kind : String) (k : Nat) : List Entry :=
  ((demands lowerCall c rs i kind k).map (·.bind (entry c ss))).filter fun e => match e with
    | .error why => !c.accepts (familyOf why)
    | .ok _ => true

/-- Op `j`'s rows in `channel` for variable `i` of `kind`: its recipe calls' rows there, refused where it has none. -/
def slotEntries (c : Cert) (rs : List Replay) (ss : Scales) (i : Nat) (kind : String) (j : Nat)
    (channel : String) : List Entry :=
  match recipeCalls c kind j channel with
  | [] => [.error s!"no call of op {j} in channel {channel} reads its inputs as variable {i}'s rows do"]
  | ks => ks.flatMap (callRows lowerCall c rs ss i kind)

/-- Capped variable `i`'s rows: its bound, and each owning op's rows from its calls in each of `callChannels`. -/
def varEntries (c : Cert) (rs : List Replay) (ss : Scales) (i : Nat) (kind : String) : List Entry :=
  .ok (s!"the bound of variable {i}", ⟨[(i, 1)], 0⟩) :: (List.range c.ops.length).flatMap fun j =>
    if (c.ops[j]?).any (ownedBy c · i) then (callChannels kind).flatMap (slotEntries lowerCall c rs ss i kind j) else []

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

end TensorEngine.Core.Cert
