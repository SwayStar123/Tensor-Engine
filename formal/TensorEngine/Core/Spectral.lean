/- A backward product has CLT scale for arbitrary signals if its Gaussian
   transpose stays tall. Read the entire family, not just this solve's ray. -/
import TensorEngine.Core.OptimBind

namespace TensorEngine.Core.Cert.Spectral

open TensorEngine.Rules

structure Fans where
  rows : Nat
  cols : Nat
  out : Exp
  inp : Exp

/-- Either a strict gap at the base that cannot close, or strict separation on
    every axis growing the input (so the ratio tends to zero on every width ray). -/
def Fans.tall (f : Fans) : Bool :=
  0 < f.rows && 0 < f.cols && f.out.le f.inp &&
    (f.rows < f.cols || f.inp.axes.all fun x => f.inp.get x ≤ 0 || f.out.get x < f.inp.get x)

/-- The base is zero only for an unknown size. The shape law rounds each
    extent separately, so check individual powers before multiplying. -/
abbrev Extent := Nat × Exp

structure Family where
  rows : List Extent
  cols : List Extent

def Family.nonshrinking (d : Family) : Bool :=
  (d.rows ++ d.cols).all fun e => Exp.one.le e.2

def base (ds : List Extent) : Nat := (ds.map Prod.fst).prod

def powers (ds : List Extent) : Exp := ds.foldr (fun e p => e.2.add p) Exp.one

def Family.fans (d : Family) : Fans :=
  ⟨base d.rows, base d.cols, powers d.rows, powers d.cols⟩

/-- A family with a width limit. Each solve additionally checks its ray. -/
def Family.tall (d : Family) : Bool :=
  d.nonshrinking && d.fans.tall && d.fans.inp.axes.any fun x => 0 < d.fans.inp.get x

/-- Each side is count;size~powers;... in storage order. -/
def side (s : String) : Option (List Extent) := do
  let n :: es := s.splitOn ";" | none
  guard (es.length == (← n.toNat?))
  es.mapM fun e => do
    let [b, p] := e.splitOn "~" | none
    let coords ← (Protocol.parseMono p).toOption
    let ps ← coords.mapM fun (x, q) => do pure (← (Protocol.pctDecode x).toOption, q)
    return (← b.toNat?, ps)

def family (g : GOp) : Option Family := do
  let rows ← side (Protocol.str g.fields "fanRows")
  let cols ← side (Protocol.str g.fields "fanCols")
  return if Protocol.bool g.fields "transpose" then ⟨cols, rows⟩ else ⟨rows, cols⟩

/-- The budget is global: each coordinate ray must grow the input. This
    suffices for every nonzero nonnegative combination of the axes. -/
def Family.covers (d : Family) (axes : List String) : Bool :=
  !axes.isEmpty && axes.all fun x => 0 < d.fans.inp.get x

/-- A partial band grants no global swap and is not a query-budget reading. -/
def classify (rows cols : String) (axes : List String) : String :=
  match side rows, side cols with
  | some a, some b =>
    let d : Family := ⟨a, b⟩
    if !d.nonshrinking then "invalid"
    else if !d.tall then "other"
    else if d.covers axes then "tall" else "partial"
  | _, _ => "invalid"

def reply (rows cols : String) (axes : List String) : Except String String := do
  return classify rows cols (← axes.mapM Protocol.pctDecode)

/-- Match the powers the rule reads, including at a transposed use. -/
def Fans.matchesRay (f : Fans) (c : Cert) (g : GOp) : Bool :=
  let tr := Protocol.bool g.fields "transpose"
  let matchesSide := fun key e =>
    (Protocol.parseMono (Protocol.str g.fields key)).toOption == some (Structure.along c.weights c.axis e)
  matchesSide (if tr then "pin" else "pout") f.out && matchesSide (if tr then "pout" else "pin") f.inp

/-- The selected ray itself must send fan-in to infinity. -/
def Fans.grows (f : Fans) (weights : Exp) : Bool :=
  Exp.one.le weights && Exp.one.le f.out && Exp.one.le f.inp &&
    f.inp.axes.any fun x => 0 < f.inp.get x && 0 < weights.get x

/-- Q at the base batch, and unprojected powers of its sequence count.
    The log enclosure uses the integer part of log₂(3Q / 10⁻⁶). -/
structure Tokens where
  count : Nat
  powers : Exp
  axes : List String

def Tokens.bits (t : Tokens) : Nat := (3000000 * t.count).log2

def Tokens.lower (t : Tokens) : Rat := t.bits * (693 / 1000 : Rat)

def Tokens.upper (t : Tokens) : Rat := (t.bits + 1 : Rat) * (694 / 1000)

/-- 2√(U/n) + 2U/n < 1, tested without square roots. -/
def margin (n : Nat) (u : Rat) : Bool :=
  let d : Rat := n
  2*u < d && 4*d*u < (d - 2*u)*(d - 2*u)

/-- Nonshrinking individual extents, bounded aspect, both fans growing
    on every ray, and the log count increasing no faster than either fan. -/
def Tokens.accept (t : Tokens) (d : Family) : Bool :=
  let f := d.fans
  0 < t.count && 1 ≤ t.upper && d.nonshrinking && f.out.le f.inp &&
    d.covers t.axes && t.axes.all (fun a => 0 < f.out.get a) &&
    t.powers.le (f.out.smul t.lower) && t.powers.le (f.inp.smul t.lower) &&
    margin f.cols t.upper && margin f.rows t.upper

def tokenFamily (count seq : String) (axes : List String) : Option Tokens := do
  let ps ← (Protocol.parseMono seq).toOption
  let powers ← ps.mapM fun (a,p) => do pure (← (Protocol.pctDecode a).toOption, p)
  return ⟨← count.toNat?, powers, ← axes.mapM fun a => (Protocol.pctDecode a).toOption⟩

def tokenReply (rows cols count seq : String) (axes : List String) : Bool :=
  match side rows, side cols, tokenFamily count seq axes with
  | some a, some b, some t => t.accept ⟨a,b⟩
  | _, _, _ => false

/-- The family a use's token band covers: the solve's ray. The band is substituted per solve (`tokenReading`) and its
    bounds hold on every ray of the family (`Tokens.Valid.ray`, `Tokens.Valid.finite`, evaluated over `t.axes`), so
    this ray is the scope the solve's coefficient needs; an axis off it scales nothing they read on it, and an axis
    growing only the token count is refused by `slopes`, which reads every axis. Python's one premise for all solves
    (`backward_scale.budgets`) covers the graph's and the solve's axes instead. -/
def familyAxes (c : Cert) : List String := (c.weights.filter (·.2 != 0)).map (·.1)

def tokens (c : Cert) (g : GOp) : Option Tokens :=
  tokenFamily (Protocol.str g.fields "tokenCount") (Protocol.str g.fields "tokenPowers") (familyAxes c)

/-- Only the random matrix term of a backward edge. No patch scatter,
    grouped reduction, value map or in-place renormalisation. -/
def eligible (c : Cert) (g : GOp) (pass : Pass) : Bool :=
  pass == .backward && !c.premised g.out bwdPremise && g.param.isSome && g.draw && !g.mapped &&
    Protocol.str g.fields "law" == "gaussian" && Protocol.str g.fields "kernel" == "_" &&
    Protocol.str g.fields "groups" == "0" && Protocol.str g.fields "ball" == "0" &&
    Protocol.str g.fields "pview" == "0" && !Optim.readsWeight c g &&
    (family g).any fun d => d.tall && d.fans.grows c.weights && d.fans.matchesRay c g

def bandClaim : String := "tall_backward_scale"

def randomProduct (cl : String) : Bool := Generated.rests.contains (cl, bwdPremise)

/-- A whole fresh projection: no parameter sharing, kept coordinates,
    detached use, parameter map, patch scatter, or compact feedback. -/
def tokenEligible (c : Cert) (g : GOp) (pass : Pass) : Bool :=
  pass == .backward && c.streams.isEmpty && g.ins.length == 1 &&
    g.param.isSome && g.draw && !g.mapped && Protocol.str g.fields "law" == "gaussian" &&
    Protocol.str g.fields "kernel" == "_" && !Optim.readsWeight c g &&
    (["groups", "ball", "pview", "detached", "depthTied", "transpose"].all fun s =>
      g.fields.lookup s == some "0") &&
    (match g.overlap.roles with
     | [some (.map axes kept)] => !axes.isEmpty && !kept.isEmpty && kept.all Option.isNone
     | _ => false) &&
    (family g).any fun d => d.fans.grows c.weights && d.fans.matchesRay c g &&
      (tokens c g).any fun t => t.accept d && c.weights.axes.all t.axes.contains

def tokenClaim : String := "per_token_step0_backward"

/-- Substitute only the initial product law. The pre-substitution list
    still supplies every training obligation to trainedRests. -/
def tokenReading (c : Cert) (j : Nat) (pass : Pass) (claims : List String) : List String :=
  if claims.any randomProduct && (c.tokenSites.getD j none).any (tokenEligible c · pass) then
    claims.map fun cl => if randomProduct cl then tokenClaim else cl
  else claims

def trainedPremise : String := "trained random backward independence"

/-- A training read of the unbanded product still needs the init premise for
    credit. It additionally requires the law for the trained signal. -/
def trainedRests (scale : String) (pass : Pass) (claims : List String) : List (String × String) :=
  if pass == .backward && scale != "init" then
    (claims.filter randomProduct).map (·, trainedPremise)
  else []

/-- Reread only the exponent, never the independent-column moment identity.
    Check the new claim's own rests and credit at this edge. -/
def reading (c : Cert) (j : Nat) (pass : Pass) (claims : List String) : List String :=
  match c.ops[j]? with
  | none => claims
  | some g =>
    if eligible c g pass then
      claims.map fun cl => if randomProduct cl then bandClaim else cl
    else claims

/-- Even an ordinary stated independence premise cannot justify an incorrect
    fan power after clamping. Unknown base sizes allow no band. -/
def checkedReading (c : Cert) (j : Nat) (pass : Pass) (claims : List String) : Checked (List String) := do
  if pass == .backward && claims.any randomProduct then
    let some d := c.ops[j]?.bind family | throw (.other "missing matrix fan dimensions")
    if !d.nonshrinking then throw (.other "shrinking matrix fan extent")
  pure (reading c j pass claims)

end TensorEngine.Core.Cert.Spectral
