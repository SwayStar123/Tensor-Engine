/- Fixed-trajectory Adam compiler: front end. No master-theorem marks or credit.
   The width parameter n is the replication of the base feature extents in vt. A
   dimension of leading size d and power 1 denotes d*n (group first, channel last),
   not n, even if its power equals that of another feature. As with Netsor, fidelity
   of vt/vd, the init laws and the width family to the model is a separate obligation.
   Unknown trajectory data is *not* recoverable from a step exponent. -/
import TensorEngine.Core.Divisor
import TensorEngine.Core.NetsorTermCompile

namespace TensorEngine.Core.AdamCompile

open TensorEngine.Rules Cert
open TensorEngine.Rules.Protocol (str)

/-- Interface shapes: one growing group axis and a fixed number of channels,
    or a fixed vocabulary. Scores have an additional fixed key position. -/
inductive Shape where
  | fixed (v : Nat)
  | stream (c : Nat)
  | heads (h d : Nat)
  | scores (h : Nat)
deriving DecidableEq, Repr, Inhabited

def Shape.channels (positions : Nat) : Shape → Nat
  | .fixed v => v
  | .stream d => d
  | .heads h d => h * d
  | .scores h => positions * h

/-- The last variant is an unresolved call to the row-local compiler. Keep
    the valued term, not just the op name, at the linking boundary. -/
inductive Op where
  | lookup | linear | readout | rms | silu | add | mul
  | head (kind : String)
deriving DecidableEq, Repr, Inhabited

structure Block where
  g : GOp
  op : Op
  xs : List Shape
  y : Shape
  initPower : Rat

/-- A direct binary product, with arbitrary SSA addresses, operand order and
    label numbering. Keep this local witness for the valued VJP, not the
    primitive's name. Other computations may precede the root. -/
structure Product (t : Term.Valued) where
  batch : Nat
  pos : Nat
  feature : Nat
  a : Nat
  b : Nat
  swap : Bool
  valid : t.evaluable
  root : t.nd t.term.root = .co [batch,pos,feature] "mul" [a,b]
  lhs : t.nd a = .input swap.toNat [batch,pos,feature]
  rhs : t.nd b = .input (!swap).toNat [batch,pos,feature]

private def inputAt (t : Term.Valued) (j k : Nat) (ls : List Nat) :
    Option (PLift (t.nd j = .input k ls)) :=
  match t.nd j with
  | .input i us => if e : (i, us) = (k, ls) then
      some ⟨by obtain ⟨rfl,rfl⟩ := Prod.mk.inj e; rfl⟩ else none
  | _ => none

def product? (t : Term.Valued) : Option (Product t) := do
  if hv : t.evaluable then
    match h : t.nd t.term.root with
    | .co [u,x,f] "mul" [a,b] =>
      let order := fun (s : Bool) => do
        let l ← inputAt t a s.toNat [u,x,f]
        let r ← inputAt t b (!s).toNat [u,x,f]
        return Product.mk u x f a b s hv h l.down r.down
      order false <|> order true
    | _ => none
  else none

private def axes (c : Cert) (g : GOp) (t : Term.Valued) : Nat → Option Netsor.Ax :=
  let sizes := (Netsor.labelSizes g).toArray
  fun j =>
    let l := Term.labelOf t.term j
    match l.sort with
    | .batch | .position | .key => some .unit
    | .feature => do
      guard (0 < l.base)
      match sizes.getD j none, l.extent with
      | some [], _ => return .fixed
      | some [(a,1)], .dim _ => guard (a == c.axis); return .width
      | _, _ => none
    | _ => none

private def shape (t : Term.Valued) (ax : Nat → Option Netsor.Ax) (ls : List Nat)
    (ds : Term.Dims) : Except String Shape := do
  let sort := fun j => (Term.labelOf t.term j).sort
  let features := ls.filter (fun j => sort j == .feature)
  unless features == ds.map Prod.snd do throw "feature labels do not match dimension map"
  let base := fun j => (Term.labelOf t.term j).base
  let keys := ls.any (fun j => sort j == .key)
  match features, features.map ax with
  | [j], [some .fixed] => return .fixed (base j)
  | [j], [some .width] => return if keys then .scores (base j) else .stream (base j)
  | [i,j], [some .width,some .fixed] => return .heads (base i) (base j)
  | _, _ => throw "feature layout or power"

private def panel (t : Term.Valued) : List Nat → Bool
  | [u,x,f] => (Term.labelOf t.term u).sort == .batch &&
      (Term.labelOf t.term x).sort == .position && (Term.labelOf t.term f).sort == .feature
  | _ => false

/- Typed intermediate results of the constructor pass. No node number is
   implicit in a result. In particular a moment retains its reduced axis,
   and inverse RMS and the gain must broadcast back along that same axis. -/
private inductive Form where
  | input (slot : Nat)
  | parameter | factor | buffer
  | contraction
  | projection
  | square
  | mean (w : Nat)
  | shifted (w : Nat)
  | inverse (w : Nat)
  | normalized (w : Nat)
  | result (op : Op)
  | other
deriving Inhabited

private def inferNode (literalFloor : Option Rat) (t : Term.Valued) (ax : Nat → Option Netsor.Ax)
    (cs : Array Form) (j : Nat) : Form := Id.run do
  let form := fun k => cs.getD k .other
  let ls := t.labelsOf j
  let same := fun k => t.labelsOf k == ls
  let binary : Nat → Nat → Term.Fn → Form := fun a b f =>
    match f, form a, form b with
    | .add, .input i, .input k | .mul, .input i, .input k =>
      if i != k && same a && same b && panel t ls then .result (if f == .add then .add else .mul)
      else .other
    | .mul, .contraction, .factor => if same a then .projection else .other
    | .add, .mean w, .buffer => if same a then .shifted w else .other
    | .mul, .input 0, .inverse w =>
      if same a && panel t ls && ls.getLast? == some w && t.labelsOf b == ls.dropLast then
        .normalized w else .other
    | .mul, .normalized w, .parameter =>
      if same a && t.labelsOf b == [w] then .result .rms else .other
    | _, _, _ => .other
  match t.nd j with
  | .input k _ => return .input k
  | .leaf dims =>
    match t.val j with
    | .param => return .parameter
    | .factor => return if dims.isEmpty then .factor else .other
    | .buffer => return if dims.isEmpty then .buffer else .other
    | .lit q => return if dims.isEmpty && literalFloor == some q then .buffer else .other
    | _ => return .other
  | .ein _ [a,b] =>
    let some (u,w) := (match form a, form b with
      | .input 0, .parameter => some (a,b)
      | .parameter, .input 0 => some (b,a)
      | _, _ => none) | return .other
    let [o,i] := t.labelsOf w | return .other
    let [batch,pos,src] := t.labelsOf u | return .other
    if panel t ls && src == i && ls == [batch,pos,o] && t.summed ls [a,b] == [i] &&
        (Netsor.oneOf ax .width ls == some o || Netsor.oneOf ax .fixed ls == some o) then
      return .contraction
    return .other
  | .red _ [w] a false =>
    if let .square := form a then
      if t.val j == .how .mean && t.labelsOf a == ls ++ [w] && ax w == some .width then
        return .mean w
    return .other
  | .co _ name args =>
    let some f := Term.Fn.ofName name | return .other
    match args with
    | [a] =>
      unless same a do return .other
      match f, form a with
      | .sq, .input 0 => return .square
      | .rsqrt, .shifted w => return .inverse w
      | .silu, .input 0 => return .result .silu
      | _, _ => return .other
    | [a,b] =>
      match binary a b f with
      | .other => return binary b a f
      | z => return z
    | _ => return .other
  | _ => return .other

/-- Only head-shaped interfaces may be left to the linker. The carried vt
    (not the port tag) must be interpreted by the local kernel library.
    A positional or key label is never classified by the primitive name. -/
private def bundle : List Shape → Shape → Bool
  | [.stream n], .heads h d | [.heads h d], .stream n => n == h*d
  | [.heads h d], .heads a e => d == e && a % h == 0
  | [.heads h d, .heads a e], .scores k
  | [.scores k, .heads a e], .heads h d => d == e && h == a && k == h
  | [.scores h], .scores k => h == k
  | _, _ => false

private def classify (hasFactor : Bool) (literalFloor : Option Rat) (t : Term.Valued) (ax : Nat → Option Netsor.Ax)
    (xs : List Shape) (y : Shape) : Except String Op := do
  if t.vals.size != t.term.nodes.size then throw "incomplete valuation"
  if bundle xs y then
    -- Masked scores and power/position maps need local semantics outside
    -- Valued.eval. Never let a malformed reduction through this boundary.
    for j in [:t.term.nodes.size] do
      match t.nd j with
      | .red .. => unless t.nodeOk j do throw "malformed local reduction"
      | _ => pure ()
    return .head (if t.evaluable then "bundle" else "opaque bundle")
  unless t.evaluable do throw "non-evaluable term"
  let mut cs := #[]
  for j in [:t.term.nodes.size] do cs := cs.push (inferNode literalFloor t ax cs j)
  unless panel t (t.labelsOf t.term.root) do throw "not a batch-position panel"
  -- Only a projection consumes a factor in the closed panel grammar.
  -- In particular a gain has no factor slot; heads check their own DAG.
  if hasFactor != (cs[t.term.root]? matches some .projection) then
    throw "factor port disagrees with valued term"
  match cs[t.term.root]?, xs, y with
  | some .projection, [.fixed _], .stream _ => return .lookup
  | some .projection, [.stream _], .stream _ => return .linear
  | some .projection, [.stream _], .fixed _ => return .readout
  | some (.result .rms), [.stream _], .stream _ => return .rms
  | some (.result .silu), [.stream _], .stream _ => return .silu
  | some (.result o), [.stream _,.stream _], .stream _ =>
    match o with
    | .mul => return .mul
    | .add => return .add
    | _ => throw "bad pointwise operands"
  | _, _, _ => throw "unsupported term or shape"

/-- Unfold inside data, before Lean eta-expands function-valued results.
    Otherwise the native closure rebuilds the buckets on every query. -/
def materialized {κ α : Type} [BEq κ] [Hashable κ] (xs : List (κ × α)) :
    {f : κ → Option α // f = nameIndex xs} := by
  unfold nameIndex
  exact ⟨_,rfl⟩

structure Tables where
  output : String → Option Nat
  parameter : String → Option Nat
  xf : String → Option Structure.Desc
  sx : String → Option Rules.Step.Reading
  point : String × String → Option Rat
  coef : String × String → Option (Option Rat)

/-- First-occurrence tables. Comparing the stored index to the current
    index catches duplicates without Nodup scans. Pair equality, not the
    hash alone, decides each hit. -/
def tables (c : Cert) : Tables :=
  let ops := c.ops.zipIdx
  { output := (materialized (ops.map fun (g,i) => (g.out,i))).val
    parameter := (materialized (ops.filterMap fun (g,i) => g.param.map (·,i))).val
    xf := (materialized c.xfs.reverse).val
    sx := (materialized c.sxs).val
    point := (materialized (c.vars.toList.zip c.lp.point)).val
    coef := (materialized (c.coefs.map fun (k,q,e) => ((k,q),e))).val }

/-- Cross-check the symbolic step laws at a formal indeterminate. These
    degrees do not identify an optimizer. bindSite separately requires the
    actual update form, bias corrections and damping convention. -/
private def scaleReading (r : Rules.Step.Reading) : Bool :=
  let z : Exp := [("g",1)]
  !r.relative && !r.peak && !r.epsSized &&
    (Rules.Step.entry r z).toOption == some Exp.one &&
    (Rules.Step.eps r z).toOption == some (some z)

/-- Exponents used both by the solve check and by the stored-weight interpreter. -/
structure Units where
  a : Rat
  h : Rat
  r : Rat

def units (a : Rat) (matrix readout : Bool) : Units :=
  let h := if matrix then 1/2 else 0
  ⟨a, h, if readout then 1 else h⟩

def Units.mult (u : Units) := -u.r - u.a
def Units.lr (u : Units) := u.a - u.h
/-- Adam damping is ε₀·n^(-1-h-a) in storage, not the fixed RMS floor δ.
    In normalized units it is ε₀·σ / n^(1+h) (Plan.rendered, Group.coeffs). -/
def Units.eps (u : Units) := -1 - u.h - u.a
def Units.wd (u : Units) := -u.lr

/-- Renderer powers on the bound op line, per solve. No scale (including
    an unstated "-") can be inferred from a failed coefficient verdict. -/
def renderedPowers (g : GOp) : Option (Rat × Rat × Rat) := do
  let [(_,v)] := g.fields.filter (·.1 == "adPowers") | none
  let [lr,eps,wd] := v.splitOn ":" | none
  return (← parseRat lr, ← parseRat eps, ← parseRat wd)

/-- Gauge check on the stored parameters. a+m=-r, lr=a-h, eps=-1-h-a,
    wd=-lr, h=1/2 for matrix tiles and 0 otherwise. -/
def checkGroup (axis : String) (d : Tables) (g : GOp) (op : Op) : Except String Rat := do
  let m ← match g.factor with
    | none => pure 0
    | some (some e) =>
      if e.all (·.1 == axis) then pure (e.get axis) else throw "off-axis factor"
    | some none => (d.point ("alpha",g.out)).elim (throw "missing factor power") pure
  if !([Op.lookup,.linear,.readout,.rms].contains op) then
    if g.param.isSome || m != 0 then throw "unexpected parameter or multiplier"
    return 0
  let some q := g.param | throw "missing parameter"
  unless (str g.fields "groups").toNat? == some 0 do throw "expected ungrouped storage"
  if !g.trainable || g.mapped || str g.fields "execTranspose" != "0" ||
      ["detached", "depthTied", "ball"].any (Rules.Protocol.bool g.fields) ||
      str g.fields "law" != (if op == .rms then "const" else "gaussian") then throw "parameter law or view"
  if d.xf (str g.fields "pname") != some (.normalised .entry 1 true false) ||
      !(d.sx q).any scaleReading then throw "incompatible step scaling"
  let some a := d.point ("sigma",q) | throw "missing init power"
  let some u := d.point ("mu",q) | throw "missing update power"
  let z := units a (op == .linear) (op == .readout)
  if let some gauge := g.fields.lookup "adGauge" then
    let [_, _, divisor] := gauge.splitOn ":" | throw "malformed adGauge"
    if parseRat divisor != some z.r then throw "inconsistent adGauge divisor"
  let coef := fun k e => d.coef (k,q) == some (some e)
  if m != z.mult || u != z.lr || !coef "lr" z.lr || !coef "eps" z.eps ||
      !coef "wd" z.wd || renderedPowers g != some (z.lr,z.eps,z.wd) then
    throw "incompatible init, step, eps or decay powers (adPowers)"
  return a

/-- Use the full version of the Netsor reader: parseDims also retains the
    declared dimension maps, needed to distinguish different growing fans. -/
def blockAt (c : Cert) (d : Tables) (g : GOp) : Except String Block := do
  let "term" :: ts := Protocol.tokens (← Rules.Protocol.pctDecode (str g.fields "vt")) | throw "missing vt"
  let ((t, ins, out), []) ← Term.Valued.parseDims.run ts | throw "extra tokens in vt"
  let ax := axes c g t
  let sources := t.term.nodes.toList.filterMap fun n => match n with
    | .input i ls => some (i,ls)
    | _ => none
  if ins.length > 2 || sources.length != ins.length then throw "unsupported input arity"
  let xs ← ins.zipIdx.mapM fun (ds,i) => do
    let some ls := sources.lookup i | throw "bad input slot"
    shape t ax ls ds
  let y ← shape t ax (t.labelsOf t.term.root) out
  let op ← classify g.factor.isSome ((g.fields.lookup "adFloor").bind parseRat) t ax xs y
  if op == .lookup && g.encs != ["one_hot"] then throw "not a one-hot selection"
  if g.loss != (op == .readout) || g.stream.isSome then throw "objective or stream"
  if g.loss then
    let .fixed v := y | throw "not a fixed output"
    unless v ≥ 2 && str g.fields "lossLaw" == "cross_entropy" &&
        (str g.fields "lossDim").toNat? == some v && g.seed == some Exp.one do
      throw "expected fixed token-mean CE seed"
  -- Some ports carry auxiliary reads after the true term operands.
  unless g.ins.length == xs.length ||
      ((op matches .head _) && g.encs.length == xs.length && g.ins.length > xs.length) do
    throw "input arity"
  let a ← checkGroup c.axis d g op
  return ⟨g, op, xs, y, a⟩

/-- Standalone diagnostic. The compiler shares one index across all sites. -/
def block (c : Cert) (g : GOp) := blockAt c (tables c) g

def atOp (i : Nat) (g : GOp) (why : String) : String :=
  s!"op {i} ({g.out}): {why}"

structure Site extends Block where
  parents : List Nat

def sitesOf (c : Cert) : Except String (Array Site) := do
  if !c.streams.isEmpty then throw "stream feedback"
  if c.lp.point.length != c.vars.size then throw "incomplete point"
  let d := tables c
  let mut sites : Array Site := #[]
  let mut tokens : Option String := none
  for g in c.ops do
    let err := atOp sites.size g
    if d.output g.out != some sites.size then throw (err "two producers")
    if g.param.any (fun q => d.parameter q != some sites.size) then throw (err "shared parameter")
    let b ← (blockAt c d g).mapError err
    let mut ps := []
    if b.op == .lookup then
      let [t] := g.ins | throw (err "expected a single lookup input")
      if (d.output t).isSome || tokens.any (· != t) then throw (err "expected one external token stream")
      tokens := some t
    else
      for (name, x) in g.ins.zip b.xs do
        let some j := d.output name | throw (err s!"unknown input {name}")
        unless sites[j]?.any (fun site => site.y == x && site.op != .readout) do throw (err s!"shape of {name}")
        ps := ps ++ [j]
    sites := sites.push ⟨b, ps⟩
  let _ ← Netsor.lossLaw c
  return sites

/-- Stock AdamW skips a parameter with no gradient, but steps a connected
    parameter even when its gradient is numerically zero. Follow actual
    operand slots, not auxiliary reads, wire liveness flags or values. -/
def markParents (ss : Array Site) (i : Fin ss.size) (seen : Array Bool) : Array Bool :=
  if ss[i].op == .readout || seen[i.val]? == some true then
    ss[i].parents.foldl (fun a j => if j < i.val then a.modify j (fun _ => true) else a)
      (seen.modify i.val (fun _ => true))
  else seen

def disconnected (ss : Array Site) : Option (Fin ss.size) :=
  let keys := List.finRange ss.size
  let live := keys.foldr (markParents ss) (Array.replicate ss.size false)
  keys.find? fun i => ss[i].g.param.isSome && live[i.val]? != some true

def graph (c : Cert) : Except String (Array Site) := do
  let ss ← sitesOf c
  if let some i := disconnected ss then
    throw (atOp i ss[i].g "non-participating AdamW parameter: no path to loss")
  return ss

/-- The panel size is part of the type of row addresses. Keep it
    definitionally constant across batches, without materializing a stream. -/
structure Column where
  size : Nat
  read : Fin size → Nat

instance : Coe (Array Nat) Column := ⟨fun a => ⟨a.size,fun i => a[i]⟩⟩
instance : GetElem Column Nat Nat (fun c i => i < c.size) := ⟨fun c i h => c.read ⟨i,h⟩⟩

def Column.getD (c : Column) (i fallback : Nat) :=
  if h : i < c.size then c[i] else fallback

def Column.any (c : Column) (f : Nat → Bool) : Bool :=
  c.size.any fun i h => f c[i]

/-- A concrete panel, not an unknown or surrogate batch. -/
structure Run where
  b1 : Rat
  b2 : Rat
  steps : Nat
  seq : Nat
  ids : Column
  targets : Column
  rates : Fin steps → Rat

/-- Width-independent rates, extended by zero outside the bound horizon. -/
def Run.rate (r : Run) (t : Nat) : Rat :=
  if ht : t < r.steps then r.rates ⟨t,ht⟩ else 0

/-- A schedule entry: a fraction, or `m:k` for the dyadic m / 2^k (a float's exact value, written short). -/
private def rateOf (s : String) : Except String Rat :=
  match s.splitOn ":" with
  | [m, k] => match m.toInt?, k.toNat? with
    | some m, some k => pure (mkRat m (2 ^ k))
    | _, _ => throw s!"a malformed dyadic rate {s}"
  | _ => rat s

private def scheduleOf (steps : Nat) (s : String) : Except String (Fin steps → Rat) := do
  if s == "-" then return fun _ => 1
  let rates := (← ((s.splitOn ",").mapM rateOf).mapError fun e => s!"adSchedule: {e}").toArray
  if rates.any (· < 0) then throw "negative lr schedule multiplier"
  if h : rates.size = steps then
    return fun t => rates[t.val]'(h.symm ▸ t.isLt)
  throw "lr schedule must supply one multiplier per step"

structure Header where
  b1 : Rat
  b2 : Rat
  steps : Nat
  seq : Nat
  rates : Fin steps → Rat

def Header.fill (h : Header) (x y : Column) : Run :=
  ⟨h.b1,h.b2,h.steps,h.seq,x,y,h.rates⟩

/-- Order is a data interface, not a random input to the master theorem.
    Empty identity (trace before sharding) quantifies over all datasets. -/
structure Order where
  identity : String
  seed : Nat
  sequences : Nat
  positive : 0 < sequences

inductive Source where
  | fixed (x y : Column)
  | order (o : Order)

private def source (batch x y : String) : Except String Source := do
  if batch == "-" then
    return .fixed (← nats x).toArray (← nats y).toArray
  unless x == "-" && y == "-" do throw "ambiguous changing batch and fixed examples"
  let ["Order", id, seed, count] := (← Rules.Protocol.pctDecode batch).splitOn ":" |
    throw "unsupported changing batch source"
  unless id.isEmpty || (id.length == 64 && id.toList.all fun c => c.isDigit || ('a' ≤ c && c ≤ 'f')) do
    throw "invalid Order manifest identity"
  let some seed := seed.toNat? | throw "invalid Order seed"
  let some size := count.toNat? | throw "invalid Order global batch size"
  if h : 0 < size then return .order ⟨id,seed,size,h⟩
  throw "empty Order batch"

/-- adRun=adam:<β₁>:<β₂>:<updates>:<seq>:<ids csv>:<targets csv>.
    Order binds both data columns externally. adSchedule=- means unit rates. -/
def recipe (c : Cert) : Except String (Header × Source) := do
  if (c.graph.filter (fun l => (Protocol.tokens l).head? == some "assume")).length != 1 then
    throw "expected one assume line"
  for field in ["adRun", "gs", "adSchedule", "adBatch", "adClip", "adSetup", "adUnscaled"] do
    unless (c.assume.filter (·.1 == field)).length == 1 do throw s!"missing or duplicate {field}"
  if str c.assume "gs" != "training" then throw "gs: not the training gradient scale"
  -- Traced.unscaled may include an RMS epsilon that the graph holds at
  -- the base literal even though the forward scales it on this ray.
  let moving := str c.assume "adUnscaled"
  unless moving == "-" || (moving.splitOn ";").all (· == "1") do
    throw "adUnscaled: width-dependent forward scalar"
  let ["adam", a, b, t, s, x, y] := (str c.assume "adRun").splitOn ":" |
    throw "missing or unsupported bound adRun (Adam betas, horizon, sequence length and input/target slots)"
  let steps ← nat t
  let rates ← scheduleOf steps (str c.assume "adSchedule")
  if str c.assume "adClip" != "-" then throw "unsupported gradient clipping"
  let h : Header := ⟨← rat a, ← rat b, steps, ← nat s, rates⟩
  unless 0 ≤ h.b1 && h.b1 < 1 && 0 < h.b2 && h.b2 < 1 && h.steps > 0 && h.seq > 0 do
    throw "Adam domain or sequence"
  return (h, ← source (str c.assume "adBatch") x y)

def trajectory (c : Cert) : Except String Run := do
  let (h, .fixed x y) ← recipe c | throw "changing batches require the indexed compiler"
  unless x.size > 0 && x.size % h.seq == 0 && x.size == y.size do
    throw "Adam domain or sequence"
  return h.fill x y

/-- Rendered storage constants at replication one. A constant gain starts
    in normalized coordinates already, not at a unit Gaussian draw. -/
structure Group where
  start : Rat
  multiplier : Rat
  σ : Rat
  lr0 : Rat
  eps0 : Rat
  wd0 : Rat
  literal : Rat
  pos : 0 < σ

def Group.baseScale (g : Group) := g.start * g.multiplier
/-- The coefficient of one use, shared by forward, both pullbacks and
    support. The fused literal changes neither storage nor Adam units. -/
def Group.scale (g : Group) := g.baseScale * g.literal
def Group.lr (g : Group) := g.lr0 / g.σ
def Group.eps (g : Group) := g.eps0 * g.σ
def Group.decay (g : Group) := g.wd0 * g.σ

private def numbers (g : GOp) (field : String) : Except String (List Rat) := do
  let some data := g.fields.lookup field | throw s!"missing {field}"
  ((data.splitOn ":").mapM rat).mapError fun e => s!"{field}: {e}"

/-- A scalar on the parameter use, not the monomial in factor or a
    component of adGauge. Require even an identity to be explicit. -/
def useLiteral (g : GOp) : Option Rat := do
  let [(_,v)] := g.fields.filter (·.1 == "adUse") | none
  parseRat v

private def groupOf (β₁ β₂ : Rat) (g : GOp) : Except String Group := do
  -- StepForm.adam: per-entry m / (sqrt(v) + eps); checkGroup also checks sx damping degree.
  unless (str g.fields "adStep").splitOn ":" == ["adam", "1", "1", "1", "0"] do
    throw "adStep: expected plain bias-corrected Adam with outside-root eps and no coupled L2"
  let [b1,b2] ← numbers g "adBetas" | throw "malformed adBetas"
  if b1 != β₁ || b2 != β₂ then throw "adBetas: per-group Adam betas"
  let some s := useLiteral g | throw "missing, duplicate or invalid adUse"
  if g.factor.isNone && s != 1 then throw "nonunit adUse without a factor port"
  let [σ, μ, _] ← numbers g "adGauge" | throw "malformed adGauge"
  let [start, lr, eps, wd] ← numbers g "adBase" | throw "malformed adBase"
  let [a,b,e] ← numbers g "adGroup" | throw "malformed adGroup"
  let [decay] ← numbers g "adDecay" | throw "malformed adDecay"
  let init := str g.fields "adInit"
  let law := str g.fields "law"
  unless (law == "gaussian" && init == "normal" && σ == start) ||
      (law == "const" && init == "const" && σ == 1 && μ == 1) do throw "adInit: unsupported trainer initialization"
  if h : 0 < σ then
    let p : Group := ⟨start, μ, σ, lr, eps, wd, s, h⟩
    unless a == p.baseScale && b == p.lr && e == p.eps && decay == p.decay do
      throw "inconsistent normalized group or decay (adGroup/adDecay vs adBase/adGauge)"
    if a ≤ 0 || b ≤ 0 || e ≤ 0 || decay < 0 then throw "invalid group constant"
    return p
  throw "nonpositive storage unit"

/-- A runtime floor denotes one positive, width-independent scalar per
    site. The executable compiler never selects a value for it. -/
inductive Floor where
  | runtime
  | fixed (ε : Rat) (pos : 0 < ε)

structure Layer extends Site where
  group : Group
  floor : Floor

/-- Probe coordinates are in trace axis order. The convention is the
    symbolic runtime token or the bound literal, never a guessed epsilon. -/
structure FloorProbe where
  point : List Rat
  policy : List String

private def floorProbe (withGain : Bool) (floor : String) (text : String) : Except String FloorProbe := do
  let [coords, mode, src, gain, out, device] := text.splitOn ":" |
    throw "malformed adFloorPolicy"
  let point ← ((coords.splitOn ",").mapM rat).mapError fun e => s!"adFloorPolicy: {e}"
  let floating := ["float16","bfloat16","float32","float64"]
  unless point.all (0 < ·) && mode == floor && floating.contains src &&
      ((!withGain && gain == "-") || floating.contains gain) && floating.contains out &&
      ["cpu","cuda","mps","xpu"].contains device do
    throw "adFloorPolicy: unestablished RMS execution dtype or floor convention"
  return ⟨point, [mode,src,gain,out,device]⟩

/-- Probe agreement is necessary, not proof about arbitrary untraced
    builds. The interpretation still takes one assignment for the ray. -/
def checkFloorPolicy (withGain : Bool) (floor text : String) : Except String Unit := do
  let count :: samples := text.splitOn ";" | throw "missing adFloorPolicy"
  unless count.toNat? == some samples.length && samples.length ≥ 2 do
    throw "adFloorPolicy: incomplete RMS probe series"
  let first :: rest ← samples.mapM (floorProbe withGain floor) | throw "empty adFloorPolicy"
  unless rest.any (·.point != first.point) && rest.all (fun r =>
      r.point.length == first.point.length && r.policy == first.policy) do
    throw "adFloorPolicy: varying or unestablished RMS execution dtype or floor convention"

private def floorOf (s : Site) : Except String Floor := do
  let rms := s.op == .rms || ((s.op matches .head _) && (Netsor.termOf s.g).any fun t =>
    t.term.nodes.any fun node => match node with
      | .co _ name _ => Term.Fn.ofName name == some .rsqrt
      | _ => false)
  if !rms && (s.g.fields.lookup "adFloor").isNone then return .fixed 1 (by decide)
  let some floor := s.g.fields.lookup "adFloor" | throw "missing adFloor"
  if floor == "unbound" then throw "adFloor: unknown positivity or width dependence"
  checkFloorPolicy s.g.param.isSome floor (str s.g.fields "adFloorPolicy")
  if floor == "runtime" then return .runtime
  let [eps] ← numbers s.g "adFloor" | throw "malformed adFloor"
  if h : 0 < eps then return .fixed eps h
  throw "adFloor: nonpositive RMS floor"

private def bindPanel (β₁ β₂ : Rat) (tokens : Nat) (s : Site) : Except String Layer := do
  for field in ["adGroup","adFloor","adFloorPolicy","adLookup","adStep","adDecay","adBetas","adReduction","groups",
                "adInit","adBase","adGauge","tokenCount","tokenPowers"] do
    if (s.g.fields.filter (·.1 == field)).length > 1 then throw s!"duplicate {field}"
  -- grad sums every matching occurrence, including repeats. One-hot
  -- forward alone does not establish that weight-side pullback.
  if s.op == .lookup && str s.g.fields "adLookup" != "scatter:-:0:0" then
    throw "adLookup: expected dense scatter-add without padding or frequency scaling"
  if [Op.lookup,.linear,.readout].contains s.op then
    if str s.g.fields "tokenPowers" != "1" ||
        (str s.g.fields "tokenCount").toNat? != some tokens then
      throw "matrix token count must match the global batch"
  if s.g.loss && str s.g.fields "adReduction" != "sum:mean:mean" then
    throw "adReduction: expected token-mean CE reduction (features sum, positions mean, batch mean)"
  if s.g.param.isNone && (s.g.fields.lookup "adUse").isSome then throw "adUse without parameter"
  let p ← if s.g.param.isSome then groupOf β₁ β₂ s.g else pure ⟨1,1,1,0,1,0,1,by decide⟩
  return ⟨s, p, ← floorOf s⟩

def bindSite (r : Run) (s : Site) : Except String Layer := do
  let l ← bindPanel r.b1 r.b2 r.ids.size s
  if let [.fixed v] := s.xs then
    if r.ids.any (· ≥ v) then throw "lookup outside vocabulary"
  if let .fixed v := s.y then
    if r.targets.any (· ≥ v) then throw "CE target outside vocabulary"
  return l

/-- Strictly earlier producers only. This second check on the result, not a
    property of the building algorithm, is what the typed instruction reader uses. -/
def ready (r : Run) (ls : Array Layer) : Bool :=
  r.targets.size == r.ids.size && 0 ≤ r.b1 && r.b1 < 1 && 0 < r.b2 && r.b2 < 1 &&
  (List.finRange ls.size).all fun i =>
    let l := ls[i]
    0 < l.group.eps &&
    l.parents.length == (if l.op == .lookup then 0 else l.xs.length) &&
    (l.parents.all (· < i.val) && match l.op with
      | .lookup => true
      | .mul | .add => l.parents.length == 2
      | .head _ => l.parents.length == 1 || l.parents.length == 2
      | _ => l.parents.length == 1)

/-- ready only compares column lengths. Check the graph with no data;
    panel transports the result to every equal-length pair. -/
def Header.valid (h : Header) := ready (h.fill ⟨0,Fin.elim0⟩ ⟨0,Fin.elim0⟩)

/-- Transpose the incidence lists once, preserving slot multiplicity and
    ascending (consumer,slot) order. Adjacent slots can have the same src. -/
abbrev Adjacency (ls : Array Layer) := Array (Array (Fin ls.size × Bool))

def record (ls : Array Layer) (j : Fin ls.size) (b : Bool) (a : Adjacency ls) :=
  match ls[j].parents[b.toNat]? with
  | none => a
  | some i => if i < j.val then a.modify i (·.push (j,b)) else a

def reverseEdges (ls : Array Layer) : Adjacency ls :=
  (List.finRange ls.size).foldl (fun a j => record ls j true (record ls j false a))
    (Array.replicate ls.size #[])

/-- Cache the padded address bound too: building a total at each row must
    not fold over the whole graph. -/
def maxChannel (r : Run) (ls : Array Layer) : Nat :=
  ls.foldl (fun m l => (l.y :: l.xs).foldl (fun k s => max k (s.channels r.seq)) m) 0

structure Plan where
  run : Run
  layers : Array Layer
  checked : ready run layers = true
  adj : Adjacency layers
  indexed : adj = reverseEdges layers
  largest : Nat
  sized : largest = maxChannel run layers

def Plan.build (r : Run) (ls : Array Layer) (ok : ready r ls = true) : Plan :=
  ⟨r,ls,ok,reverseEdges ls,rfl,maxChannel r ls,rfl⟩

/-- If there is no trajectory, report the first structural link requirement
    as well. Never invent examples to get as far as the standalone link check. -/
private def trajectoryError (ss : Array Site) (err : String) : String := Id.run do
  for h : i in [:ss.size] do
    if ss[i].op matches .head _ then
      return atOp i ss[i].g s!"fixed-bundle link required; trainer: {err}"
  return err

/-- An open family. Check the vocabulary against every lookup and the
    objective, rather than picking tokens to make the fixed compiler pass. -/
structure Stream where
  header : Header
  order : Order
  vocab : Nat
  nonempty : 1 < vocab
  layers : Array Layer
  checked : header.valid layers = true

def bindOrder (h : Header) (o : Order) (vocab : Nat) (s : Site) : Except String Layer := do
  if let [.fixed v] := s.xs then
    if v != vocab then throw "different lookup vocabulary"
  if let .fixed v := s.y then
    if v != vocab then throw "different target vocabulary"
  bindPanel h.b1 h.b2 (o.sequences * h.seq) s

def compileOrderOpen (c : Cert) : Except String Stream := do
  let ss ← graph c
  let (h, .order o) ← (recipe c).mapError (trajectoryError ss) | throw "expected a changing batch source"
  let some loss := ss.find? (fun s => s.op == .readout) | throw "missing CE"
  let .fixed v := loss.y | throw "missing CE vocabulary"
  unless ss.any (fun s => s.op == .lookup) do throw "missing lookup"
  let ls ← ss.mapIdxM fun i s => (bindOrder h o v s).mapError (atOp i s.g)
  if hv : 1 < v then
    if ok : h.valid ls then return ⟨h,o,v,hv,ls,ok⟩
  throw "invalid Order plan"

namespace Stream

variable (b : Stream)

abbrev Step := Fin (b.header.steps + 1)
abbrev Pos := Fin (b.order.sequences * b.header.seq)

/-- Each configured data source supplies windows in global order, indexed
    by step and batch slot. The last panel is an observation only. -/
abbrev Windows := b.Step → Fin b.order.sequences → Fin (b.header.seq + 1) → Fin b.vocab

/-- The dataset and its permutation need not exist at certificate time.
    The external reader supplies the kth ordered window (including its
    extra target token), indexed by the bound manifest and seed. -/
abbrev Window := Fin (b.header.seq + 1) → Fin b.vocab
abbrev Reader := String → Nat → Nat → b.Window

def windows (read : b.Reader) (probe : Fin b.order.sequences → b.Window) : b.Windows :=
  fun t row => if t.val < b.header.steps then
    read b.order.identity b.order.seed (t.val * b.order.sequences + row.val)
  else probe row

def sample (D : b.Windows) (t : b.Step) (x : b.Pos) : Nat × Nat :=
  let seq := b.header.seq
  have hs : 0 < seq := Nat.pos_of_ne_zero (by
    intro he
    have := x.isLt
    change x.val < b.order.sequences * seq at this
    simp [he] at this)
  let w := D t ⟨x.val / seq, (Nat.div_lt_iff_lt_mul hs).mpr x.isLt⟩
  have hm := Nat.mod_lt x.val hs
  (w ⟨x.val % seq, Nat.lt_succ_of_lt hm⟩, w ⟨x.val % seq + 1, Nat.succ_lt_succ hm⟩)

def panel (D : b.Windows) (t : b.Step) : Plan :=
  let k := b.order.sequences * b.header.seq
  let r := b.header.fill ⟨k,fun x => (b.sample D t x).1⟩ ⟨k,fun x => (b.sample D t x).2⟩
  Plan.build r b.layers (by
    have h := b.checked
    simp only [ready, Header.valid, r, Header.fill, beq_self_eq_true] at h ⊢
    exact h)

end Stream

/-- The fixed-only API can never give changing data fixed-trajectory credit. -/
def compileOpen (c : Cert) : Except String Plan := do
  let ss ← graph c
  let r ← (trajectory c).mapError (trajectoryError ss)
  let ls ← ss.mapIdxM fun i s => (bindSite r s).mapError (atOp i s.g)
  if h : ready r ls then return Plan.build r ls h
  throw "internal: invalid Adam plan"

def headKind (s : Layer) : Option String := match s.op with
  | .head k => some k
  | _ => none

def missingIn (ls : Array Layer) : Option (Fin ls.size) :=
  (List.finRange ls.size).find? fun i => (headKind ls[i]).isSome

def missing (p : Plan) := missingIn p.layers
/-- The original Closed fragment resolves no ports. A richer closure can
    supply a checked resolver without changing compileOpen or Plan. -/
def missingWith (p : Plan) (resolved : Layer → Bool) : Option (Fin p.layers.size) :=
  (List.finRange p.layers.size).find? fun i =>
    !resolved p.layers[i] && (headKind p.layers[i]).isSome


/-- Standalone compiler. Linking a local kernel requires the separate
    fixed-bundle lowering and its fidelity theorem. -/
structure Closed where
  plan : Plan
  linked : missing plan = none

def compileFixed (c : Cert) : Except String Closed := do
  let p ← compileOpen c
  match h : missing p with
  | none => return ⟨p,h⟩
  | some i => throw (atOp i p.layers[i].g "unlinked fixed-bundle forward and VJP")

/-- A panel can be used as evidence only for the stream it came from.
    This index is propositional; no stream enumeration in the checker. -/
abbrev Plan.Compiled (p : Plan) (c : Cert) (ordered : Bool) : Prop :=
  if ordered then ∃ b : Stream, compileOrderOpen c = .ok b ∧ ∃ D t, b.panel D t = p
  else compileOpen c = .ok p

/-- Retain the successful compilation and index the source certificate once
    for all gate reads. Neither a matching local name nor a digest can
    substitute for the very same trajectory. -/
structure Plan.Origin (p : Plan) (c : Cert) (ordered : Bool := false) where
  compiled : p.Compiled c ordered
  ops : Array GOp
  source : ops.toList = c.ops

def Plan.origin {p : Plan} {c : Cert} (h : compileOpen c = .ok p) : p.Origin c :=
  ⟨h, c.ops.toArray, List.toList_toArray⟩

def Closed.origin {b : Closed} {c : Cert} (h : compileFixed c = .ok b) : b.plan.Origin c :=
  Plan.origin (by
    unfold compileFixed at h
    simp only [bind, Except.bind, pure, Except.pure] at h
    split at h <;> try contradiction
    rename_i hp
    split at h <;> try contradiction
    cases h
    exact hp)

structure Stream.Closed where
  family : Stream
  linked : missingIn family.layers = none

def compileOrder (c : Cert) : Except String Stream.Closed := do
  let b ← compileOrderOpen c
  match h : missingIn b.layers with
  | none => return ⟨b,h⟩
  | some i => throw (atOp i b.layers[i].g "unlinked fixed-bundle forward and VJP")

def compile (c : Cert) : Except String (Closed ⊕ Stream.Closed) :=
  if str c.assume "adBatch" == "-" then Sum.inl <$> compileFixed c else Sum.inr <$> compileOrder c

end TensorEngine.Core.AdamCompile
