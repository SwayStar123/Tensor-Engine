/- Fixed-trajectory Adam compiler: front end. No master-theorem marks or credit.
   The width parameter n is the replication of the base feature extents in vt. A
   dimension of leading size d and power 1 denotes d*n (group first, channel last),
   not n, even if its power equals that of another feature. As with Netsor, fidelity
   of vt/vd, the init laws and the width family to the model is a separate obligation.
   Unknown trajectory data is *not* recoverable from a step exponent. -/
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

private def shape (c : Cert) (g : GOp) (t : Term.Valued) (ds : Term.Dims) : Except String Shape := do
  let dims ← ds.mapM fun (_, j) => do
    let l := Term.labelOf t.term j
    let some e := (Netsor.labelSizes g).getD j none | throw "no feature power"
    if l.sort != .feature || l.base == 0 then throw "no positive feature size"
    if e == [(c.axis, 1)] then
      let .dim _ := l.extent | throw "no growing dimension"
      return (true, l.base)
    if e != [] then throw "not a fixed or linearly growing feature"
    return (false, l.base)
  match dims with
  | [(false, v)] => return .fixed v
  | [(true, d)] => return .stream d
  | [(true, h), (false, d)] => return .heads h d
  | _ => throw "feature layout"

private def dense (t : Term.Valued) : Bool :=
  match t.term.nodes.toList, t.vals.toList with
  | [.input 0 [0,1,2], .leaf [3,2], .ein [0,1,3] [0,1], .leaf [], .co [0,1,3] "mul" [2,3]],
      [.none, .param, .none, .factor, .none] => t.term.root == 4
  | _, _ => false

def point (t : Term.Valued) (fn : String) : Bool :=
  match t.term.nodes.toList with
  | [.input 0 [0,1,2], .input 1 [0,1,2], .co [0,1,2] f [0,1]] => t.term.root == 2 && f == fn
  | _ => false

private def streamRms (t : Term.Valued) : Bool :=
  match t.term.nodes.toList, t.vals.toList with
  | [.input 0 [0,1,2], .co [0,1,2] "sq" [0], .red [0,1] [2] 1 _, .leaf [],
     .co [0,1] "add" [2,3], .co [0,1] "rsqrt" [4], .co [0,1,2] "mul" [0,5],
     .leaf [2], .co [0,1,2] "mul" [6,7]],
    [.none,.none,.how .mean,.buffer,.none,.none,.none,.param,.none] => t.term.root == 8
  | _, _ => false

private def classify (g : GOp) (k : String) (t : Term.Valued) (xs : List Shape) (y : Shape) :
    Option Op := do
  match k, xs, y with
  | "linear", [.fixed _], .stream _ =>
    guard (dense t && g.encs == ["one_hot"])
    return .lookup
  | "linear", [.stream _], .stream _ => guard (dense t); return .linear
  | "linear", [.stream _], .fixed v =>
    guard (dense t && v ≥ 2 && str g.fields "lossLaw" == "cross_entropy" &&
      (str g.fields "lossDim").toNat? == some v)
    return .readout
  | "norm", [.stream n], .stream m =>
    guard (n == m && streamRms t && str g.fields "norm_kind" == "rms")
    return .rms
  | "act", [.stream n], .stream m =>
    let [.input 0 [0,1,2], .co [0,1,2] "silu" [0]] := t.term.nodes.toList | none
    guard (n == m && str g.fields "fn" == "silu" && t.term.root == 1)
    return .silu
  | "add", [.stream a, .stream b], .stream d
  | "mul", [.stream a, .stream b], .stream d =>
    guard (a == d && b == d && point t k)
    return if k == "add" then .add else .mul
  | "reshape", [.stream n], .heads h d
  | "reshape", [.heads h d], .stream n => guard (n == h*d); return .head k
  | "expand", [.heads h d], .heads h' d' => guard (d == d' && h' % h == 0); return .head k
  | "norm", [.heads h d], .heads h' d'
  | "rope", [.heads h d], .heads h' d' => guard (d == d' && h == h'); return .head k
  | "contract", [.heads h d, .heads h' d'], .scores a
  | "attend", [.scores a, .heads h d], .heads h' d' =>
    guard (d == d' && h == h' && a == h)
    return .head k
  | "softmax", [.scores h], .scores h' => guard (h == h'); return .head k
  | _, _, _ => none

/-- Gauge check on the *stored* parameters (not statistics measured on a run).
    a+m=-r, lr=a-h, eps=-1-h-a, wd=-lr, h=1/2 for matrix tiles and 0 otherwise. -/
def checkGroup (c : Cert) (g : GOp) (op : Op) : Except String Unit := do
  let m ← Netsor.factor c g
  if !([Op.lookup,.linear,.readout,.rms].contains op) then
    if g.param.isSome || m != 0 then throw "unexpected parameter or multiplier"
    return
  let some q := g.param | throw "missing parameter"
  if !g.trainable || g.mapped || str g.fields "execTranspose" != "0" ||
      ["detached", "depthTied", "ball", "groups"].any (Rules.Protocol.bool g.fields) ||
      str g.fields "law" != (if op == .rms then "const" else "gaussian") then throw "parameter law or view"
  let key := str g.fields "pname"
  if c.xfOf key != some .elementwise ||
      c.sxs.lookup q != some ⟨Claims.ADAM_STEP_BOUND.name, some (Claims.ADAM_DAMPING.name, 1),
        false, false, false⟩ then throw "not a direct Adam reading"
  let some j := varOf c "sigma" q | throw "missing init power"
  let some u := varOf c "mu" q | throw "missing update power"
  let a := c.lp.at j
  let h : Rat := if op == .linear then 1/2 else 0
  let r : Rat := if op == .readout then 1 else h
  if let some gauge := g.fields.lookup "adGauge" then
    let [_, _, divisor] := gauge.splitOn ":" | throw "malformed adGauge"
    if (← rat divisor) != r then throw "inconsistent gauge divisor"
  let coef := fun k e => c.coefs.contains (k, q, some e)
  if a+m != -r || c.lp.at u != a-h || !coef "lr" (a-h) || !coef "eps" (-1-h-a) ||
      !coef "wd" (h-a) then throw "incompatible init, step, eps or decay powers"

/-- Structural pass, also usable on its own for diagnostics. A head is a port,
    NOT evidence of a particular local kernel or its regularity. -/
def block (c : Cert) (g : GOp) : Except String Block := do
  let k := str g.fields "kind"
  let "term" :: ts := Protocol.tokens (← Rules.Protocol.pctDecode (str g.fields "vt")) | throw "missing vt"
  let ((t, ins, out), []) ← Term.Valued.parseDims.run ts | throw "extra tokens in vt"
  let sh := shape c g t
  let mut xs ← ins.mapM sh
  let mut y ← sh out
  -- Score tensors have a key axis in addition to the feature dimensions.
  if k == "contract" || k == "softmax" then
    let .stream h := y | throw "score dimensions"
    y := .scores h
  if k == "softmax" || k == "attend" then
    let .stream h :: tail := xs | throw "key dimensions"
    xs := .scores h :: tail
  let some op := classify g k t xs y | throw "unsupported term or shape"
  if !(op matches .head _) then
    if (Term.labelOf t.term 0).sort != .batch || (Term.labelOf t.term 1).sort != .position then
      throw "not a batch-position panel"
  if g.loss != (op == .readout) || g.ins.length != xs.length + (if k == "attend" then 1 else 0)
     || !g.cut.isEmpty || g.ignored || g.stream.isSome then throw "objective, arity, cut or stream"
  checkGroup c g op
  return ⟨g, op, xs, y⟩

def atOp (i : Nat) (g : GOp) (why : String) : String :=
  s!"op {i} ({str g.fields "kind"} {g.out}): {why}"

structure Site extends Block where
  parents : List Nat

/-- Check each dependency at the producer, including both slots of a diamond.
    The extra read on attend is metadata, not a third operand of vt. -/
def graph (c : Cert) : Except String (Array Site) := do
  if !c.streams.isEmpty || Netsor.sharedParam c then throw "stream feedback or shared parameter"
  if c.lp.point.length != c.vars.size then throw "incomplete point"
  let mut sites : Array Site := #[]
  let mut tokens : Option String := none
  for g in c.ops do
    let err := atOp sites.size g
    let b ← (block c g).mapError err
    if sites.any (·.g.out == g.out) then throw (err "two producers")
    let mut ps := []
    if b.op == .lookup then
      let [t] := g.ins | throw (err "expected a single lookup input")
      if produced c t || tokens.any (· != t) then throw (err "expected one external token stream")
      tokens := some t
    else
      for (name, x) in g.ins.zip b.xs do
        let some j := sites.findIdx? (·.g.out == name) | throw (err s!"unknown input {name}")
        unless sites[j]?.any (fun site => site.y == x && site.op != .readout) do throw (err s!"shape of {name}")
        ps := ps ++ [j]
    sites := sites.push ⟨b, ps⟩
  let _ ← Netsor.lossLaw c
  return sites

/-- Additional fields are tokens *on the bound lines*, not ambient defaults.
    adRun=adam:<β₁>:<β₂>:<last step>:<seq>:<input ids csv>:<CE targets csv>.
    Fixed batch-major sequences, token-mean CE, constant rates, outside-root eps,
    bias correction and zero decay. adBatch/adSchedule/adClip use - for fixed data,
    constant lr and no clipping. adStep gives form, plain step, both corrections and coupled L2;
    adDecay and adBetas come from each actual group, not the step exponents. -/
structure Run where
  b1 : Rat
  b2 : Rat
  steps : Nat
  seq : Nat
  ids : Array Nat
  targets : Array Nat
deriving Repr

/-- adGroup=<forward constant>:<lr>:<eps>, all in the normalized gauge.
    For constant gains the first field is the gain init. -/
structure Group where
  scale : Rat
  lr : Rat
  eps : Rat
deriving Repr

private def groupOf (g : GOp) : Except String Group := do
  let [a,b,e] := (str g.fields "adGroup").splitOn ":" | throw "missing adGroup"
  return ⟨← rat a, ← rat b, ← rat e⟩

/-- Stored init, lr, eps, wd at n=1 and the change of coordinates (σ, μ, divisor).
    A gain starts in normalized coordinates already, not at a unit Gaussian draw. -/
private def normalizedDecay (g : GOp) : Except String Rat := do
  let [σ, μ, _] ← ((str g.fields "adGauge").splitOn ":").mapM rat | throw "missing adGauge"
  let [start, lr, eps, wd] ← ((str g.fields "adBase").splitOn ":").mapM rat | throw "missing adBase"
  let decay ← rat (str g.fields "adDecay")
  let p ← groupOf g
  let init := str g.fields "adInit"
  let law := str g.fields "law"
  unless (law == "gaussian" && init == "normal" && σ == start) ||
      (law == "const" && init == "const" && σ == 1 && μ == 1) do throw "unsupported trainer initialization"
  unless σ > 0 && p.scale == start * μ && p.lr * σ == lr && p.eps == eps * σ && decay == wd * σ do
    throw "inconsistent normalized group or decay"
  return decay

def trajectory (c : Cert) : Except String Run := do
  if str c.assume "gs" != "training" then throw "not the training gradient scale"
  if (c.graph.filter (·.trimAsciiStart.startsWith "assume ")).length != 1 then throw "expected one assume line"
  for field in ["adRun", "adSchedule", "adBatch", "adClip"] do
    unless (c.assume.filter (·.1 == field)).length == 1 do throw s!"missing or duplicate {field}"
  let ["adam", a, b, t, s, x, y] := (str c.assume "adRun").splitOn ":" |
    throw "missing or unsupported bound adRun (Adam betas, horizon, sequence length and fixed input/target batch)"
  -- Check even the unsupported policies on their original lines, before reading any fixed examples.
  let mut unsupported : Array String := #[]
  for g in c.ops do
    for field in ["adDecay", "adStep", "adBetas", "adInit", "adReduction", "adBase", "adGauge", "adGroup"] do
      if (g.fields.filter (·.1 == field)).length > 1 then throw s!"duplicate {field}"
    if g.loss && str g.fields "adReduction" != "sum:mean:mean" then
      throw "expected token-mean CE reduction (features sum, positions mean, batch mean)"
    if g.param.isSome then
      let decay ← normalizedDecay g
      if decay != 0 && unsupported.isEmpty then unsupported := unsupported.push "AdamW decoupled weight decay"
      -- StepForm.adam: per-entry m / (sqrt(v) + eps); checkGroup also checks sx damping degree.
      unless (str g.fields "adStep").splitOn ":" == ["adam", "1", "1", "1", "0"] do
        throw "expected plain bias-corrected Adam with outside-root eps and no coupled L2"
      if str g.fields "adBetas" != a ++ ":" ++ b then throw "per-group Adam betas"
  if str c.assume "adSchedule" != "-" then unsupported := unsupported.push "lr schedule/warmup"
  if str c.assume "adBatch" != "-" then unsupported := unsupported.push "changing batches"
  if str c.assume "adClip" != "-" then unsupported := unsupported.push "gradient clipping"
  unless unsupported.isEmpty do throw ("unsupported " ++ ", ".intercalate unsupported.toList)
  let r : Run := ⟨← rat a, ← rat b, ← nat t, ← nat s, (← nats x).toArray, (← nats y).toArray⟩
  unless 0 ≤ r.b1 && r.b1 < 1 && 0 < r.b2 && r.b2 < 1 && r.steps > 0 &&
      r.seq > 0 && r.ids.size > 0 && r.ids.size % r.seq == 0 && r.ids.size == r.targets.size do throw "Adam domain or sequence"
  return r

structure Layer extends Site where
  group : Group
  floor : Rat

def bindSite (r : Run) (s : Site) : Except String Layer := do
  if (s.g.fields.filter (·.1 == "adFloor")).length > 1 then throw "duplicate adFloor"
  if [Op.lookup,.linear,.readout].contains s.op then
    if str s.g.fields "tokenPowers" != "1" ||
        (str s.g.fields "tokenCount").toNat? != some r.ids.size then
      throw "matrix token count must match the fixed batch"
  let mut p : Group := ⟨1,0,1⟩
  if s.g.param.isSome then
    p ← groupOf s.g
    if p.eps ≤ 0 || p.lr ≤ 0 || p.scale ≤ 0 then throw "nonpositive group constant"
  if let [.fixed v] := s.xs then
    if r.ids.any (· ≥ v) then throw "lookup outside vocabulary"
  if let .fixed v := s.y then
    if r.targets.any (· ≥ v) then throw "CE target outside vocabulary"
  let mut floor : Rat := 1
  if s.op == .rms || s.op == .head "norm" then
    floor ← rat (str s.g.fields "adFloor")
    if floor ≤ 0 then throw "nonpositive or missing RMS floor"
  return ⟨s, p, floor⟩

/-- Strictly earlier producers only. This second check on the result, not a
    property of the building algorithm, is what the typed instruction reader uses. -/
def ready (r : Run) (ls : Array Layer) : Bool :=
  0 ≤ r.b1 && r.b1 < 1 && 0 < r.b2 && r.b2 < 1 &&
  (List.finRange ls.size).all fun i =>
    let l := ls[i]
    0 < l.group.eps && 0 < l.floor &&
    l.parents.length == (if l.op == .lookup then 0 else l.xs.length) &&
    l.parents.all (· < i.val)

structure Plan where
  run : Run
  layers : Array Layer
  checked : ready run layers = true

def compileOpen (c : Cert) : Except String Plan := do
  let ss ← graph c
  let r ← trajectory c
  let ls ← ss.mapIdxM fun i s => (bindSite r s).mapError (atOp i s.g)
  if h : ready r ls then return ⟨r, ls, h⟩
  throw "internal: invalid Adam plan"

def headKind (s : Layer) : Option String := match s.op with
  | .head k => some k
  | _ => none

def missing (p : Plan) : Option (Fin p.layers.size) :=
  (List.finRange p.layers.size).find? fun i => (headKind p.layers[i]).isSome

/-- Standalone compiler. Linking a local kernel requires the separate
    fixed-bundle lowering and its fidelity theorem. -/
structure Closed where
  plan : Plan
  linked : missing plan = none

def compile (c : Cert) : Except String Closed := do
  let p ← compileOpen c
  match h : missing p with
  | none => return ⟨p,h⟩
  | some i => throw (atOp i p.layers[i].g "unlinked fixed-bundle forward and VJP")

end TensorEngine.Core.AdamCompile
