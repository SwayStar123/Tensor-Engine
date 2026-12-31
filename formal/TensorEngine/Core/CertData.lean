/- A derivation certificate's lines and what they bind (`tensor_engine/certificate.py` emits them, `Core/Cert.lean`
   checks them): the graph IR's ops and variables, each rule call's fields (`fieldsOf`), the rows' justifications, the
   calls and channels a variable's rows read, and the parser. Free of the rule executor, which only the check replays.
   Lean core only. -/
import Std.Data.HashSet.Basic
import TensorEngine.Core.Coherence
import TensorEngine.Core.Copies
import TensorEngine.Core.DepthRead
import TensorEngine.Core.DepthTie
import TensorEngine.Core.Linear
import TensorEngine.Core.Lookup
import TensorEngine.Core.Lp
import TensorEngine.Core.Overlap
import TensorEngine.Core.OverlapCarry
import TensorEngine.Core.ValueRows
import TensorEngine.Core.Product
import TensorEngine.Core.Rank
import TensorEngine.Core.ScalarApi
import TensorEngine.Core.ScalarInit
import TensorEngine.Core.Selection
import TensorEngine.Core.NormStatistic
import TensorEngine.Core.Sums
import TensorEngine.Core.SliceParity
import TensorEngine.Core.Split
import TensorEngine.Core.TermEvalApi
import TensorEngine.Core.Token
import TensorEngine.Core.Trust
import TensorEngine.Generated.Readings
import TensorEngine.Generated.Rests
import TensorEngine.Rules.Gen
import TensorEngine.Rules.GenReads
import TensorEngine.Rules.Step

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Solver

/-- The family controls what-if acceptance. Neither names nor prose determine it. -/
structure Rejection where
  family : String
  text : String

def Rejection.other (text : String) : Rejection := ⟨"other", text⟩
def Rejection.prefixed (e : Rejection) (context : String) : Rejection := { e with text := context ++ e.text }
instance : ToString Rejection := ⟨Rejection.text⟩

abbrev Checked := Except Rejection

/-- How the certificate justifies one row. -/
inductive Why
  | rule (var : Nat) (calls : List Nat)   -- a term of a call's replay minus the variable `var` bounding it
  | require (calls : List Nat)            -- a call's `require_le(e, b)`: `e - b ≤ 0`
  | bound (var : Nat)                     -- the recipe's Θ(1) bound `var ≤ 0`
  | desideratum (family : String)        -- a recipe desideratum, rebuilt from one op's calls
  | none (reason : Rejection)                -- the certificate holds no justification (the reason the emitter gives)

/-- The core's cuts of an op's reads (`Cert.cut`): its forward reads split (`Split.decide`), a bounded copy sum
    cutting its inputs' gradients or its parameter's own (`Copies.inputs`, `Copies.own`). -/
structure Cut where
  split : Bool
  csum : Bool
  osum : Bool

/-- One op of the graph IR. -/
structure GOp where
  ins : List String                       -- the tensors its rules read: its inputs, then its reads (`withReads`)
  encs : List String                      -- each input's declared encoding (`_`: none)
  out : String
  stream : Option String                  -- the residual stream the op starts or updates
  param : Option String                   -- decoded parameter name (the rule fields keep its token)
  factor : Option (Option Exp)            -- none: no factor; `some none`: a free one; `some (some e)`: fixed `e`
  budget : Exp                            -- how far below its natural scale its own change may be (`solve._own_budget`)
  unit : Bool                             -- its output is exactly unit at init (`Graph.unit_tensors`)
  mapped : Bool                           -- some use reads its parameter through a value map (`mappedParams`)
  zero : Bool                             -- its output is exactly zero at init: `GOp.decideZero` (set by `parse`)
  prog : Option String                    -- its term's scalar program and labelling (`ScalarApi.guarded`;
                                          -- bound by a term witness: its encoding and input floors)
  arity : Nat := 0                        -- its inputs (`in`), the ones its program reads
  hidden : Option String := some "undecided"  -- why its row may hide every key: `decideVisibles` (set by `parse`)
  draw : Bool                             -- its parameter is a sign-symmetric zero-mean draw (`store`: normal)
  unknown : Bool                          -- its parameter's value is unknown at init (`store`: neither zero nor const)
  psum : Bool                             -- its parameter pairs each summed coordinate: `GOp.decideSums`
  odd : List (Option Nat)                 -- slots odd at init: `GOp.decideOdd` (set by `parse`; with `GOp.passes`)
  carry : List (Nat × Option (Nat × Nat)) -- slice carries (`Node.carry`): its valued term's (`Valued.carries`)
  blocks : List (Nat × Nat)               -- their output axes' class sizes (`Node.blocks`), the same
  regroup : List Nat                      -- their regrouped output axes (`Node.regroup`), the same
  sums : List (List (Nat × Nat))          -- summed coordinates' input slots: `GOp.decideSums` (set by `parse`; the
                                          -- classification is proved, the term's labelling and lookups trusted)
  joint : List (Nat × List (Nat × Nat))   -- joint carries (`Node.joint`): its valued term's (`Valued.carries`)
  addends : Bool                          -- adds its inputs (and parameter) with unit weights (`Program.addends`)
  joins : Bool                            -- its terms may cancel (`Program.joins`; always without `prog`)
  noise : Option String := none           -- the noise channel it injects a fresh draw into (`Primitive.noise_channel`; `?`: not said)
  group : Option Exp := none              -- the size of the group its reduction runs over, on every axis (`over`)
  once : Bool := false                    -- its valued term's `Selection.once` (set by `gop`)
  entries : Nat := 0                      -- its valued term's `NormStatistic.entries` (0: not decided; set by `gop`)
  undeclared : Bool := false              -- its valued term's `NormStatistic.undeclared` (set by `gop`)
  overlap : Overlap.Data                  -- its overlap carries and sizes (`Core/OverlapCarry.lean`, `withCarries`)
  loss : Bool                             -- its output is a loss input (`Graph.loss_inputs`)
  seed : Option Exp := none               -- a loss input's backward seed per entry (`objectives.seed`; trusted)
  sends : List Bool                       -- per input, it may send a gradient there: `GOp.decideLive` (set by `parse`)
  live : Bool                             -- it may pass its parameter a gradient: `GOp.decideLive` (set by `parse`)
  -- `sends` and `live` where the gradient is nonzero on the stated premise: what attainment reads (`decideAttained`);
  -- until `parse` sets them, none: fail-closed, nothing attained
  attSends : List Bool := []
  attLive : Bool := false
  trainable : Bool := true                -- its parameter is updated (`Parameter.trainable`; a frozen one has no `mu`)
  rank : Nat := 0                         -- its place in the lex order's op order (`Graph.canonical_ops`; trusted
                                          -- within one depth: `Cert.ranked` checks it against the core's depths)
  fields : Protocol.Fields
deriving BEq

def GOp.tokenOp (g : GOp) : Token.Op :=
  ⟨g.out, g.ins, g.param, g.loss, Protocol.str g.fields "lossLaw", Protocol.str g.fields "vt"⟩

structure Call where
  op : Nat
  fn : String
  fields : Protocol.Fields

/-- Which replay a call is: a forward call (the init forward row of a forward variable), a backward call (the init
    gradient an op returns to its input), or a change call; or the gradient read (the init gradient at an op's output,
    `Netsor.limitOps`'s third route, which no call replays). -/
inductive Pass
  | forward | backward | change | gradient
deriving DecidableEq

/-- The report's and the replay's name of a pass. -/
def Pass.name : Pass → String
  | .forward => "forward"
  | .backward => "backward"
  | .change => "change"
  | .gradient => "gradient"

/-- A premise, the update-path edge or use that read it (`Attained.gradNode`) and the claim resting on it (`claimRests`). -/
structure Source where
  premise : String
  site : Option (Nat × Pass) := none
  claim : Option String := none
deriving DecidableEq

/-- The ops of one pass whose init rows the master theorem reads (`Netsor.withLimit`, `Netsor.bwdLift`), and why none
    is, when none is. -/
structure Limit where
  mask : List Bool := []
  why : String := ""
  grad : List Bool := []    -- the ops whose output's init gradient the master theorem reads (`limitOps .gradient`)
  gradWhy : String := ""    -- why `grad` is empty

/-- The backward route (`Netsor.bwdLift`): the upper bound (`ub` line) on the logits' gain and the ops whose backward
    edges' `bwdPremise` a report relabels (`Solved.liftMask`), or why there is none. No op is marked without a bound. -/
structure Lift where
  route : Option (Nat × List Bool) := none
  why : String := ""

structure Cert where
  graph : List String                     -- the bound lines, in order (the digest's input)
  ops : List GOp
  vars : Array (String × String)          -- each variable's (kind, owner), by index
  axis : String
  weights : Exp := []                     -- the ray's rate per scaling axis (`axis`; a named axis: itself at rate 1)
  given : List (Nat × Rat) := []          -- exponents given to the derivation, not solved
  lp : Certificate
  disjs : List (List Row) := []           -- the disjunctions a proof may split on, one row per alternative (`disj`)
  proofs : List (Nat × Proof) := []       -- a step's case-split proof, in place of its duals (`proof`)
  ubs : List (Form × Proof) := []         -- upper bounds on linear forms of the variables over the feasible set (`ub`)
  calls : Array Call
  whys : List Why
  assume : Protocol.Fields                -- the derivation's assumptions (rulecheck fields, `aas` per op), echoed
  stated : List String                    -- premises stated for the whole derivation
  statedAt : List (String × String) := [] -- (premise, op output): stated for that op only
  decided : List (String × String)        -- (premise, how): decided by the engine's Python (where: `decidedOps`)
  decidedOps : List (String × Option (List String))   -- per decided line: the ops it decided at (none: every op)
  xfs : List (String × Structure.Desc) := []  -- each parameter's transform descriptor (`xf`), by its `st` token
  sxs : List (String × Rules.Step.Reading) := []    -- each stepped parameter's step reading (`sx`; trusted as `xf` is)
  xws : List (String × List String) := []    -- each stepped parameter's optimizer witness tokens (`xw`, `Core/OptimBind.lean`)
  optim : List (String × Option String × Option String) := []  -- `Optim.bindings`, computed once (`Chain.witnessBound`)
  coefs : List (String × String × Option Rat) := []  -- the step coefficients: kind, parameter, exponent (none: no one scale)
  stepStated : List (String × String) := []   -- (premise, parameter): a rendered rule's, for its step coefficients only
  whatIf : List String := []              -- the blocker families a what-if accepts (`accepts`, `acceptsDecided`)
  streams : List Dependence.Carry := []    -- the repeated blocks and their local parameters
  tokenSites : Array (Option GOp) := #[]           -- single-use products in a token-local suffix
  indep : List Bool := []                 -- per op, whether the core discharges the forward independence premises
  limit : Limit := {}                     -- the ops whose init forward rows the master theorem reads (`withLimit`)
  clt : List Bool := []                   -- per op, whether the core reads its sums CLT (`Coherence.decide`, `parse`)
  exact : List Bool := []                 -- per op, whether that reading also bounds them from below
  uncorr : List Bool := []                -- per op, whether its inputs are pairwise uncorrelated at init
  overlaps : List (Option Overlap.Decision) := []  -- per op, the score-value overlap the core reads (`Overlap.decide`)
  averages : Array (Option Bool) := #[]    -- per op, an average's scale over fixed keys or ids (`Overlap.averages`)
  leads : Array (Option (String × List String)) := #[]  -- per op, a lookup-led average's sum, lookups (`Overlap.averages`)
  freeCounts : List Bool := []            -- per op, whether all of an average's counts are width-free (`Overlap.freeCounts`)
  product : List Bool := []               -- per op, whether the core decides its contraction product law (`Product.decide`)
  meanZero : List Bool := []              -- per op, whether its writes are mean zero over depth (`DepthTie.decide`)
  cuts : List (String × Cut) := []        -- per op output, the core's cuts (`Cert.decideCuts`, set by `parse`)
  updated : List (String × List Source) := []  -- parameter and attained gradient path premises
  substituted : List (String × String) := []  -- (key, op output or parameter): read at its safe value (`Trust.read`)
  held : List (String × String × String) := []  -- (key, op output, value): a no-safe trusted value it carries
  declared : List String := []            -- the declared values it rests on, as premises (`Trust.Source.declared`)
  dims : List (String × String) := []     -- each dim's size on the ray (`dim`), by its term token

/-- Families no what-if accepts: a refutation, a dual failure, a premise not stated, an unjustified pin,
    or an unclassified refusal. -/
def refusedFamilies : List String :=
  ["recipe row", "infeasible", "LP", "other", "unstated premise", "pinned", "step value", "step reading"]

/-- Whether a what-if (`cert-whatif`) names blocker `family`; none does in the strict check. A refusal
    family accepts the rows it refuses unchecked (a row no rule justifies: `unemitted`, `relaxed desideratum`;
    a call that never replays: `noise channel`, `symbolic branch`), not just a premise. -/
def Cert.accepts (c : Cert) (family : String) : Bool := !refusedFamilies.contains family && c.whatIf.contains family

/-- `accepts`, or a what-if naming `decided`: every decision of the engine's Python (decided reads and call fields,
    attained updates, copy deviations). -/
def Cert.acceptsDecided (c : Cert) (family : String) : Bool := c.accepts family || c.whatIf.contains "decided"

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

/-- The variable of `kind` that `t` owns. -/
def varOf (c : Cert) (kind t : String) : Option Nat := c.vars.findIdx? fun (k, o) => k == kind && o == t

/-- A stream's change variable of `channel`: `Sprop` (init map) or `S` (grown map). -/
def streamChange (channel k : String) : Bool :=
  (channel == "prop" && k == "Sprop") || (channel == "prop_grown" && k == "S")

/-- A change variable of `channel`: `D<channel>`, `A<channel>` or a stream's. -/
def changeIn (channel k : String) : Bool := k == "D" ++ channel || k == "A" ++ channel || streamChange channel k

/-- The variable of `kind` owned by `owner`, as a call writes it (`$i:1`; `_`: none). -/
def slot (c : Cert) (kind owner : String) : Option String :=
  (varOf c kind owner).map (s!"${·}:1")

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

/-- Parameter `n`'s transform descriptor: its last `xf` line's. -/
def Cert.xfOf (c : Cert) (n : String) : Option Structure.Desc := (c.xfs.reverse.find? (·.1 == n)).map (·.2)

/-- Whether the core decides parameter `n`'s update rank: it has an `xf` line whose rank is not exact (an exact rank's
    value is the `ur` entry's). -/
def Cert.coreRank (c : Cert) (n : String) : Bool := (c.xfOf n).any (·.rank != .exact)

/-- The input whose rule-level forward is `x + b`: `add_forward` of it and the parameter's own scale, nothing else.
    Trusted: the emitted `kind` is what links this rule shape to the value `x + b`. -/
def addsParam : Rules.Expr → Option Nat
  | .claim c (.cons "a" (.input i) (.cons "b" (.orElse (.var .sigma) (.need (.var .grown) _)) .nil)) _ =>
    if c.name == "add_forward" then some i else none
  | _ => none

/-- Its output, stream and `depth` field, as `DepthRead.decide` reads them. -/
def GOp.depthEntry (g : GOp) : DepthRead.Entry := ⟨g.out, g.stream, Protocol.str g.fields "depth" "_"⟩

/-- Whether its parameter is exactly zero at init: declared zero (`law=zero`, never a pretrained one) and read through no
    value map. -/
def GOp.paramZero (g : GOp) : Bool := g.param.isSome && !g.mapped && Protocol.str g.fields "law" "-" == "zero"

/-- Its term's program and labelling (`prog`), decoded. -/
def GOp.term (g : GOp) : Option (Scalar.Program × Scalar.Labelling) :=
  g.prog.bind fun t => (ScalarApi.opProgram t).toOption

/-- Its term's program and the key visibility `analyze` reads (`masked`, `empty`): the core's (`decideVisibles`);
    a hidden row gives (1, 1), which asserts nothing of it (`Scalar.rowSafe`). -/
def GOp.program (g : GOp) : Option (Scalar.Program × Bool × Bool) :=
  g.term.map fun (p, _) => (p, g.hidden.isSome, g.hidden.isSome)

/-- The premise a row read visible rests on, echoed per such row (`Cert.visibleRows`): the base of `FiniteBefore`. -/
def finiteInputs : String := "graph inputs, parameters, tables and buffers are finite reals"

/-- Whether program `p` keeps finite inputs finite: its exact analysis (no input known zero, no key hidden) is safe with
    a finite range. -/
def finiteOut (p : Scalar.Program) : Bool :=
  let v := (Scalar.analyze p { precision := .exact, zeros := [] } false false).value
  v.safe && v.range.finite

/-- Why tensor `x` may hold a non-finite entry, none where it is finite, by `fin` (the tensors earlier ops made, the
    latest first) and `made` (whether any op makes it). -/
def unfinite (made : String → Bool) (fin : List (String × Option String)) (x : String) : Option String :=
  match fin.lookup x with
  | some why => why
  | none => if made x then some s!"{x} is made after its reader" else none

/-- Why its program's normalised row may lose every key to its own mask, none where it has no row or its row is the
    root's over a direct input or one masked by `k ≤ j` on its key axis `k` (`Scalar.plainLogits`: key 0 stays). -/
def GOp.maskFault (g : GOp) : Option String := do
  let (p, _) ← g.term
  let ns := p.nodes.toArray
  guard (Scalar.normalized ns p.labels).isSome
  if (Scalar.normalizedRow ns p.labels (ns.size - 1)).any fun r => Scalar.plainLogits ns r.1 r.2.1 then none
  else some "its row's own mask is not shown to keep a key"

/-- The ops' `hidden` in order, from the earlier ops' table `fin` (`unfinite`). -/
def visibleSweep (made : String → Bool) : List (String × Option String) → List GOp → List GOp
  | _, [] => []
  | fin, g :: gs =>
    let root := (g.ins.take g.arity).findSome? fun x => (unfinite made fin x).map (x, ·)
    let own := match g.term with
      | some (p, _) => if finiteOut p then none else some s!"{g.out}'s program may leave an entry non-finite"
      | none => some s!"{g.out} has no program"
    let shown := root.map fun (x, why) => s!"its input {x} may hold a hidden key ({why})"
    let why := (root.map (·.2)).orElse fun _ => g.maskFault
    { g with hidden := shown.orElse fun _ => g.maskFault } ::
      visibleSweep made ((g.out, why.orElse fun _ => own) :: fin) gs

/-- Every op's `hidden`: none where each input its program reads is finite and its row's own mask keeps a key, else
    why not (naming the first cause). A tensor is finite where no op makes it (a graph input, `finiteInputs`) or the
    last earlier op making it reads finite inputs, keeps its row's keys and its program keeps them finite
    (`finiteOut`); one only a later op makes is not (`decideVisibles_closure`). -/
def decideVisibles (ops : List GOp) : List GOp := visibleSweep (fun x => ops.any (·.out == x)) [] ops

/-- The input the exponential row of program `p` reads its scores from, itself or masked (`Scalar.directInput`). -/
def rowInput (p : Scalar.Program) : Option Nat := do Scalar.directInput p (← Scalar.rowSite p)

/-- The logits of weights `t` (`Primitive.logits`, read as `weights_logits(t) or t`): `t` itself where no op produces
    it, else the input of the exponential row its producer's program computes (`rowInput`); none where neither holds
    (the engine also walks value-preserving maps and dropout; the core derives no read there). -/
def logitsOf (ops : List GOp) (t : String) : Option String :=
  match ops.find? (·.out == t) with
  | none => some t
  | some g => do g.ins[← rowInput (← g.program).1]?

/-- What op `g` reads past its inputs (`rules.operands`; its kind's `Gen.readsTable` row): a ranked input's ranking
    tensor, then its first input's logits (`logitsOf`); none where one is not derived (a ranking tensor never is). -/
def readsPast (ops : List GOp) (g : GOp) : Option (List String) :=
  match Gen.readsTable.lookup (Protocol.str g.fields "kind" "") with
  | none => some []
  | some (some _, _) => none
  | some (none, logits) => if logits then (g.ins.head?.bind (logitsOf ops)).map ([·]) else some []

/-- Each op with what it reads past its inputs appended (`readsPast`), none where that is not derived: a rule reading
    past its inputs then finds no operand there, and its rows are not rebuilt. -/
def withReads (ops : List GOp) : List GOp :=
  ops.map fun g => { g with ins := g.ins ++ (readsPast ops g).getD [] }

/-- Its init value's facts (`Scalar.atInit`) with these inputs' zero flags and its parameter's (`paramZero`). -/
def GOp.atInit (g : GOp) (zeros : List Bool) : Option Scalar.AtInit :=
  g.program.map fun (p, masked, empty) =>
    Scalar.atInit p (zeros.take p.arity ++ (g.param.map fun _ => g.paramZero).toList) masked empty

/-- The input its output equals at init, its inputs not known zero, never at a stream start (it stands for the stream
    at a typical layer, which carries earlier blocks' writes): its term's copy (`Scalar.atInit`); without a term, an op
    whose kind's forward rule adds its parameter (`addsParam`) declared zero (`paramZero`). -/
def GOp.passes (g : GOp) : Option Nat :=
  if g.stream == some g.out then none
  else if g.prog.isSome then (g.atInit (g.ins.map fun _ => false)).bind (·.passes)
  else if g.paramZero then (Gen.forwardRules (Protocol.str g.fields "kind" "")).bind (addsParam ·.forward)
  else none

/-- What a sweep reads of an op decided in the previous one: its stream, output and zero. -/
abbrev ZeroKey := (Option String × String) × Bool

def zeroKey (u : GOp) : ZeroKey := ((u.stream, u.out), u.zero)

/-- Whether every op updating the stream `g` starts was zero in the previous sweep (`prev`; true off a stream start). -/
def GOp.held (g : GOp) (prev : List ZeroKey) : Bool :=
  prev.all fun ((stream, out), zero) => stream != some g.out || out == g.out || zero

/-- Whether its output is exactly zero at init, given the ops before it (`done`, decided) and the previous sweep
    (`prev`, empty on the first): its term's jet (`Scalar.atInit`) with each input zero where its producer is, and at a
    stream start only where every op updating the stream was (`held`: the typical layer). Without a term: the sent
    `zero`. -/
def GOp.decideZero (g : GOp) (done : List GOp) (prev : List ZeroKey) : Bool :=
  match g.atInit (g.ins.map fun t => (done.find? (·.out == t)).any (·.zero)) with
  | none => g.zero
  | some r => r.zero && g.held prev

/-- One sweep: each op's `zero` decided in order over the ops before it. -/
def zeroSweep (ops : List GOp) (prev : List ZeroKey) : List GOp :=
  ops.foldl (fun done g => done ++ [{ g with zero := g.decideZero done prev }]) []

/-- Not converged: no term decides a zero. -/
def zeroFallback (ops : List GOp) : List GOp := ops.map fun g => if g.prog.isSome then { g with zero := false } else g

/-- Sweeps until one reads what it decides (`zeroKey`), at most `n`; then `zeroFallback`. -/
def zeroFix (ops : List GOp) : Nat → List ZeroKey → List GOp
  | 0, _ => zeroFallback ops
  | n + 1, prev =>
    let next := zeroSweep ops prev
    if next.map zeroKey == prev then next else zeroFix ops n (next.map zeroKey)

/-- Every op's `zero` (`GOp.decideZero`): the sweep's fixed point from every stream held (`decideZeros_spec`). -/
def decideZeros (ops : List GOp) : List GOp := zeroFix ops (ops.length + 3) []

/-- Per input, and for its parameter, whether its term's tangent may read it, no slot assumed zero
    (`Scalar.liveSlots`). -/
def GOp.liveSlots (g : GOp) : Option (List Bool × Bool) :=
  g.program.map fun (p, masked, empty) =>
    let slots := Scalar.liveSlots p (p.arity + (g.param.map fun _ => 1).getD 0) masked empty
    (slots.take p.arity, g.param.isSome && slots.getD p.arity false)

/-- Whether a loss gradient may reach its output through the edges `edges` picks of the ops after it (`later`,
    decided): it is a loss input or a later op's edge to it is set. -/
def GOp.reached (g : GOp) (later : List GOp) (edges : GOp → List Bool) : Bool :=
  g.loss || later.any fun u => (u.ins.zip (edges u)).any fun (t, s) => s && t == g.out

/-- Its `sends` and `live` given the ops after it (`onset.gradient_reach`): where its output may be `reached`, the slots
    its term's tangent reads (`liveSlots`; its parameter's not where the module detaches it, a graph attribute). Without
    a term: the sent fields. -/
def GOp.decideLive (g : GOp) (later : List GOp) : GOp :=
  match g.liveSlots with
  | none => g
  | some (ins, own) =>
    { g with sends := ins.map (g.reached later (·.sends) && ·),
             live := g.reached later (·.sends) && own && !Protocol.bool g.fields "detached" }

/-- Every op's `sends` and `live` (`GOp.decideLive`), from the loss backwards (`decideLives_spec`). -/
def decideLives (ops : List GOp) : List GOp := ops.foldr (fun g later => g.decideLive later :: later) []

/-- Whether its input `k` is read by column lookup: a graph input (`produced` false) of a lookup encoding. -/
def GOp.lookup (g : GOp) (produced : String → Bool) (k : Nat) : Bool :=
  (g.ins[k]?).any (!produced ·) && (g.encs[k]?).any Lookup.encodings.contains

/-- Its `odd`: the slots its term's output is odd in (`Scalar.oddSlots`, `decideOdd_spec`); without a term, none. -/
def GOp.decideOdd (g : GOp) : GOp :=
  { g with odd := match g.program with
    | none => []
    | some (p, _) => Scalar.oddSlots p g.param.isSome }

/-- Its `sums`: its term's summed coordinates' input slots (`Scalar.summedSlots`), and its `psum`: whether its
    parameter pairs each (`Scalar.paramSums`; `decideSums_spec`); without a term, `[[]]` (a summed coordinate nothing
    covers), unpaired. -/
def GOp.decideSums (g : GOp) (produced : String → Bool) : GOp :=
  { g with sums := match g.term with
             | none => [[]]
             | some (p, lab) => Scalar.summedSlots p lab (g.lookup produced),
           psum := match g.term with
             | none => false
             | some (p, lab) => g.param.isSome && Scalar.paramSums p lab (g.lookup produced) }

/-- The op as read by both forward decisions. A zero-init parameter can grow even at a nonzero output. -/
def GOp.node (g : GOp) (c : Cert) : Dependence.Node :=
  { ins := g.ins, out := g.out, draw := g.draw, psum := g.psum, stream := g.stream, param := g.param,
    odd := g.odd ++ g.passes.toList.map some, carry := g.carry, blocks := g.blocks, regroup := g.regroup,
    sums := g.sums, joint := g.joint,
    zero := g.zero || g.param.any fun p => !c.vars.contains ("sigma", p) }

/-- Whether the core decides op `j`'s init coherence: its sums CLT (`Core/Coherence.lean`). -/
def Cert.coreCoherent (c : Cert) (j : Nat) : Bool := c.clt.getD j false

/-- The op as read by the product law decision. -/
def GOp.productOp (g : GOp) (c : Cert) : Product.Op := ⟨g.node c, g.unknown⟩

/-- Only an executed pure permutation can reorient an iid table. -/
def GOp.order (g : GOp) : Option (List Nat) := do
  let s ← g.fields.lookup "rawOrder"
  (s.splitOn ",").mapM String.toNat?

def GOp.tableLayout (g : GOp) : Bool :=
  (g.fields.lookup "pview" == some "0" && g.fields.lookup "rawOrder" == some "-") ||
  (g.fields.lookup "pview" == some "1" && g.order.any (ValueRows.orderOk g.overlap.tableRank))

/-- Require unmodified iid storage and no reuse, grouping or norm ball. -/
def GOp.rawTable (g : GOp) : Bool :=
  g.draw && !g.mapped && g.param.isSome && g.factor.isSome &&
    Protocol.str g.fields "law" "-" == "gaussian" &&
    g.tableLayout && ["ball", "groups", "reused", "transpose", "execTranspose"].all fun k => g.fields.lookup k == some "0"

/-- The op as read by the overlap decision. -/
def GOp.overlapOp (g : GOp) (c : Cert) (made : String → Bool := fun _ => true) : Overlap.Op :=
  ⟨g.node c, { g.overlap with
    passes := g.passes, fixedIds := Protocol.str g.fields "insizes" "-" == "1"
    column := g.overlap.column && g.rawTable && Lookup.selects made g.ins g.encs }⟩

/-- Op `j`'s score-value overlap, where the core decides it (`Core/Overlap.lean`). -/
def Cert.coreOverlap (c : Cert) (j : Nat) : Option Overlap.Decision := (c.overlaps.getD j none)

/-- The factor on a lookup: unit, fixed on the ray, or an LP multiplier. -/
def factorFrom (axis : String) (slot : String → String → Option Nat) (point : Nat → Rat) (g : GOp) : Option Rat :=
  match g.factor with
  | none => some 0
  | some (some e) => some ((e.filter (·.1 == axis)).foldl (· + ·.2) 0)
  | some none => (slot "alpha" g.out).map point

def Cert.lookupFactor (c : Cert) := factorFrom c.axis (varOf c) c.lp.at

/-- A lookup's output scale at x*: its table's init scale times its factor (none: a variable missing). -/
def scaleFrom (axis : String) (slot : String → String → Option Nat) (point : Nat → Rat) (g : GOp) : Option Rat := do
  let s ← slot "sigma" (← g.param)
  let f ← factorFrom axis slot point g
  pure (point s + f)

def Cert.lookupScale (c : Cert) := scaleFrom c.axis (varOf c) c.lp.at

def reaches (powers : List (Option Rat)) (q : Rat) : Bool := powers.any fun s => s.any (q ≤ ·)

/-- A candidate lower read: a lookup reaches the sum's LP coordinate. This coordinate alone need not
    bound the sum. Both the exponent and gradient gates re-check the replayed scale and depth bounds (`ledFault`). -/
def Cert.ledTied (c : Cert) (j : Nat) : Bool :=
  (c.leads.getD j none).all fun (x, outs) => (varOf c "F" x).any fun f =>
    outs.any fun o => ((c.ops.find? (·.out == o)).bind c.lookupScale).any (c.lp.at f ≤ ·)

/-- The variables `lookupScale` reads at op `j`'s lookups at `x*`: their table scales and multipliers. -/
def Cert.ledVars (c : Cert) (j : Nat) : List Nat :=
  ((c.leads.getD j none).map fun (_, outs) => outs.flatMap fun o =>
    ((c.ops.find? (·.out == o)).bind (·.param) |>.bind (varOf c "sigma")).toList ++ (varOf c "alpha" o).toList).getD []

/-- Op `j`'s average over width-free keys or ids, where the core decides its values' scale: both sides (`some true`) or
    from above only (a lookup-led one also where its lookups' share is not shown Theta(1) at x*). -/
def Cert.coreAverage (c : Cert) (j : Nat) : Option Bool := (c.averages.getD j none).map (· && c.ledTied j)

/-- A supplemental lead is for `averageScale` only. Require a replay peak at
    the viewed input's scale. Keep `coreUpperOnly` for all other witnesses. -/
def Cert.divisorAverage (c : Cert) (j : Nat) : Option Bool :=
  if c.averages.getD j none == some false && (c.leads.getD j none).isSome then some (c.ledTied j)
  else c.coreAverage j

/-- Op `j`'s CLT reading bounds its sums from above only: a block of terms may cancel inside. So does a fixed-count
    average that lacks lower-side evidence or fails the lookup share check. -/
def Cert.coreUpperOnly (c : Cert) (j : Nat) : Bool :=
  (c.coreCoherent j && !c.exact.getD j false) || c.coreAverage j == some false

/-- Op `j` adds its inputs (and parameter) with constant weights, each term odd in its own addend, pairwise
    uncorrelated at init (`Slices.uncorrelated`). -/
def Cert.uncorrelatedSum (c : Cert) (j : Nat) (g : GOp) : Bool := g.addends && c.uncorr.getD j false

/-- The premise at a row the master theorem reads, in place of what its route replaces: a premise on the whole compiled
    init program. -/
def limitPremise : String := "Gaussian init draws"

/-- The premises on the whole model, stated for the whole derivation only. -/
def wholePremises : List String := [limitPremise]

/-- Premise `p` is stated where op output `out` reads it: for the whole derivation, or for that op unless it is a
    premise on the whole model (`wholePremises`). -/
def Cert.statedFor (c : Cert) (out p : String) : Bool :=
  c.stated.contains p || !wholePremises.contains p && c.statedAt.contains (p, out)

/-- The engine decided premise `p` at op output `out`: by a decided line naming no op (every failed one: `line`) or
    naming `out`. -/
def Cert.decidedHere (c : Cert) (out p : String) : Bool :=
  c.decidedOps.any fun (q, ops) => q == p && ops.all (·.contains out)

/-- The premises a gradient's not vanishing rests on (`assumptions.DENSE_GRADIENT_SUPPORT`, checked at a seed, and
    its remainder beyond the sample): no parameter's gradient is identically zero. -/
def attainPremises : List String := ["dense gradient support", "dense gradient support beyond the sample"]

/-- Premise `p` may be read at op output `out`: stated for it and not decided there by the engine. -/
def Cert.premised (c : Cert) (out p : String) : Bool :=
  c.statedFor out p && !c.decidedHere out p

/-- `reachesAvoiding`'s step at op `g` (index `j`) given what the later ops reach (`acc`): where `g` reaches, its
    output and the inputs it sends a gradient to other than `e`. -/
def avoidStep (e : Option (Nat × Nat)) : GOp × Nat → Std.HashSet String → Std.HashSet String
  | (g, j), acc =>
    if g.loss || acc.contains g.out then
      (acc.insert g.out).insertMany
        ((g.ins.zip g.sends).zipIdx.filterMap fun ((t, s), i) => if s && e != some (j, i) then some t else none)
    else acc

/-- The tensors a may-live path (the ops' `sends`) carries to a loss input avoiding edge `e` (op index, input slot):
    each op's output where it is a loss input or a reaching later op reads it, from the last op backwards
    (`livePath_reaches`). Linear in the ops and edges. -/
def reachesAvoiding (ops : List GOp) (e : Option (Nat × Nat)) : Std.HashSet String := ops.zipIdx.foldr (avoidStep e) ∅

/-- Its output is a loss input or among `avoid` (`reachesAvoiding`'s). -/
def GOp.reaches (g : GOp) (avoid : Std.HashSet String) : Bool := g.loss || avoid.contains g.out

/-- Parameter `p`'s live uses, with their op index. -/
def Cert.liveUses (c : Cert) (p : String) : List (GOp × Nat) :=
  c.ops.zipIdx.filter fun (g, _) => g.param == some p && g.live

/-- Premise `p` stated for op output `out` itself (not only for the whole derivation) and not decided there. -/
def Cert.premisedAt (c : Cert) (out p : String) : Bool :=
  c.statedAt.contains (p, out) && !c.decidedHere out p

/-- Parameter `p`'s gradient is not identically zero by `attainPremises`, stated for and undecided at each live use: a
    whole-derivation statement names no parameter. -/
def Cert.attainCovered (c : Cert) (p : String) : Bool :=
  (c.liveUses p).all fun (g, _) => attainPremises.all (c.premisedAt g.out ·)

/-- The trained parameters with a live use that `attainCovered` covers. -/
def Cert.attainParams (c : Cert) : List String :=
  (c.ops.filterMap fun g => if g.live && g.trainable then g.param else none).eraseDups.filter c.attainCovered

/-- Attainment's reads (`attSends`, `attLive`): the gradient on an edge or a use nonzero on the stated premise, by the
    chain rule through a cut (argued, not formalised). An `attainParams` parameter's gradient is not identically zero
    (`attainPremises`); where no may-live path from its live uses reaches a loss input avoiding edge `e`, that gradient
    factors through `e`'s, which is then not identically zero either; a use is where every other live use of its
    parameter reaches no loss input, so a tied parameter with two reaching uses attains neither
    (`decideAttained_sends`, `decideAttained_live`). Paths are the ops' inputs and `sends` (reads carry none). Each
    edge's set is built once, the parameters' uses once. Nothing else is attained. -/
def decideAttained (c : Cert) : List GOp :=
  let table := c.attainParams.map fun p => (p, c.liveUses p)
  let full := reachesAvoiding c.ops none
  c.ops.zipIdx.map fun (g, j) =>
    { g with attSends := g.sends.zipIdx.map fun (s, i) => s &&
               (let avoid := reachesAvoiding c.ops (some (j, i))
                table.any fun (_, us) => us.all fun (u, _) => !u.reaches avoid),
             attLive := g.live && g.param.any fun p =>
               table.any fun (q, us) => q == p && us.all fun (u, k) => k == j || !u.reaches full }

/-- Premise `p` is stated for the whole derivation, or for some op unless it is a premise on the whole model. -/
def Cert.statedAny (c : Cert) (p : String) : Bool :=
  c.stated.contains p || !wholePremises.contains p && c.statedAt.any (·.1 == p)

/-- Whether op `g`'s floored-divisor branch (`floorReading` of its `floor_bound` field) rests on its per-op premise
    (`Generated.readingsAt`'s family for the reading, `<family> at <op>`), read at it (`Cert.premised`). -/
def Cert.floorPremised (c : Cert) (g : GOp) (f : Protocol.Fields) : Bool :=
  let reading := floorReading (Protocol.str f "floor_bound" "0" == "1")
  Generated.readingsAt.any fun (key, family) => key == reading &&
    let premise := s!"{family} at {g.out}"
    c.premised g.out premise

/-- Whether op `g`'s engine entry reads only its averaged count coherent (`averagedPremised`), on its premise
    (`Generated.rests`' for `averagedReading`) stated and not decided by the engine. -/
def Cert.averagePremised (c : Cert) (g : GOp) (a : Assumptions) : Bool :=
  averagedPremised a g.out !g.sums.isEmpty && Generated.rests.any fun (key, premise) =>
    key == averagedReading && c.stated.contains premise && (c.decided.lookup premise).isNone

/-- Variable `i` is an exact minimum `M` (a kind no replay term, listed row or call field may read: `free`). -/
def Cert.minimum (c : Cert) (i : Nat) : Bool := (c.vars[i]?).any (·.1 == "M")

/-- The form reads an exact minimum. -/
def readsMinimum (c : Cert) (f : Form) : Bool := (clean f).any (c.minimum ·.1)

/-- The `$i` indices a call field's text names. -/
def fieldVars (v : String) : List Nat :=
  (v.splitOn "$").tail.filterMap fun s =>
    let ds := s.toList.takeWhile Char.isDigit
    if ds.isEmpty then Option.none else parseNatChars ds

/-- Op `g`'s monomial field `k`, if bound and well formed. -/
def GOp.mono (g : GOp) (k : String) : Option Exp := (Protocol.parseMono (Protocol.str g.fields k "_")).toOption

/-- Op `g`'s lookup read share (`Lookup.readShare`) at its input 0's encoding and its op line's counts on the ray
    (`lookup_ids`, `lookup_uses`, `positions`: the contracted ids, an example's uses and their positions, trusted as the
    traced graph), with whether it rests on the ids' law (`Lookup.needsLaw`), then stated for it; none: not decided. -/
def Cert.lookupShare (c : Cert) (g : GOp) : Option (Exp × Bool) := do
  guard (Lookup.selects (produced c) g.ins g.encs)
  let enc ← g.encs.head?
  let ids ← g.mono "lookup_ids"
  let uses ← g.mono "lookup_uses"
  let share ← Lookup.readShare enc ids uses (g.mono "positions")
  let law := Lookup.needsLaw enc share
  guard (!law || c.premised g.out Generated.uniformIdGrowth)
  pure (share, law)

def Cert.readShare (c : Cert) (g : GOp) : Option Exp := (c.lookupShare g).map (·.1)

/-- The fields of a call of op `g` with factor `factor` and activation alignment `aa`: whether its op selects
    (`Lookup.selects` on the graph) and its read share where the core decides it (`Cert.readShare`), its op's (the
    graph's), the certificate's assumptions, its own, its factor and activation alignment. A field is read at its first
    entry: `selects` and a decided `read_share` are the core's, whatever the rest set. -/
def callFields (c : Cert) (g : GOp) (call : Call) (factor aa : String) : Protocol.Fields :=
  ("selects", if Lookup.selects (produced c) g.ins g.encs then "1" else "0") ::
    ((c.readShare g).map fun e => ("read_share", e.toStr)).toList ++
    g.fields ++ c.assume.filter (·.1 != "aa") ++ call.fields ++ [("factor", factor), ("aa", aa)]

/-- The call's op and fields (`callFields`: its factor the graph's, its activation alignment the op's own entry, else
    the global setting); and whether the op has an own entry, its parameter an `xf` line and a rank the core decides,
    and its floored-divisor branch a stated premise. -/
def fieldsOf (c : Cert) (k : Nat) (call : Call) : Checked (GOp × Protocol.Fields × Own) := do
  let g ← (c.ops[call.op]?).elim (throw (Rejection.other s!"no op {call.op}")) pure
  if let some (key, _) := call.fields.find? fun (key, _) => !callKeys.contains key then
    throw (Rejection.other s!"call {k} sets {key}, a field of its op")
  if let some (key, _) := call.fields.find? fun (key, v) => !dollar.contains key && hasDollar v then
    throw (Rejection.other s!"call {k}: an unknown in {key}, which the linearity guard reads as known")
  if let some (key, _) := call.fields.find? fun (_, v) => (fieldVars v).any fun i => readsMinimum c [(i, 1)] then
    throw (Rejection.other s!"call {k}: {key} reads an exact minimum, which no replay term may")
  let some channel := call.fields.lookup "channel" | throw (Rejection.other s!"call {k} names no channel")
  if noiseChannels.contains channel then
    throw (Rejection.mk "noise channel"
      s!"call {k} is in a noise channel: its assumptions (rules.noise_assumptions) are not rebuilt by the checker")
  let factor ← match g.factor with
    | Option.none => pure "_"
    | some (some e) => pure e.toStr
    | some Option.none => match varOf c "alpha" g.out with
      | some i => pure s!"${i}:1"
      | Option.none => throw (Rejection.other s!"no multiplier variable of {g.out}")
  let entries := (Protocol.str c.assume "aas" "-").splitOn "|"
  let own := entries.findSome? fun e => match e.splitOn ">" with
    | [n, v] => if n == Protocol.str g.fields "oname" then some v else Option.none
    | _ => Option.none
  let some global := c.assume.lookup "aa" | throw (Rejection.other "the assumptions name no activation alignment (aa)")
  let f := callFields c g call factor (own.getD global)
  let n := Protocol.str f "pname" "_"
  pure (g, f, { accepts := c.acceptsDecided, aa := own.isSome, xf := c.xfs.any (·.1 == n), rank := c.coreRank n,
                coherent := c.coreCoherent call.op, overlap := (c.coreOverlap call.op).isSome,
                depth := DepthRead.decide c.assume (c.ops.map GOp.depthEntry) g.depthEntry,
                -- A fixed id space can settle the divisor, but not a growing count's coherence.
                fixedAverage := if g.overlap.sizes[0]? == some Exp.one then c.coreAverage call.op else none,
                floorPremised := c.floorPremised g f, meanZero := c.meanZero.getD call.op false,
                readShare := (c.readShare g).isSome })

/-- A regime read at an ordinary operand (none: the op's parameter). -/
structure RegimeRead where
  input : Option Nat
  gain : Rat
  what : String

/-- A replayed call: its op, the channel of its terms (`forward` for a forward call), its terms and effects, the
    claims its taken branches read, whether every replay it ran stays in `Expr.substFrag`, whether every claim its
    results rest on (`usedExpr`) is shown attained (`attainedAt`), the regime reads, and the decided reads it
    over-states (`over`, `Expr.overstated`). -/
structure Replayed where
  op : Nat
  channel : String
  terms : List (Exp × Exp)               -- the minimum of each pair (equal operands for an ordinary term)
  effects : Effects
  claims : List String
  /-- The claims the replay's results read (`usedExpr`, the branch conditions, a floor or average reading): a term of
      an unchanged operand is absent, so its claim is not. What a row justified by this replay is credited against. -/
  used : List String
  frag : Bool
  attained : Bool
  premises : List String                 -- premises of the selected attainment witnesses
  /-- Its direct terms' passthrough rows and the claims it reads, each shown attained
      (`directPremises`, `attainedAt`): their premises, else the first not. -/
  upperOn : Except String (List String)
  regimes : List RegimeRead
  over : List String
  /-- A part was dropped (`Expr.dropOver`, `Expr.dropRoles`): its terms are a lower bound, not the change. -/
  dropped : Bool := false

abbrev Replay := Checked Replayed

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

/-- The premise discharged at a contraction whose operands' own draws are fresh and apart (`Core/Product.lean`). -/
def productPremise : String := "contraction forward product law"

/-- The premise about reductions over a growing count of positions (`position_reduce.INDEPENDENT_POSITIONS`): vacuous
    where the core decides an average whose counts are all width-free (`averages`, `freeCounts`). -/
def positionPremise : String := "position-reduction initialization independence and trained-change coherence"

/-- The premise that a selection reads each input entry at most once (`assumptions.INJECTIVE_SELECTION`). -/
def selectionPremise : String := "injective selection"

/-- Op `g` shows `premise` itself: the selection premise where its term's moves read each entry once
    (`Selection.once`). -/
def GOp.shows (g : GOp) (premise : String) : Bool := premise == selectionPremise && g.once

def Cert.positions (c : Cert) : List String :=
  c.ops.flatMap fun o => (o.ins.zip o.encs).filterMap fun (t, e) =>
    if e == "position_index" then some t else none

/-- All denominators, not just the first reported floor. -/
def normDivisor (n : Scalar.Node) : Option Nat :=
  match n.op with
  | .co "rsqrt" => n.args[0]?
  | .co "div" => n.args[1]?
  | _ => none

def normPositive (p : Scalar.Program) : Bool :=
  let ds := p.nodes.filterMap normDivisor
  let st := Scalar.facts ⟨.exact, [], none, none, none⟩ p.nodes
  !ds.isEmpty && ds.all fun i => (Scalar.atNode st i).sign.pos

def Cert.apart (c : Cert) (x y : String) : Bool :=
  Product.isolated (c.ops.map (·.productOp c)) c.streams c.positions x y

def Cert.orthogonal (c : Cert) (g : GOp) : Bool :=
  let ns := c.ops.map (·.node c)
  let a := Dependence.analyse ns c.streams
  let fs := Slices.facts ns c.streams a
  (a.grown.any fun ts => !ts.contains g.out) &&
    match g.ins, g.param with
    | [x], none => !(fs.at x).isEmpty  -- fixed offset
    | [_, _], none | [_], some _ => Slices.uncorrelated a fs (g.node c)
    | _, _ => false

/-- The op's moment premise shown by its program or draw graph. -/
def Cert.moment (c : Cert) (j : Nat) : Option String := do
  let g ← c.ops[j]?
  let kind := Protocol.str g.fields "kind" ""
  if kind == "norm" then
    guard (g.program.any fun (p, _, _) => normPositive p)
    return "nonzero norm rows"
  else if kind == "mul" then
    let [x, y] := g.ins | none
    guard (c.apart x y || c.apart y x)
    return "independent product factors"
  else
    guard (["offset", "add", "bias", "score_bias"].contains kind && c.orthogonal g)
    return "orthogonal addends"

/-- The premises `Cert.moment` shows. -/
def momentPremises : List String := ["orthogonal addends", "independent product factors", "nonzero norm rows"]

/-- Whether the core shows `premise` at op `op` (`indep`, `product`, `averages`, `freeCounts`, the op's moves). -/
def Cert.discharged (c : Cert) (op : Nat) (premise : String) : Bool :=
  (c.indep.getD op false && independentPremises.contains premise) ||
    (c.product.getD op false && premise == productPremise) ||
    ((c.coreAverage op).isSome && c.freeCounts.getD op false && premise == positionPremise) ||
    (c.ops[op]?).any (·.shows premise) ||
    (momentPremises.contains premise && c.moment op == some premise)

/-- The premise a backward edge's `linear_backward_random` reading rests on: the backward route's to replace. -/
def bwdPremise : String := "random backward independence"

/-- `s` is a claim's `bwdPremise` (not a witness's) read at the backward edge of an op `marked` marks. -/
def Source.lifted (marked : List Bool) (s : Source) : Bool :=
  s.premise == bwdPremise && s.claim.isSome &&
    match s.site with
    | some (op, .backward) => marked.getD op false
    | _ => false

/-- `ps` reads `bwdPremise`, and every source of it is `lifted`. -/
def Source.lifts (marked : List Bool) (ps : List Source) : Bool :=
  let rbi := ps.filter (·.premise == bwdPremise)
  !rbi.isEmpty && rbi.all (·.lifted marked)

/-- `ps` as reported: `bwdPremise` replaced by `adds` where `ps` `lifts` (`Proofs/Core/Verdict.lean`, `relabel_iff`).
    A report-time relabelling only: no row's check reads it. -/
def relabel (marked : List Bool) (adds : List String) (ps : List Source) : List String :=
  let names := ps.map (·.premise)
  (if Source.lifts marked ps then names.filter (· != bwdPremise) ++ adds else names).eraseDups

/-- The (claim, premise) pairs `claims`, read by a call of op `op`, rest on: the table's (`Generated.rests`), those of
    the op's kind (`Generated.restsByKind`), and each per-op family's premise at the op (`Generated.restsAt`, and
    `Generated.readingsAt` for a rule reading no claim carries: `<family> at <op's output>`). -/
def claimRests (c : Cert) (op : Nat) (claims : List String) : List (String × String) :=
  let out := ((c.ops[op]?).map (·.out)).getD ""
  let kind := ((c.ops[op]?).map (Protocol.str ·.fields "kind" "")).getD ""
  (Generated.rests.filter (claims.contains ·.1)) ++
    (Generated.restsByKind.filterMap fun (k, claim, premise) =>
      if k == kind && claims.contains claim then some (claim, premise) else Option.none) ++
    (Generated.restsAt ++ Generated.readingsAt).filterMap fun (claim, family) =>
      if claims.contains claim then some (claim, s!"{family} at {out}") else Option.none

/-- What claim `claim`'s premise `premise`, not shown at op output `out`, gives way to (`Generated.momentAlternatives`):
    where the premise is not read there (`Cert.premised`) and each of a nonempty list of alternative premises is. A
    premise the engine's Python decided there is not read, so it too gives way to the (weaker) alternative premises. -/
def Cert.alternative (c : Cert) (out claim premise : String) : Option Generated.MomentAlternative := do
  let a ← Generated.momentAlternatives.find? fun a => a.claim == claim && a.premise == premise
  let premised := c.premised out
  guard (!a.premises.isEmpty && !a.claims.isEmpty && !premised premise && a.premises.all premised)
  pure a

/-- Claim `claim`'s premise `premise` is one its statement does not need at op `op` (`Generated.flipShown`): a stream
    update whose writes the core shows mean zero over depth (`DepthTie.decide`), which the derivation reads untied. -/
def Cert.flipShows (c : Cert) (op : Nat) (claim premise : String) : Bool :=
  c.meanZero.getD op false && Generated.flipShown.contains (claim, premise) &&
    (c.ops[op]?).any fun g => !((Protocol.str c.assume "dt" "-").splitOn "|").contains (Protocol.str g.fields "oname")

/-- The (claim, premise) pairs `claims`, read by a call of op `op` in `pass`, keep: all but those the core shows
    (`discharged`, `flipShows`) and, at a forward call of an op in the forward limit mask, the two forward premises. -/
def kept (c : Cert) (op : Nat) (pass : Pass) (claims : List String) : List (String × String) :=
  let limit := pass == .forward && c.limit.mask.getD op false
  (claimRests c op claims).filter fun (claim, premise) =>
    !(c.discharged op premise || c.flipShows op claim premise || limit && independentPremises.contains premise)

/-- The alternative a kept premise of `claim` at op `op` gives way to, if any (`Cert.alternative`). -/
def Cert.swap (c : Cert) (op : Nat) (pass : Pass) (claim : String) : Option Generated.MomentAlternative :=
  let out := ((c.ops[op]?).map (·.out)).getD ""
  (kept c op pass [claim]).findSome? fun (_, premise) => c.alternative out claim premise

/-- `claims` as a call of op `op` in `pass` reads them: one whose premise gives way (`Cert.swap`) is read as its
    alternative's claims, each pinned to its side (Theta, not the claim's identity); the rest unpinned,
    on the side of the row reading them (`Core/Credit.lean`). -/
def reread (c : Cert) (op : Nat) (pass : Pass) (claims : List String) : List (String × Option Generated.Side) :=
  (claims.flatMap fun claim => match c.swap op pass claim with
    | some a => a.claims.map fun (name, side) => (name, some side)
    | none => [(claim, none)]).eraseDups

/-- The kept premises (`kept`), a premise that gives way read as its alternative's premises, each resting each of the
    alternative's claims; at a forward call of an op in the forward limit mask, `limitPremise` once per claim that
    rested on one of the two forward premises; and the ids' law of a lookup share read on it. -/
def restsOn (c : Cert) (op : Nat) (pass : Pass) (claims : List String) : List (String × String) :=
  let rests := claimRests c op claims
  let out := ((c.ops[op]?).map (·.out)).getD ""
  let limit := pass == .forward && c.limit.mask.getD op false
  let swapped := claims.eraseDups.filter fun cl => rests.any fun (k, q) => k == cl && independentPremises.contains q
  (kept c op pass claims).flatMap (fun (claim, premise) => match c.alternative out claim premise with
      | some a => a.claims.flatMap fun (name, _) => a.premises.map (name, ·)
      | none => [(claim, premise)]) ++
    (if limit then swapped.map (·, limitPremise) else []) ++
    (if ((c.ops[op]?).bind c.lookupShare).any (·.2) then [(Generated.lookupRows, Generated.uniformIdGrowth)] else [])

/-- Why the (claim, premise) pairs a replay of op `op` rests on are not all stated for it (`none`: they are). A
    premise the engine's Python decided at this op is not stated, even if also listed stated, unless discharged at this
    use or given way to its alternative (`restsOn`). -/
def unstated (c : Cert) (op : Nat) (rests : List (String × String)) : Option Rejection :=
  let out := ((c.ops[op]?).map (·.out)).getD ""
  let missing := rests.find? fun (_, premise) => !c.premised out premise
  missing.map fun (claim, premise) =>
    let deciding := (c.decided.zip c.decidedOps).find? fun ((q, _), (_, ops)) => q == premise && ops.all (·.contains out)
    match deciding.map (·.1.2) with
    | some how =>
      let also := if c.statedFor out premise then ", and listed stated" else ""
      let why := if independentPremises.contains premise || premise == productPremise || premise == positionPremise ||
          momentPremises.contains premise then
          "not shown by the core at this use"
        else "no core fact checker"
      ⟨"decided premise", s!"{claim} rests on {premise}, decided by the engine ({how}){also}: {why}"⟩
    | Option.none =>
      let elsewhere := if c.statedAt.any (·.1 == premise) then s!" for {out} (only for other ops)" else ""
      ⟨"unstated premise", s!"{claim} rests on {premise}, not stated{elsewhere}"⟩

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
def inChannels (channels : List String) (r : Replayed) : List (Exp × Exp) :=
  (if channels.contains r.channel then r.terms else []) ++
    (r.effects.emits.filter (channels.contains ·.1)).map fun (_, t) => (t, t)

/-- Call `k`'s input changes, each `none` or a variable index. -/
def changeVars (c : Cert) (k : Nat) : List (Option Nat) :=
  match c.calls[k]? with
  | some call => match Protocol.optList call.fields "dxs" with
    | .ok ds => ds.map (·.bind single)
    | .error _ => []
  | Option.none => []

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

/-- The selected gradient path for a live update, empty if the call reads none. -/
def updatePath (c : Cert) (k : Nat) : Option (List Source) := do
  let call ← c.calls[k]?
  if Protocol.str call.fields "mu" "_" == "_" then return []
  let g ← c.ops[call.op]?
  c.updated.lookup (← g.param)

/-- Why a live update the core does not show attained is refused in an attained-change row in the strict check. -/
def attainedUpdate : String :=
  "reads its update as attained, decided by the engine (solve.unattained_gradients): the core shows no attained \
    gradient path to it (Core/Gradient.lean)"

/-- Input `t`'s change variable in `channel`: its `D<channel>`, else, for a view of a stream, the stream's change
    there. -/
def changeVar (c : Cert) (channel t : String) : Option Nat :=
  (varOf c ("D" ++ channel) t).orElse fun _ => (streamOf c t).bind fun s =>
    c.vars.findIdx? fun (k, o) => streamChange channel k && o == s

/-- Call `k` is op `op`'s call in `channel` (`forward`: its forward call, in channel `shared`) as the rows of a `kind`
    variable read it: no exact point, each input at its forward variable and, in a change channel, each input's change
    at its change variable (`changeVar`, `_` where none); for an attained kind, at its attained part (`A<channel>`)
    where it has one, else at its change variable or absent (`_`: the trivial lower input, its dropped roles resting on
    noncancellation, `droppedChange`; the engine's `A` variables are trusted, `absent` checks only `F` and `D`). -/
def recipeCall (c : Cert) (kind : String) (op : Nat) (channel : String) (k : Nat) : Bool :=
  match c.calls[k]? with
  | some call =>
    call.op == op && call.fn == (if channel == "forward" then "forward" else "delta") &&
      (call.fields.lookup "exact").isNone && (c.ops[op]?).any fun g =>
        (match Protocol.list call.fields "xs" with
          | .ok xs => xs.length == g.ins.length && (xs.zip g.ins).all fun (x, t) => forwardRead c x t
          | .error _ => false) &&
        Protocol.str call.fields "channel" "shared" == (if channel == "forward" then "shared" else channel) &&
        (channel == "forward" ||
          (changeVars c k).length == g.ins.length && ((changeVars c k).zip g.ins).all fun (d, t) =>
            match kind.startsWith "A", varOf c ("A" ++ channel) t with
            | true, some a => d == some a
            | true, Option.none => d == changeVar c channel t || d.isNone
            | false, _ => d == changeVar c channel t)
  | Option.none => false

/-- The channels whose calls a `kind` variable's rows are built from: its forward call for `F`, else the delta calls in
    every change channel (each emits into the others: `solve._delta_terms`). -/
def callChannels (kind : String) : List String :=
  if kind == "F" then ["forward"] else ["shared", "local", "prop", "prop_grown"]

/-- The calls of op `j` in `channel` that are recipe calls of a `kind` variable (`recipeCall`). -/
def recipeCalls (c : Cert) (kind : String) (j : Nat) (channel : String) : List Nat :=
  (List.range c.calls.size).filter (recipeCall c kind j channel)

/-! ### The lex order and the variables, from the graph -/

/-- Each op's output and depth: one past its deepest input's producer (a graph input: 0), as `Graph._classes`. -/
def depths (ops : List GOp) : List (String × Nat) :=
  ops.foldl (fun done g => done ++ [(g.out, 1 + ((g.ins.take g.encs.length).filterMap fun t => List.lookup t done).foldl max 0)]) []

/-- The ops in the lex order's op order: by `rank`, which must number them with no op before a shallower one (the depths
    are the core's; within a depth the rank is the graph line's). `none`: the ranks are no such numbering. -/
def Cert.ranked (c : Cert) : Option (List GOp) :=
  let keyed := ((c.ops.zip (depths c.ops)).map fun (g, d) => (g.rank, d.2, g)).mergeSort fun a b => a.1 ≤ b.1
  let deep := keyed.map (·.2.1)
  if keyed.map (·.1) == List.range c.ops.length && (deep.zip deep.tail).all (fun (a, b) => a ≤ b) then
    some (keyed.map (·.2.2))
  else none

/-- The solved exponents the graph has, in lex order (`solve._objective_segments` without ordered stream changes or
    deferred parameters, which no rank derives: a solve ordering those is not this order): per op in `ranked` order,
    its parameter's init and update at its first use, then its free multiplier. -/
def Cert.solved (c : Cert) : Option (List (String × String)) :=
  c.ranked.map fun ops => (ops.foldl (fun (acc : List (String × String) × List String) g =>
    let own := match g.param with
      | some p => if acc.2.contains p then [] else [("sigma", p), ("mu", p)]
      | Option.none => []
    (acc.1 ++ own ++ (if g.factor == some Option.none then [("alpha", g.out)] else []), acc.2 ++ g.param.toList))
    ([], [])).1

/-- The lex order: the variables of `solved` not `held` (the justified pins, `heldPins`), in its order. A step's target
    is checked against it (`orderFault`); no certificate line states it. -/
def Cert.objective (c : Cert) (held : Nat → Bool) : Option (List Nat) :=
  c.solved.map fun names => (names.filterMap fun (k, o) => varOf c k o).filter (!held ·)

/-- A `var` line the graph does not bear out: a (kind, owner) listed twice, an init, update or grown scale of no op's
    parameter, an update scale of a frozen one (`tr`), a multiplier of no op with a free factor. The lines only number
    the variables; what a variable is follows from its name's place in the graph (`varOf`, `solved`). -/
def Cert.varFault (c : Cert) : Option String :=
  if let some (k, o) := c.vars.find? (1 < c.vars.count ·) then some s!"two variables {k}[{o}]"
  else (c.vars.find? fun (k, o) =>
      (["sigma", "mu", "grown"].contains k && !c.ops.any (·.param == some o)) ||
      (k == "mu" && c.ops.any fun g => g.param == some o && !g.trainable) ||
      (k == "alpha" && !c.ops.any fun g => g.out == o && g.factor == some Option.none)).map
    fun (k, o) => s!"variable {k}[{o}] is no exponent of the graph's"

/-- The parameter exponents the graph has and no `var` line numbers: the init scale of a parameter not zero at init
    (`law`), the update scale of a trained one (`tr`), a free factor's multiplier. -/
def Cert.unnumbered (c : Cert) : List String :=
  c.ops.flatMap fun g =>
    let own := match g.param with
      | some p => (if Protocol.str g.fields "law" "-" != "zero" then [("sigma", p)] else []) ++
          if g.trainable then [("mu", p)] else []
      | Option.none => []
    ((own ++ if g.factor == some Option.none then [("alpha", g.out)] else []).filter fun (k, o) =>
      (varOf c k o).isNone).map fun (k, o) => s!"{k}[{o}]"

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

/-- `bound@form`: a row. -/
def rowOf (s : String) : Except String Row := match s.splitOn "@" with
  | [b, f] => do pure ⟨← pairs f, ← rat b⟩
  | _ => throw s!"bad row '{s}'"

/-- A proof in prefix order: `L dual`, `E dual`, `S disjunction n` and its `n` subproofs; the rest of the tokens. Each
level takes a token, so fuel at least the token count never runs out. -/
def proofF : Nat → List String → Except String (Proof × List String)
  | _ + 1, "L" :: d :: rest => do pure (.leaf (← pairs d), rest)
  | _ + 1, "E" :: d :: rest => do pure (.empty (← pairs d), rest)
  | fuel + 1, "S" :: i :: n :: rest => do
    let mut rest := rest
    let mut children := []
    for _ in List.range (← nat n) do
      let (child, more) ← proofF fuel rest
      children := children ++ [child]
      rest := more
    pure (.split (← nat i) children, rest)
  | _, ts => throw s!"bad proof {ts.take 3}"

def proofP (ts : List String) : Except String (Proof × List String) := proofF ts.length ts

def nats (s : String) : Except String (List Nat) := if s == "-" then pure [] else (s.splitOn ",").mapM nat

def why : List String → Except String Why
  | ["rule", v, ks] => do pure (.rule (← nat v) (← nats ks))
  | ["require", ks] => do pure (.require (← nats ks))
  | ["bound", v] => do pure (.bound (← nat v))
  | ["desideratum", family] => pure (.desideratum family)
  | ["none", tag, n] => do
    let family ← match tag with
      | "unemitted" => pure "unemitted"
      | "relaxed" => pure "relaxed desideratum"
      | _ => throw s!"unknown rejection {tag}"
    pure (.none ⟨family, ← Protocol.pctDecode n⟩)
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
    | "insizes" | "infeat" | "vd" => parts ";" mono v w
    | "pin" | "pout" | "over" | "outsize" | "positions" | "action_positions" | "backward_action_positions"
    | "keys" | "queries" | "depth" | "size" | "top" | "rows" | "block" | "stack_depth" | "read_share"
    | "mean_collision" | "hidden_diagonal" | "targets" | "kernel" | "group" | "support" | "support_over"
    | "lookup_ids" | "lookup_uses"
    | "memory" | "defect" | "copy_axis_size" | "routed_output" | "prd" => mono v w
    | _ => false

private def items (s : String) : List String := if s == "-" then [] else s.splitOn ";"

/-- A term label's size on the ray: its dim's (`dims`, the `dim` lines) where its extent is one dim, fixed (`1`) where
    it is a literal, `_` otherwise. -/
def extentSize (dims : List (String × String)) : Term.Size → String
  | .dim d => (dims.lookup d).getD "_"
  | .lit _ => "1"
  | _ => "_"

/-- Each label's size in term `t`, in label order (`extentSize`). -/
def sizeList (dims : List (String × String)) (t : Term.Valued) : List String :=
  (List.range t.term.labels.size).map fun l => extentSize dims (Term.labelOf t.term l).extent

/-- Op `g`'s term labels' sizes in wire order (`vd`): `sizeList` of its valued term, parsed as the compilers parse it
    (`Netsor.termOf`); none without one. -/
def labelSizes (dims : List (String × String)) (g : GOp) : Option String :=
  match Protocol.pctDecode (Protocol.str g.fields "vt" "-") with
  | .ok text => match Protocol.tokens text with
    | "term" :: ts => match Term.Valued.parse.run ts with
      | .ok (t, []) => some (";".intercalate (sizeList dims t))
      | _ => none
    | _ => none
  | .error _ => none

/-- Op `g`'s valued term with its inputs' and output's feature dims (`vt`); none without a parsed one. -/
def GOp.valued (g : GOp) : Option (Term.Valued × List Term.Dims × Term.Dims) :=
  match Protocol.pctDecode (Protocol.str g.fields "vt" "-") with
  | .ok text => match Protocol.tokens text with
    | "term" :: ts => match Term.Valued.parseDims.run ts with
      | .ok (v, []) => some v
      | _ => none
    | _ => none
  | .error _ => none

/-- `Rules.initCoherent` of the op of output `out` (it reads only the output's name). -/
private def coherentAt (a : Assumptions) (out : String) : Bool := initCoherent { kind := "", outputName := out } a

/-- Its copy sums' cuts of its inputs' and its parameter's own gradients (`Copies.inputs`, `Copies.own`): its term's
    copy dims (`Copies.sums`; none without its program or term), read coherent where the assumptions `a` declare it
    (everywhere where they do not parse), its parameter grouped (`groups`) or shared by the layers of a stream `cs`. -/
def GOp.copyCuts (g : GOp) (cs : List Dependence.Carry) (a : Option Assumptions) : Bool × Bool :=
  let name := Protocol.str g.fields "oname"
  let coherent := a.all fun a => coherentAt a g.out ||
    a.copyCommon.all (·.contains name) || a.broadcastMeans.any fun (n, m, t) => n == name && m.isSome && !t
  let draws := g.draw && !g.mapped && !g.paramZero
  let f : Copies.Facts :=
    { sums := if g.prog.isNone then none else g.valued.map fun (v, xs, y) => Copies.sums v draws xs.length y,
      param := g.param.isSome, grouped := g.param.isSome && Protocol.str g.fields "groups" "_" != "0", coherent,
      shared := g.param.any fun p => cs.any fun c => c.block.contains g.out && !c.own.contains p }
  (Copies.inputs f, Copies.own f)

/-- Each op with its term labels' sizes (`labelSizes`) in its fields as `vd`. -/
def withSizes (dims : List (String × String)) (ops : List GOp) : List GOp :=
  ops.map fun g => match labelSizes dims g with
    | some v => { g with fields := g.fields ++ [("vd", v)] }
    | none => g

/-- What an op's carries read off its traced fields and program (`Overlap.Traced`): a factor; a parameter stored as an
    unviewed, unmapped, ungrouped, unshared, unpadded draw used untransposed and unrouted; ids in (a lookup encoding); a
    constant start; a machine epsilon in its program. -/
private def traced (f : Protocol.Fields) (encs : List String) (term : Option (Scalar.Program × Scalar.Labelling)) : Overlap.Traced :=
  let is := fun k v => Protocol.str f k "-" == v
  { factor := Protocol.str f "factor" "_" != "_",
    iid := Protocol.str f "pname" "_" != "_" && is "store" "normal" && is "support_over" "_" &&
      ["vmap", "pview", "ball", "groups", "reused", "transpose", "execTranspose", "batched", "pad"].all (is · "0"),
    ids := encs.head?.any fun e => (Generated.lookupLaws.lookup e).isSome,
    gain := is "store" "const",
    epsilon := term.any fun (p, _) => p.nodes.any (·.op matches .epsilon) }

/-- An average's counts off its traced attributes: keys per query, queries per key, and its value coordinates (its
    output's size over its weights'); none where one is not a monomial. -/
private def averageSizes (f : Protocol.Fields) : List Exp :=
  let mono := fun s => (Protocol.parseMono s).toOption
  ((do
    let w ← mono ((items (Protocol.str f "insizes" "-")).headD "_")
    pure [← mono (Protocol.str f "keys" "_"), ← mono (Protocol.str f "queries" "_"),
          (← mono (Protocol.str f "outsize" "_")) - w]) : Option (List Exp)).getD []

/-- Its carries (`Overlap.carries`, off its valued term `vt` and traced fields), its additive Fold slots and slice
    carries (`Term.Valued.carries`, `Proofs/Core/SliceParity.lean`), its parameter zero where it starts so (`paramZero`),
    and the term; without a term, no carry. -/
private def termCarries (f : Protocol.Fields) (arity : Nat) (encs : List String) (term : Option (Scalar.Program × Scalar.Labelling))
    (param mapped pz : Bool)
    (ov : Overlap.Data) : Except String (Term.Valued.Carries × Overlap.Data × Option Term.Valued) := do
  let ov := { ov with roles := List.replicate arity none }
  if Protocol.str f "vt" "-" == "-" then return (⟨[], [], [], []⟩, ov, none)
  match Protocol.tokens (← Protocol.pctDecode (Protocol.str f "vt")) with
  | "term" :: ts => match Term.Valued.parseDims.run ts with
    | .ok ((t, xs, y), []) =>
      let (roles, sized) := Overlap.carries t arity xs y (traced f encs term)
      let ov := { ov with roles, sized := sized.map (·.1 : String × Nat → String),
                          sizes := if roles == [some Overlap.Role.weights, some .values] then averageSizes f else [] }
      let rowAxis := match ov.roles with
        | [none] | [some .lookup] | [some (.map ..)] | [some (.norm ..)] => Overlap.keepsPosition t.term
        | [some .weights, some .values] => Overlap.keySlot t ov.roles
        | _ => none
      let view := !param && ov.roles == [none] && rowAxis.any (ValueRows.view t)
      let column := param && !mapped && rowAxis == some 1 && ValueRows.column t
      let tableRank := if column then (t.labelsOf t.term.root).length - 1 else 0
      pure (t.carries xs y param pz, { ov with fold := Overlap.additive t, rowAxis, view, column, tableRank }, some t)
    | _ => throw "a malformed valued term"
  | _ => throw "a malformed valued term"

/-- A lookup's declared collision exponent (`ovc`) and, per input, whether it is declared dense at a fixed size. -/
private def overlapData (f : Protocol.Fields) (encs : List String) : Except String Overlap.Data := do
  pure { collision := ← match Protocol.str f "ovc" "_" with
           | "_" => pure none
           | m => some <$> Protocol.parseMono m,
         fixed := (encs.zip (items (Protocol.str f "insizes" "-"))).map fun (e, s) =>
           e == "dense" && (Protocol.parseMono s).toOption == some Exp.one }

/-- Its carries' sizes, by the dims they name (`Overlap.Data.sized`), from the `dim` lines; none where one is unsized. A
    softmax's rows carry only where the core decides them finite and nonempty (`hidden`, `decideVisibles`). -/
def GOp.withCarries (dims : List (String × String)) (g : GOp) : GOp :=
  let ov := g.overlap
  let sizes := if ov.sized.isEmpty then ov.sizes else
    ((ov.sized.mapM fun d => (dims.lookup d).bind fun m => (Protocol.parseMono m).toOption).getD [])
  let roles := if ov.roles == [some .rows] && g.hidden.isSome then [none] else ov.roles
  { g with overlap := { ov with sizes, roles } }

/-- Index the initial decision scope and zip the local suffix, operator
    and independent-input facts once. No linked-list search at each edge. -/
def tokenIndex (ops : List GOp) (indep : List Bool)
    (decided : List (String × Option (List String))) : Array (Option GOp) :=
  let scopes := (decided.filter (·.1 == bwdPremise)).map (·.2)
  let allSites := scopes.any Option.isNone
  let names := scopes.flatMap (·.getD [])
  let size := names.length + 1
  let hits := Token.table size names
  ((Token.flags (ops.map GOp.tokenOp)).zip (ops.zip indep)).toArray.map fun (ok,g,fresh) =>
    if ok && fresh && (allSites || (hits.getD (Token.bucket size g.out) []).contains g.out) then some g else none

/-- An `op` line's tokens: `in=a;b enc=e;_ out=t stream=s|- factor=_|free|<mono> budget=<mono>
    unit=0|1 vmap=0|1 zero=0|1 (without prog) prog=<program>|- vt=<valued term>|- store=<law>|-
    ovc=_|<mono> grp=_|<mono>
    loss=0|1 sends=0;1|- live=0|1 (without prog) ord=<rank>` and its op fields,
    all free of unknowns and read as `r` reads them (`Trust.read`); its `oname` is its output, its `draw` and `unk` its
    parameter's stored law's (`store`: `primitives.base.sign_symmetric_draw`, `unknown_value`), its `mapped` whether its
    parameter is one of `mapped` (`mappedParams`, by parameter token). -/
def gop (r : Trust.Reading) (tokens : List String) (mapped : List String) :
    Except String (GOp × Trust.Notes) := do
  let wire := Protocol.parseFields tokens
  if let some (key, _) := wire.find? (hasDollar ·.2) then throw s!"an unknown in the graph's field {key}"
  let out ← Protocol.pctDecode (Protocol.str wire "out")
  let (f, notes) ← Trust.read Trust.opKeys r out wire
  let (f, op) ← Trust.ops r out wire f
  let notes := { notes with changed := notes.changed ++ op.changed, held := notes.held ++ op.held }
  let store := Protocol.str f "store" "-"
  let budget ← Protocol.parseMono (Protocol.str f "budget" "1")
  let factor ← match Protocol.str f "factor" "_" with
    | "_" => pure Option.none
    | "free" => pure (some Option.none)
    | m => do pure (some (some (← Protocol.parseMono m)))
  let arity := (← names (Protocol.str f "in" "-")).length
  let param := Protocol.str f "pname" "_" != "_"
  -- a parameter use says whether it is viewed and value-mapped: an absent `vmap` would read as no map
  if param && ["vmap", "pview"].any fun k => (f.lookup k).isNone then throw "a parameter use without its vmap and pview"
  if Protocol.str f "vmap" "0" == "1" && Protocol.str f "pview" "0" != "1" then
    throw "a value map on a use without a parameter view"
  let program ← match Protocol.str f "prog" "-" with
    | "-" => pure Option.none
    | t => do
      let text ← Protocol.pctDecode t
      let (p, _) ← ScalarApi.opProgram text
      if p.arity != arity || (!param && p.nodes.any fun n => match n.op with | .param .. => true | _ => false) then
        throw "a program not over the op's inputs and parameter"
      pure (some (text, p))
  let g : GOp :=
    { ins := ← names (Protocol.str f "in" "-"),
      encs := ← names (Protocol.str f "enc" "-"), arity,
      out,
      stream := ← match Protocol.str f "stream" "-" with
        | "-" => pure none
        | s => some <$> Protocol.pctDecode s,
      param := ← match Protocol.str f "pname" "_" with
        | "_" => pure none
        | s => some <$> Protocol.pctDecode s,
      factor, budget, unit := Protocol.str f "unit" "0" == "1",
      mapped := param && mapped.contains (Protocol.str f "pname"),
      draw := store == "normal",
      zero := Protocol.str f "zero" "1" != "0",
      prog := program.map (·.1),
      unknown := param && !["zero", "const"].contains store,
      psum := false, odd := [],
      carry := [], blocks := [], regroup := [], sums := [[]],
      joint := [],
      addends := program.any (·.2.addends),
      joins := program.all (·.2.joins), overlap := ← overlapData f (← names (Protocol.str f "enc" "-")),
      group := ← match Protocol.str f "grp" "_" with
        | "_" => pure none
        | m => some <$> Protocol.parseMono m,
      loss := Protocol.str f "loss" "0" == "1",
      seed := ← match Protocol.str f "seed" "_" with
        | "_" => pure none
        | m => some <$> Protocol.parseMono m,
      sends := (← names (Protocol.str f "sends" "-")).map (· == "1"), live := Protocol.str f "live" "0" == "1",
      rank := ← nat (Protocol.str f "ord" "0"),
      trainable := Protocol.str f "tr" "1" == "1",
      noise := ← match f.lookup "noise" with
        | some "-" => pure none
        | some ch => if noiseChannels.contains ch then pure (some ch) else throw s!"no noise channel {ch}"
        | Option.none => pure (some "?"),     -- not said (the `overlap` request's lines): a source to the checker
      fields := ("oname", Protocol.pctEncode out) :: f.filter fun (k, _) => !["in", "enc", "out", "stream",
        "factor", "budget", "unit", "vmap", "zero", "prog", "ovc", "grp",
        "loss", "seed", "sends", "live", "ord", "tr", "noise"].contains k }
  let (cs, overlap, vt) ← termCarries f arity g.encs g.term g.param.isSome g.mapped g.paramZero g.overlap
  pure ({ g with carry := cs.carry, blocks := cs.blocks, regroup := cs.regroup, joint := cs.joint, overlap,
                 once := arity == 1 && vt.any Selection.once, entries := vt.elim 0 NormStatistic.entries,
                 undeclared := vt.any NormStatistic.undeclared }, notes)

/-- The certificate with a line's reading notes at `scope` (`Trust.read`). -/
def Cert.noted (c : Cert) (scope : String) (n : Trust.Notes) : Cert :=
  { c with substituted := c.substituted ++ n.changed.map (·, scope),
           held := c.held ++ n.held.map fun (k, v) => (k, scope, v),
           declared := c.declared ++ n.declared.map fun d => if scope.isEmpty then s!"declared {d}" else
             s!"declared {d} at {scope}" }

/-- A line of `kind` (`xf`, `sx`) of parameter `n` the reading leaves out (`Trust.lineKinds`' safe `-`). -/
def dropped (r : Trust.Reading) (kind n : String) : Bool :=
  ((Trust.find Trust.lineKinds kind).bind (r.safe n)) == some "-"

/-- `c` with line `l` sizing dim `d` at `m`: refused where `m` is no monomial or holds a `;` (it would split into two
    `vd` entries), or `d` already has another size (a different spelling of the same monomial included). -/
def Cert.withDim (c : Cert) (l d m : String) : Except String Cert :=
  if m.contains ';' || (Protocol.parseMono m).toOption.isNone then .error s!"dim {d}: a size {m} not a monomial"
  else if (c.dims.lookup d).any (· != m) then .error s!"two sizes of dim {d}"
  else .ok { c with graph := c.graph ++ [l], dims := c.dims ++ [(d, m)] }

def line (r : Trust.Reading) (mapped : List String) (c : Cert) (l : String) : Except String Cert := do
  let ts := (l.splitOn " ").filter (!·.isEmpty)
  if let k :: _ := ts then
    if (Trust.find Trust.lineKinds k).isNone then throw s!"{k}: a line the core does not read (Core/Trust.lean)"
  match ts with
  | [] => pure c
  | "op" :: i :: fs => do
    if (← nat i) != c.ops.length then throw s!"op {i} out of order"
    let (g, notes) ← gop r fs mapped
    -- bound keys are scoped by output: a second op of one output could read the first's binding
    if c.ops.any (·.out == g.out) then throw s!"two ops of output {g.out}"
    pure (Cert.noted { c with graph := c.graph ++ [l], ops := c.ops ++ [g] } g.out notes)
  | ["stream", start, output, own, block] => do
    let carry : Dependence.Carry :=
      ⟨← Protocol.pctDecode start, ← Protocol.pctDecode output, ← names own, ← names block⟩
    pure { c with graph := c.graph ++ [l], streams := c.streams ++ [carry] }
  | ["var", i, k, o] => do
    if (← nat i) != c.vars.size then throw s!"variable {i} out of order"
    pure { c with graph := c.graph ++ [l], vars := c.vars.push (k, ← Protocol.pctDecode o) }
  | ["axis", a] => pure { c with graph := c.graph ++ [l], axis := a, weights := [(a, 1)] }
  | ["axis", a, w] => pure { c with graph := c.graph ++ [l], axis := a, weights := ← Protocol.parseMono w }
  | ["row", b, f] => pure { c with lp.rows := c.lp.rows ++ [⟨← pairs f, ← rat b⟩] }
  | ["given", i, q] => pure { c with graph := c.graph ++ [l], given := c.given ++ [(← nat i, ← rat q)] }
  | ["pin", i] => pure { c with graph := c.graph ++ [l], lp.pins := c.lp.pins ++ [← nat i] }
  | ["disj", alts] => pure { c with disjs := c.disjs ++ [← (alts.splitOn "|").mapM rowOf] }
  | "proof" :: k :: ts => do
    let (p, rest) ← proofP ts
    if !rest.isEmpty then throw s!"proof {k}: tokens after the tree"
    pure { c with proofs := c.proofs ++ [(← nat k, p)] }
  | "ub" :: f :: ts => do
    let (p, rest) ← proofP ts
    if !rest.isEmpty then throw s!"ub: tokens after the tree"
    pure { c with ubs := c.ubs ++ [(← pairs f, p)] }
  | "point" :: qs => pure { c with graph := c.graph ++ [l], lp.point := ← qs.mapM rat }
  | ["step", t, d] => pure { c with lp.steps := c.lp.steps ++ [⟨← nat t, ← pairs d⟩] }
  | "call" :: op :: fn :: fs => pure { c with calls := c.calls.push ⟨← nat op, fn, Protocol.parseFields fs⟩ }
  | "why" :: w => pure { c with whys := c.whys ++ [← why w] }
  | "assume" :: fs => do
    let f := Protocol.parseFields fs
    if let some (key, _) := f.find? (hasDollar ·.2) then throw s!"an unknown in the assumption {key}"
    let (f, notes) ← Trust.read Trust.assumeKeys r "" f
    pure (Cert.noted { c with graph := c.graph ++ [l], assume := f } "" notes)
  | ["stated", n] => pure { c with graph := c.graph ++ [l], stated := c.stated ++ [← Protocol.pctDecode n] }
  | ["stated", n, out] => do
    let out ← Protocol.pctDecode out
    if !c.ops.any (·.out == out) then throw s!"a stated line for {out}, no op's output"
    pure { c with graph := c.graph ++ [l], statedAt := c.statedAt ++ [(← Protocol.pctDecode n, out)] }
  | "xf" :: n :: d => do
    if n == "_" then throw "an xf line of no parameter (_)"
    if c.xfs.any (·.1 == n) then throw s!"two xf lines of {n}"
    let desc ← Structure.Desc.parse d
    let c := { c with graph := c.graph ++ [l] }
    if dropped r "xf" n then pure { c with substituted := c.substituted ++ [("xf", n)] }
    else pure { c with xfs := c.xfs ++ [(n, desc)] }
  | "sx" :: n :: d => do
    let name ← Protocol.pctDecode n
    if c.sxs.any (·.1 == name) then throw s!"two sx lines of {name}"
    let reading ← Rules.Step.Reading.parse rat d
    let c := { c with graph := c.graph ++ [l] }
    if dropped r "sx" name then pure { c with substituted := c.substituted ++ [("sx", name)] }
    else pure { c with sxs := c.sxs ++ [(name, reading)] }
  | "xw" :: n :: ts => do
    let name ← Protocol.pctDecode n
    if c.xws.any (·.1 == name) then throw s!"two xw lines of {name}"
    pure { c with graph := c.graph ++ [l], xws := c.xws ++ [(name, ts)] }
  | ["sstated", n, p] => do
    pure { c with graph := c.graph ++ [l], stepStated := c.stepStated ++ [(← Protocol.pctDecode n, ← Protocol.pctDecode p)] }
  | ["coef", kind, n, q] => do
    let entry := (kind, ← Protocol.pctDecode n, ← if q == "-" then pure none else some <$> rat q)
    if c.coefs.any fun e => e.1 == entry.1 && e.2.1 == entry.2.1 then throw s!"two coef lines of {kind} {n}"
    pure { c with coefs := c.coefs ++ [entry] }
  | "decided" :: n :: h :: scope => do
    let premise ← Protocol.pctDecode n
    let how ← Protocol.pctDecode h
    let ops ← match scope with
      | [] => pure Option.none
      | [ops] => do
        if how.startsWith "failed" || wholePremises.contains premise then
          throw s!"a decided line of {premise}: a failure or a premise on the whole model names no op"
        some <$> (ops.splitOn ",").mapM fun o => do
          let out ← Protocol.pctDecode o
          if !c.ops.any (·.out == out) then throw s!"a decided line at {out}, no op's output"
          pure out
      | _ => throw "a decided line: name, how and at most one op list"
    pure { c with graph := c.graph ++ [l], decided := c.decided ++ [(premise, how)],
                  decidedOps := c.decidedOps ++ [(premise, ops)] }
  | "wit" :: _ => pure { c with graph := c.graph ++ [l] }   -- an op's term witness (`Core/TermBind.lean` reads it)
  | ["dim", d, m] => c.withDim l d m
  | ts => throw s!"bad certificate line {ts.take 3}"

/-- Per op, whether it is a fresh map (`Split.decide`'s `maps`): a map summing all its input's features
    (`Overlap.carries`) of a draw no input of it depends on (`Dependence.Analysis.fresh`). -/
def freshMaps (ops : List GOp) (ns : List Dependence.Node) (cs : List Dependence.Carry) : List Bool :=
  let a := Dependence.analyse ns cs
  List.zipWith (fun (g : GOp) n => n.param.any (a.fresh n ·) && match g.overlap.roles with
    | [some (.map _ kept)] => kept.all Option.isNone
    | _ => false) ops ns

/-- Per op output, the core's cuts (`Cut`), `mean` its stream updates' writes shown mean zero (`DepthTie.decide`). -/
def Cert.decideCuts (c : Cert) (mean : List Bool) : List (String × Cut) :=
  let a := (Protocol.assumptions c.assume).toOption
  let ns := c.ops.map (·.node c)
  let split := Split.decide ns c.streams mean (freshMaps c.ops ns c.streams) fun out => a.all (coherentAt · out)
  List.zipWith (fun g s => let (i, o) := g.copyCuts c.streams a; (g.out, ⟨s, i, o⟩)) c.ops split

/-- Op `out`'s cuts; all, refusing, where the core decided none. -/
def Cert.cut (c : Cert) (out : String) : Cut := (c.cuts.lookup out).getD ⟨true, true, true⟩

/-- The structural decisions of a parsed certificate, from its checked lines (`parse` ends here). -/
def Cert.analysed (c : Cert) : Cert :=
  let (clt, exact, indep) := Coherence.decide (c.ops.map (·.node c)) c.streams
  let uncorr := Coherence.uncorrelated (c.ops.map (·.node c)) c.streams
  let made := Overlap.members (c.ops.map (·.out))
  let ops := c.ops.map (·.overlapOp c made)
  let overlaps := Overlap.decide ops c.streams
  let (cache, averages, leads) := Overlap.assessed ops c.streams
  let leads := ValueRows.supplement ops cache averages leads
  let freeCounts := Overlap.freeCounts ops
  let product := Product.decide (c.ops.map (·.productOp c)) c.streams
  let meanZero := DepthTie.decide (c.ops.map (·.node c)) c.streams
  let tokenSites := if c.streams.isEmpty then tokenIndex c.ops indep c.decidedOps else #[]
  { c with tokenSites, lp.baseRowCount := c.lp.rows.length, clt, exact, indep, uncorr, overlaps, freeCounts
           averages := averages.toArray, leads := leads.toArray
           product, meanZero, cuts := c.decideCuts meanZero }

/-- An `op` line's fields, none for another line. -/
def opFields (l : String) : Option Protocol.Fields :=
  match (l.splitOn " ").filter (!·.isEmpty) with
  | "op" :: _ :: fs => some (Protocol.parseFields fs)
  | _ => none

/-- The parameters (by token) some use reads through a value-changing map (`vmap=1`; `Graph.fixed_inits`): every use
    reads them as held at a map's start (`GOp.mapped`, `Proofs/Core/MappedParams.lean`). -/
@[irreducible] def mappedParams (text : String) : List String :=
  (text.splitOn "\n").filterMap fun l => (opFields l).bind fun f =>
    if Protocol.str f "vmap" "0" == "1" then some (Protocol.str f "pname" "_") else none

/-- The certificate's lines, read as `r` reads them (`Trust.Reading`; the other requests read the wire as sent). -/
def parse (text : String) (r : Trust.Reading := {}) : Except String Cert := do
  let empty : Cert := { graph := [], ops := [], vars := #[], axis := "",
                        lp := ⟨[], [], 0, [], [], [], [], [], []⟩,
                        calls := #[], whys := [], assume := [], stated := [], decided := [], decidedOps := [] }
  let c ← (text.splitOn "\n").foldlM (line r (mappedParams text)) empty
  let c := { c with ops := decideLives (decideZeros ((decideVisibles (withReads (withSizes c.dims c.ops))).map
    (GOp.withCarries c.dims))) }
  let c : Cert := { c with ops := c.ops.map fun g => (g.decideSums (produced c)).decideOdd }
  let c : Cert := { c with ops := decideAttained c }
  if c.whys.length != c.lp.rows.length then throw s!"{c.whys.length} justifications for {c.lp.rows.length} rows"
  if let some why := c.varFault then throw why
  let targets := c.lp.steps.map (·.target)
  if let some (k, _) := c.proofs.find? (·.1 ≥ c.lp.steps.length) then throw s!"a proof of no step {k}"
  if let some t := (targets ++ c.lp.pins).find? (· ≥ c.vars.size) then throw s!"no variable {t}"
  if let some e := (c.ubs.flatMap (·.1)).find? (·.1 ≥ c.vars.size) then throw s!"no variable {e.1}"
  pure c.analysed

/-- Why every coefficient of the solve is uncertified: the first no-safe trusted value it carries (`Trust.opKeys` order),
    none where it carries none (or a what-if accepts each). -/
def Cert.trust (c : Cert) : Option Rejection := do
  let k ← Trust.firstOf (Trust.opKeys ++ Trust.assumeKeys) (c.held.map (·.1))
  let (_, out, v) ← c.held.find? (·.1 == k)
  pure ⟨Trust.family k, s!"{out}: {k}={v} is a Python analysis the core does not check (Core/Trust.lean)"⟩

/-- Why a coefficient certified only with the wire's values is uncertified: the first substituted key (`Trust` order),
    none where nothing was substituted. -/
def Cert.substitution (c : Cert) : Option Rejection := do
  let k ← Trust.firstOf (Trust.opKeys ++ Trust.lineKinds) (c.substituted.map (·.1))
  let (_, at_) ← c.substituted.find? (·.1 == k)
  pure ⟨Trust.family k, s!"certified only reading {k} at {at_} as sent, a Python analysis (Core/Trust.lean)"⟩

end TensorEngine.Core.Cert
