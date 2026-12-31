/- A certificate's init forward and backward passes compiled at x* from each op's valued term (`vt`, trusted like `law`:
   `Core/TermEval`'s term of the op) to a NETSOR⊤+ program: one recursion over the term's nodes per op forward, one
   reverse sweep per op backward mirroring `Valued.cotangents`. A node compiles to a row over the program's width (its
   value n^x times an `Expr` at its width coordinate), a constant (n^x times an `Expr`), a parameter leaf a contraction
   reads, the selected input or the readout; anything else is refused with a reason. The exponent x tracks the powers
   of n a node's value carries apart from its row (init scales, factors, sums over the width); every row the program
   keeps carries none. The passes run twice: once adding the program's entries as they are met (`Entries.build`), then
   reading them from the built program alone (`Entries.lookup`), which the proofs read; the program's shape checks
   (`Prog.shaped`, `Prog.steps`) follow. Trusted op fields besides the term: `law` (a parameter's start: `zero`,
   `const`, `gaussian` an i.i.d. zero-mean draw, else `undrawn`), `vd` (each term label's size), and `lossLaw`,
   `lossDim` (`lossLaw`). Proofs: `Proofs/Core/NetsorProg.lean`, `NetsorTerm{Sound,Fwd,Bwd,Passes}.lean`. -/
import TensorEngine.Core.Netsor

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert TensorEngine.Core.Term

/-- Op `g`'s valued term (`vt`), none if absent or malformed. -/
def termOf (g : GOp) : Option Valued :=
  match Protocol.pctDecode (Protocol.str g.fields "vt" "-") with
  | .ok text => match Protocol.tokens text with
    | "term" :: ts => match Valued.parse.run ts with
      | .ok (t, []) => some t
      | _ => none
    | _ => none
  | .error _ => none

/-- Op `g`'s term labels' sizes (`vd`), none for a label without a dim or an unparsed size. -/
def labelSizes (g : GOp) : List (Option Exp) :=
  (Protocol.str g.fields "vd" "-").splitOn ";" |>.map fun s => (Protocol.parseMono s).toOption

/-- A term label's role: one example at one position (`unit`), the program's width, or a fixed feature size. -/
inductive Ax
  | unit | width | fixed
deriving DecidableEq, Repr

/-- The program's width: the first label of any op's term whose size is exactly the axis. -/
def widthDim (c : Cert) : Option String :=
  c.ops.findSome? fun g => (termOf g).bind fun t =>
    ((List.range t.term.labels.size).zip (labelSizes g)).findSome? fun (l, e) =>
      match (labelOf t.term l).extent, e with
      | .dim d, some e => if e == [(c.axis, 1)] then some d else none
      | _, _ => none

/-- Label `l` of op `g`'s term `t`: batch and position labels are one example at one position; a feature label is the
    width (its dim `D` and size exactly the axis) or fixed (its size constant along the axis); none otherwise. -/
def axOf (c : Cert) (g : GOp) (D : String) (t : Valued) (l : Nat) : Option Ax :=
  let lab := labelOf t.term l
  match lab.sort, lab.extent, (labelSizes g).getD l none with
  | .batch, _, _ | .position, _, _ => some .unit
  | .feature, .dim d, some e =>
    if d == D && e == [(c.axis, 1)] then some .width
    else if along c e == some 0 then some .fixed else none
  | _, _, _ => none

/-- The one label of `ls` with role `r`, the rest units. -/
def oneOf (ax : Nat → Option Ax) (r : Ax) (ls : List Nat) : Option Nat :=
  match ls.filter (ax · != some .unit) with
  | [w] => if ax w == some r then some w else none
  | _ => none

def units (ax : Nat → Option Ax) (ls : List Nat) : Bool := ls.all (ax · == some .unit)

/-- A compiled node: a row over width label `w` (value n^x · `e` at coordinate `c w`), a constant (n^x · `e`), a
    parameter leaf only a contraction reads, the selected input over fixed label `f`, or the readout over fixed label
    `o` with base constant `k` (n^x · κ_k · (1/n) Σ_j u_{c o, j} · `e`_j, `u` the readout's rows). -/
inductive Cls
  | row (w : Nat) (e : Expr) (x : Rat)
  | scal (e : Expr) (x : Rat)
  | param
  | sel (f : Nat)
  | ro (o k : Nat) (e : Expr) (x : Rat)
deriving Inhabited, Repr

/-- A node's cotangent: none yet, a row over `w` (n^x · `e`), a constant (n^x · `e`), or the readout's (n^x times the
    loss gradient at the readout coordinate). -/
inductive Cot
  | zero
  | row (w : Nat) (e : Expr) (x : Rat)
  | scal (e : Expr) (x : Rat)
  | ro (x : Rat)
deriving Inhabited, Repr

def Cls.kind : Cls → String
  | .row .. => "a row"
  | .scal .. => "a constant"
  | .param => "a parameter"
  | .sel _ => "the selected input"
  | .ro .. => "the readout"

def Cot.kind : Cot → String
  | .zero => "a zero"
  | .row .. => "a row"
  | .scal .. => "a constant"
  | .ro _ => "the readout"

/-- Where the passes get an entry's index in the program (a base constant's, a vector's, a matrix's, an
    instruction's): the build adds an entry it lacks, the check reads the program it is given. -/
structure Entries (m : Type → Type) where
  const : String → m Nat
  /-- A vector's index from its parameter, its op's output, and whether it starts at zero. -/
  vec : String → String → Bool → m Nat
  mat : String → m Nat
  emit : Instr → m Nat
  /-- Parameter `q` is the readout's zero bias. -/
  bias : String → m Unit
  instrs : m (List Instr)
  /-- The forward pass ends here. -/
  mark : m Unit

/-- The first index of `x` in `l`. -/
def idxIn {α : Type} [DecidableEq α] (l : List α) (x : α) : Except Refusal Nat :=
  match l.findIdx? (fun y => decide (y = x)) with
  | some i => pure i
  | none => throw "an entry the program lacks"

/-- The check: every index read from `p`, nothing added. -/
def Entries.lookup (p : Prog) : Entries (Except Refusal) where
  const := idxIn p.params
  vec q _ z := if p.zvecs.contains q == z then idxIn p.vecs q
    else throw s!"{q}: its init law {if z then "zero" else "gaussian"} is not the program's"
  mat := idxIn p.mats
  emit := idxIn p.instrs
  bias q := if p.rbias == some q then pure () else throw s!"{q}: not the program's readout bias"
  instrs := pure p.instrs
  mark := pure ()

abbrev BM := StateT Prog (Except Refusal)

/-- The index of `x` in the program's list `l`, added by `add` if absent. -/
def BM.find {α : Type} [DecidableEq α] (l : Prog → List α) (add : Prog → Prog) (x : α) : BM Nat := do
  let p ← get
  match (l p).findIdx? (fun y => decide (y = x)) with
  | some i => pure i
  | none =>
    set (add p)
    pure (l p).length

/-- The build: a missing entry appended. -/
def Entries.build : Entries BM where
  const q := BM.find (·.params) (fun p => { p with params := p.params ++ [q] }) q
  vec q out z := BM.find (·.vecs)
    (fun p => { p with vecs := p.vecs ++ [q], vecOut := p.vecOut ++ [(q, out)],
                       zvecs := p.zvecs ++ if z then [q] else [] })
    q
  mat q := BM.find (·.mats) (fun p => { p with mats := p.mats ++ [q] }) q
  emit i := BM.find (·.instrs) (fun p => { p with instrs := p.instrs ++ [i] }) i
  bias q := modify fun p => { p with rbias := some q }
  instrs := do pure (← get).instrs
  mark := modify fun p => { p with forward := p.instrs.length }

section Passes

variable {m : Type → Type} [Monad m] [MonadExcept Refusal m] (E : Entries m)

def liftE {α : Type} : Except Refusal α → m α
  | .ok a => pure a
  | .error e => throw e

/-- The exponent at x* of parameter `q`'s init scale, where its op's factor has one too (`gauge` is defined: a point
    off x* moves both). -/
def sigma (c : Cert) (g : GOp) (q : String) : Except Refusal Rat :=
  match varOf c "sigma" q, factor c g with
  | some s, .ok _ => pure (c.lp.at s)
  | Option.none, _ => throw s!"{g.out}: {q} has no init scale (an undrawn init)"
  | _, .error e => throw e

/-- `e` is the literal `q`. -/
def Expr.isLit (q : Rat) : Expr → Bool
  | .lit r => r == q
  | _ => false

/-- `a + b`, a zero operand dropped. -/
def Expr.plus (a b : Expr) : Expr := if b.isLit 0 then a else if a.isLit 0 then b else .add a b

/-- `a · b`, a unit operand dropped. -/
def Expr.times (a b : Expr) : Expr := if b.isLit 1 then a else if a.isLit 1 then b else .mul a b

/-- `e` is syntactically non-negative without reading a moment: a square, a sum of such, a non-negative constant. -/
def Expr.sqLike : Expr → Bool
  | .mul a b => decide (a = b)
  | .add a b => a.sqLike && b.sqLike
  | .lit q => decide (0 ≤ q)
  | _ => false

/-- `e` is syntactically non-negative: `sqLike`, a moment of a `sqLike` row, or a sum of such. -/
def Expr.nonneg (ins : List Instr) : Expr → Bool
  | .mom b => (ins[b]?.map fun i => decide (i = Instr.moment i.input) && i.input.sqLike).getD false
  | .add a b => a.nonneg ins && b.nonneg ins
  | e => e.sqLike

/-- Why parameter `q`'s start `law` is no row or constant. -/
def lawFault (q law : String) : String :=
  if law == "gaussian" then s!"{q} is a Gaussian constant, outside the program"
  else s!"{q}'s init law {law} is outside the program"

/-- Why parameter `q` over `n` labels takes no selected input. -/
def noInputLayer (q : String) (n : Nat) : String :=
  if n != 2 then s!"{q} is no matrix" else "the selected input contracted to no single width label"

/-- Which side of an input layer (fan-in label `a`, selected input `f`) disagrees. -/
def inputFault (a f : Nat) : String :=
  if a != f then "fan-in is not the selected input's label" else "fan-out is not the output's width label"

/-- Why the readout times constant `b` is no readout. -/
def readoutTimesFault (b : Expr) : String :=
  if b.isLit 1 then "the readout broadcast off its output label"
  else "the readout times a factor other than the literal 1"

/-- Why the readout's gradient does not pass its factor `e`. -/
def readoutFactorFault (e : Expr) : String :=
  if e.isLit 1 then "a readout factor that is not a leaf" else "a readout factor other than the literal 1"

/-- Why two row cotangents over widths `w`, `v` have no sum. -/
def rowSumFault (w v : Nat) : String :=
  if w != v then "gradients over different width labels" else "gradients of different gauges"

/-- What an op after the readout does, `other`: reads another input too. -/
def afterFault (other : Bool) : String := if other then "with another input" else "other than its bias"

/-- Why a readout of `n` inputs does not read its input's row. -/
def readoutRowFault (n : Nat) : String :=
  if n != 1 then s!"a readout of {n} inputs" else "a readout whose row is not its input's"

/-- What one op's term compiles in: its certificate, op, term and label roles. -/
structure Ctx where
  c : Cert
  g : GOp
  t : Valued
  ax : Nat → Option Ax

namespace Ctx

variable (C : Ctx)

def law : String := Protocol.str C.g.fields "law" "-"

def param : Except Refusal String := C.g.param.elim (throw s!"{C.g.out}: a parameter leaf without a parameter") pure

/-- A row (`w`) or a constant (none) of `e` at exponent `x`, if node labels `ls` are that shape. -/
def shaped (ls : List Nat) (w : Option Nat) (e : Expr) (x : Rat) : Except Refusal Cls := match w with
  | some w => if oneOf C.ax .width ls == some w then pure (.row w e x) else throw s!"{C.g.out}: a row broadcast"
  | Option.none => if units C.ax ls then pure (.scal e x) else throw s!"{C.g.out}: a constant broadcast"

/-- A parameter leaf over `ls`: a constant or row (zero, constant or a Gaussian vector), else matrix-shaped. -/
def leafParam (ls : List Nat) : m Cls := do
  let q ← liftE C.param
  let law := C.law
  if units C.ax ls || (oneOf C.ax .width ls).isSome then
    let w := oneOf C.ax .width ls
    if law == "zero" then
      if w.isSome then return ← liftE (C.shaped ls w (.mul (.c (← E.const q)) (.v (← E.vec q C.g.out true))) 0)
      return ← liftE (C.shaped ls w (.lit 0) 0)
    if law == "const" then return ← liftE (C.shaped ls w (.c (← E.const q)) (← liftE (sigma C.c C.g q)))
    if law == "gaussian" && w.isSome then
      return ← liftE (C.shaped ls w (.mul (.c (← E.const q)) (.v (← E.vec q C.g.out false)))
        (← liftE (sigma C.c C.g q)))
    throw s!"{C.g.out}: {lawFault q law}"
  if ls.any (C.ax · == Option.none) then
    throw s!"{C.g.out}: {q} has a dimension that is neither the width nor fixed"
  pure .param

/-- Why matrix fan-out `b` gives no G-var and no readout. -/
def fanOutFault (b : Nat) : String := match C.ax b with
  | some .width => "width fan-out is not the contraction's one output label"
  | some .fixed => "fixed fan-out is not the contraction's one output label"
  | _ => "fan-out is neither the width nor fixed"

/-- Contraction `ls` of a row `e` (`x`, width `w`) with matrix leaf `lf` (labels fan-out, fan-in): a G-var (a square
    matrix contracted on its fan-in) or the readout (fan-out fixed). -/
def einRow (ls args : List Nat) (lf w : Nat) (e : Expr) (x : Rat) : m Cls := do
  let q ← liftE C.param
  if C.law != "gaussian" then throw s!"{C.g.out}: {q}'s init law {C.law} is outside the program"
  if C.t.summed ls args != [w] then throw s!"{C.g.out}: a contraction not summing the width alone"
  match C.t.labelsOf lf with
  | [b, a] =>
    if a != w then throw s!"{C.g.out}: {q} contracted on its fan-out (a transposed use)"
    if C.ax b == some .width && oneOf C.ax .width ls == some b then
      let k ← E.const q
      let mt ← E.mat q
      let s ← liftE (sigma C.c C.g q)
      let j ← E.emit (Instr.mk mt false k e false)
      pure (.row b (.g j) (x + s + 1/2))
    else if C.ax b == some .fixed && oneOf C.ax .fixed ls == some b then
      pure (.ro b (← E.const q) e (x + (← liftE (sigma C.c C.g q)) + 1))
    else throw s!"{C.g.out}: {q}'s {C.fanOutFault b}"
  | _ => throw s!"{C.g.out}: {q} is no matrix"

/-- Contraction `ls` of the selected input (fixed label `f`) with matrix leaf `lf`: the parameter's selected column. -/
def einSel (ls args : List Nat) (lf f : Nat) : m Cls := do
  let q ← liftE C.param
  if C.law != "gaussian" then throw s!"{C.g.out}: {q}'s init law {C.law} is outside the program"
  if C.t.summed ls args != [f] then throw s!"{C.g.out}: a contraction not summing the selected input alone"
  match C.t.labelsOf lf, oneOf C.ax .width ls with
  | [b, a], some w =>
    if a != f || b != w then
      throw s!"{C.g.out}: {q}'s {inputFault a f}"
    pure (.row w (.mul (.c (← E.const q)) (.v (← E.vec q C.g.out false))) (← liftE (sigma C.c C.g q)))
  | fans, _ => throw s!"{C.g.out}: {noInputLayer q fans.length}"

/-- The row or constant shape of a `co` node's operands: their width label, none if all constants. -/
def shapeOf : List Cls → Except Refusal (Option Nat × List (Expr × Rat))
  | [] => pure (Option.none, [])
  | .row v e x :: cs => do
    let (w, es) ← shapeOf cs
    if w.any (· != v) then throw "two width labels in one map"
    pure (some v, (e, x) :: es)
  | .scal e x :: cs => do
    let (w, es) ← shapeOf cs
    pure (w, (e, x) :: es)
  | cl :: _ => throw s!"a map of {cl.kind}"

/-- An `rsqrt` operand: node `a` is `s + q`, q a positive literal, `s` a non-negative exponent-0 row or constant. -/
def rsqrtArg (cs : Array Cls) (ins : List Instr) (a : Nat) : Except Refusal (Expr × ScalarMap) := do
  let .co _ "add" [s, l] := C.t.nd a | throw s!"{C.g.out}: rsqrt of no two-term sum"
  let .leaf _ := C.t.nd l | throw s!"{C.g.out}: rsqrt whose floor is not a leaf"
  let .lit q := C.t.val l | throw s!"{C.g.out}: rsqrt whose floor is not a literal"
  if h : 0 < q then
    let e ← match cs.getD s default with
      | .row _ e x | .scal e x => if x == 0 then pure e else throw s!"{C.g.out}: rsqrt of a sum off the O(1) gauge"
      | cl => throw s!"{C.g.out}: rsqrt of a sum over {cl.kind}"
    if e.nonneg ins then pure (e, .rsqrt q h) else throw s!"{C.g.out}: rsqrt of a sum not shown non-negative"
  else throw s!"{C.g.out}: rsqrt whose floor is not positive"

/-- Kernel `k` of a row or constant `a` at gauge `x`, which must be O(1). -/
def act (ls : List Nat) (w : Option Nat) (k : Kernel) (a : Expr) (x : Rat) : m Cls :=
  if x == 0 then liftE (C.shaped ls w (.act k a) 0) else throw s!"{C.g.out}: a kernel off the O(1) gauge"

/-- Map `f` of rows and constants `args` (`cs`). -/
def coRow (cs : Array Cls) (ls : List Nat) (f : Fn) (args : List Nat) : m Cls := do
  let (w, es) ← liftE ((shapeOf (args.map (cs.getD · default))).mapError fun m => s!"{C.g.out}: {m}")
  match f, es with
  | .add, [(a, x), (b, y)] =>
    if b.isLit 0 then liftE (C.shaped ls w a x)
    else if a.isLit 0 then liftE (C.shaped ls w b y)
    else if x == y then liftE (C.shaped ls w (.add a b) x) else throw s!"{C.g.out}: a sum of different gauges"
  | .sub, [(a, x), (b, y)] =>
    if x == y then liftE (C.shaped ls w (.add a (.mul (.lit (-1)) b)) x)
    else throw s!"{C.g.out}: a difference of different gauges"
  | .mul, [(a, x), (b, y)] => liftE (C.shaped ls w (a.times b) (x + y))
  | .neg, [(a, x)] => liftE (C.shaped ls w (.mul (.lit (-1)) a) x)
  | .sq, [(a, x)] => liftE (C.shaped ls w (.mul a a) (x + x))
  | .identity, [(a, x)] => liftE (C.shaped ls w a x)
  | .relu, [(a, x)] => C.act ls w .relu a x
  | .tanh, [(a, x)] => C.act ls w .tanh a x
  | .silu, [(a, x)] => C.act ls w .silu a x
  | .rsqrt, [(_, x)] =>
    if x == 0 then do
      let (e, sm) ← liftE (C.rsqrtArg cs (← E.instrs) (args.headD 0))
      liftE (C.shaped ls w (.map sm e) 0)
    else throw s!"{C.g.out}: rsqrt off the O(1) gauge"
  | _, _ => throw s!"{C.g.out}: map {repr f} of {es.length} operands is outside the program"

/-- A `co` node's value: the catalogue map of its operands' rows and constants; the readout times a factor. -/
def co (cs : Array Cls) (ls : List Nat) (fn : String) (args : List Nat) : m Cls := do
  let some f := Fn.ofName fn | throw s!"{C.g.out}: map {fn} outside the catalogue"
  match f, args.map (cs.getD · default) with
  | .mul, [.ro o k e x, .scal b y] | .mul, [.scal b y, .ro o k e x] =>
    if b.isLit 1 && oneOf C.ax .fixed ls == some o then pure (.ro o k e (x + y))
    else throw s!"{C.g.out}: {readoutTimesFault b}"
  | _, _ => C.coRow E cs ls f args

/-- Node `n` is a mean (else a sum). -/
def isMean (n : Nat) : Bool := match C.t.val n with
  | .how .mean => true
  | _ => false

/-- Node `n` is a max reduction. -/
def isMax (n : Nat) : Bool := match C.t.val n with
  | .how .max => true
  | _ => false

/-- Why a contraction of operands `cls` is neither a row nor the selected input times a matrix. -/
def einFault (cls : List Cls) : String :=
  if cls.length != 2 then s!"a contraction of {cls.length} operands"
  else match cls with
  | [.param, .param] => "a contraction of two parameters"
  | [.param, cl] | [cl, .param] => s!"a contraction of a parameter with {cl.kind}"
  | _ => "a contraction without a parameter"

/-- Why a reduction over `over` of a row of width `w` to labels of its node is no moment. -/
def reductionFault (w : Nat) (over : List Nat) : String :=
  if !over.contains w then "a reduction not over the width"
  else if !units C.ax (over.erase w) then "a reduction over the width and a non-unit label"
  else "a width reduction that keeps a non-unit label"

/-- Node `n`, its operands compiled to `cs`, the forward rows `fw`. -/
def node (fw : List (String × Expr)) (cs : Array Cls) (n : Nat) : m Cls := do
  let ls := C.t.labelsOf n
  match C.t.nd n with
  | .input k _ =>
    let some u := C.g.ins[k]? | throw s!"{C.g.out}: no input {k}"
    match fw.lookup u, oneOf C.ax .width ls, oneOf C.ax .fixed ls with
    | some e, some w, _ => pure (.row w e 0)
    | Option.none, _, some f =>
      if k == 0 && Lookup.selects (produced C.c) C.g.ins C.g.encs then pure (.sel f)
      else throw s!"{C.g.out}: a dense fixed fan-in input"
    | _, _, _ => throw s!"{C.g.out}: input {u} is no compiled row"
  | .leaf _ => match C.t.val n with
    | .lit q => liftE (C.shaped ls Option.none (.lit q) 0)
    | .factor => liftE (C.shaped ls Option.none (.lit 1) (← liftE (factor C.c C.g)))
    | .param => C.leafParam E ls
    | _ => throw s!"{C.g.out}: a buffer leaf"
  | .stop _ a => match cs.getD a default with
    | .row w e x => liftE (C.shaped ls (some w) e x)
    | .scal e x => liftE (C.shaped ls Option.none e x)
    | cl => throw s!"{C.g.out}: a stop of {cl.kind}"
  | .ein _ args => match args, args.map (cs.getD · default) with
    | [_, lf], [.row w e x, .param] | [lf, _], [.param, .row w e x] => C.einRow E ls args lf w e x
    | [_, lf], [.sel f, .param] | [lf, _], [.param, .sel f] => C.einSel E ls args lf f
    | _, cls => throw s!"{C.g.out}: {einFault cls}"
  | .co _ fn args => C.co E cs ls fn args
  | .red _ over a _ =>
    if C.isMax n then throw s!"{C.g.out}: a max reduction" else
    match cs.getD a default with
    | .row w e x =>
      if over.contains w && units C.ax (over.erase w) && units C.ax ls then
        let b ← E.emit (Instr.moment e)
        pure (.scal (.mom b) (if C.isMean n then x else x + 1))
      else throw s!"{C.g.out}: {C.reductionFault w over}"
    | .scal e x =>
      if units C.ax over then liftE (C.shaped ls Option.none e x)
      else throw s!"{C.g.out}: a reduction of a constant over a non-unit label"
    | cl => throw s!"{C.g.out}: a reduction of {cl.kind}"
  | _ => throw s!"{C.g.out}: a node outside the program"

/-- Every node of the term, in order. -/
def nodes (fw : List (String × Expr)) : m (Array Cls) :=
  (List.range C.t.term.nodes.size).foldlM (fun cs n => do pure (cs.push (← C.node E fw cs n))) #[]

/-- Add cotangents. -/
def Cot.plus : Cot → Cot → Except Refusal Cot
  | .zero, d => pure d
  | d, .zero => pure d
  | .row w e x, .row v d y => if w == v && x == y then pure (.row w (e.plus d) x)
      else throw (rowSumFault w v)
  | .scal e x, .scal d y => if x == y then pure (.scal (e.plus d) x) else throw "gradients of different gauges"
  | a, b => throw s!"gradients of {a.kind} and {b.kind}"

/-- The cotangent `n` (class `cl`) sends operand `a` (class `ca`) as `dy · e` at exponent `x`: a row or a constant,
    summed over the width as a moment where a row node sends to a constant. -/
def toward (cl ca : Cls) (e : Expr) (x : Rat) : m Cot := match cl, ca with
  | .row .., .row v _ _ => pure (.row v e x)
  | .row .., .scal .. => do pure (.scal (.mom (← E.emit (Instr.moment e))) (x + 1))
  | .scal .., .scal .. => pure (.scal e x)
  | _, _ => throw s!"{C.g.out}: a gradient from {cl.kind} to {ca.kind}"

/-- The partial of map `f` in operand `k` at operand rows `es`, as a factor of the cotangent `d`: its row and exponent. -/
def partialRow (cs : Array Cls) (args : List Nat) (f : Fn) (k : Nat) (d : Expr) (es : List (Expr × Rat)) :
    m (Expr × Rat) := do
  match f, k, es with
  | .add, _, _ | .identity, _, _ => pure (d, 0)
  | .sub, 0, _ => pure (d, 0)
  | .sub, _, _ | .neg, _, _ => pure (.mul (.lit (-1)) d, 0)
  | .mul, 0, [_, (b, y)] => pure (d.times b, y)
  | .mul, _, [(a, x), _] => pure (d.times a, x)
  | .sq, _, [(a, x)] => pure (.mul d (.mul (.lit 2) a), x)
  | .relu, _, [(a, x)] | .tanh, _, [(a, x)] | .silu, _, [(a, x)] | .rsqrt, _, [(a, x)] =>
    if x != 0 then throw s!"{C.g.out}: map {repr f} off the O(1) gauge"
    match f with
    | .relu => pure (.vjp .relu d a, 0)
    | .tanh => pure (.vjp .tanh d a, 0)
    | .silu => pure (.vjp .silu d a, 0)
    | _ => do
      let (e, sm) ← liftE (C.rsqrtArg cs (← E.instrs) (args.headD 0))
      let r := Expr.map sm e
      pure (.mul (.mul d (.lit (-1 / 2))) (.mul r (.mul r r)), 0)
  | _, _, _ => throw s!"{C.g.out}: no gradient of map {repr f}"

/-- Node `a` carries a cotangent the sweep tracks: a row or constant that is no leaf, or the readout. -/
def tracked (cs : Array Cls) (a : Nat) : Bool :=
  !(match C.t.nd a with | .leaf _ => true | _ => false) && match cs.getD a default with
    | .row .. | .scal .. | .ro .. => true
    | _ => false

/-- What node `n` with cotangent `dy` sends its operands; untracked operands (leaves, the selected input) get none. -/
def send (cs : Array Cls) (n : Nat) (dy : Cot) : m (List (Nat × Cot)) := do
  let cl := cs.getD n default
  let fail : String → m (List (Nat × Cot)) := fun why => throw s!"{C.g.out}: {why}"
  let factorFail := fail "the readout's gradient through a map other than its unit factor"
  match dy, C.t.nd n with
  | .zero, _ => pure []
  | .ro x, .co _ fn args => match Fn.ofName fn, args, args.map (cs.getD · default) with
    | some .mul, [a, b], [.ro .., .scal e y] | some .mul, [b, a], [.scal e y, .ro ..] =>
      if e.isLit 1 && !C.tracked cs b then pure [(a, .ro (x + y))]
      else throw s!"{C.g.out}: {readoutFactorFault e}"
    | _, _, _ => factorFail
  | .row _ d xd, .co _ fn args | .scal d xd, .co _ fn args =>
    let some f := Fn.ofName fn | fail s!"map {fn} outside the catalogue"
    let (_, es) ← liftE ((shapeOf (args.map (cs.getD · default))).mapError fun m => s!"{C.g.out}: {m}")
    args.zipIdx.filterMapM fun (a, k) => do
      if !C.tracked cs a then return Option.none
      let (e, y) ← C.partialRow E cs args f k d es
      pure (some (a, ← C.toward E cl (cs.getD a default) e (xd + y)))
  | .row _ d xd, .ein _ args => args.filterMapM fun a => do
    if !C.tracked cs a then return Option.none
    let .row w _ _ := cs.getD a default
      | throw s!"{C.g.out}: a row gradient through a contraction to {(cs.getD a default).kind}"
    let q ← liftE C.param
    let j ← E.emit (Instr.mk (← E.mat q) true (← E.const q) d false)
    pure (some (a, .row w (.g j) (xd + (← liftE (sigma C.c C.g q)) + 1/2)))
  | .ro xd, .ein _ args => args.filterMapM fun a => do
    if !C.tracked cs a then return Option.none
    match cs.getD a default, cl with
    | .row w _ _, .ro .. => do
      let q ← liftE C.param
      pure (some (a, .row w (.mul (.c (← E.const q)) .seed) (xd + (← liftE (sigma C.c C.g q)))))
    | .row .., cl => throw s!"{C.g.out}: the readout's gradient from {cl.kind}"
    | ca, _ => throw s!"{C.g.out}: the readout's gradient through a contraction to {ca.kind}"
  | .scal d xd, .red _ _ a _ =>
    if !C.tracked cs a then return []
    match cs.getD a default with
    | .row w _ _ => pure [(a, .row w d (if C.isMean n then xd - 1 else xd))]
    | .scal .. => pure [(a, .scal d xd)]
    | ca => fail s!"a gradient to a reduction of {ca.kind}"
  | _, .stop .. | _, .input .. | _, .leaf _ => pure []
  | dy, _ => fail s!"no rule sends {dy.kind} gradient through this node"

/-- Add the cotangents `out` into `cots`. -/
def gather (cots : Array Cot) (out : List (Nat × Cot)) : m (Array Cot) :=
  out.foldlM (fun cots (a, d) => do
    pure (cots.set! a (← liftE ((Cot.plus (cots.getD a .zero) d).mapError fun m => s!"{C.g.out}: {m}")))) cots

/-- Every node's cotangent from `dy` at the root, swept from the root down as `Valued.cotangents`. -/
def sweep (cs : Array Cls) (dy : Cot) : m (Array Cot) :=
  let init := (Array.replicate C.t.term.nodes.size Cot.zero).set! C.t.term.root dy
  (List.range C.t.term.nodes.size).foldrM (fun n cots => do C.gather cots (← C.send E cs n (cots.getD n .zero)))
    init

end Ctx

/-- Node `m`'s weight under the move a point off x* makes on an op with a free factor: its parameter leaf times `a`,
    its factor leaf over `a` (the program moves the base constant instead); none where the node is not homogeneous. -/
def weightOf (t : Valued) (ws : Array Int) (m : Nat) : Option Int :=
  let w := fun a => ws.getD a 0
  match t.nd m with
  | .input .. => some 0
  | .leaf _ => match t.val m with
    | .param => some 1
    | .factor => some (-1)
    | .lit _ => some 0
    | _ => none
  | .stop _ a | .red _ _ a _ => some (w a)
  | .ein _ args => some (args.map w).sum
  | .co _ fn args => match Fn.ofName fn, args.map w with
    | some .mul, [a, b] => some (a + b)
    | some .sq, [a] => some (2 * a)
    | some .add, [a, b] | some .sub, [a, b] => if a == b then some a else none
    | some .neg, [a] | some .identity, [a] => some a
    | _, xs => if xs.all (· == 0) then some 0 else none
  | _ => none

/-- Every node's weight (`weightOf`), in order. -/
def weights (t : Valued) : Option (Array Int) :=
  (List.range t.term.nodes.size).foldlM (fun ws m => ws.push <$> weightOf t ws m) #[]

/-- The readout's gauge exponent: its init scale times its factor must make it the moment κ (1/n) Σ_j u_j x_j: μP's
    readout V = n^(-1/2) v, v ~ N(0, 1/n), entries n^-1 (`docs/papers/tp4.md`, 1-hidden-layer μP). -/
def readoutGauge : Rat := -1

/-- Term `t` (label roles `ax`) is evaluable, its root an `add` of its one input and a parameter leaf (a bias) over one
    fixed label the leaf has (one bias per readout coordinate), the input over the root's labels. -/
def Valued.addsLeaf (t : Valued) (ax : Nat → Option Ax) : Bool :=
  let ls := t.labelsOf t.term.root
  let input := fun a => (match t.nd a with | .input 0 _ => true | _ => false) && t.labelsOf a == ls
  let leaf := fun a => (match t.nd a, t.val a with | .leaf _, .param => true | _, _ => false) &&
    (oneOf ax .fixed ls).any (t.labelsOf a).contains
  t.evaluable && match t.nd t.term.root with
  | .co _ "add" [a, b] => input a && leaf b || input b && leaf a
  | _ => false

/-- The forward pass so far: each width tensor's row, each compiled op's node classes, and the readout (its op's
    index, output, base constant and row). -/
structure Fwd where
  fw : List (String × Expr) := []
  cls : List (String × Array Cls) := []
  readout : Option (Nat × String × Nat × Expr) := none

/-- Add `e` to `t`'s gradient row (a tensor read by several ops sums their VJPs). -/
def addGrad (bw : List (String × Expr)) (t : String) (e : Expr) : List (String × Expr) :=
  match List.lookup t bw with
  | some d => bw.map fun (u, x) => (u, if u == t then .add d e else x)
  | Option.none => bw ++ [(t, e)]

/-- Which kind of op outside the program `g` is. -/
def opFault (g : GOp) : String :=
  if g.stream.isSome then "a stream op"
  else if g.mapped then "a mapped op"
  else if g.split then "a split op"
  else "a unit op"

/-- Which field of readout op `g` (parameter `q`) disagrees with its term. -/
def readoutFault (c : Cert) (g : GOp) (q : String) : String :=
  if (size c g "pin").toOption != some 1 then "a readout whose fan-in is not the width"
  else if (size c g "pout").toOption != some 0 then "a readout whose fan-out grows"
  else s!"a readout whose parameter {q} is off the μP gauge"

/-- One op (index `j`, reading only earlier ops) of the forward pass: its term's nodes; its output a row, the readout,
    or (reading the readout) its zero bias, recorded (`Entries.bias`) with a base constant where the loss reads it. -/
def fwdOp (c : Cert) (D : String) (f : Fwd) : GOp × Nat → m Fwd
  | (g, j) => do
    if g.stream.isSome || g.mapped || g.split || g.unit then throw s!"{g.out}: {opFault g}"
    if g.sends.any (!·) then throw s!"{g.out}: a stopped gradient"
    if g.ins.any fun u => produced c u && !(c.ops.take j).any (·.out == u) then throw s!"{g.out}: reads a later op"
    if f.readout.any (g.ins.contains ·.2.1) then
      if !(termOf g).any (fun t => Valued.addsLeaf t (axOf c g D t)) || f.readout.any (g.ins != [·.2.1]) then
        throw s!"{g.out}: an op after the readout {afterFault (f.readout.any (g.ins != [·.2.1]))}"
      if Protocol.str g.fields "law" "-" != "zero" then throw s!"{g.out}: a drawn readout bias"
      if g.factor.isSome then throw s!"{g.out}: a readout bias with a factor"
      if g.loss then
        let some q := g.param | throw s!"{g.out}: a readout bias without a parameter"
        let _ ← E.const q
        E.bias q
      return f
    let some t := termOf g | throw s!"{g.out}: no valued term"
    if !t.evaluable then throw s!"{g.out}: its term is outside the value semantics"
    if g.factor == some Option.none && (weights t).bind (·[t.term.root]?) != some 0 then
      throw s!"{g.out}: a free factor its base constant cannot carry off x*"
    let C : Ctx := ⟨c, g, t, axOf c g D t⟩
    let cs ← C.nodes E f.fw
    if (cs.any fun cl => match cl with | .sel _ => true | _ => false) &&
        (t.labelsOf t.term.root).any (C.ax · == some .fixed) then
      throw s!"{g.out}: a selected input in an op with a fixed output label"
    let f := { f with cls := f.cls ++ [(g.out, cs)] }
    match cs.getD t.term.root default with
    | .row _ e x =>
      if x != 0 then throw s!"{g.out}: a row off the O(1) gauge (n^{x})"
      pure { f with fw := f.fw ++ [(g.out, e)] }
    | .ro _ k e x =>
      if x != 0 then throw s!"{g.out}: a readout off the μP gauge (its value is not a moment)"
      if f.readout.isSome then throw s!"{g.out}: a second readout"
      let some q := g.param | throw s!"{g.out}: a readout without a parameter"
      if (size c g "pin").toOption != some 1 || (size c g "pout").toOption != some 0 ||
          (gauge c g q).toOption != some readoutGauge then
        throw s!"{g.out}: {readoutFault c g q}"
      if g.ins.length != 1 || (g.ins.head?.bind (List.lookup · f.fw)).all fun e' => decide (e' ≠ e) then
        throw s!"{g.out}: {readoutRowFault g.ins.length}"
      if (← E.const q) != k then throw s!"{g.out}: a readout off its parameter's base constant"
      pure { f with readout := some (j, g.out, k, e) }
    | cl => throw s!"{g.out}: its value is {cl.kind}, not a row"

/-- Node `n`'s cotangent (`cots`) added to its op input's gradient row, where `n` reads the input as a row. -/
def inputGrad (C : Ctx) (cs : Array Cls) (cots : Array Cot) (bw : List (String × Expr)) (n : Nat) :
    m (List (String × Expr)) :=
  match C.t.nd n, cs.getD n default with
  | .input k _, .row .. => match cots.getD n .zero, C.g.ins[k]? with
    | .zero, _ => pure bw
    | .row _ e x, some u =>
      if x == 0 then pure (addGrad bw u e) else throw s!"{C.g.out}: an input gradient off the O(1) gauge"
    | .row .., Option.none => throw s!"{C.g.out}: a gradient to input {k}, which the op lacks"
    | d, _ => throw s!"{C.g.out}: {d.kind} gradient at a row input"
  | _, _ => pure bw

/-- One op of the backward pass, its output's gradient complete: its term swept from its output's gradient row (the
    readout's: the loss gradient), its inputs' cotangents added to their gradient rows. -/
def bwdOp (c : Cert) (D : String) (f : Fwd) (bw : List (String × Expr)) (g : GOp) : m (List (String × Expr)) := do
  let some cs := List.lookup g.out f.cls | return bw
  let some t := termOf g | return bw
  let C : Ctx := ⟨c, g, t, axOf c g D t⟩
  let dy ← if f.readout.any (·.2.1 == g.out) then pure (Cot.ro (-readoutGauge))
    else match List.lookup g.out bw, cs.getD t.term.root default with
      | some d, .row w _ _ => pure (Cot.row w d 0)
      | _, _ => return bw
  let cots ← C.sweep E cs dy
  (List.range t.term.nodes.size).foldlM (inputGrad C cs cots) bw

/-- The forward pass, then the backward pass over the ops up to the readout, in reverse. -/
def passes (c : Cert) (D : String) : m (Fwd × List (String × Expr)) := do
  let f ← c.ops.zipIdx.foldlM (fwdOp E c D) {}
  let some (r, o, _, _) := f.readout | throw "no readout"
  if !(c.ops.filter (·.loss)).all fun l => l.out == o || l.ins == [o] then
    throw "a loss input other than the readout or its bias"
  E.mark
  let bw ← (c.ops.take (r + 1)).reverse.foldlM (bwdOp E c D f) []
  pure (f, bw)

end Passes

/-- `e` reads only G-vars and moments below `gb`, initial vectors below `vb`, and the seed if `sd`. -/
def Expr.within (gb vb : Nat) (sd : Bool) : Expr → Bool
  | .g j | .mom j => decide (j < gb)
  | .v i => decide (i < vb)
  | .act _ e | .map _ e => e.within gb vb sd
  | .vjp _ a b | .add a b | .mul a b => a.within gb vb sd && b.within gb vb sd
  | .seed => sd
  | _ => true

/-- Each instruction reads earlier stages and is a moment or a matrix instruction (forward below `forward`, its
    transpose after), the readout reads the forward pass, every row the program. -/
def Prog.wf (p : Prog) : Bool :=
  decide (p.forward ≤ p.instrs.length) &&
    p.instrs.zipIdx.all (fun (i, k) => i.input.within k p.vecs.length (decide (p.forward ≤ k)) &&
      (i.mom || (i.tr == decide (p.forward ≤ k) && decide (i.mat < p.mats.length)))) &&
    p.readout.within p.forward p.vecs.length false && p.rows.all fun r => r.expr.within p.instrs.length p.vecs.length true

/-- The compiled rows: each width tensor's forward row, then each gradient row. -/
def termRows (f : Fwd) (bw : List (String × Expr)) : List Row :=
  f.fw.map (fun (t, e) => Row.mk t false e) ++ bw.map fun (t, e) => Row.mk t true e

/-- The passes read back from `p` alone give its rows, readout and base constant. -/
def checks (c : Cert) (D : String) (p : Prog) : Bool :=
  match passes (Entries.lookup p) c D with
  | .ok (f, bw) => decide (termRows f bw = p.rows) && f.readout.any fun (_, _, k, e) => k == p.scale && decide (e = p.readout)
  | .error _ => false

/-- `a * b` is a column `κ_q v_i` of a parameter's vector through its own base constant, or the seed through the readout's
    (`sc`, where `sd`). -/
def Expr.leafShape (P V : List String) (sc : Nat) (sd : Bool) (a b : Expr) : Bool := match a, b with
  | .c q, .v i => (V[i]?).any fun x => P.contains x && q == P.idxOf x
  | .c q, .seed => sd && q == sc
  | _, _ => false

/-- `e` reads each column and the seed (if `sd`) through its own base constant, over G-vars, maps, sums and products. -/
def Expr.shape (P V : List String) (sc : Nat) (sd : Bool) : Expr → Bool
  | .g _ => true
  | .act _ e => e.shape P V sc sd
  | .vjp _ d x => d.shape P V sc sd && x.shape P V sc sd
  | .add a b => a.shape P V sc sd && b.shape P V sc sd
  | .mul a b => Expr.leafShape P V sc sd a b || (a.shape P V sc sd && b.shape P V sc sd)
  | _ => false

/-- A plain program's instructions apply one parameter's matrix at its base constant, and its maps are `Expr.shape`. -/
def Prog.shaped (p : Prog) : Bool :=
  p.instrs.all (fun i => (p.mats[i.mat]?).any (fun q => p.params.contains q && i.scale == p.params.idxOf q) &&
    i.input.shape p.params p.vecs p.scale true) &&
  p.readout.shape p.params p.vecs p.scale true && p.rows.all fun r => r.expr.shape p.params p.vecs p.scale true

/-- Tensor `t`'s first row (its gradient's if `bw`). -/
def Prog.rowOf (p : Prog) (t : String) (bw : Bool) : Option Expr :=
  (p.rows.find? fun r => r.tensor == t && r.backward == bw).map (·.expr)

/-- Op `g` (parameter `q`, input `t`) steps along the gradient its rows compute: where `q` is a square matrix and `g`
    has a gradient row, `q` applies at its base constant forward to `t`'s row and backward to that gradient row; where
    `q` is a drawn vector and `g` has a gradient row, the vector writes `g`'s output; where `q` is the readout's,
    the readout reads `t`'s row. -/
def Prog.steps (p : Prog) (g : GOp) (q t : String) : Bool :=
  let use := fun (tr : Bool) (e : Expr) =>
    p.instrs.any fun i => decide (i = Instr.mk (p.mats.idxOf q) tr (p.params.idxOf q) e false)
  let grad := (p.rowOf g.out true).isSome
  (!(p.mats.contains q && grad) || (p.rowOf t false).any (use false) && (p.rowOf g.out true).any (use true)) &&
  (!(p.vecs.contains q && grad) || p.vecOut.lookup q == some g.out) &&
  (p.scale != p.params.idxOf q || decide (p.rowOf t false = some p.readout))

/-- Every single-input op with a parameter `steps`. -/
def Prog.stepsAll (c : Cert) (p : Prog) : Bool :=
  c.ops.all fun g => match g.param, g.ins with
    | some q, [t] => p.steps g q t
    | _, _ => true

/-- Which part of a program that is not `shaped` is off its parameter's base constant. -/
def Prog.shapedFault (p : Prog) : String :=
  if !p.instrs.all (fun i => (p.mats[i.mat]?).any fun q => p.params.contains q && i.scale == p.params.idxOf q) then
    "a matrix off its parameter's base constant"
  else "a column or seed off its parameter's base constant"

/-- A compiled program's shape checks: `Prog.shaped` where it is plain, and `Prog.stepsAll`. -/
def Prog.checkShape (p : Prog) (c : Cert) : Except Refusal Unit := do
  if p.plain && !p.shaped then throw p.shapedFault
  if !p.stepsAll c then throw "a parameter's step is not the gradient its rows compute"

/-- The program of `c`'s init forward and backward passes at its point from its ops' valued terms, or why it is outside
    the class. -/
def compile (c : Cert) : Except Refusal Prog := do
  if !c.streams.isEmpty then throw "a repeated block (stream)"
  if !decide (c.ops.map (·.out)).Nodup then throw "two ops with one output"
  if sharedParam c then throw "a parameter read by two ops"
  let _ ← lossLaw c
  let some D := widthDim c | throw "no width label"
  let ((f, bw), p) ← (passes Entries.build c D).run {}
  let some (_, _, k, e) := f.readout | throw "no readout"
  let p := { p with readout := e, scale := k, rows := termRows f bw }
  if !checks c D p then throw "a program its own check does not read back"
  if !p.wf then throw "an ill-formed program"
  p.checkShape c
  pure p

end TensorEngine.Core.Netsor
