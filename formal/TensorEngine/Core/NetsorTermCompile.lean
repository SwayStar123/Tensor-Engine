/- A certificate's init forward and backward passes compiled at x* from each op's valued term (`vt`, trusted like `law`:
   `Core/TermEval`'s term of the op) to a NETSOR⊤+ program: one recursion over the term's nodes per op forward, one
   reverse sweep per op backward mirroring `Valued.cotangents`. A node compiles to a row over the program's width (its
   value n^x times an `Expr` at its width coordinate), a constant (n^x times an `Expr`), a parameter leaf a contraction
   reads, the selected input or the readout; anything else is refused with a reason. The exponent x tracks the powers
   of n a node's value carries apart from its row (init scales, factors, sums over the width); every row the program
   keeps carries none. Trusted op fields besides the term: `law`, `vd` (each term label's size) and those `compile`
   trusts for the loss. Proofs: `Proofs/Core/NetsorTermSound.lean`. -/
import TensorEngine.Core.Netsor
import TensorEngine.Core.TermEvalApi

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
deriving BEq, DecidableEq, Repr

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

/-- The compiler's state: the program so far, each width tensor's forward and gradient rows, the readout op (index,
    output) and each compiled op's node classes. In a replay (`replay`) the program is fixed: its constants, vectors,
    matrices and instructions are looked up, never added, so a replay that succeeds reads the program it was given. -/
structure TState where
  prog : Prog := {}
  fw : List (String × Expr) := []
  bw : List (String × Expr) := []
  readout : Option (Nat × String) := none
  cls : List (String × Array Cls) := []
  replay : Bool := false

abbrev TM := StateT TState (Except Refusal)

/-- The index of `x` in the program's list `l`, added by `add` if absent (refused in a replay). -/
def TM.find {α : Type} [BEq α] (l : Prog → List α) (add : Prog → Prog) (x : α) : TM Nat := do
  let s ← get
  match (l s.prog).idxOf? x with
  | some i => pure i
  | Option.none =>
    if s.replay then throw "a replay missing an entry"
    set { s with prog := add s.prog }
    pure (l s.prog).length

def TM.const (q : String) : TM Nat := TM.find (·.params) (fun p => { p with params := p.params ++ [q] }) q

def TM.vec (q out : String) : TM Nat :=
  TM.find (·.vecs) (fun p => { p with vecs := p.vecs ++ [q], vecOut := p.vecOut ++ [(q, out)] }) q

def TM.mat (q : String) : TM Nat := TM.find (·.mats) (fun p => { p with mats := p.mats ++ [q] }) q

/-- The index of instruction `i`, appended if new. -/
def TM.emit (i : Instr) : TM Nat := TM.find (·.instrs) (fun p => { p with instrs := p.instrs ++ [i] }) i

/-- Set the readout's row and base constant (checked in a replay). -/
def TM.setReadout (e : Expr) (k : Nat) : TM Unit := do
  let s ← get
  if s.replay then
    if s.prog.readout != e || s.prog.scale != k then throw "a replay with another readout"
  else set { s with prog.readout := e, prog.scale := k }

/-- Add `e` to `t`'s gradient row (a tensor read by several ops sums their VJPs). -/
def TM.addBw (t : String) (e : Expr) : TM Unit := modify fun s =>
  match s.bw.lookup t with
  | some d => { s with bw := s.bw.map fun (u, x) => (u, if u == t then .add d e else x) }
  | Option.none => { s with bw := s.bw ++ [(t, e)] }

/-- The exponent at x* of parameter `q`'s init scale. -/
def sigma (c : Cert) (g : GOp) (q : String) : Except Refusal Rat :=
  match varOf c "sigma" q with
  | some s => pure (c.lp.at s)
  | Option.none => throw s!"{g.out}: {q} has no init scale (an undrawn init)"

/-- `a + b`, a zero operand dropped. -/
def Expr.plus (a b : Expr) : Expr := if b == .lit 0 then a else if a == .lit 0 then b else .add a b

/-- `a · b`, a unit operand dropped. -/
def Expr.times (a b : Expr) : Expr := if b == .lit 1 then a else if a == .lit 1 then b else .mul a b

/-- `e` is syntactically non-negative without reading a moment: a square, a sum of such, a non-negative constant. -/
def Expr.sqLike : Expr → Bool
  | .mul a b => a == b
  | .add a b => a.sqLike && b.sqLike
  | .lit q => decide (0 ≤ q)
  | _ => false

/-- `e` is syntactically non-negative: `sqLike`, a moment of a `sqLike` row, or a sum of such. -/
def Expr.nonneg (ins : List Instr) : Expr → Bool
  | .mom b => (ins[b]?.map fun i => i.mom && i.input.sqLike).getD false
  | .add a b => a.nonneg ins && b.nonneg ins
  | e => e.sqLike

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
def leafParam (ls : List Nat) : TM Cls := do
  let q ← C.param
  let law := C.law
  if units C.ax ls || (oneOf C.ax .width ls).isSome then
    let w := oneOf C.ax .width ls
    if law == "zero" then return ← C.shaped ls w (.lit 0) 0
    if law == "const" then return ← C.shaped ls w (.c (← TM.const q)) (← sigma C.c C.g q)
    if law == "gaussian" && w.isSome then
      return ← C.shaped ls w (.mul (.c (← TM.const q)) (.v (← TM.vec q C.g.out))) (← sigma C.c C.g q)
    throw s!"{C.g.out}: {q}'s init law {law} is outside the program"
  if ls.any (C.ax · == Option.none) then throw s!"{C.g.out}: {q} is not square"
  pure .param

/-- Contraction `ls` of a row `e` (`x`, width `w`) with matrix leaf `lf` (labels fan-out, fan-in): a G-var (a square
    matrix contracted on its fan-in) or the readout (fan-out fixed). -/
def einRow (ls args : List Nat) (lf w : Nat) (e : Expr) (x : Rat) : TM Cls := do
  let q ← C.param
  if C.law != "gaussian" then throw s!"{C.g.out}: {q}'s init law {C.law} is outside the program"
  if C.t.summed ls args != [w] then throw s!"{C.g.out}: a contraction over more than the width"
  match C.t.labelsOf lf with
  | [b, a] =>
    if a != w then throw s!"{C.g.out}: {q} contracted on its fan-out (a transposed use)"
    if C.ax b == some .width && oneOf C.ax .width ls == some b then
      let k ← TM.const q
      let m ← TM.mat q
      let s ← sigma C.c C.g q
      let j ← TM.emit (Instr.mk m false k e false)
      pure (.row b (.g j) (x + s + 1/2))
    else if C.ax b == some .fixed && oneOf C.ax .fixed ls == some b then
      pure (.ro b (← TM.const q) e (x + (← sigma C.c C.g q) + 1))
    else throw s!"{C.g.out}: {q} is not square"
  | _ => throw s!"{C.g.out}: {q} is no matrix"

/-- Contraction `ls` of the selected input (fixed label `f`) with matrix leaf `lf`: the parameter's selected column. -/
def einSel (ls args : List Nat) (lf f : Nat) : TM Cls := do
  let q ← C.param
  if C.law != "gaussian" then throw s!"{C.g.out}: {q}'s init law {C.law} is outside the program"
  if C.t.summed ls args != [f] then throw s!"{C.g.out}: a contraction over more than the selected input"
  match C.t.labelsOf lf, oneOf C.ax .width ls with
  | [b, a], some w =>
    if a != f || b != w then throw s!"{C.g.out}: {q} is not an input layer"
    pure (.row w (.mul (.c (← TM.const q)) (.v (← TM.vec q C.g.out))) (← sigma C.c C.g q))
  | _, _ => throw s!"{C.g.out}: {q} is not an input layer"

/-- The row or constant shape of a `co` node's operands: their width label, none if all constants. -/
def shapeOf (cs : List Cls) : Except Refusal (Option Nat × List (Expr × Rat)) := do
  let mut w : Option Nat := Option.none
  let mut es : List (Expr × Rat) := []
  for cl in cs do
    match cl with
    | .row v e x =>
      if w.any (· != v) then throw "two width labels in one map"
      w := some v
      es := es ++ [(e, x)]
    | .scal e x => es := es ++ [(e, x)]
    | _ => throw "a map of a parameter, the input or the readout"
  pure (w, es)

/-- An `rsqrt` operand: node `a` is `s + q`, q a positive literal, `s` a non-negative exponent-0 row or constant. -/
def rsqrtArg (cs : Array Cls) (ins : List Instr) (a : Nat) : Except Refusal (Expr × ScalarMap) := do
  let why := s!"{C.g.out}: rsqrt without a positive floor over a non-negative sum"
  let .co _ "add" [s, l] := C.t.nd a | throw why
  let .leaf _ := C.t.nd l | throw why
  let .lit q := C.t.val l | throw why
  if h : 0 < q then
    let e ← match cs.getD s default with
      | .row _ e 0 | .scal e 0 => pure e
      | _ => throw why
    if e.nonneg ins then pure (e, .rsqrt q h) else throw why
  else throw why

/-- A `co` node's value: the catalogue map of its operands' rows and constants; the readout times a factor. -/
def co (cs : Array Cls) (ls : List Nat) (fn : String) (args : List Nat) : TM Cls := do
  let cl := args.map (cs.getD · default)
  let some f := Fn.ofName fn | throw s!"{C.g.out}: map {fn} outside the catalogue"
  match f, cl with
  | .mul, [.ro o k e x, .scal (.lit 1) y] | .mul, [.scal (.lit 1) y, .ro o k e x] => return .ro o k e (x + y)
  | _, _ => pure ()
  let (w, es) ← (shapeOf cl).mapError fun m => s!"{C.g.out}: {m}"
  let kernel : Option Kernel := match f with
    | .relu => some .relu | .tanh => some .tanh | .silu => some .silu | _ => Option.none
  match f, es, kernel with
  | .add, [(a, x), (b, y)], _ =>
    if b == .lit 0 then C.shaped ls w a x
    else if a == .lit 0 then C.shaped ls w b y
    else if x == y then C.shaped ls w (.add a b) x else throw s!"{C.g.out}: a sum of different gauges"
  | .sub, [(a, x), (b, y)], _ =>
    if x == y then C.shaped ls w (.add a (.mul (.lit (-1)) b)) x else throw s!"{C.g.out}: a sum of different gauges"
  | .mul, [(a, x), (b, y)], _ => C.shaped ls w (a.times b) (x + y)
  | .neg, [(a, x)], _ => C.shaped ls w (.mul (.lit (-1)) a) x
  | .sq, [(a, x)], _ => C.shaped ls w (.mul a a) (x + x)
  | .identity, [(a, x)], _ => C.shaped ls w a x
  | _, [(a, 0)], some k => C.shaped ls w (.act k a) 0
  | .rsqrt, [(_, 0)], _ => do
    let (e, m) ← C.rsqrtArg cs (← get).prog.instrs args[0]!
    C.shaped ls w (.map m e) 0
  | _, _, _ => throw s!"{C.g.out}: map {fn} outside the program at its operands' gauges"

/-- Node `n`, its operands compiled to `cs`. -/
def node (cs : Array Cls) (n : Nat) : TM Cls := do
  let ls := C.t.labelsOf n
  match C.t.nd n with
  | .input k _ =>
    let some u := C.g.ins[k]? | throw s!"{C.g.out}: no input {k}"
    match (← get).fw.lookup u, oneOf C.ax .width ls, oneOf C.ax .fixed ls with
    | some e, some w, _ => pure (.row w e 0)
    | Option.none, _, some f =>
      if k == 0 && Lookup.selects (produced C.c) C.g.ins C.g.encs then pure (.sel f)
      else throw s!"{C.g.out}: a dense fixed fan-in input"
    | _, _, _ => throw s!"{C.g.out}: input {u} is no compiled row"
  | .leaf _ => match C.t.val n with
    | .lit q => C.shaped ls Option.none (.lit q) 0
    | .factor => C.shaped ls Option.none (.lit 1) (← factor C.c C.g)
    | .param => C.leafParam ls
    | _ => throw s!"{C.g.out}: a buffer leaf"
  | .stop _ a => match cs.getD a default with
    | .row w e x => C.shaped ls (some w) e x
    | .scal e x => C.shaped ls Option.none e x
    | _ => throw s!"{C.g.out}: a stop of a parameter, the input or the readout"
  | .ein _ args => match args.map (cs.getD · default) with
    | [.row w e x, .param] => C.einRow ls args args[1]! w e x
    | [.param, .row w e x] => C.einRow ls args args[0]! w e x
    | [.sel f, .param] => C.einSel ls args args[1]! f
    | [.param, .sel f] => C.einSel ls args args[0]! f
    | _ => throw s!"{C.g.out}: a contraction outside the program"
  | .co _ fn args => C.co cs ls fn args
  | .red _ over a _ =>
    let mean := C.t.val n == .how .mean
    match cs.getD a default with
    | .row w e x =>
      if over.contains w && units C.ax (over.erase w) && units C.ax ls then
        let b ← TM.emit (Instr.moment e)
        pure (.scal (.mom b) (if mean then x else x + 1))
      else throw s!"{C.g.out}: a reduction not over the width"
    | .scal e x => if units C.ax over then C.shaped ls Option.none e x else throw s!"{C.g.out}: a reduction of a constant"
    | _ => throw s!"{C.g.out}: a reduction of a parameter, the input or the readout"
  | _ => throw s!"{C.g.out}: a node outside the program"

/-- Every node of the term, in order. -/
def nodes : TM (Array Cls) :=
  (List.range C.t.term.nodes.size).foldlM (fun cs n => do pure (cs.push (← C.node cs n))) #[]

/-- Add cotangents. -/
def Cot.plus : Cot → Cot → Except Refusal Cot
  | .zero, d => pure d
  | d, .zero => pure d
  | .row w e x, .row v d y => if w == v && x == y then pure (.row w (e.plus d) x) else throw "gradients of different gauges"
  | .scal e x, .scal d y => if x == y then pure (.scal (e.plus d) x) else throw "gradients of different gauges"
  | _, _ => throw "gradients of different shapes"

/-- The cotangent `n` (class `cl`, labels' row `w`) sends operand `a` (class `ca`) as `dy · e` at exponent `x`: a row
    or a constant, summed over the width as a moment where a row node sends to a constant. -/
def toward (cl ca : Cls) (e : Expr) (x : Rat) : TM Cot := match cl, ca with
  | .row .., .row v _ _ => pure (.row v e x)
  | .row .., .scal .. => do pure (.scal (.mom (← TM.emit (Instr.moment e))) (x + 1))
  | .scal .., .scal .. => pure (.scal e x)
  | _, _ => throw s!"{C.g.out}: a gradient outside the program"

/-- The partial of map `f` in operand `k` at operand rows `es`, as a factor of the cotangent `d`: its row and exponent. -/
def partialRow (cs : Array Cls) (args : List Nat) (f : Fn) (k : Nat) (d : Expr) (es : List (Expr × Rat)) :
    TM (Expr × Rat) := do
  match f, k, es with
  | .add, _, _ | .identity, _, _ => pure (d, 0)
  | .sub, 0, _ => pure (d, 0)
  | .sub, _, _ | .neg, _, _ => pure (.mul (.lit (-1)) d, 0)
  | .mul, 0, [_, (b, y)] => pure (d.times b, y)
  | .mul, _, [(a, x), _] => pure (d.times a, x)
  | .sq, _, [(a, x)] => pure (.mul d (.mul (.lit 2) a), x)
  | .relu, _, [(a, _)] => pure (.vjp .relu d a, 0)
  | .tanh, _, [(a, _)] => pure (.vjp .tanh d a, 0)
  | .silu, _, [(a, _)] => pure (.vjp .silu d a, 0)
  | .rsqrt, _, _ => do
    let (e, m) ← C.rsqrtArg cs (← get).prog.instrs args[0]!
    let r := Expr.map m e
    pure (.mul (.mul d (.lit (-1 / 2))) (.mul r (.mul r r)), 0)
  | _, _, _ => throw s!"{C.g.out}: no gradient of map {repr f}"

/-- Node `a` carries a cotangent the sweep tracks: a row or constant that is no leaf, or the readout. -/
def tracked (cs : Array Cls) (a : Nat) : Bool :=
  !(match C.t.nd a with | .leaf _ => true | _ => false) && match cs.getD a default with
    | .row .. | .scal .. | .ro .. => true
    | _ => false

/-- What node `n` with cotangent `dy` sends its operands; untracked operands (leaves, the selected input) get none. -/
def send (cs : Array Cls) (n : Nat) (dy : Cot) : TM (List (Nat × Cot)) := do
  let cl := cs.getD n default
  let fail : TM (List (Nat × Cot)) := throw s!"{C.g.out}: a gradient outside the program"
  match dy, C.t.nd n with
  | .zero, _ => pure []
  | .ro x, .co _ _ args => match args, args.map (cs.getD · default) with
    | [a, b], [.ro .., .scal _ y] | [b, a], [.scal _ y, .ro ..] =>
      if C.tracked cs b then throw s!"{C.g.out}: a readout factor that is not a leaf" else pure [(a, .ro (x + y))]
    | _, _ => fail
  | .row _ d xd, .co _ fn args | .scal d xd, .co _ fn args =>
    let some f := Fn.ofName fn | fail
    let es := args.map fun a => match cs.getD a default with
      | .row _ e x | .scal e x => (e, x)
      | _ => (.lit 0, 0)
    args.zipIdx.filterMapM fun (a, k) => do
      if !C.tracked cs a then return Option.none
      let (e, y) ← C.partialRow cs args f k d es
      pure (some (a, ← C.toward cl (cs.getD a default) e (xd + y)))
  | .row _ d xd, .ein _ args => args.filterMapM fun a => do
    if !C.tracked cs a then return Option.none
    let .row w _ _ := cs.getD a default | throw s!"{C.g.out}: a gradient outside the program"
    let q ← C.param
    let j ← TM.emit (Instr.mk (← TM.mat q) true (← TM.const q) d false)
    pure (some (a, .row w (.g j) (xd + (← sigma C.c C.g q) + 1/2)))
  | .ro xd, .ein _ args => args.filterMapM fun a => do
    if !C.tracked cs a then return Option.none
    match cs.getD a default, cl with
    | .row w _ _, .ro _ k _ _ => pure (some (a, .row w (.mul (.c k) .seed) (xd + (← sigma C.c C.g (← C.param)))))
    | _, _ => throw s!"{C.g.out}: a gradient outside the program"
  | .scal d xd, .red _ _ a _ =>
    if !C.tracked cs a then return []
    match cs.getD a default with
    | .row w _ _ => pure [(a, .row w d (if C.t.val n == .how .mean then xd - 1 else xd))]
    | .scal .. => pure [(a, .scal d xd)]
    | _ => fail
  | _, .stop .. | _, .input .. | _, .leaf _ => pure []
  | _, _ => fail

/-- Every node's cotangent from `dy` at the root, swept from the root down as `Valued.cotangents`. -/
def sweep (cs : Array Cls) (dy : Cot) : TM (Array Cot) :=
  let init := (Array.replicate C.t.term.nodes.size Cot.zero).set! C.t.term.root dy
  (List.range C.t.term.nodes.size).foldrM (fun n cots => do
    let out ← C.send cs n (cots.getD n .zero)
    out.foldlM (fun cots (a, d) => do
      pure (cots.set! a (← ((Cot.plus (cots.getD a .zero) d).mapError fun m => s!"{C.g.out}: {m}")))) cots) init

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

/-- The readout's gauge exponent: its init scale times its factor must make it the moment κ (1/n) Σ_j u_j x_j. -/
def readoutGauge : Rat := -1

/-- One op of the forward pass: its term's nodes; its output a row, the readout, or (reading the readout) its zero
    bias. -/
def fwdOp (c : Cert) (D : String) (j : Nat) (g : GOp) : TM Unit := do
  if g.stream.isSome || g.mapped || g.split || g.unit then throw s!"{g.out}: a stream, mapped, split or unit op"
  if g.sends.any (!·) then throw s!"{g.out}: a stopped gradient"
  if let some (_, o) := (← get).readout then
    if g.ins.contains o then
      if Protocol.str g.fields "kind" "" != "bias" || g.ins != [o] then throw s!"{g.out}: an op after the readout"
      if Protocol.str g.fields "law" "-" != "zero" then throw s!"{g.out}: a drawn readout bias"
      return
  let some t := termOf g | throw s!"{g.out}: no valued term"
  if !t.evaluable then throw s!"{g.out}: its term is outside the value semantics"
  if g.factor == some Option.none && (weights t).bind (·[t.term.root]?) != some 0 then
    throw s!"{g.out}: a free factor its base constant cannot carry off x*"
  let C : Ctx := ⟨c, g, t, axOf c g D t⟩
  let cs ← C.nodes
  modify fun s => { s with cls := s.cls ++ [(g.out, cs)] }
  match cs.getD t.term.root default with
  | .row _ e x =>
    if x != 0 then throw s!"{g.out}: a row off the O(1) gauge (n^{x})"
    modify fun s => { s with fw := s.fw ++ [(g.out, e)] }
  | .ro _ k e x =>
    if x != 0 then throw s!"{g.out}: a readout off the μP gauge (its value is not a moment)"
    if (← get).readout.isSome then throw s!"{g.out}: a second readout"
    let some q := g.param | throw s!"{g.out}: a readout without a parameter"
    if Protocol.str g.fields "kind" "" != "linear" || (size c g "pin").toOption != some 1 ||
        (size c g "pout").toOption != some 0 || (gauge c g q).toOption != some readoutGauge then
      throw s!"{g.out}: a readout whose fields disagree with its term"
    modify fun s => { s with readout := some (j, g.out) }
    TM.setReadout e k
  | _ => throw s!"{g.out}: its value is no row"

/-- One op of the backward pass, its output's gradient complete: its term swept from its output's gradient row (the
    readout's: the loss gradient), its inputs' cotangents added to their gradient rows. -/
def bwdOp (c : Cert) (D : String) (g : GOp) : TM Unit := do
  let s ← get
  let some cs := s.cls.lookup g.out | return
  let some t := termOf g | return
  let C : Ctx := ⟨c, g, t, axOf c g D t⟩
  let dy ← if s.readout.any (·.2 == g.out) then pure (Cot.ro (-readoutGauge))
    else match s.bw.lookup g.out, cs.getD t.term.root default with
      | some d, .row w _ _ => pure (Cot.row w d 0)
      | _, _ => return
  let cots ← C.sweep cs dy
  for n in List.range t.term.nodes.size do
    if let .input k _ := t.nd n then
      if let .row .. := cs.getD n default then
        match cots.getD n .zero, g.ins[k]? with
        | .zero, _ => pure ()
        | .row _ e 0, some u => TM.addBw u e
        | _, _ => throw s!"{g.out}: an input gradient off the O(1) gauge"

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

/-- A row's fields, compared by decidable equality. -/
def Row.key (r : Row) : String × Bool × Expr := (r.tensor, r.backward, r.expr)

/-- The compiled rows: each width tensor's forward row, then each gradient row. -/
def rowsOfT (s : TState) : List Row :=
  s.fw.map (fun (t, e) => Row.mk t false e) ++ s.bw.map fun (t, e) => Row.mk t true e

/-- The program of `c`'s init forward and backward passes at its point from its ops' valued terms, or why it is outside
    the class. -/
def compileTerm (c : Cert) : Except Refusal Prog := do
  if !c.streams.isEmpty then throw "a repeated block (stream)"
  if !decide (c.ops.map (·.out)).Nodup then throw "two ops with one output"
  if sharedParam c then throw "a parameter read by two ops"
  let _ ← lossLaw c
  let some D := widthDim c | throw "no width label"
  let ((), s) ← (go c D).run {}
  let ((), r) ← (go c D).run { prog := s.prog, replay := true }
  if !decide (r.prog.rows.map Row.key = (rowsOfT r).map Row.key) then throw "a replay with other rows"
  if !s.prog.wf then throw "an ill-formed program"
  pure s.prog
where
  go (c : Cert) (D : String) : TM Unit := do
    for (g, j) in c.ops.zipIdx do fwdOp c D j g
    let some (r, o) := (← get).readout | throw "no readout"
    if !(c.ops.filter (·.loss)).all fun l => l.out == o || l.ins == [o] then
      throw "a loss input other than the readout or its bias"
    modify fun s => if s.replay then s else { s with prog.forward := s.prog.instrs.length }
    for g in (c.ops.take (r + 1)).reverse do bwdOp c D g
    modify fun s => if s.replay then s else { s with prog.rows := rowsOfT s }

end TensorEngine.Core.Netsor
