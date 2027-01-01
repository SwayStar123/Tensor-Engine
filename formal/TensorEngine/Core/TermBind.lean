/- Each op's term checked against its executed kernel by a differential the core runs (`tensor_engine/term_witness.py`
   writes the certificate's `wit` lines; `vtBinding`, `progBinding`).

   Soundness statement. An op's valued term (`vt`) is bound when, at its witness: every label holds extent ≥ 2, a
   label on a dim the dim's one extent (distinct dims distinct extents) and a fixed label its literal, or one extent
   of its own, no dim's in the solve, where the term and program are natural in it (`Term.natural`: box operations
   only, reading no coordinate of it as a value). That the kernel computes the same at the literal (as at a dim's
   own sizes) and the literal's value rest on the trace; `Valued.eval`
   (`Core/TermEval`, Float) equals the executed output and `Valued.vjp` at the fixed `cotangent` equals each input's
   and the parameter's witnessed gradient (one with no autograd path: exactly zero), each entry finite and within
   `tol · max(m, tiny)`, `m` the largest witnessed magnitude of that tensor; the output, every gradient
   with a path and every input and parameter the term reads are nonzero and not constant; each factor leaf equals the
   op line's fused literal (`adUse`, `adFactor`), a free factor's the core's `freeLeaf`. Its scalar program (`prog`,
   read as a valued term by `ofProgram`) is bound under the same comparison, its extents (checked as the term's) and
   context leaves those of the `vt` nodes it shares (`pm`; a data-free move, checked within its instruction's class, or
   leaf is the `vt` node it shares), and its input floors holding of the witnessed inputs; its key visibility is the
   core's (`Cert.decideVisibles`, reported per normalised row: `row`), not a wire claim. A mask (in `vt` or `prog`) is −∞ in
   this Float evaluation only; `Num ℝ` and the proofs never see it. A fold is evaluated as its step, as run.py
   executes it (`evaluated`), and its stream must be its op's input on the op's own stream (`carried`): a bound fold
   claims one step's value and which input it carries, not the repetition (no count is on the wire) nor what its
   consumers decide from that structure (`Overlap.additive`, `Fold.decide`, `Term.through`).
   This is a finite differential at one point (class 2): not a proof that the term is the kernel. Free witness data
   the core does not tie: the values of buffer and table leaves and of draws (a term reading one is bound relative to
   those values), and `prog`'s labelling. `pm` is the emitter's node correspondence, trusted as witness data: the core
   checks extents, labels (one to one) and operands along it, and a wrong `pm` can only make the program evaluate
   another `vt` node's data, which the comparison with the kernel then judges. Residual:
   the witnessed values are Python's torch run (trace faithfulness), compared in floats. `tol` = 10⁻¹²: float64
   round-off at these extents is ~10⁻¹⁶ of the scale (largest seen on llama-dense and the model zoo: 6·10⁻¹⁶). -/
import TensorEngine.Core.CertData
import TensorEngine.Core.TermNatural

namespace TensorEngine.Core.TermBind

open Cert Term

def tol : Float := 1e-12
def tiny : Float := 2.2250738585072014e-308     -- the least positive normal double

/-- One op's witness: each tensor flat, row-major over its node's labels in wire order. -/
structure Witness where
  ve : List Nat                       -- each `vt` label's extent
  vl : List (Nat × Array Float)       -- (node, value) of `vt` context leaves
  pe : List Nat                       -- each `prog` label's extent
  pm : List (Option Nat)              -- per `prog` node, the `vt` node of the same term node
  xs : List (Option (Array Float))    -- each input (none: no term node reads it)
  w : Option (Array Float)
  y : Array Float
  dxs : List (Array Float)
  dw : Option (Array Float)
  du : List Bool                      -- per input, then the parameter: no autograd path to it

/-- A base64 digit's value. -/
def digit (c : Char) : Option Nat :=
  if 'A' ≤ c && c ≤ 'Z' then some (c.toNat - 'A'.toNat)
  else if 'a' ≤ c && c ≤ 'z' then some (c.toNat - 'a'.toNat + 26)
  else if '0' ≤ c && c ≤ '9' then some (c.toNat - '0'.toNat + 52)
  else if c == '+' then some 62 else if c == '/' then some 63 else none

/-- Padded base64 as bytes. -/
def unbase64 (s : String) : Except String ByteArray := do
  let cs := s.toList.reverse.dropWhile (· == '=') |>.reverse
  if s.length % 4 != 0 || s.length - cs.length > 2 then throw "malformed base64"
  let mut acc := 0
  let mut bits := 0
  let mut out := ByteArray.emptyWithCapacity (cs.length * 3 / 4)
  for c in cs do
    let some v := digit c | throw s!"a base64 digit {c}"
    acc := acc * 64 + v
    bits := bits + 6
    if 8 ≤ bits then
      bits := bits - 8
      out := out.push (acc / 2 ^ bits).toUInt8
      acc := acc % 2 ^ bits
  pure out

/-- A tensor: its float64 entries, big-endian, in base64 (`-`: none). -/
def tensor (s : String) : Except String (Array Float) := do
  if s == "-" then return #[]
  let b ← unbase64 s
  if b.size % 8 != 0 then throw "not a whole number of floats"
  let word := fun k => (List.range 8).foldl (fun (acc : UInt64) j => acc * 256 + (b.get! (8 * k + j)).toUInt64) 0
  pure ((Array.range (b.size / 8)).map (Float.ofBits ∘ word))

def items (s : String) : List String := if s == "-" then [] else s.splitOn ";"

def optTensor (s : String) : Except String (Option (Array Float)) :=
  if s == "_" then pure none else some <$> tensor s

def natOf (s : String) : Except String Nat := Core.Protocol.nat.run' [s]

/-- A `wit` line's fields (`term_witness.line`), every one required. -/
def Witness.parse (fields : List String) : Except String Witness := do
  let f := Rules.Protocol.parseFields fields
  let get := fun k => match f.lookup k with
    | some v => pure v
    | none => throw s!"no {k} field"
  pure { ve := ← (items (← get "ve")).mapM natOf,
         vl := ← (items (← get "vl")).mapM fun p => match p.splitOn ":" with
           | [n, v] => do pure (← natOf n, ← tensor v)
           | _ => throw "a malformed leaf",
         pe := ← (items (← get "pe")).mapM natOf,
         pm := ← (items (← get "pm")).mapM fun n => if n == "_" then pure none else some <$> natOf n,
         xs := ← (items (← get "x")).mapM optTensor, w := ← optTensor (← get "w"), y := ← tensor (← get "y"),
         dxs := ← (items (← get "dx")).mapM tensor, dw := ← optTensor (← get "dw"),
         du := ← (items (← get "du")).mapM fun b => match b with
           | "0" => pure false
           | "1" => pure true
           | _ => throw "a malformed du flag" }

/-- A `wit` line's witness, or the emitter's reason it has none (`why`). -/
def Witness.read (fields : List String) : Except String Witness :=
  match (Rules.Protocol.parseFields fields).lookup "why" with
  | some why => .error s!"no witness: {(Rules.Protocol.pctDecode why).toOption.getD why}"
  | none => (Witness.parse fields).mapError (s!"a malformed witness: {·}")

/-- Whether the witness has the shape the op line gives: an input and a gradient per input, a parameter and its
    gradient exactly where the op has one, a path flag per source. -/
def Witness.fits (w : Witness) (g : GOp) : Bool :=
  w.xs.length == g.encs.length && w.dxs.length == w.xs.length && w.w.isSome == g.param.isSome &&
    w.dw.isSome == g.param.isSome && w.du.length == w.xs.length + (if g.param.isSome then 1 else 0)

/-- The witness cotangent over `n` root entries in label order: the high 16 bits r of k 2654435761 mod 2^32 as
    (2 r + 1) / 2^16 - 1, exact in float64, never 0 (`term_witness.cotangent`). -/
def cotangent (n : Nat) : Array Float :=
  (Array.range n).map fun k => Float.ofNat (2 * (k * 2654435761 % 2 ^ 32 / 2 ^ 16) + 1) / 65536 - 1

/-- Each entry of `got` within `tol · max(m, tiny)` of `want`'s, every entry finite (NaN and ±∞, shared or not, never
    match: an infinite entry would make the tolerance infinite). -/
def close (got want : Array Float) : Bool :=
  let m := want.foldl (fun m v => if v.abs > m then v.abs else m) tiny
  got.size == want.size && (got ++ want).all (·.isFinite) && (got.zip want).all fun (g, v) => (g - v).abs ≤ tol * m

def anyNonzero (a : Array Float) : Bool := a.any (· != 0)

/-- Two entries differ. -/
def varies (a : Array Float) : Bool := (a[0]?).any fun v => a.any (· != v)

/-- A label's identity its witness extent must tell apart (`extentFault`): its dim, or a fixed label's literal where it
    is witnessed off it. -/
def key (t : Valued) (ext : Nat → Nat) (l : Nat) : Option String :=
  match (labelOf t.term l).extent with
  | .dim d => some s!"dim {d}"
  | .lit n => if (ext l : Int) != n then some s!"lit {n}" else none
  | _ => none

/-- Each keyed label's key and witness extent. -/
def keys (t : Valued) (ext : Nat → Nat) : List (String × Nat) :=
  (List.range t.term.labels.size).filterMap fun l => (key t ext l).map (·, ext l)

/-- Some key of `ks` at another extent than in `all`, or at one another key of `all` holds. -/
def clash (ks all : List (String × Nat)) : Bool :=
  ks.any fun (a, e) => all.any fun (b, f) => (a == b) != (e == f)

/-- Why the extents break the labels' own: two keys (`keys`: dims, moved literals) at one extent or one at two; a
    fixed label off its literal unless it may move (`moved`: its op's table has no padding row), its literal is at
    least 2 and its traced size (`base`), the term is natural in it (`Term.natural`) and no unmoved literal label of the
    term holds its extent. A moved literal's value then rests on the trace, as `base` does. -/
def extentFault (t : Valued) (ext : Nat → Nat) (moved : Bool) : Option String := Id.run do
  let ls := List.range t.term.labels.size
  if clash (keys t ext) (keys t ext) then return some "its extents do not tell its dims apart"
  for l in ls do
    let lab := labelOf t.term l
    match lab.extent with
    | .lit n =>
      if (ext l : Int) != n then
        if !moved || n < 2 || (lab.base : Int) != n || !natural t l then
          return some s!"a fixed label of extent {n} witnessed at {ext l}"
        if ls.any fun m => match (labelOf t.term m).extent with
            | .lit k => (ext m : Int) == k && ext m == ext l
            | _ => false then
          return some "a moved fixed label at another's extent"
    | _ => pure ()
  return none

/-- A fraction `a` or `a/b`. -/
def ratOf (s : String) : Option Rat :=
  match s.splitOn "/" with
  | [a] => a.toInt?.map fun n => (n : Rat)
  | [a, b] => do let n ← a.toInt?; let d ← b.toNat?; if d == 0 then none else some (mkRat n d)
  | _ => none

/-- The value op `i`'s free factor leaf must hold (`term_witness.free_leaf` runs the factor at it): (i + 3) / (i + 2),
    never 0 or 1 and distinct per op, so a term reading the factor at another power, or another op's, differs. -/
def freeLeaf (i : Nat) : Rat := mkRat (i + 3) (i + 2)

/-- Why a factor leaf of op `i`'s term `t` is not its bound value: the op line's fused literal (`adUse` with a
    parameter, else `adFactor`), or for a free factor the core's own `freeLeaf i`; every leaf of it that one value. -/
def factorFault (g : GOp) (i : Nat) (t : Valued) (leaf : Nat → Option (Array Float)) : Option String :=
  let key := if g.param.isSome then "adUse" else "adFactor"
  let factors := t.suppliedNodes.filter fun n => t.val n matches .factor
  let value := if g.factor == some none then some (freeLeaf i) else ratOf (Rules.Protocol.str g.fields key "-")
  if factors.isEmpty then none
  else match value with
    | none => some "a factor leaf the certificate does not bind"
    | some q => if factors.all fun n => (leaf n).any fun v => close v #[(ofRat q : Float)] then none
      else some "a factor leaf not its bound value"

/-- What one projection's evaluation reads of a witness: its label extents and context leaves by node. -/
structure Point where
  ext : List Nat
  leaf : Nat → Option (Array Float)
  hidden : Nat → Bool := fun _ => false     -- a leaf at −∞ everywhere (a mask): the core supplies it

/-- −∞, a mask's value on Float: Float evaluation only, never a `Num ℝ` value (`AdamLink` keeps masks out). -/
def negInf : Float := -1 / 0

/-- Why `t` at the witness differs from the kernel, none where every value is `close` and none is degenerate. -/
def mismatch (t : Valued) (w : Witness) (p : Point) : Option String := Id.run do
  if !t.evaluable then return some t.refusal
  if p.ext.length != t.term.labels.size then return some "an extent per label"
  let ext := fun l => p.ext.getD l 0
  let nodes := List.range t.term.nodes.size
  if nodes.any fun n => (t.labelsOf n).any (ext · < 2) then return some "a label of extent below 2"
  let size := fun n => (box ext (t.labelsOf n)).length
  let data := fun n => match t.nd n, t.val n with
    | .input i _, _ => w.xs.getD i none
    | _, .param => w.w
    | _, _ => if p.hidden n then some (Array.replicate (size n) negInf) else p.leaf n
  if (t.inputNodes ++ t.suppliedNodes ++ t.drawNodes).any fun n => (data n).all (·.size != size n) then
    return some "a witnessed tensor not over its node's box"
  if w.y.size != size t.term.root then return some "a witnessed output not over its box"
  if t.inputNodes.any fun n => match t.nd n with
      | .input i _ => w.xs.length ≤ i
      | _ => false then
    return some "an input node of no op input"
  let params := nodes.filter fun n => t.val n matches .param
  if !anyNonzero w.y || (t.inputNodes ++ params).any (fun n => !(data n).any varies) then
    return some "a degenerate witness"
  let read := fun n xs => ((data n).getD #[]).getD (flat ext (t.labelsOf n) xs) 0
  let inputNode := fun i => t.inputNodes.find? fun n => match t.nd n with
    | .input j _ => j == i
    | _ => false
  let env : Env Float := ⟨ext, fun i => (inputNode i).elim (fun _ => 0) read, read, read⟩
  let store := t.tabulate ext
  let load := t.lookup ext
  let vs := t.valuesWith env #[] store load
  if !close (vs.getD t.term.root #[]) w.y then return some "its output differs from its kernel's"
  let cs := t.cotangentsWith env #[] store load (load t.term.root (cotangent w.y.size))
  let table := fun n => store n (load n (cs.getD n #[]))
  -- a source with an autograd path has a nonzero gradient; one without, exactly zero
  let gradient := fun (k : Nat) (got want : Array Float) =>
    if w.du.getD k true then want.all (· == 0) && got.all (· == 0) else anyNonzero want && close got want
  for (dx, i) in w.dxs.zipIdx do
    if !gradient i ((inputNode i).elim (dx.map fun _ => 0) table) dx then
      return some s!"its input {i}'s gradient differs from its kernel's"
  match w.dw with
  | some dw =>
    if params.any (size · != dw.size) then return some "a parameter leaf not over the parameter's box"
    let got := params.foldl (fun acc n => (acc.zip (table n)).map fun (a, b) => a + b) (dw.map fun _ => 0)
    if !gradient w.dxs.length got dw then return some "its parameter's gradient differs from its kernel's"
  | none => if !params.isEmpty then return some "a parameter leaf with no witnessed parameter"
  return none

/-- Which `Term` moves a data-free move instruction stands for. The core reads such an instruction only by its class,
    operand and labels (`ScalarTerm.transfer`: `copy` and `radix` pass their operand's entries, `patch` its entries
    or zeros), so the class is its whole semantics: `copy` a pick, slice, gather or roll; `radix` a regrouping;
    `patch` a broadcast or a zero-padded window. -/
def standsFor : Scalar.Op → Action → Bool
  | .copy, .pick _ | .copy, .slice .. | .copy, .gather .. | .copy, .roll .. => true
  | .patch, .copy | .patch, .affine .. => true
  | .radix, .radix .. => true
  | _, _ => false

def renameSize (f : Nat → Option Nat) : Size → Option Size
  | .lit n => some (.lit n)
  | .dim d => some (.dim d)
  | .unknown => some .unknown
  | .axis l => (f l).map .axis
  | .round l q => (f l).map (.round · q)
  | .add a b => return .add (← renameSize f a) (← renameSize f b)
  | .mul a b => return .mul (← renameSize f a) (← renameSize f b)
  | .div a b => return .div (← renameSize f a) (← renameSize f b)

def renameIx (f : Nat → Option Nat) : Ix → Option Ix
  | .coord l => (f l).map .coord
  | .size l => (f l).map .size
  | .table data i => (renameIx f i).map (.table data)
  | .floor32 e q => (renameIx f e).map (.floor32 · q)
  | .bin op a b => return .bin op (← renameIx f a) (← renameIx f b)
  | .lit n => some (.lit n)

/-- A move's action with its labels renamed by `f` (none: one it cannot rename). -/
def renameAction (f : Nat → Option Nat) : Action → Option Action
  | .copy => some .copy
  | .pick k => some (.pick k)
  | .slice out a b c => return .slice (← f out) a b c
  | .gather out ids => return .gather (← f out) ids
  | .roll out shift tile => return .roll (← f out) (← renameSize f shift) tile
  | .affine w tap frames => return .affine (← f w) (← tap.mapM f) (← frames.mapM fun r =>
      return ⟨← renameSize f r.lo, ← renameSize f r.hi, ← renameSize f r.stride, ← renameSize f r.dilation,
        ← renameSize f r.kernel⟩)
  | .radix axes outs => return .radix (← axes.mapM f) (← outs.mapM f)
  | _ => none

/-- The program label each `vt` label stands for, read off the nodes they share (`pm`) label by label: none where a
    shared node's label counts differ or the pairing is not one to one. -/
def labelMap (p : Scalar.Program) (t : Valued) (pm : List (Option Nat)) : Option (List (Nat × Nat)) :=
  pm.zipIdx.foldlM (fun acc (m, n) => match m with
    | none => some acc
    | some m =>
      let ps := p.labels.getD n []
      let vs := t.labelsOf m
      if ps.length != vs.length then none
      else (vs.zip ps).foldlM (fun acc (v, q) => match acc.lookup v, acc.find? (·.2 == q) with
        | some q', _ => if q == q' then some acc else none
        | none, some _ => none
        | none, none => some ((v, q) :: acc)) acc) []

/-- The sign an index expression's every value has: an extent positive, a coordinate nonnegative. -/
def ixSign : Ix → Scalar.Sign
  | .size _ => Scalar.positive
  | .coord _ => { nn := true }
  | _ => {}

/-- Every flag of sign `s` is one of `known`'s. -/
def implied (s known : Scalar.Sign) : Bool :=
  (!s.nn || known.nn) && (!s.np || known.np) && (!s.pos || known.pos) && (!s.neg || known.neg)

/-- A scalar program as a valued term over `count` labels, each instruction the `Term` node it computes; a data-free
    move or leaf the `vt` node it shares (`pm`), renamed; a mask a leaf at −∞ (`Point.hidden`). -/
def ofProgram (p : Scalar.Program) (count : Nat) (t : Valued) (pm : List (Option Nat)) : Except String Valued := do
  let label : Label := { sort := .feature, base := 0, scale := 0, extent := .lit 0 }
  let some shared := labelMap p t pm | throw "its program's labels are not its term's"
  let toProgram := fun (v : Nat) => shared.lookup v
  let nodes : List (Node × Val) ← p.nodes.zipIdx.mapM fun (nd, i) => do
    let ls := p.labels.getD i []
    let a := nd.args.headD 0
    match nd.op with
    | .input k _ => pure (.input k ls, .none)
    | .param .. => pure (.leaf ls, .param)
    | .const q => pure (.leaf ls, .lit q)
    | .epsilon => pure (.leaf ls, .lit (1 / 2 ^ 52))     -- float64's: the witness runs in float64
    | .mask => pure (.leaf ls, .buffer)
    -- a table or predicate leaf: the `vt` node it shares, which computes it or reads its witnessed values; a
    -- predicate's sign only what its expression gives (`ixSign`)
    | .leaf sign _ => match (pm.getD i none).map fun m => (t.nd m, t.val m) with
      | some (.pred _ _, .pred e) =>
        if !implied sign (ixSign e) then throw "a predicate leaf's sign its expression does not give"
        match renameIx toProgram e with
        | some e => pure (.pred ls .other, .pred e)
        | none => throw "not evaluable: a leaf whose labels do not rename"
      | some (.leaf _, .lit q) => pure (.leaf ls, .lit q)
      | some (.leaf _, .buffer) | some (.leaf _, .factor) => pure (.leaf ls, .buffer)
      | _ => throw "not evaluable: a leaf no shared vt node computes or supplies"
    | .draw => pure (.draw ls, .none)
    -- its step, as `evaluated` reads the `vt` fold it shares, on that fold's step and stream (`carried` checks it)
    | .fold => match (pm.getD i none).map t.nd with
      | some (.fold _ va vs) =>
        if pm.getD a none == some va && pm.getD (nd.args.getD 1 0) none == some vs then
          pure (.co ls "identity" [a], .none)
        else throw "not evaluable: a fold on another step or stream than its vt fold's"
      | _ => throw "not evaluable: a fold sharing no vt fold"
    | .co fn => pure (.co ls fn nd.args, .none)
    | .sharedMul => pure (.co ls "mul" nd.args, .none)
    | .ein => pure (.ein ls nd.args, .none)
    | .stop => pure (.stop ls a, .none)
    | .red how axes _ _ 1 _ => match how with
      | "sum" => pure (.red ls axes a true, .how .sum)
      | "mean" => pure (.red ls axes a false, .how .mean)
      | "max" => pure (.red ls axes a false, .how .max)
      | _ => throw s!"not evaluable: red {how}"
    | .relation op i j 0 0 => match op with
      | "=" => pure (.pred ls .other, .pred (.bin .eq (.coord i) (.coord j)))
      | "<=" => pure (.pred ls .other, .pred (.bin .le (.coord i) (.coord j)))
      | _ => throw s!"not evaluable: rel {op}"
    | op => match (pm.getD i none).map fun m => (m, t.nd m) with
      | some (m, .move _ [(va, axes, act)]) =>
        if !standsFor op act then throw "not evaluable: a move outside its instruction's class"
        if pm.getD a none != some va then throw "not evaluable: a move on another operand"
        match axes.mapM toProgram, renameAction toProgram act with
        | some axes, some act => pure (.move ls [(a, axes, act)], t.val m)
        | _, _ => throw "not evaluable: a move whose labels do not rename"
      | _ => throw "not evaluable: an instruction with no value data"
  if nodes.isEmpty then throw "not evaluable: no node"
  pure ⟨⟨Array.replicate count label, (nodes.map (·.1)).toArray, nodes.length - 1, []⟩, (nodes.map (·.2)).toArray⟩

/-- Whether input value `v` is within range `r` (a floor, a ceiling, integer bounds). -/
def within (r : Scalar.Range) (v : Float) : Bool :=
  (!r.sign.pos || v > 0) && (!r.sign.nn || v ≥ 0) && (!r.sign.np || v ≤ 0) &&
    r.bounds.all fun (a, b) => Float.ofInt a ≤ v && v ≤ Float.ofInt b

/-- Why its program's input floors are not bound, none where every witnessed input keeps them. -/
def floorFault (p : Scalar.Program) (w : Witness) : Option String :=
  if p.nodes.any fun nd => match nd.op with
      | .input k r => !((w.xs.getD k none).getD #[]).all (within r)
      | _ => false then some "an input floor the witnessed input breaks"
  else none

/-- Whether ops `g` and `h` run one kernel as far as the certificate tells: one kind, term, program, input encodings,
    fixed factor, padding and fused literals (`adUse`, `adFactor`), all a binding check but `foldFault` reads. A free
    factor is bound per op (`freeLeaf`), so never shared. Agreement past these is the trace's claim. -/
def sameKernel (g h : GOp) : Bool :=
  let f := fun (g : GOp) => (g.prog, g.encs, g.param.isSome, g.factor,
    ["kind", "vt", "adUse", "adFactor", "pad"].map (Rules.Protocol.str g.fields · "-"))
  g.factor != some none && f g == f h

/-- `ws` with op `k`'s own witness line (`fields`) read in: two lines for one op are refused. -/
def readOwn (ws : Array (Except String Witness)) (k : Nat) (fields : List String) : Array (Except String Witness) :=
  match ws[k]? with
  | some (.error "no witness") => ws.set! k (Witness.read fields)
  | some _ => ws.set! k (.error "two witnesses")
  | none => ws

/-- Each op's witness by index, or why it has none (`wit` lines among the bound ones; `emit` puts them in a
    derivation's first solve), and the shares it admits: `wit i as=j` gives op `i` an earlier op `j`'s where they run
    one kernel (`sameKernel`). -/
def witnessTable (c : Cert) : Array (Except String Witness) × List (Nat × Nat) :=
  let (ws, shared) := c.graph.foldl (fun (acc, shared) l => match (l.splitOn " ").filter (!·.isEmpty) with
    | "wit" :: i :: fs => match i.toNat?, fs with
      | some k, [a] => match (a.dropPrefix? "as=").bind (·.toString.toNat?) with
        | some j => (acc, (k, j) :: shared)
        | none => (readOwn acc k fs, shared)
      | some k, _ => (readOwn acc k fs, shared)
      | none, _ => (acc, shared)
    | _ => (acc, shared)) (Array.replicate c.ops.length (.error "no witness"), [])
  let valid := fun (k j : Nat) => match (ws[k]? : Option (Except String Witness)), c.ops[k]?, c.ops[j]? with
    | some (.error e), some g, some h =>
      e == "no witness" && j < k && sameKernel g h && (shared.filter (·.1 == k)).length == 1
    | _, _, _ => false
  (ws.mapIdx fun k w => match shared.lookup k with
    | none => w
    | some j => if valid k j then ws.getD j (.error "no witness") else .error "a witness shared amiss",
   shared.filter fun (k, j) => valid k j)

/-- Each op's witness by index, or why it has none (`witnessTable`). -/
def witnesses (c : Cert) : Array (Except String Witness) := (witnessTable c).1

/-- Its valued term (`vt`), none without one. -/
def vtTerm (g : GOp) : Option (Except String Valued) :=
  match Rules.Protocol.str g.fields "vt" "-" with
  | "-" => none
  | s => some do
    match Core.Protocol.tokens (← Rules.Protocol.pctDecode s) with
    | "term" :: ts => match Valued.parseDims.run ts with
      | .ok ((t, _), []) => pure t
      | _ => throw "a malformed valued term"
    | _ => throw "a malformed valued term"

/-- The witness of op `i` with a term, fitting its op line, and its term. -/
def witnessed (g : GOp) (i : Nat) (ws : Array (Except String Witness)) : Except String (Valued × Witness) := do
  let t ← (vtTerm g).getD (.error "no valued term")
  let w ← ws.getD i (.error "no witness")
  if !w.fits g then throw "a witness not of its op's inputs and parameter"
  pure (t, w)

/-- The `vt` context leaf of node `n`. -/
def vtLeaf (w : Witness) (n : Nat) : Option (Array Float) := (w.vl.find? (·.1 == n)).map (·.2)

/-- `t` as the Float evaluation reads it: each mask a leaf the core gives −∞ (`Point.hidden`), each fold its step
    (`co identity`: run.py's value; its stream and repetition count are scaling data, not value). -/
def evaluated (t : Valued) : Valued :=
  let hide := fun n => (t.nd n) matches .masked
  { term := { t.term with nodes := t.term.nodes.map fun
      | .masked => .leaf []
      | .fold ls a _ => .co ls "identity" [a]
      | nd => nd },
    vals := (Array.range t.term.nodes.size).map fun n => if hide n then .buffer else t.val n }

/-- The op input that op `g`'s stream carries in (its `in` and `stream`, and its producers'): the one input made on
    `g`'s own stream; for the op starting the stream (its stream its own output), its one input. -/
def carried (c : Cert) (g : GOp) : Option Nat := do
  let s ← g.stream
  let ins := g.ins.take g.arity
  if s == g.out then
    if ins.length == 1 then return 0 else none
  let [k] := (List.range ins.length).filter fun k =>
    (c.ops.find? (·.out == ins.getD k "")).any (·.stream == some s) | none
  return k

/-- Why a fold of `t` does not carry op `g`'s stream: its stream is not the input `carried` names, over its labels. -/
def foldFault (c : Cert) (g : GOp) (t : Valued) : Option String :=
  let folds := (List.range t.term.nodes.size).filterMap fun n => match t.nd n with
    | .fold ls _ s => some (ls, s)
    | _ => none
  if folds.all fun (ls, s) => match t.nd s with
      | .input k xs => xs == ls && carried c g == some k
      | _ => false then none
  else some "a fold not carrying its op's stream input"

/-- Every witnessed op's dims' witness extents (the witness runs twice, `term_witness.witnesses`, so a dim may hold
    two). -/
def dimExtents (c : Cert) (ws : Array (Except String Witness)) : List Nat :=
  c.ops.zipIdx.flatMap fun (g, i) => match witnessed g i ws with
    | .ok (t, w) => (keys t (w.ve.getD · 0)).filterMap fun (k, e) => if k.startsWith "dim " then some e else none
    | .error _ => []

/-- Why op `g`'s witness extents break its term's labels (`extentFault`), or a moved literal of it holds an extent some
    dim holds in the solve (`dimExtents`): no scaling dim stands in for a moved literal. -/
def extents (g : GOp) (t : Valued) (w : Witness) (dims : List Nat) : Option String :=
  let ext := (w.ve.getD · 0)
  (extentFault t ext (Rules.Protocol.str g.fields "pad" "0" == "0")).orElse fun _ =>
    if (keys t ext).any fun (k, e) => k.startsWith "lit " && dims.contains e then
      some "a moved fixed label at a dim's extent in the solve"
    else none

/-- Why a moved literal (`keys`) is not natural in the program too: each program label at a moved extent, or at a
    multiple of one (a packed label), is the program label of a moved term label (`labelMap`) at that extent, and the
    program, read as a term (`ofProgram`), is natural in it. -/
def movedFault (p : Scalar.Program) (t : Valued) (w : Witness) : Option String := do
  let moved := (List.range t.term.labels.size).filter fun l => (key t (w.ve.getD · 0) l).any (·.startsWith "lit ")
  if moved.isEmpty then none
  let ms := moved.map (w.ve.getD · 0)
  let shared := (labelMap p t w.pm).getD []
  let q := (ofProgram p w.pe.length t w.pm).toOption
  let images := moved.filterMap fun l => shared.find? (·.1 == l) |>.map (·.2)
  let packed := (List.range w.pe.length).filter fun k => ms.any fun m => w.pe.getD k 0 % m == 0
  if packed.all fun k => images.contains k && ms.contains (w.pe.getD k 0) && q.any (natural · k) then none
  else some "a moved fixed label its program reads off its box"

/-- Each op's binding verdict (`compute`) for the ops `has` holds of, an op sharing an earlier op's witness
    (`witnessTable`) reading that op's verdict and its own `foldFault`, the one check reading more than `sameKernel`. -/
def bindAll (c : Cert) (has : GOp → Bool) (compute : GOp → Nat → Option String) : List (Nat × Option String) :=
  let shared := (witnessTable c).2
  (c.ops.zipIdx.foldl (fun (done : List (Nat × Option String)) (g, i) => if !has g then done else
    let own := fun _ : Unit => compute g i
    let r := match (shared.lookup i).bind (fun j => done.lookup j), vtTerm g with
      | some prev, some (Except.ok t) => prev.orElse fun _ => foldFault c g t
      | _, _ => own ()
    (i, r) :: done) []).reverse

/-- Per op with a valued term (`vt`): none where its witness binds it, else why not. The witnesses sit in a
    derivation's first solve's certificate only: on a later solve every op reads `no witness`. -/
def vtBinding (c : Cert) : List (Nat × Option String) :=
  let ws := witnesses c
  let all := dimExtents c ws
  bindAll c (fun g => (vtTerm g).isSome) fun g i => (match witnessed g i ws with
    | .error e => some e
    | .ok (t, w) => (extents g t w all).orElse fun _ =>
      (factorFault g i t (vtLeaf w)).orElse fun _ => (foldFault c g t).orElse fun _ =>
      mismatch (evaluated t) w ⟨w.ve, vtLeaf w, fun n => (t.nd n) matches .masked⟩)

/-- Why the program's extents are not those of the `vt` nodes it shares (`pm`): the same labels' extents, or the same
    box where one holds a packed label. -/
def sharedFault (p : Scalar.Program) (t : Valued) (w : Witness) : Option String :=
  if w.pm.length != p.nodes.length then some "not a shared node per program node"
  else if (w.pm.zipIdx.all fun (m, n) => m.all fun m =>
      let a := (p.labels.getD n []).map (w.pe.getD · 0)
      let b := (t.labelsOf m).map (w.ve.getD · 0)
      if a.length == b.length then a == b else a.foldl (· * ·) 1 == b.foldl (· * ·) 1) then none
  else some "its program's extents are not its term's"

/-- Per op with a scalar program (`prog`): none where its witness binds it, else why not; from the first solve's
    certificate only, as `vtBinding`. -/
def progBinding (c : Cert) : List (Nat × Option String) :=
  let ws := witnesses c
  let all := dimExtents c ws
  bindAll c (fun g => g.term.isSome) fun g i => (match g.term with
  | none => some "no program"
  | some (p, _) => match witnessed g i ws with
    | .error e => some e
    | .ok (t, w) => (floorFault p w).orElse fun _ => (extents g t w all).orElse fun _ =>
      (sharedFault p t w).orElse fun _ => (movedFault p t w).orElse fun _ =>
      let leaf := fun n => (w.pm.getD n none).bind (vtLeaf w)
      let hidden := fun n => (p.nodes[n]?).any (·.op matches .mask)
      match ofProgram p w.pe.length t w.pm with
      | .error e => some e
      | .ok q => (factorFault g i t (vtLeaf w)).orElse fun _ => (foldFault c g t).orElse fun _ =>
        mismatch q w ⟨w.pe, leaf, hidden⟩)

/-- What a witness binds of an op: its output, inputs and their encodings, kind and the term and program it checks. -/
def bindKey (g : GOp) : String × List String × List String × String × Option String × String :=
  (g.out, g.ins, g.encs, Rules.Protocol.str g.fields "kind" "", g.prog, Rules.Protocol.str g.fields "vt" "-")

/-- `c` reading `first`'s witnesses where it has none of its own and the same ops as far as a witness binds them
    (`bindKey`; the solves of one derivation differ in their axis's sizes only): a derivation's witnesses are emitted
    once, in its first solve. A shared witness ties each term to its kernel at the witness's extents only; nothing of
    the later solve's sizes (`vd`, its axis's fields), which no witness reads. -/
def sharing (c : Cert) (first : Option Cert) : Cert :=
  let wits := fun (d : Cert) => d.graph.filter (·.startsWith "wit ")
  match first with
  | some d => if wits c == [] && c.ops.map bindKey == d.ops.map bindKey then { c with graph := c.graph ++ wits d }
    else c
  | none => c

/-- Per op whose program normalises a row (`Scalar.normalized`): none where the core reads its keys visible
    (`Cert.decideVisibles`), else why not; a diagnostic (`term_witness.bindings`), no check reads it. -/
def rowVisibility (c : Cert) : List (Nat × Option String) :=
  c.ops.zipIdx.filterMap fun (g, i) => g.term.bind fun (p, _) =>
    (Scalar.normalized p.nodes.toArray p.labels).map fun _ => (i, g.hidden)

/-- The `term-bind` request's reply for its last solve (solves separated as in `Chain.answer`, the first's witnesses
    shared: `sharing`): a line per bound projection, `vt|prog <op> ok` or its reason, then `row <op> ok` or why its
    keys may be hidden. -/
def answer (text : String) : Except String String := do
  let blocks := text.splitOn "\nsolve\n"
  let c ← Cert.parse (blocks.getLastD "")
  let first ← if blocks.length > 1 then some <$> Cert.parse (blocks.headD "") else pure none
  let c := sharing c first
  let line := fun (key : String) ((i, r) : Nat × Option String) => s!"{key} {i} {r.getD "ok"}"
  pure ("\n".intercalate ((vtBinding c).map (line "vt") ++ (progBinding c).map (line "prog") ++
    (rowVisibility c).map (line "row")))

end TensorEngine.Core.TermBind
