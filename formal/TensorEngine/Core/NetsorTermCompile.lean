/- A certificate's init forward and backward passes compiled at x* from each op's valued term (`vt`, trusted like `law`:
   `Core/TermEval`'s term of the op) to a NETSOR⊤+ program: one recursion over the term's nodes per op forward, one
   reverse sweep per op backward mirroring `Valued.cotangents`. A node compiles to a row over the program's width (its
   value n^x times an `Expr` at its width coordinate), a constant (n^x times an `Expr`), a parameter leaf a contraction
   reads, a fixed family of scalars, the selected input or the readout; anything else is refused with a reason.
   The exponent x tracks the powers of n a node's value carries apart from its row (init scales, factors, sums
   over the width); every row the program keeps carries none. The passes run twice: once adding the program's
   entries as they are met (`Entries.build`), then reading them from the built program alone (`Entries.lookup`),
   which the proofs read; the program's shape checks
   (`Prog.shaped`, `Prog.steps`) follow. Trusted op fields besides the term: `law` (a parameter's start: `zero`,
   `const`, `gaussian` an i.i.d. zero-mean draw, else `undrawn`), `vd` (each term label's size), and `lossLaw`,
   `lossDim` (`lossLaw`), `vs` (replay shape factors) and `vl` (physical layouts of inputs).
   Proofs: `Proofs/Core/NetsorProg.lean`,
   `NetsorTerm{Sound,Fwd,Bwd,Passes}.lean`. -/
import TensorEngine.Core.NetsorIntern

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

/-- Unprojected sizes in label order. A dimension in the term must have the corresponding
    registered binding, not merely a monomial of the same growth. -/
def labelSizes (g : GOp) (t : Valued) : Array (Option Exp) :=
  ((Protocol.str g.fields "vd" "-").splitOn ";").toArray.mapIdx fun i s => do
    let (d, e) ← boundSize s
    if let .dim name := (labelOf t.term i).extent then
      guard (d.isSome && d == (Protocol.pctDecode name).toOption)
    return e

/-- Exact product of a positive literal and registered dimension symbols, not just a growth rate. -/
abbrev PackSize := Nat × List String

def packProduct (atom : String → Option (Nat ⊕ String)) (s : String) : Option PackSize :=
  (s.splitOn ";").foldlM (fun (n, ds) a => do
    match ← atom a with
    | .inl k => guard (k > 0) *> pure (n * k, ds)
    | .inr d => pure (n, d :: ds)) (1, [])

/-- A physical extent atom: a literal or a dimension, using its literal extent if globally fixed. -/
def physicalAtom (s : String) : Option (Nat ⊕ String) := do
  if s.startsWith "#" then return .inl (← (s.drop 1).toString.toNat?)
  let (some d, e) ← boundSize s | none
  if e.isEmpty then
    if let some k := (s.splitOn "~").getLast?.bind String.toNat? then return .inl k
  return .inr d

/-- An unpacked digit by its index in the valued term. A unit digit must actually be singleton. -/
def digitAtom (t : Valued) (s : String) : Option (Nat ⊕ String) := do
  let lab ← t.term.labels[← s.toNat?]?
  match lab.sort, lab.extent with
  | .feature, .dim d => return .inr (← (Protocol.pctDecode d).toOption)
  | .feature, .lit k => return .inl k.toNat
  | _, .lit 1 => return .inl 1
  | _, _ => none

/-- Physical label and its logical factorization before and after unpacking (`vp`). -/
def packedSizes (g : GOp) (t : Valued) : List (String × Option PackSize × Option PackSize) :=
  let packs := Protocol.str g.fields "vp" "_"
  if packs == "-" then [] else (packs.splitOn "|").map fun entry =>
    match entry.splitOn ">" with
    | [name, physical, digits] =>
      ((Protocol.pctDecode name).toOption.getD name, packProduct physicalAtom physical,
        packProduct (digitAtom t) digits)
    | _ => ("?", none, none)

def packFault (name : String) (physical digits : Option PackSize) : Option Refusal :=
  match physical, digits with
  | some a, some b => if a = b then none else some s!"{name}: packed extent differs from its factors"
  | _, _ => some s!"{name}: unknown packed extent or factor"

/-- The selected example and position (`unit`), the growing feature dimension (`width`),
    a selected input or loss feature (`fixed`), or an internal finite family of scalars (`band`). -/
inductive Ax
  | unit | width | fixed | band
deriving DecidableEq, Repr

/-- Select a candidate width from rate-one feature dimensions. Only `widthOnly` checks the other sizes. -/
def widthDim (c : Cert) : Option String :=
  c.ops.findSome? fun g => (termOf g).bind fun t =>
    let sizes := labelSizes g t
    (List.range t.term.labels.size).findSome? fun l =>
      let lab := labelOf t.term l
      match lab.sort, lab.extent, sizes.getD l none with
      | .feature, .dim d, some e => if Structure.rate c.weights e == 1 then some d else none
      | _, _, _ => none

/-- The reference count is exact for a label fixed on this solve. -/
def countOf (t : Valued) (l : Nat) := (labelOf t.term l).base

/-- Reserve only the loss output coordinates and actual external-input axes.
    A graph input on one label cannot reclassify another input's label. -/
def boundary (made : String → Bool) (terminal : Bool) (g : GOp) (t : Valued) : Array Bool :=
  let mark := fun (a : Array Bool) (ls : List Nat) => ls.foldl (fun b l => b.setIfInBounds l true) a
  let a := Array.replicate t.term.labels.size false
  let a := if terminal then mark a (t.labelsOf t.term.root) else a
  let ins := g.ins.toArray
  t.term.nodes.foldl (fun a nd => match nd with
    | .input k ls => if ins[k]?.any (!made ·) then mark a ls else a
    | _ => a) a

abbrev Axes := GOp → Valued → Prepared (Nat → Option Ax)

/-- Compute the boundary flags and the label table once per term. The prepared
    wrapper prevents partial application from rebuilding the table at each query. -/
def labelTable (c : Cert) (D : String) (made frontier : String → Bool) (g : GOp) (t : Valued) :
    Prepared (Nat → Option Ax) :=
  let edges := boundary made (g.loss || frontier g.out) g t
  let sizes := labelSizes g t
  let roles := t.term.labels.mapIdx fun l lab =>
    let edge := edges[l]?.getD false
    let r := (sizes.getD l none).map (Structure.rate c.weights)
    match lab.sort, lab.extent with
    | .batch, _ | .position, _ => if r = some 0 then some Ax.unit else none
    | .feature, .dim d =>
      if r = some 0 then some (if edge then .fixed else .band)
      else if d = D ∧ r = some 1 then some .width else none
    | .feature, .lit d => if d == (lab.base : Int) && r == some 0 && !edge then some .band else none
    | _, _ => none
  ⟨fun l => roles[l]?.getD none⟩

/-- All input-boundary and loss-frontier queries in the two sweeps share these indices. -/
def axes (c : Cert) (D : String) : Prepared Axes :=
  let made := members (c.ops.map GOp.out)
  let frontier := members ((c.ops.filter GOp.loss).flatMap GOp.ins)
  ⟨labelTable c D made frontier⟩

abbrev axOf (c : Cert) (g : GOp) (D : String) (t : Valued) := ((axes c D).read g t).read

/-- All optional exponent fields of `OpInfo` except the shape product `over` below.
    In the rule protocol `_` means no declaration, not an unknown count as in `vd`. -/
def replayCounts (op : OpInfo) : List (String × Exp) :=
  [("positions", op.positions), ("action positions", op.actionPositions),
   ("backward action positions", op.backwardActionPositions), ("depth", op.depth),
   ("stack depth", op.stackDepth), ("keys", op.keys), ("queries", op.queries), ("group", op.group),
   ("size", op.size), ("top", op.top), ("rows", op.rows), ("block", op.block), ("targets", op.targets),
   ("kernel", op.kernel), ("support", op.support), ("support over", op.supportOver),
   ("routed output", op.routedOutput), ("read share", op.readShare), ("mean collision", op.meanCollision),
   ("hidden diagonal", op.hiddenDiagonal), ("memory", op.memory), ("copy axis", op.copyAxisSize),
   ("defect", op.defect)].filterMap fun (name, e) => e.map (name, ·)

/-- A shape can grow only by its factors that are the program width. Check every
    binding before summing rates; opposite rates on distinct factors cannot cancel. -/
def shapeRate (c : Cert) (width : Option String) (shape : String) : Option Rat := do
  if shape == "-" then return 0
  (shape.splitOn ";").foldlM (fun r s => do
    let (d, e) ← boundSize s
    let q := Structure.rate c.weights e
    guard (q == 0 || q == 1 && d.isSome && d == width)
    return r + q) 0

/-- Projected tensor and parameter sizes and reduction domain, paired with the rates of
    their original factors (`vs`). Only a width reduction can have a growing `over`. -/
def replayShapes (c : Cert) (D : String) (g : GOp) (t : Valued) (op : OpInfo)
    (ax : Nat → Option Ax) : List (String × Exp × Option Rat) :=
  let w := fun l => ax l == some .width
  let width := if (List.range t.term.labels.size).any w then (Protocol.pctDecode D).toOption else none
  let reduces := t.term.nodes.any fun n => match n with
    | .red _ over .. => over.any w
    | _ => false
  let shapes := (Protocol.str g.fields "vs" "_").splitOn "|" |>.toArray
  let fields := [("fan-in", op.paramFanIn, width), ("fan-out", op.paramFanOut, width),
    ("output", op.outputSize, width), ("over", op.over.getD [], if reduces then width else none)] ++
    op.inputSizes.mapIdx (fun i e => (s!"input {i}", e, width)) ++
    op.inFeatures.mapIdx (fun i e => (s!"input feature {i}", e.getD [], width))
  fields.mapIdx fun i (name, e, dim) => (name, e, shapes[i]?.bind (shapeRate c dim))

def sizeFault (name : String) (r : Option Rat) (expected : Rat := 0) : Option Refusal :=
  match r with
  | none => some s!"{name}: unknown size"
  | some q => if q == expected then none else some s!"{name} grows at rate {q}, expected {expected}"

def labelName (lab : Label) : String :=
  match lab.sort, lab.extent with
  | .feature, .dim d => s!"feature {d}"
  | .feature, _ => "feature"
  | .batch, _ => "batch"
  | .position, _ => "position"
  | .key, _ => "key"
  | .entries, _ => "entries"

/-- The box sums in `Valued.send` for tensor cotangents. Like a leaf, a
    scalar reduction of a literal sends nothing to any tensor input. The
    reduction's own axes are still checked by `sumAxes`. -/
def scatterAxes (t : Valued) (domain args : List Nat) : List Nat :=
  args.flatMap fun a =>
    let missing := domain.filter fun l => !(t.labelsOf a).contains l
    match t.nd a with
    | .leaf _ => []
    | .red [] _ b _ => match t.nd b, t.val b with
      | .leaf _, .lit _ => []
      | _, _ => missing
    | _ => missing

/-- All labels summed by a value or its tensor VJP, including reverse broadcasts. -/
def sumAxes (t : Valued) : Node → List Nat
  | .red _ over .. => over
  | .ein ls args =>
    let over := t.summed ls args
    over ++ scatterAxes t (ls ++ over) args
  | .co ls _ args => scatterAxes t ls args
  | _ => []

/-- A fixed growth rate does not establish a singleton summation domain.
    A one-position program cannot sum over other examples or positions. -/
def sumFault (out : String) (t : Valued) (nd : Node) : Option Refusal :=
  (sumAxes t nd).findSome? fun l =>
    let lab := labelOf t.term l
    match lab.sort with
    | .batch | .position =>
      if lab.extent = .lit 1 then none
      else some s!"{out}: a sum over {labelName lab} label {l} without a proved singleton extent"
    | _ => none

/-- Check every label, including reduction domains, not just the coordinates surviving at the root. -/
def opSizeFault (c : Cert) (D : String) (plan : Axes) (g : GOp) : Option Refusal :=
  match termOf g with
  | none => some s!"{g.out}: no valued term"
  | some t =>
    let sizes := labelSizes g t
    let ax := (plan g t).read
    ((packedSizes g t).findSome? fun (name, a, b) => packFault s!"{g.out}: {name}" a b) <|>
    ((List.range t.term.labels.size).findSome? fun l =>
      sizeFault s!"{g.out}: {labelName (labelOf t.term l)} label {l}"
        ((sizes.getD l none).map (Structure.rate c.weights)) (if ax l == some .width then 1 else 0)) <|>
    t.term.nodes.toList.findSome? (sumFault g.out t) <|>
    match Protocol.opInfo g.fields with
    | .error why => some s!"{g.out}: unknown replay counts: {why}"
    | .ok op =>
      ((replayCounts op).findSome? fun (name, e) => sizeFault s!"{g.out}: {name}" (along c e)) <|>
      (replayShapes c D g t op ax).findSome? fun (name, e, expected) =>
        match expected with
        | none => some s!"{g.out}: unknown or inconsistent {name} shape"
        | some r => sizeFault s!"{g.out}: {name}" (along c e) r

/-- First obstruction to a width limit on this ray. Check the actual loop sizes before the
    earliest-layer rule projections, and each count source separately before any products. -/
def widthOnly (c : Cert) (D : String) : Option Refusal :=
  (c.streams.findSome? fun b => sizeFault s!"{b.start} loop"
    ((rawMono b.loop).toOption.map (Structure.rate c.weights))) <|>
  (match c.counts with
    | none => some "unknown graph counts"
    | some counts => counts.findSome? fun (name, e) => sizeFault name (e.map (Structure.rate c.weights))) <|>
  c.ops.findSome? (opSizeFault c D (axes c D).read)

/-- The one label of `ls` with role `r`, the rest units. -/
def oneOf (ax : Nat → Option Ax) (r : Ax) (ls : List Nat) : Option Nat :=
  match ls.filter (ax · != some .unit) with
  | [w] => if ax w == some r then some w else none
  | _ => none

def units (ax : Nat → Option Ax) (ls : List Nat) : Bool := ls.all (ax · == some .unit)

/-- A row or scalar carries an expression and a power of n. A finite family (`band`)
    carries one scalar per coordinate. Only the loss readout (`ro`) seeds the reverse pass.
    The other classes describe a parameter leaf or the selected external input. -/
inductive Cls
  | row (w : Nat) (e : Expr) (x : Rat)
  | scal (e : Expr) (x : Rat)
  | param
  | sel (f : Nat)
  | ro (o k : Nat) (e : Expr) (x : Rat)
  | band (o : Nat) (es : Array Expr) (x : Rat)
deriving Inhabited, Repr

/-- A cotangent of the corresponding shape and gauge. The loss readout uses
    the loss gradient at its fixed coordinate instead of a stored expression. -/
inductive Cot
  | zero
  | row (w : Nat) (e : Expr) (x : Rat)
  | scal (e : Expr) (x : Rat)
  | ro (x : Rat)
  | band (o : Nat) (es : Array Expr) (x : Rat)
deriving Inhabited, Repr

/-- Op boundaries distinguish width rows from finite scalar families. A family's
    cotangent is stored divided by n, like the loss gradient in the seed. -/
inductive Port
  | row (e : Expr)
  | band (es : Array Expr)
deriving Inhabited

abbrev Wires := List (String × Port)

def Port.row? : Port → Option Expr
  | .row e => some e
  | _ => none

/-- Accumulate a tensor contribution. A mismatched shape or cardinality is not a sum. -/
def Port.plus : Option Port → Port → Option Port
  | none, e => some e
  | some (.row d), .row e => some (.row (.add d e))
  | some (.band ds), .band es =>
    if ds.size == es.size then some (.band (ds.zipWith Expr.add es)) else none
  | _, _ => none

def Expr.scalarStep (e : Expr) (l r : Bool) : Bool := match e with
  | .v _ | .g _ | .seed => false
  | _ => l && r

/-- Coordinate independence at fixed moment registers. -/
def Expr.scalar := Expr.fold true scalarStep

def Port.coordinates : Port → List Expr
  | .row _ => []
  | .band es => es.toList

/-- One memo per pass, shared by every finite coordinate and every map prefix. -/
def scalarPorts (w : Wires) : Bool :=
  (Expr.batch true Expr.scalarStep id (fun _ x => x) (w.flatMap (·.2.coordinates))).all id

/-- Where the passes get an entry's index in the program (a base constant's, a vector's, a matrix's, an
    instruction's): the build adds an entry it lacks, the check reads the program it is given. -/
structure Entries (m : Type → Type) where
  const : String → m Nat
  /-- A vector's index from its parameter, its op's output, and whether it starts at zero. -/
  vec : String → String → Bool → m Nat
  /-- First index of a block of d Gaussian vectors with the same scale. -/
  block : String → String → Nat → m Nat
  mat : String → m Nat
  emit : Instr → m Nat
  /-- Parameter `q` is the readout's zero bias. -/
  bias : String → m Unit
  positive : Expr → m Bool
  /-- The forward pass ends here. -/
  mark : m Unit

/-- The first index of `x` in `l`. -/
def idxIn {α : Type} [DecidableEq α] (l : List α) (x : α) : Except Refusal Nat :=
  match l.findIdx? (fun y => decide (y = x)) with
  | some i => pure i
  | none => throw "an entry the program lacks"

/-- Bucket once, preserving the first occurrence even in a block with many identical names. -/
def firstSlot (ps : List String) : Prepared (String → Option Nat) :=
  let n := ps.length
  let a := buckets Prod.fst n ps.zipIdx
  ⟨fun p => ((a[bucket n p]?.getD []).find? (·.1 == p)).map Prod.snd⟩

theorem firstSlot_eq (ps : List String) : (firstSlot ps).read = ps.idxOf? := by
  funext p
  simp only [firstSlot, buckets_get, Option.getD_some, List.find?_filter, List.idxOf?,
    List.findIdx?_eq_fst_find?_zipIdx]
  congr 2
  funext x
  rcases x with ⟨q,j⟩
  by_cases h : q = p <;> simp [h]

/-- A batch/position coordinate is common to the batch, has an exact length,
    or is the same axis of the same upstream tensor. Equal growth is not an extent. -/
inductive PhysicalAxis
  | batch
  | fixed (length : Nat)
  | source (tensor : String) (slot : Nat)
  | traced (tensor : String) (slot base : Nat) (scale : Exp)
deriving DecidableEq, Repr

abbrev Domain := List PhysicalAxis
abbrev Domains := String → Option Domain

def retained (t : Valued) (ls : List Nat) : List Nat :=
  ls.filter fun l => match (labelOf t.term l).sort with
    | .batch | .position => true
    | _ => false

/-- Interpret the physical source at a position slot. A monomial alone supplies
    no length: use its producer's checked axis or a distinct input coordinate.
    A traced base length is constant only for an unscaled count. -/
def positionAxis (u : String) (prev : Option Domain) (i : Nat) (s : String) : Option PhysicalAxis := do
  match s.splitOn ":" with
  | ["n", n] => return .fixed (← n.toNat?)
  | ["i", name, slot, n, size] =>
    let j ← slot.toNat?
    let d ← n.toNat?
    let rate ← (rawMono (← (Protocol.pctDecode size).toOption)).toOption
    if rate.isEmpty then return .fixed d
    return .traced (← (Protocol.pctDecode name).toOption) j d rate
  | ["m"] => return (prev.bind (·[i]?)).getD (.source u i)
  | _ => none

def PhysicalAxis.fits (a : PhysicalAxis) (lab : Label) : Bool :=
  let role := match a with
    | .batch => lab.sort == .batch
    | _ => lab.sort == .position
  role && match lab.extent with
    | .lit n => match a with
      | .fixed d => n == (d : Int)
      | _ => false
    | _ => true

/-- Bind an input node's labels to its own physical layout (`vl`), in storage
    order. Only an already checked producer can supply an unrecorded layout.
    Require one physical axis per label; do not flatten position runs. -/
def operandDomain (t : Valued) (u : String) (prev : Option Domain) (ls : List Nat) (raw : Option String) :
    Option Domain := do
  let kept := retained t ls
  if kept.isEmpty then return []
  let s ← raw
  let ds ← if s == "-" then prev else do
    let shape := s.splitOn "|"
    guard (shape.length == ls.length)
    let mut ds := #[]
    for (l, cell) in ls.zip shape do
      match (labelOf t.term l).sort with
      | .batch =>
        guard (cell == "b")
        ds := ds.push PhysicalAxis.batch
      | .position => ds := ds.push (← positionAxis u prev ds.size cell)
      | _ => guard (cell == "f")
    pure ds.toList
  guard (ds.length == kept.length && (ds.zip kept).all fun (a, l) => a.fits (labelOf t.term l))
  return ds

def layouts (g : GOp) : Array String :=
  ((Protocol.str g.fields "vl" "_").splitOn ";").toArray

/-- Propose one domain per produced tensor in topological order. Only the
    all-input check below can validate a proposal. -/
def domainTable (c : Cert) : Prepared Domains :=
  let slots := (firstSlot (c.ops.map GOp.out)).read
  let read := fun (ds : Array Domain) (u : String) => (slots u).bind (ds[·]?)
  let table := c.ops.foldl (fun ds g =>
    let ins := g.ins.toArray
    let dims := layouts g
    let proposed := (termOf g).bind fun t => t.term.nodes.toList.findSome? fun nd => do
      let .input k ls := nd | none
      let u ← ins[k]?
      operandDomain t u (read ds u) ls dims[k]?
    ds.push (proposed.getD [])) #[]
  ⟨read table⟩

/-- Unit labels not explicitly summed must actually have the same physical
    extent on every operand. A literal may have singleton digits but cannot enlarge a domain. -/
def sameDomains (table : Domains) (g : GOp) (t : Valued) (d : Domain) : Bool :=
  let ins := g.ins.toArray
  let dims := layouts g
  let root := retained t (t.labelsOf t.term.root)
  (List.range t.term.nodes.size).all fun j => match t.nd j with
    | .input k ls => ins[k]?.any fun u =>
      let prev := table u
      retained t ls == root && prev.all (fun ds => decide (ds = d)) &&
        decide (operandDomain t u prev ls dims[k]? = some d)
    | .leaf ls => (retained t ls).all fun l =>
      (labelOf t.term l).extent == .lit 1 && match t.val j with | .lit _ => true | _ => false
    | _ => true

def domainFault (c : Cert) : Option Refusal :=
  let table := (domainTable c).read
  c.ops.findSome? fun g =>
    if (termOf g).any fun t => (table g.out).any (sameDomains table g t) then none
    else some s!"{g.out}: unequal or unknown physical batch/position domains; no summed broadcast VJP"

/-- Read back every slot of the requested Gaussian block from the final vector array. -/
def blockReader (p : Prog) : Prepared (String → String → Nat → Except Refusal Nat) :=
  let first := (firstSlot p.vecs).read
  let zero := members p.zvecs
  let vecs := p.vecs.toArray
  ⟨fun q _ d => do
    let why := s!"{q}: no block of {d} Gaussian vectors"
    let some j := first q | throw why
    if !zero q && (List.range d).all (fun r => vecs[j + r]? == some q) then pure j else throw why⟩

/-- The check: every index read from `p`, nothing added. -/
def Entries.lookup (p : Prog) : Entries (Except Refusal) where
  const := idxIn p.params
  vec q _ z := if p.zvecs.contains q == z then idxIn p.vecs q
    else throw s!"{q}: its init law {if z then "zero" else "gaussian"} is not the program's"
  block := (blockReader p).read
  mat := idxIn p.mats
  emit := idxIn p.instrs
  bias q := if p.rbias == some q then pure () else throw s!"{q}: not the program's readout bias"
  positive x := pure (x.nonneg p.instrs)
  mark := pure ()

/-- The compiler keeps instruction order in an array. The logical instruction
    list in the index type is erased; it need not be rebuilt on insertion. -/
structure Draft where
  prog : Prog
  ins : Array Instr
  token : Intern.Token ins.toList
  vecs : Array String
  blocks : Dag.Tree (List (String × Nat × Nat × Bool))

def Draft.start : Draft := ⟨{}, #[], Intern.empty, #[], .empty⟩

abbrev BM := StateT Draft (Except Refusal)

/-- The index of a named entry, added if absent. -/
def BM.find (l : Prog → List String) (add : Prog → Prog) (x : String) : BM Nat := do
  let d ← get
  match (l d.prog).idxOf? x with
  | some i => pure i
  | none =>
    set {d with prog := add d.prog}
    pure (l d.prog).length

def Draft.emit (d : Draft) (i : Instr) : Nat × Draft :=
  let (pos, t) := Intern.query d.token i
  match h : pos.val with
  | some j => (j, {d with token := t})
  | none =>
    let t' := Intern.push t i (pos.property.symm.trans h)
    (d.ins.size, ⟨d.prog, d.ins.push i, by simpa only [Array.toList_push] using t', d.vecs, d.blocks⟩)

theorem Draft.emit_eq (d : Draft) (i : Instr) :
    (d.emit i).1 = (Intern.first d.ins.toList i).getD d.ins.size ∧
    (d.emit i).2.ins = if (Intern.first d.ins.toList i).isSome then d.ins else d.ins.push i := by
  unfold emit
  generalize Intern.query d.token i = a
  obtain ⟨⟨j,h⟩,t⟩ := a
  cases j <;> simp [← h]

/-- Register both single vectors and blocks by parameter. Names in the same hash
    bucket are compared in full. Reuse requires the same cardinality and zero mask.
    Replay independently checks all returned indices against the frozen vector list. -/
def BM.columns (q out : String) (n : Nat) (zero : Bool) : BM Nat := fun d =>
  let key := (hash q).toNat
  let entries := (d.blocks.get key).getD []
  match entries.lookup q with
  | some (j, m, z) =>
    if n == m && z == zero then .ok (j, d) else .error s!"{q}: inconsistent initial vector block"
  | none =>
    let j := d.vecs.size
    let prog := {d.prog with vecOut := (q, out) :: d.prog.vecOut,
                             zvecs := if zero then q :: d.prog.zvecs else d.prog.zvecs}
    let blocks := d.blocks.put ((q, j, n, zero) :: entries) key
    .ok (j, {d with prog, blocks, vecs := d.vecs ++ Array.replicate n q})

/-- The build: a missing entry appended. -/
def Entries.build : Entries BM where
  const q := BM.find (·.params) (fun p => { p with params := p.params ++ [q] }) q
  vec q out z := BM.columns q out 1 z
  block q out n := BM.columns q out n false
  mat q := BM.find (·.mats) (fun p => { p with mats := p.mats ++ [q] }) q
  emit i := modifyGet (·.emit i)
  bias q := modify fun d => {d with prog := {d.prog with rbias := some q}}
  positive e := modifyGet fun d =>
    let (b,t) := Intern.positive d.token e
    (b.val, {d with token := t})
  mark := modify fun d => {d with prog := {d.prog with forward := d.ins.size}}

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
    throw s!"{C.g.out}: {q}'s init law {law} is outside the program"
  if ls.any (C.ax · == Option.none) then throw s!"{C.g.out}: {q} is not square"
  pure .param

/-- Moments against Gaussian rows; also the transpose of a finite fan-in.
    For a fresh centred row independent of the operand, the limit is exactly zero:
    at nondegenerate RMS the finite value fluctuates on the n⁻¹ᐟ² scale. This is
    not a gate certificate. Downstream marks still require gauge and support checks. -/
def analyse (d j k : Nat) (e : Expr) : m (Array Expr) := do
  let xs ← (List.range d).mapM fun r => do
    let i ← E.emit (.moment (.mul (.v (j + r)) e))
    pure (Expr.mul (.c k) (.mom i))
  pure xs.toArray

/-- The transpose map from coefficients to a width row. -/
def synthesise (j k : Nat) (es : Array Expr) : Expr :=
  .mul (.c k) ((List.finRange es.size).foldr
    (fun (r : Fin es.size) acc => .add (.mul (.v (j + r.val)) es[r]) acc) (.lit 0))

/-- Contraction `ls` of a row `e` (`x`, width `w`) with matrix leaf `lf` (labels fan-out, fan-in): a G-var (a square
    matrix contracted on its fan-in), a finite family of moments, or the loss readout. -/
def einRow (ls args : List Nat) (lf w : Nat) (e : Expr) (x : Rat) : m Cls := do
  let q ← liftE C.param
  if C.law != "gaussian" then throw s!"{C.g.out}: {q}'s init law {C.law} is outside the program"
  if C.t.summed ls args != [w] then throw s!"{C.g.out}: a contraction over more than the width"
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
    else if C.ax b == some .band && oneOf C.ax .band ls == some b then
      let d := countOf C.t b
      if d == 0 then throw s!"{C.g.out}: an internal moment needs a declared fixed fan-out"
      let s ← liftE (sigma C.c C.g q)
      let es ← analyse E d (← E.block q C.g.out d) (← E.const q) e
      pure (.band b es (x + s + 1))
    else throw s!"{C.g.out}: {q} is not square"
  | _ => throw s!"{C.g.out}: {q} is no matrix"

/-- Contraction `ls` of the selected input (fixed label `f`) with matrix leaf `lf`: the parameter's selected column. -/
def einSel (ls args : List Nat) (lf f : Nat) : m Cls := do
  let q ← liftE C.param
  if C.law != "gaussian" then throw s!"{C.g.out}: {q}'s init law {C.law} is outside the program"
  if C.t.summed ls args != [f] then throw s!"{C.g.out}: a contraction over more than the selected input"
  match C.t.labelsOf lf, oneOf C.ax .width ls with
  | [b, a], some w =>
    if a != f || b != w then throw s!"{C.g.out}: {q} is not an input layer"
    pure (.row w (.mul (.c (← E.const q)) (.v (← E.vec q C.g.out false))) (← liftE (sigma C.c C.g q)))
  | _, _ => throw s!"{C.g.out}: {q} is not an input layer"

/-- A finite family contracts with Gaussian columns over its own label alone. -/
def einBand (ls args : List Nat) (lf f : Nat) (es : Array Expr) (x : Rat) : m Cls := do
  let q ← liftE C.param
  let some w := oneOf C.ax .width ls | throw s!"{C.g.out}: no fixed-to-fixed matrix law"
  if C.law != "gaussian" || C.t.labelsOf lf != [w, f] || C.t.summed ls args != [f] then
    throw s!"{C.g.out}: expected Gaussian columns contracted over one fixed label"
  pure (.row w (synthesise (← E.block q C.g.out es.size) (← E.const q) es)
    (x + (← liftE (sigma C.c C.g q))))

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
  | .band .. :: _ => throw "no multivariate finite-coordinate map and VJP law"
  | _ :: _ => throw "a map of a parameter, the input or the readout"

/-- An `rsqrt` operand: node `a` is `s + q`, q a positive literal, `s` a non-negative exponent-0 row or constant. -/
def rsqrtArg (cs : Array Cls) (positive : Expr → m Bool) (a : Nat) : m (Expr × ScalarMap) := do
  let why := s!"{C.g.out}: rsqrt without a positive floor over a non-negative sum"
  let .co _ "add" [s, l] := C.t.nd a | throw why
  let .leaf _ := C.t.nd l | throw why
  let .lit q := C.t.val l | throw why
  if h : 0 < q then
    let e ← match cs.getD s default with
      | .row _ e x | .scal e x => if x == 0 then pure e else throw why
      | _ => throw why
    if ← positive e then pure (e, .rsqrt q h) else throw why
  else throw why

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
    else throw s!"{C.g.out}: a sum of different gauges"
  | .mul, [(a, x), (b, y)] => liftE (C.shaped ls w (a.times b) (x + y))
  | .neg, [(a, x)] => liftE (C.shaped ls w (.mul (.lit (-1)) a) x)
  | .sq, [(a, x)] => liftE (C.shaped ls w (.mul a a) (x + x))
  | .identity, [(a, x)] => liftE (C.shaped ls w a x)
  | .relu, [(a, x)] => C.act ls w .relu a x
  | .tanh, [(a, x)] => C.act ls w .tanh a x
  | .silu, [(a, x)] => C.act ls w .silu a x
  | .rsqrt, [(_, x)] =>
    if x == 0 then do
      let (e, sm) ← C.rsqrtArg cs E.positive (args.headD 0)
      liftE (C.shaped ls w (.map sm e) 0)
    else throw s!"{C.g.out}: rsqrt off the O(1) gauge"
  | _, _ => throw s!"{C.g.out}: a map outside the program at its operands' gauges"

/-- Unary maps with a continuous forward law and a VJP checked by the existing support pass. -/
inductive Point
  | kernel (k : Kernel)
  | sigmoid

/-- Reuse the kernel registry. Sigmoid additionally lowers to the tanh identity. -/
def point (fn : String) : Option Point :=
  match Kernel.ofName fn with
  | some k => some (.kernel k)
  | none => if fn == "sigmoid" then some .sigmoid else none

def Point.apply (a : Expr) : Point → Expr
  | .kernel k => .act k a
  | .sigmoid => .mul (.lit (1/2)) (.add (.lit 1) (.act .tanh (.mul (.lit (1/2)) a)))

def Point.pull (d a : Expr) : Point → Expr
  | .kernel k => .vjp k d a
  | .sigmoid =>
    let s := Point.sigmoid.apply a
    .mul (.mul d (.add (.lit 1) (.mul (.lit (-1)) s))) s

/-- A `co` node's value: the catalogue map of its operands' rows and constants; the readout times a factor. -/
def co (cs : Array Cls) (ls : List Nat) (fn : String) (args : List Nat) : m Cls := do
  let some f := Fn.ofName fn | throw s!"{C.g.out}: map {fn} outside the catalogue"
  match f, args.map (cs.getD · default) with
  | .mul, [.ro o k e x, .scal b y] | .mul, [.scal b y, .ro o k e x] =>
    if b.isLit 1 && oneOf C.ax .fixed ls == some o then pure (.ro o k e (x + y))
    else throw s!"{C.g.out}: the readout times a row or a broadcast"
  | .mul, [.band o es x, .scal b y] | .mul, [.scal b y, .band o es x] =>
    if b.isLit 1 && oneOf C.ax .band ls == some o then pure (.band o es (x + y))
    else throw s!"{C.g.out}: a finite family times a non-unit factor or broadcast"
  | _, [.band o es x] =>
    match point fn with
    | some a =>
      if x == 0 && oneOf C.ax .band ls == some o then pure (.band o (es.map a.apply) 0)
      else throw s!"{C.g.out}: a fixed map needs moment-scale inputs on one label"
    | none => throw s!"{C.g.out}: no fixed-coordinate limit and VJP law for {fn}"
  | _, _ => C.coRow E cs ls f args

/-- Node `n` is a mean (else a sum). -/
def isMean (n : Nat) : Bool := match C.t.val n with
  | .how .mean => true
  | _ => false

/-- Node `n` is a max reduction. -/
def isMax (n : Nat) : Bool := match C.t.val n with
  | .how .max => true
  | _ => false

/-- Node `n`, its operands compiled to `cs`, the forward rows `fw`. -/
def node (fw : Wires) (cs : Array Cls) (n : Nat) : m Cls := do
  let ls := C.t.labelsOf n
  match C.t.nd n with
  | .input k _ =>
    let some u := C.g.ins[k]? | throw s!"{C.g.out}: no input {k}"
    match fw.lookup u, oneOf C.ax .width ls, oneOf C.ax .fixed ls with
    | some (.row e), some w, _ => pure (.row w e 0)
    | some (.band es), _, _ =>
      let some o := oneOf C.ax .band ls | throw s!"{C.g.out}: a finite input off its fixed label"
      if es.size == countOf C.t o then pure (.band o es 0)
      else throw s!"{C.g.out}: inconsistent finite scalar family"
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
    | _ => throw s!"{C.g.out}: a stop of a parameter, the input or the readout"
  | .ein _ args => match args, args.map (cs.getD · default) with
    | [_, lf], [.row w e x, .param] | [lf, _], [.param, .row w e x] => C.einRow E ls args lf w e x
    | [_, lf], [.sel f, .param] | [lf, _], [.param, .sel f] => C.einSel E ls args lf f
    | [_, lf], [.band f es x, .param] | [lf, _], [.param, .band f es x] => C.einBand E ls args lf f es x
    | _, _ => throw s!"{C.g.out}: a contraction outside the program"
  | .co _ fn args => C.co E cs ls fn args
  | .red _ over a _ =>
    if C.isMax n then throw s!"{C.g.out}: a max reduction" else
    match cs.getD a default with
    | .row w e x =>
      if over.contains w && units C.ax (over.erase w) && units C.ax ls then
        let b ← E.emit (Instr.moment e)
        pure (.scal (.mom b) (if C.isMean n then x else x + 1))
      else throw s!"{C.g.out}: a reduction not over the width"
    | .scal e x =>
      if units C.ax over then liftE (C.shaped ls Option.none e x)
      else throw s!"{C.g.out}: a reduction of a constant"
    | .band .. => throw s!"{C.g.out}: no finite-coordinate reduction and VJP law"
    | _ => throw s!"{C.g.out}: a reduction of a parameter, the input or the readout"
  | _ => throw s!"{C.g.out}: a node outside the program"

/-- Every node of the term, in order. -/
def nodes (fw : Wires) : m (Array Cls) :=
  (List.range C.t.term.nodes.size).foldlM (fun cs n => do pure (cs.push (← C.node E fw cs n))) #[]

/-- Add cotangents. -/
def Cot.plus : Cot → Cot → Except Refusal Cot
  | .zero, d => pure d
  | d, .zero => pure d
  | .row w e x, .row v d y => if w == v && x == y then pure (.row w (e.plus d) x) else throw "gradients of different gauges"
  | .scal e x, .scal d y => if x == y then pure (.scal (e.plus d) x) else throw "gradients of different gauges"
  | .band .., .band .. => throw "no intra-term finite cotangent join law"
  | _, _ => throw "gradients of different shapes"

/-- The cotangent `n` (class `cl`) sends operand `a` (class `ca`) as `dy · e` at exponent `x`: a row or a constant,
    summed over the width as a moment where a row node sends to a constant. -/
def toward (cl ca : Cls) (e : Expr) (x : Rat) : m Cot := match cl, ca with
  | .row .., .row v _ _ => pure (.row v e x)
  | .row .., .scal .. => do pure (.scal (.mom (← E.emit (Instr.moment e))) (x + 1))
  | .scal .., .scal .. => pure (.scal e x)
  | _, _ => throw s!"{C.g.out}: a gradient outside the program"

/-- Map partial in operand `k`, as a factor of the cotangent `d`: its row and exponent. -/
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
      let (e, sm) ← C.rsqrtArg cs E.positive (args.headD 0)
      let r := Expr.map sm e
      pure (.mul (.mul d (.lit (-1 / 2))) (.mul r (.mul r r)), 0)
  | _, _, _ => throw s!"{C.g.out}: no gradient of map {repr f}"

/-- Node `a` carries a cotangent the sweep tracks: a row or constant that is no leaf, or the readout. -/
def tracked (cs : Array Cls) (a : Nat) : Bool :=
  !(match C.t.nd a with | .leaf _ => true | _ => false) && match cs.getD a default with
    | .row .. | .scal .. | .ro .. | .band .. => true
    | _ => false

/-- What node `n` with cotangent `dy` sends its operands; untracked operands (leaves, the selected input) get none. -/
def send (cs : Array Cls) (n : Nat) (dy : Cot) : m (List (Nat × Cot)) := do
  let cl := cs.getD n default
  let fail : m (List (Nat × Cot)) := throw s!"{C.g.out}: a gradient outside the program"
  match dy, C.t.nd n with
  | .zero, _ => pure []
  | .ro x, .co _ fn args => match Fn.ofName fn, args, args.map (cs.getD · default) with
    | some .mul, [a, b], [.ro .., .scal e y] | some .mul, [b, a], [.scal e y, .ro ..] =>
      if e.isLit 1 && !C.tracked cs b then pure [(a, .ro (x + y))]
      else throw s!"{C.g.out}: a readout factor that is not a unit leaf"
    | _, _, _ => fail
  | .row _ d xd, .co _ fn args | .scal d xd, .co _ fn args =>
    let some f := Fn.ofName fn | fail
    let (_, es) ← liftE ((shapeOf (args.map (cs.getD · default))).mapError fun m => s!"{C.g.out}: {m}")
    args.zipIdx.filterMapM fun (a, k) => do
      if !C.tracked cs a then return Option.none
      let (e, y) ← C.partialRow E cs args f k d es
      pure (some (a, ← C.toward E cl (cs.getD a default) e (xd + y)))
  | .band o ds xd, .co _ fn args => match Fn.ofName fn, args, args.map (cs.getD · default) with
    | some .mul, [a, b], [.band .., .scal e y] | some .mul, [b, a], [.scal e y, .band ..] =>
      if e.isLit 1 && !C.tracked cs b then pure [(a, .band o ds (xd + y))] else fail
    | some _, [a], [.band _ es x] =>
      let some k := point fn | fail
      if x == 0 then pure [(a, .band o (ds.zipWith k.pull es) xd)]
      else fail
    | _, _, _ => fail
  | .band _ ds xd, .ein _ args => args.filterMapM fun a => do
    if !C.tracked cs a then return Option.none
    let .row w _ _ := cs.getD a default | throw s!"{C.g.out}: a gradient outside the program"
    let q ← liftE C.param
    let e := synthesise (← E.block q C.g.out ds.size) (← E.const q) ds
    pure (some (a, .row w e (xd + (← liftE (sigma C.c C.g q)))))
  | .row _ d xd, .ein _ args => args.filterMapM fun a => do
    if !C.tracked cs a then return Option.none
    if let .band o es _ := cs.getD a default then
      let q ← liftE C.param
      let xs ← analyse E es.size (← E.block q C.g.out es.size) (← E.const q) d
      return some (a, .band o xs (xd + (← liftE (sigma C.c C.g q)) + 1))
    let .row w _ _ := cs.getD a default | throw s!"{C.g.out}: a gradient outside the program"
    let q ← liftE C.param
    let j ← E.emit (Instr.mk (← E.mat q) true (← E.const q) d false)
    pure (some (a, .row w (.g j) (xd + (← liftE (sigma C.c C.g q)) + 1/2)))
  | .ro xd, .ein _ args => args.filterMapM fun a => do
    if !C.tracked cs a then return Option.none
    match cs.getD a default, cl with
    | .row w _ _, .ro .. => do
      let q ← liftE C.param
      pure (some (a, .row w (.mul (.c (← E.const q)) .seed) (xd + (← liftE (sigma C.c C.g q)))))
    | _, _ => throw s!"{C.g.out}: a gradient outside the program"
  | .scal d xd, .red _ _ a _ =>
    if !C.tracked cs a then return []
    match cs.getD a default with
    | .row w _ _ => pure [(a, .row w d (if C.isMean n then xd - 1 else xd))]
    | .scal .. => pure [(a, .scal d xd)]
    | _ => fail
  | _, .stop .. | _, .input .. | _, .leaf _ => pure []
  | _, _ => fail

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

/-- Ports, node classes and the readout (index, output, base constant and row). -/
structure Fwd where
  fw : Wires := []
  cls : List (String × Array Cls) := []
  readout : Option (Nat × String × Nat × Expr) := none

/-- Record the new total of the reader contributions without changing port order. -/
def setGrad (bw : Wires) (t : String) (e : Port) : Wires :=
  match List.lookup t bw with
  | some _ => bw.map fun (u, x) => (u, if u == t then e else x)
  | Option.none => bw ++ [(t, e)]

/-- Compile a topologically ordered op to a width row or finite family, reserving
    the readout and its optional zero bias for the loss frontier. -/
def fwdWith (c : Cert) (plan : Axes) (f : Fwd) : GOp × Nat → m Fwd
  | (g, j) => do
    if g.stream.isSome || g.mapped || g.split || g.unit then throw s!"{g.out}: a stream, mapped, split or unit op"
    if g.sends.any (!·) then throw s!"{g.out}: a stopped gradient"
    if g.ins.any fun u => produced c u && !(c.ops.take j).any (·.out == u) then throw s!"{g.out}: reads a later op"
    if f.readout.any (g.ins.contains ·.2.1) then
      if !(termOf g).any (fun t => Valued.addsLeaf t ((plan g t).read)) || f.readout.any (g.ins != [·.2.1]) then
        throw s!"{g.out}: an op after the readout"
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
    let C : Ctx := ⟨c, g, t, (plan g t).read⟩
    let cs ← C.nodes E f.fw
    if (cs.any fun cl => match cl with | .sel _ => true | _ => false) &&
        (t.labelsOf t.term.root).any (C.ax · == some .fixed) then
      throw s!"{g.out}: a selected input in an op with a fixed output label"
    let f := { f with cls := f.cls ++ [(g.out, cs)] }
    match cs.getD t.term.root default with
    | .row _ e x =>
      if x != 0 then throw s!"{g.out}: a row off the O(1) gauge (n^{x})"
      pure { f with fw := f.fw ++ [(g.out, .row e)] }
    | .band _ es x =>
      if x != 0 then throw s!"{g.out}: an internal readout off the moment gauge (n^{x}); no fluctuation law"
      pure { f with fw := f.fw ++ [(g.out, .band es)] }
    | .ro _ k e x =>
      if x != 0 then throw s!"{g.out}: a readout off the μP gauge (its value is not a moment)"
      if f.readout.isSome then throw s!"{g.out}: a second readout"
      let some q := g.param | throw s!"{g.out}: a readout without a parameter"
      if (size c g "pin").toOption != some 1 || (size c g "pout").toOption != some 0 ||
          (gauge c g q).toOption != some readoutGauge then
        throw s!"{g.out}: a readout whose fields disagree with its term"
      if g.ins.length != 1 || ((g.ins.head?.bind (List.lookup · f.fw)).bind Port.row?).all fun e' => decide (e' ≠ e) then
        throw s!"{g.out}: a readout of more than its input's row"
      if (← E.const q) != k then throw s!"{g.out}: a readout off its parameter's base constant"
      pure { f with readout := some (j, g.out, k, e) }
    | _ => throw s!"{g.out}: its value is no row"

/-- Add an input node’s cotangent in its port’s gauge. -/
def inputGrad (C : Ctx) (cs : Array Cls) (cots : Array Cot) (bw : Wires) (n : Nat) :
    m Wires := do
  let .input k _ := C.t.nd n | return bw
  let some u := C.g.ins[k]? | throw s!"{C.g.out}: missing input"
  let d ← match cots.getD n .zero, cs.getD n default with
    | .zero, _ | _, .sel _ => return bw
    | .row _ e x, .row .. =>
      if x == 0 then pure (Port.row e)
      else throw s!"{C.g.out}: an input gradient off the O(1) gauge"
    | .band _ es x, .band .. =>
      if x == 1 then pure (Port.band es)
      else throw s!"{C.g.out}: a finite input gradient off the moment gauge"
    | _, _ => throw s!"{C.g.out}: inconsistent input gradient"
  let some total := Port.plus (bw.lookup u) d | throw s!"{C.g.out}: gradients of different shapes"
  pure (setGrad bw u total)

/-- One op of the backward pass, its output's gradient complete: its term swept from its output's gradient row (the
    readout's: the loss gradient), its inputs' cotangents added to their gradient rows. -/
def bwdWithAxes (c : Cert) (plan : Axes) (f : Fwd) (bw : Wires) (g : GOp) : m Wires := do
  let some cs := List.lookup g.out f.cls | return bw
  let some t := termOf g | return bw
  let C : Ctx := ⟨c, g, t, (plan g t).read⟩
  let dy ← if f.readout.any (·.2.1 == g.out) then pure (Cot.ro (-readoutGauge))
    else match List.lookup g.out bw, cs.getD t.term.root default with
      | some (.row d), .row w _ _ => pure (Cot.row w d 0)
      | some (.band ds), .band o es _ =>
        if ds.size == es.size then pure (Cot.band o ds 1)
        else throw s!"{g.out}: inconsistent finite cotangent"
      | Option.none, _ => return bw
      | _, _ => throw s!"{g.out}: inconsistent cotangent"
  let cots ← C.sweep E cs dy
  (List.range t.term.nodes.size).foldlM (inputGrad C cs cots) bw

abbrev fwdOp (c : Cert) (D : String) := fwdWith E c (axes c D).read

abbrev bwdOp (c : Cert) (D : String) := bwdWithAxes E c (axes c D).read

/-- Both passes expose a single value at each name. Count within its own bucket
    only, comparing complete names even on hash collisions. -/
def distinctPorts (w : Wires) : Bool :=
  let xs := w.map Prod.fst
  let n := xs.length
  let index := buckets id n xs
  xs.all fun x => ((index[bucket n x]?).getD []).count x == 1

theorem distinctPorts_iff (w : Wires) : distinctPorts w = true ↔ (w.map Prod.fst).Nodup := by
  simp [distinctPorts, List.nodup_iff_count_of_mem, buckets_get, List.count_filter]

/-- The forward pass, then the backward pass over the ops up to the readout, in reverse. -/
def passes (c : Cert) (D : String) : m (Fwd × Wires) := do
  let plan := (axes c D).read
  let f ← c.ops.zipIdx.foldlM (fwdWith E c plan) {}
  let some (r, o, _, _) := f.readout | throw "no readout"
  if !(c.ops.filter (·.loss)).all fun l => l.out == o || l.ins == [o] then
    throw "a loss input other than the readout or its bias"
  E.mark
  let bw ← (c.ops.take (r + 1)).reverse.foldlM (bwdWithAxes E c plan f) []
  if !distinctPorts f.fw || !distinctPorts bw then throw "duplicate port"
  if !scalarPorts f.fw || !scalarPorts bw then throw "a finite port depends on the width coordinate"
  pure (f, bw)

end Passes

/-- The compiled rows: each width tensor's forward row, then each gradient row. -/
def termRows (f : Fwd) (bw : Wires) : List Row :=
  f.fw.filterMap (fun (t, e) => e.row?.map (Row.mk t false)) ++
    bw.filterMap fun (t, e) => e.row?.map (Row.mk t true)

/-- The passes read back from `p` alone give its rows, readout and base constant. -/
def checks (c : Cert) (D : String) (p : Prog) : Bool :=
  match passes (Entries.lookup p) c D with
  | .ok (f, bw) => decide (termRows f bw = p.rows) && f.readout.any fun (_, _, k, e) => k == p.scale && decide (e = p.readout)
  | .error _ => false

/-! The compiler replay lifts the reference lookup through a private state.
    Commutation with binds, folds and the sweep gives agreement for the whole pass. -/
namespace Replay

abbrev M (σ : Type) := StateT σ (Except Refusal)
variable {σ α β : Type}

def lift (e : Except Refusal α) : M σ α :=
  fun s => e.bind fun x => .ok (x,s)

def entries (σ : Type) (e : Entries (Except Refusal)) : Entries (M σ) where
  const p := lift (e.const p)
  vec p t z := lift (e.vec p t z)
  block p t d := lift (e.block p t d)
  mat p := lift (e.mat p)
  emit i := lift (e.emit i)
  bias q := lift (e.bias q)
  positive x := lift (e.positive x)
  mark := lift e.mark

theorem lift_eq (e : Except Refusal α) : lift (σ := σ) (liftE e) = liftE e := by cases e <;> rfl
theorem bind_eq (e : Except Refusal α) (f : α → Except Refusal β) :
    lift (σ := σ) (e >>= f) = lift e >>= fun a => lift (f a) := by
  cases e <;> rfl

theorem fold_eq (l : List α) (f : β → α → Except Refusal β) (z : β) :
    lift (σ := σ) (l.foldlM f z) = l.foldlM (fun b a => lift (f b a)) z := by
  induction l generalizing z with
  | nil => rfl
  | cons _ l ih => simp only [List.foldlM_cons, bind_eq, ih]

theorem filter_eq (l : List α) (f : α → Except Refusal (Option β)) :
    lift (σ := σ) (l.filterMapM f) = l.filterMapM (fun a => lift (f a)) := by
  suffices ∀ bs, lift (σ := σ) (List.filterMapM.loop f l bs) =
      List.filterMapM.loop (fun a => lift (f a)) l bs from this []
  induction l with
  | nil => exact fun _ => rfl
  | cons a l ih =>
    intro bs
    rw [List.filterMapM.loop, List.filterMapM.loop, bind_eq]
    congr 1
    funext x
    cases x <;> apply ih

theorem bind_congr {e : Except Refusal α} {m : M σ α} {f : α → Except Refusal β} {g : α → M σ β}
    (h : lift e = m) (k : ∀ a, lift (f a) = g a) : lift (e >>= f) = m >>= g := by
  rw [bind_eq, h, funext k]

theorem fold_congr {xs : List α} {z : β} {f : β → α → Except Refusal β} {g : β → α → M σ β}
    (h : ∀ b a, lift (f b a) = g b a) : lift (xs.foldlM f z) = xs.foldlM g z := by
  rw [fold_eq, funext fun b => funext (h b)]

theorem filter_congr {xs : List α} {f : α → Except Refusal (Option β)} {g : α → M σ (Option β)}
    (h : ∀ a, lift (f a) = g a) : lift (xs.filterMapM f) = xs.filterMapM g := by
  rw [filter_eq, funext h]

theorem cond_congr {p : Prop} [Decidable p] {x y : Except Refusal α} {u v : M σ α}
    (h : lift x = u) (k : lift y = v) : lift (if p then x else y) = if p then u else v := by
  split <;> assumption

variable (σ : Type) (e : Entries (Except Refusal)) (C : Ctx)

local macro "commute" ids:ident* : tactic => `(tactic|
  repeat' first
    $[| (with_reducible apply $ids)]*
    | (dsimp only)
    | rfl
    | apply bind_congr
    | apply cond_congr
    | apply fold_congr
    | apply filter_congr
    | exact lift_eq _
    | (intro)
    | split)

theorem map_eq (l : List α) (f : α → Except Refusal β) :
    lift (σ := σ) (l.mapM f) = l.mapM (fun a => lift (f a)) := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    simp only [List.mapM_cons, bind_eq, ih]
    rfl

theorem analyse (d j k x) : lift (Ctx.analyse e d j k x) = Ctx.analyse (entries σ e) d j k x := by
  unfold Ctx.analyse
  rw [bind_eq, map_eq]
  simp only [bind_eq]
  rfl

theorem rsqrt (cs a) : lift (C.rsqrtArg cs e.positive a) =
    C.rsqrtArg cs (entries σ e).positive a := by
  unfold Ctx.rsqrtArg
  commute

theorem node (fw cs n) : lift (C.node e fw cs n) = C.node (entries σ e) fw cs n := by
  unfold Ctx.node Ctx.leafParam Ctx.einRow Ctx.einSel Ctx.einBand Ctx.co Ctx.coRow Ctx.act
  commute rsqrt analyse

theorem send (cs n dy) : lift (C.send e cs n dy) = C.send (entries σ e) cs n dy := by
  unfold Ctx.send Ctx.partialRow Ctx.toward
  commute rsqrt analyse

theorem fwd (c D f i) : lift (fwdOp e c D f i) = fwdOp (entries σ e) c D f i := by
  unfold fwdOp fwdWith Ctx.nodes
  commute node

theorem bwd (c D f bw g) : lift (bwdOp e c D f bw g) = bwdOp (entries σ e) c D f bw g := by
  unfold bwdOp bwdWithAxes Ctx.sweep Ctx.gather inputGrad
  commute send

theorem passesComm (c D) : lift (passes e c D) = passes (entries σ e) c D := by
  unfold passes
  commute fwd bwd

end Replay

namespace Intern

abbrev Read (p : Prog) := Replay.M (Token p.instrs)

def emit (p : Prog) (i : Instr) : Read p Nat := fun s =>
  let (pos, t) := query s i
  match pos.val with
  | some j => .ok (j,t)
  | none => .error "an entry the program lacks"

theorem emit_eq (p : Prog) (i : Instr) : emit p i = Replay.lift (idxIn p.instrs i) := by
  funext s
  unfold emit
  generalize query s i = r
  obtain ⟨⟨j,h⟩,t⟩ := r
  subst j
  rw [Subsingleton.elim t s]
  simp only [idxIn, first]
  split <;> rfl

def test (p : Prog) (e : Expr) : Read p Bool := fun s =>
  let (v,t) := positive s e
  .ok (v.val,t)

theorem test_eq (p : Prog) (e : Expr) :
    test p e = Replay.lift ((Entries.lookup p).positive e) := by
  funext s
  unfold test
  generalize positive s e = r
  obtain ⟨⟨b,h⟩,t⟩ := r
  subst b
  rw [Subsingleton.elim t s]
  rfl

def replay (p : Prog) : Entries (Read p) :=
  {Replay.entries _ (Entries.lookup p) with emit := emit p, positive := test p}

theorem replay_eq (p : Prog) : replay p = Replay.entries _ (Entries.lookup p) := by
  have he : emit p = (Replay.entries (Token p.instrs) (Entries.lookup p)).emit := funext (emit_eq p)
  have hn : test p = (Replay.entries (Token p.instrs) (Entries.lookup p)).positive := funext (test_eq p)
  unfold replay
  rw [he, hn]

def equalRows {xs : List Instr} (t : Token xs) (a b : List Row) : Bool := @decide (a = b) (same t a b)

theorem equalRows_eq {xs : List Instr} (t : Token xs) (a b : List Row) : equalRows t a b = decide (a = b) :=
  congrArg (@decide (a = b)) (Subsingleton.elim _ _)

/-- Start readback at the build's table and compare all replayed rows and
    the readout in the extended dictionary. -/
def verify (c : Cert) (D : String) (p : Prog) (s : Token p.instrs) : Bool :=
  match (passes (replay p) c D).run s with
  | .error _ => false
  | .ok ((f,bw),t) => f.readout.any fun (_,_,k,e) => k == p.scale &&
    equalRows t (⟨"",false,e⟩ :: termRows f bw) (⟨"",false,p.readout⟩ :: p.rows)

theorem verify_eq (c : Cert) (D : String) (p : Prog) (s : Token p.instrs) :
    verify c D p s = checks c D p := by
  unfold verify checks
  rw [replay_eq, ← Replay.passesComm]
  cases passes (Entries.lookup p) c D with
  | error _ => rfl
  | ok r =>
    obtain ⟨f,bw⟩ := r
    simp only [StateT.run, Replay.lift, Except.bind, equalRows_eq]
    cases f.readout <;> simp [Row.mk.injEq, Bool.and_assoc, Bool.and_comm]

def contains {xs : List Instr} (s : Token xs) (i : Instr) := (query s i).1.val.isSome

theorem contains_eq {xs : List Instr} (s : Token xs) :
    contains s = fun i => xs.any fun a => decide (a = i) := by
  funext i
  rw [contains, (query s i).1.property]
  apply Bool.eq_iff_iff.mpr
  simp [first, List.findIdx?_isSome]

end Intern

/-- The stored order resolves duplicates by the first occurrence of the name. -/
@[macro_inline] def paramIndex (ps : List String) : String → Nat → Bool :=
  let slots := (firstSlot ps).read
  fun p i => slots p == some i

theorem paramIndex_eq (ps : List String) :
    paramIndex ps = fun p i => ps.contains p && i == ps.idxOf p := by
  funext p i
  simp only [paramIndex, firstSlot_eq]
  apply Bool.eq_iff_iff.mpr
  simp only [beq_iff_eq, Bool.and_eq_true, List.contains_iff_mem, List.idxOf?, List.findIdx?_eq_some_iff_findIdx_eq]
  change i < ps.length ∧ ps.idxOf p = i ↔ _
  rw [← List.idxOf_lt_length_iff]
  constructor <;> rintro ⟨h, rfl⟩ <;> exact ⟨h, rfl⟩

def Expr.leafWith (owns : String → Nat → Bool) (vec : Nat → Option String) (sc : Nat) (sd : Bool)
    (a b : Expr) : Bool := match a, b with
  | .c q, .v i => (vec i).any (fun x => owns x q)
  | .c q, .seed => sd && q == sc
  | _, _ => false

/-- A column through its parameter's own base constant or a seed through the readout scale. -/
def Expr.leafShape (P V : List String) (sc : Nat) (sd : Bool) : Expr → Expr → Bool :=
  leafWith (fun x q => P.contains x && q == P.idxOf x) (V[·]?) sc sd

def Expr.shapeWith (leaf : Expr → Expr → Bool) (e : Expr) (l r : Bool) : Bool := match e with
  | .g _ => true
  | .act .. => l
  | .vjp .. | .add .. => l && r
  | .mul a b => leaf a b || (l && r)
  | _ => false

def Expr.shapeStep (P V : List String) (sc : Nat) (sd : Bool) :=
  shapeWith (leafShape P V sc sd)

/-- `e` reads each column and the seed (if `sd`) through its own base constant, over G-vars, maps, sums and products. -/
def Expr.shape (P V : List String) (sc : Nat) (sd : Bool) : Expr → Bool :=
  Expr.fold false (shapeStep P V sc sd)

/-- A plain program's instructions apply one parameter's matrix at its base constant, and its maps are `Expr.shape`. -/
def Prog.shaped (p : Prog) : Bool :=
  p.instrs.all (fun i => (p.mats[i.mat]?).any (fun q => p.params.contains q && i.scale == p.params.idxOf q) &&
    i.input.shape p.params p.vecs p.scale true) &&
  p.readout.shape p.params p.vecs p.scale true && p.rows.all fun r => r.expr.shape p.params p.vecs p.scale true

def Prog.shapedIndexed (p : Prog) : Bool :=
  let owns := paramIndex p.params
  let mats := p.mats.toArray
  let vecs := p.vecs.toArray
  let step := Expr.shapeWith (Expr.leafWith owns (vecs[·]?) p.scale true)
  (Expr.batch false step Instr.input (fun i a => mats[i.mat]?.any (fun q => owns q i.scale) && a) p.instrs).all id &&
  p.readout.fold false step && (Expr.batch false step Row.expr (fun _ a => a) p.rows).all id

@[csimp] theorem Prog.shaped_eq_indexed : Prog.shaped = Prog.shapedIndexed := by
  funext p
  simp only [shaped, shapedIndexed, Expr.batch_eq_map, List.all_map, Function.comp_def, id_eq, Expr.shape,
    Expr.shapeStep, Expr.leafShape, paramIndex_eq, List.getElem?_toArray]

/-- Tensor `t`'s first row (its gradient's if `bw`). -/
def Prog.rowOf (p : Prog) (t : String) (bw : Bool) : Option Expr :=
  (p.rows.find? fun r => r.tensor == t && r.backward == bw).map (·.expr)

/-- Op `g` (parameter `q`, input `t`) steps along the gradient its rows compute: where `q` is a square matrix and `g`
    has a gradient row, `q` applies at its base constant forward to `t`'s row and backward to that gradient row; where
    `q` is a drawn vector and `g` has a gradient row, the vector writes `g`'s output; where `q` is the readout's,
    the readout reads `t`'s row. -/
def Prog.steps (p : Prog) (g : GOp) (q t : String)
    (has : Instr → Bool := fun x => p.instrs.any fun i => decide (i = x)) : Bool :=
  let use := fun (tr : Bool) (e : Expr) =>
    has (Instr.mk (p.mats.idxOf q) tr (p.params.idxOf q) e false)
  let grad := (p.rowOf g.out true).isSome
  (!(p.mats.contains q && grad) || (p.rowOf t false).any (use false) && (p.rowOf g.out true).any (use true)) &&
  (!(p.vecs.contains q && grad) || p.vecOut.lookup q == some g.out) &&
  (p.scale != p.params.idxOf q || decide (p.rowOf t false = some p.readout))

/-- Every single-input op with a parameter `steps`. -/
def Prog.stepsAll (c : Cert) (p : Prog)
    (has : Instr → Bool := fun x => p.instrs.any fun i => decide (i = x)) : Bool :=
  c.ops.all fun g => match g.param, g.ins with
    | some q, [t] => p.steps g q t has
    | _, _ => true

/-- A compiled program's shape checks: `Prog.shaped` where it is plain, and `Prog.stepsAll`. -/
def Prog.checkShape (p : Prog) (c : Cert)
    (has : Instr → Bool := fun x => p.instrs.any fun i => decide (i = x)) : Except Refusal Unit := do
  if p.plain && !p.shaped then throw "a column, seed or matrix off its parameter's base constant"
  if !p.stepsAll c has then throw "a parameter's step is not the gradient its rows compute"

/-- Freeze the append-only instruction and vector tables in slot order.
    Replay checks the resulting program without consulting the build indices. -/
def Draft.finish (d : Draft) (k : Nat) (e : Expr) (rows : List Row) : Prog :=
  {d.prog with instrs := d.ins.toList, readout := e, scale := k, rows,
               vecs := d.vecs.toList, vecOut := d.prog.vecOut.reverse, zvecs := d.prog.zvecs.reverse}

/-- The program of `c`'s init forward and backward passes at its point from its ops' valued terms, or why it is outside
    the class. -/
def compile (c : Cert) : Except Refusal Prog := do
  let width := widthDim c
  if let some why := widthOnly c (width.getD "") then throw why
  if !c.streams.isEmpty then throw "a repeated block (stream)"
  if !decide (c.ops.map (·.out)).Nodup then throw "two ops with one output"
  if sharedParam c then throw "a parameter read by two ops"
  let _ ← lossLaw c
  let some D := width | throw "no width label"
  let ((f, bw), d) ← (passes Entries.build c D).run Draft.start
  let some (_, _, k, e) := f.readout | throw "no readout"
  let p := d.finish k e (termRows f bw)
  let names := p.rows.foldl (fun t r => Intern.classify t r.expr) (Intern.classify d.token e)
  if !Intern.verify c D p names then throw "a program its own check does not read back"
  if !p.wf then throw "an ill-formed program"
  p.checkShape c (Intern.contains names)
  if let some why := domainFault c then throw why
  pure p

end TensorEngine.Core.Netsor
