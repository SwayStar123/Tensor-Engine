/- A reverse image of the whole SSA program. Retain the digits that *every* path copies,
   separately tracking causal inequalities and possible cotangent flow. No lower bound is
   obtained by assuming that a multiplier, winner, mask or draw is live. -/
import TensorEngine.Core.TermEvalApi

namespace TensorEngine.Core.ReadImage

open Term Protocol

structure Edge where
  src : Nat
  same : List Nat
  earlier : List Nat := []

def differentiates : Node → Bool
  | .stop .. | .shape .. | .sel .. => false
  | _ => true

/-- Coordinates not named here have the full fibre, including changed radix digits,
    taps, the joined digit of Cat, selected axes and reduction groups. -/
def edges (t : Term) : Node → List Edge
  | .move ls es => es.map fun (a,axes,act) =>
    let changed := match act with
      | .radix ins outs => if ins == outs then [] else axes
      | _ => axes
    ⟨a, ls.filter (!changed.contains ·), []⟩
  | .red ls over a _ => [⟨a, ls.filter (!over.contains ·), []⟩]
  | .sel ls l a => [⟨a, ls.filter (· != l), []⟩]
  | .shape ls a => [⟨a, ls, []⟩]
  | .recur ls args _ _ _ _ =>
    let time := ls.find? fun l => (labelOf t l).sort == .position
    args.map fun a => ⟨a, [], time.toList⟩
  | .opaque _ args => args.map fun a => ⟨a, [], []⟩
  | n => n.operands.map fun a => ⟨a, n.labels, []⟩

structure Image where
  fixed : List Nat
  earlier : List Nat
  live : Bool

def top : Image := ⟨[], [], true⟩

def join (x y : Image) : Image :=
  ⟨x.fixed.filter y.fixed.contains, x.earlier.filter y.earlier.contains, x.live || y.live⟩

def transfer (t : Term) (n : Node) (x : Image) (e : Edge) : Image :=
  let ls := (node t e.src).labels
  ⟨ls.filter fun l => x.fixed.contains l && e.same.contains l,
   ls.filter fun l => x.earlier.contains l && (e.same.contains l || e.earlier.contains l),
   x.live && differentiates n⟩

abbrev Store := Array (Option Image)

def atNode (s : Store) (i : Nat) : Image := ((s[i]?).join).getD top

def put (s : Store) (e : Edge) (x : Image) : Store :=
  s.modify e.src fun prev => some (prev.elim x (join x))

def visit (t : Term) (i : Nat) (s : Store) : Store :=
  let n := node t i
  let x := atNode s i
  (edges t n).foldl (fun a e => put a e (transfer t n x e)) s

def sweep (t : Term) : Nat → Store → Store
  | 0, s => s
  | i+1, s => sweep t i (visit t i s)

def analyse (t : Term) : Store :=
  let ls := (node t t.root).labels
  sweep t (t.root+1) ((Array.replicate t.nodes.size none).setIfInBounds t.root (some ⟨ls,ls,true⟩))

/-- The non-feature frame must be identical and in order. Even a bijection of
    positions may move the support of a route to different examples. -/
def frame (t : Term) (ls : List Nat) := ls.filter fun l => (labelOf t l).sort != .feature

def diagonal (t : Term) (s : Store) (i : Nat) : Bool :=
  let src := frame t (node t i).labels
  let dst := frame t (node t t.root).labels
  src == dst && src.all (atNode s i).fixed.contains

def occurrences (ds : Dims) (d : String) := (ds.filter (·.1 == d)).map Prod.snd

def localAt (t : Term) (s : Store) (i : Nat) (x y : Dims) (d : String) : Bool :=
  let ls := occurrences x d
  diagonal t s i && !ls.isEmpty && ls == occurrences y d && ls.all (atNode s i).fixed.contains

/-- A direct view without a changed digit. This is stronger than equinumerosity:
    the full ordered assignments agree up to a known axis permutation. -/
def view (t : Term) : Option Nat :=
  match node t 1, node t 0 with
  | .move ls [(0, [], .radix [] [])], .input port src =>
    if t.root == 1 && src.all ls.contains && ls.all src.contains then some port else none
  | _, _ => none

/-- Complete unary axis placement. The wire records the expanded physical frame
    (including the individual digits of a packed axis), in storage order. -/
def placed (t : Term) (ls : List Nat) (ds : Dims) (layout : List String) : Bool :=
  let features := ls.filter fun l => (labelOf t l).sort == .feature
  features == ds.map Prod.snd && layout == ls.map fun l =>
    match (labelOf t l).sort with
    | .batch => "b"
    | .feature => "f" ++ ((ds.find? (·.2 == l)).map Prod.fst).getD ""
    | _ => "p"

abbrev Bindings := List (Nat × Nat)

structure Placement where
  src : List String
  dst : List String
  attrs : Bindings
  plain : Bool

/-- Only consume a negative link when every input slot is accounted for, by
    a kept digit or a reduction with an explicit attribute binding. -/
def links (t : Term) (s : Store) (xs : List Dims) (y : Dims) (p : Placement) :
    Option (List Nat × List Nat × Bindings) := do
  let [x] := xs | none
  let .input 0 ls := node t 0 | none
  let bound := p.plain && placed t ls x p.src && placed t (node t t.root).labels y p.dst
  let dst := y.map Prod.snd
  let src := x.map Prod.snd
  let reduced := t.nodes.toList.flatMap fun n => match n with
    | .red _ over 0 _ => over
    | _ => []
  if bound && (src.all fun l => if dst.contains l then (atNode s 0).fixed.contains l
    else reduced.contains l && p.attrs.any (·.1 == l))
  then some (src,dst,p.attrs) else none

/-- A finite, actual row, not a count extrapolated along a growth ray. -/
def mask (v : Valued) : Option (Nat × Ix) :=
  match v.nd v.term.root with
  | .co ls "where" [p,a,b] =>
    match v.nd a, v.nd b, v.nd p, v.val p with
    | .input port src, .masked, .pred _ _, .pred expr =>
      if ls == src then some (port,expr) else none
    | _, _, _, _ => none
  | _ => none

def visible (ext : Nat → Nat) (c : Coord) (key : Nat) (e : Ix) :=
  (List.range (ext key)).filter fun k => e.eval ext (c.set key k) != 0

/-- For a point product return the *other* input on which activity depends,
    not an unconditional lower bound. No assumption about graph aliases. -/
def gate (t : Term) : Option (Nat × Nat) :=
  match node t t.root with
  | .co ls "mul" [a,b] =>
    match node t a, node t b with
    | .input i x, .input j y => if ls == x && ls == y && i != j then some (i,j) else none
    | _, _ => none
  | _ => none

/-- Finite exact pull on a direct Move in the admitted TermEval fragment.
    Outer none is unknown, inner none is an actual zero fill. -/
def direct (v : Valued) (ext : Nat → Nat) (c : Coord) : Option (Nat × Option Coord) :=
  match v.nd v.term.root with
  | .move _ [(a, axes, act)] =>
    match v.nd a with
    | .input i _ =>
      if v.nodeOk v.term.root then some (i, v.pull ext v.term.root a axes act c) else none
    | _ => none
  | _ => none

open ReadsApi (showList showBit)

private def showIds := showList (fun n : Nat => toString n)

def report (t : Term) (xs : List Dims) (y : Dims) (p : Placement) : String :=
  let s := analyse t
  let dims := xs.toArray
  let inputs := (List.range t.nodes.size).filterMap fun n => do
    let .input i _ := node t n | none
    let x := dims.getD i []
    let r := atNode s n
    let localDims := x.filter fun d => localAt t s n x y d.1
    let same := showBit (diagonal t s n)
    return " ".intercalate [toString i, same, showBit r.live, showIds r.fixed, showIds r.earlier,
      showList Prod.fst localDims]
  let axes := links t s xs y p
  let entry := if xs.length == 1 && axes.isSome then view t else none
  let slots := match axes with
    | some (src,dst,attrs) =>
      " ".intercalate ["+", showIds src, showIds dst, showList (fun (l,j) => s!"{l} {j}") attrs]
    | none => "_"
  let pair := match gate t with
    | none => "_"
    | some (i,j) => s!"{i} {j}"
  let kind := match entry with
    | none => "_"
    | some _ => if diagonal t s 0 then "uniform" else "view"
  " ".intercalate [showList id inputs, slots, kind, pair]

def run : Parser String := do
  let (v,xs,y) ← Valued.parseDims
  let aux ← nat
  match ← token with
  | "pull" =>
    let ext := (← ids).toArray
    let pos := (← ids).toArray
    unless ext.size == v.term.labels.size && pos.size == ext.size do
      throw "malformed move coordinates"
    if aux != 0 then return "_"
    match direct v (ext.getD · 0) (pos.getD · 0) with
    | none => return "_"
    | some (i,none) => return s!"{i} fill"
    | some (i,some c) => return s!"{i} at " ++ showIds ((List.range ext.size).map c)
  | "row" =>
    let key ← nat
    let ext := (← ids).toArray
    let pos := (← ids).toArray
    unless ext.size == v.term.labels.size && pos.size == ext.size && key < ext.size do
      throw "malformed mask coordinates"
    if aux != 0 then return "_"
    let some (i,e) := mask v | return "_"
    return s!"{i} " ++ showIds (visible (ext.getD · 0) (pos.getD · 0) key e)
  | "image" =>
    let src ← repeatP token (← nat)
    let dst ← repeatP token (← nat)
    let attrs ← repeatP (do pure (← nat, ← nat)) (← nat)
    let params ← nat
    if aux != 0 then return "_"
    return report v.term xs y ⟨src,dst,attrs,params == 0⟩
  | _ => throw "unknown read image request"

/-- Standalone protocol entry pending integration into Queries. -/
def query (request : String) : String :=
  match run.run (tokens request).tail with
  | .ok (answer, []) => "ok " ++ answer
  | .ok _ => "error trailing tokens"
  | .error msg => "error " ++ msg

end TensorEngine.Core.ReadImage
