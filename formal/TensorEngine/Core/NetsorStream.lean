/- A repeated program as a DAG of occurrences. At one occurrence of an op,
   the one-iteration tape is exact on the slice closed under reading the
   same layer (or a shared source). Open rows use the carried edges instead.
   Reverse slices also require unchanged fan-out and VJP environments. -/
import TensorEngine.Core.NetsorTermCompile

namespace TensorEngine.Core.Netsor.Stream

open TensorEngine.Rules Cert

/-- Block containing the op which writes a tensor, by stream start. -/
@[macro_inline] def block (c : Cert) : String → Option String :=
  let names := c.streams.flatMap fun b => b.block.map (·, b.start)
  let n := names.length
  let a := buckets Prod.fst n names
  fun u => (a[bucket n u]?.getD []).lookup u

def start (c : Cert) (u : String) := c.streams.find? (·.start == u)

abbrev Key := String × Nat

/-- Last layer (zero-based), independently for each stream. -/
abbrev Depth := String → Nat

def layers (c : Cert) (d : Depth) (u : String) : List Nat :=
  List.range (((block c u).map d).getD 0 + 1)

/-- The unrolled graph, by output occurrence. The input edges are `source`;
    the term and its input labels are shared, not copied per use. -/
def unroll (c : Cert) (d : Depth) : List (GOp × Nat) :=
  c.ops.flatMap fun g => (layers c d g.out).map (g, ·)

/-- A block sees the preceding carry at its start and its own intermediates.
    External consumers see the final layer, including through the start alias. -/
def source (c : Cert) (d : Depth) (g : GOp) (k : Nat) (u : String) : Key :=
  match start c u with
  | some b =>
    if block c g.out = some b.start then
      if k = 0 then (u, 0) else (b.output, k - 1)
    else (b.output, d b.start)
  | none => match block c u with
    | none => (u, 0)
    | some a => (u, if block c g.out = some a then k else d a)

/-- Shared slots stay at zero, even inside a repeated block. -/
def slot (c : Cert) (p : Prog) (k m : Nat) : Nat :=
  if ((p.mats ++ p.vecs)[m]?).any (members (c.streams.flatMap (·.own))) then k else 0

private abbrev Set := Dag.Tree (List String)
private def has (s : Set) (u : String) := ((s.get (hash u).toNat).getD []).contains u
private def put (s : Set) (u : String) : Set :=
  let j := (hash u).toNat
  s.put (u :: (s.get j).getD []) j

structure Slice where
  forward : String → Bool
  reverse : String → Bool

/-- The gate for a cotangent contribution: even an empty gradient row
    must not be used in place of a VJP. The loss seeds the fixed root. -/
def sends (c : Cert) (D : String) (region : String → Option String) (bw : String → Bool)
    (s : Slice) (g : GOp) : Bool :=
  (region g.out).isNone && s.forward g.out &&
    (s.reverse g.out && bw g.out ||
      (termOf g).any fun t => (t.labelsOf t.term.root).any (axOf c g D t · == some Ax.fixed))

@[macro_inline] def rows (p : Prog) (b : Bool) : String → Bool :=
  members ((p.rows.filter (·.backward == b)).map (·.tensor))

/-- The postcondition checked after the scans. No hypothesis on their
    convergence, traversal order or dictionary implementation. -/
def closed (c : Cert) (p : Prog) (D : String) (s : Slice) : Bool :=
  let region := block c
  let bw := rows p true
  let starts := members (c.streams.map (·.start))
  let ends := members (c.streams.map (·.output))
  let fw := rows p false
  let produced := members (c.ops.map (·.out))
  let own := members (c.streams.flatMap (·.own))
  c.ops.all fun g =>
    ((region g.out).isSome || !own (g.param.getD "")) &&
    (!s.forward g.out || g.ins.all fun u => !starts u && s.forward u && (!produced u || fw u) &&
      ((region u).isNone || region u == region g.out)) &&
    (!s.reverse g.out || (region g.out).isNone && !starts g.out && !ends g.out) &&
    (!(g.ins.any s.reverse) || sends c D region bw s g)

/-- Taint the forward descendants of the carried inputs, and in reverse
    the ancestors of an open VJP or a changed set of readers. -/
def scan (c : Cert) (p : Prog) (D : String) : Slice :=
  let region := block c
  let bw := rows p true
  let starts := members (c.streams.map (·.start))
  let ends := members (c.streams.map (·.output))
  let fw := c.ops.foldl (fun s g =>
    if starts g.out || g.ins.any (fun u => starts u || has s u || (region u).isSome && region u != region g.out)
    then put s g.out else s) .empty
  let f := fun u => !has fw u
  let rev := c.ops.foldr (fun g s =>
    let t := if (region g.out).isSome || starts g.out || ends g.out then put s g.out else s
    if sends c D region bw ⟨f, fun u => !has t u⟩ g then t else g.ins.foldl put t) .empty
  ⟨f, fun u => !has rev u⟩

def slice (c : Cert) (p : Prog) : Option Slice :=
  let D := (widthDim c).getD ""
  let s := scan c p D
  if closed c p D s then some s else none

@[macro_inline] def eligible (c : Cert) (p : Prog) (pass : Pass) : GOp → Bool :=
  if c.streams.isEmpty then fun _ => true else
    let s := slice c p
    match pass with
    | .forward => fun g => s.any (·.forward g.out)
    | .gradient => fun g => s.any (·.reverse g.out)
    | _ => fun _ => false

end TensorEngine.Core.Netsor.Stream
