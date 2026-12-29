/- A marked occurrence reads only its own layer and shared ancestors, and
   no Fold. The proof permits arbitrary values at the stream boundary. -/
import TensorEngine.Core.NetsorTermCompile

namespace TensorEngine.Core.Netsor.Stream

open TensorEngine.Rules Cert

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

abbrev Slice := Prepared (String → Bool)

/-- Check the result independently of scan order and dictionary implementation.
    Every input is either shared or read from the same layer. -/
def closed (c : Cert) (p : Prog) (s : Slice) : Bool :=
  let region := block c
  let starts := members (c.streams.map (·.start))
  let rows := members ((p.rows.filter (!·.backward)).map (·.tensor))
  let produced := members (c.ops.map (·.out))
  let own := members (c.streams.flatMap (·.own))
  c.ops.all fun g =>
    ((region g.out).isSome || !own (g.param.getD "")) &&
    (!s.read g.out || g.stream.isNone && g.ins.all fun u => !starts u && s.read u &&
      (!produced u || rows u) && ((region u).isNone || region u == region g.out))

/-- Taint every Fold, its descendants and any read leaving a block. -/
def scan (c : Cert) : Slice :=
  let region := block c
  let openRows := c.ops.foldl (fun s g =>
    if g.stream.isSome || g.ins.any (fun u => has s u || (region u).isSome && region u != region g.out)
    then put s g.out else s) .empty
  ⟨fun u => !has openRows u⟩

/-- Materialise the checked predicate once, before the candidate and diagnostic
    loops. Return the prepared string reader directly: wrapping its projection
    in a lambda can move the scan under the lambda during compilation. -/
@[noinline] def slice (c : Cert) (p : Prog) : Slice :=
  if c.streams.isEmpty then ⟨fun _ => true⟩ else
    let s := scan c
    if closed c p s then s else ⟨fun _ => false⟩

def eligible (c : Cert) (p : Prog) : Pass → Slice
  | .forward => slice c p
  | _ => ⟨fun _ => c.streams.isEmpty⟩

end TensorEngine.Core.Netsor.Stream
