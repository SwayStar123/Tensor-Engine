/- May-reads, not independence. Each instruction retains its ordered operand occurrences (including
   repeated uses), with one source bitset per instruction. Unmodelled functions are opaque in all
   arguments, loop slots top. The only positive row evidence is a local sum-of-products identity. -/
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Term.MeetCoverage

structure Program where
  dag : Valued
  /-- Ports first, then local resources (parameters, draws, buffers, callbacks). -/
  keys : Nat
  ports : Nat
  localKeys : Array (List Nat)
  auxiliary : Array (List Nat)
  features : Array Bool
  hasCoherence : Bool

def edges (p : Program) (i : Nat) := (p.dag.nd i).refs ++ p.auxiliary.getD i []

def own (p : Program) (i : Nat) : List Nat :=
  let locals := p.localKeys.getD i []
  match p.dag.nd i with
  | .input j _ => j :: locals
  | .slot _ => List.range p.keys
  | _ => locals

def transfer (p : Program) (r : Nat → Nat) (i : Nat) : Nat :=
  let seed := (own p i).foldl (fun m k => m ||| (1 <<< k)) 0
  (edges p i).foldl (fun m a => m ||| r a) seed

def support (p : Program) : Array Nat :=
  (List.range p.dag.term.nodes.size).foldl (fun r i => r.push (transfer p (r.getD · 0) i)) #[]

/-- Every reduced axis, including unnormalised sums and selectors. Loop horizons are separate. -/
def axes (t : Valued) (i : Nat) : List Nat :=
  match t.nd i with
  | .red _ over .. => over
  | .ein ls args => t.summed ls args
  | .sel _ l _ => [l]
  | _ => []

structure Row where
  axis : Nat
  value : Nat
  weight : Nat
  logits : Nat
  deriving Repr

/-- Require exactly the same exponentials and the same reduced label at both sums.
    No inference about visibility, uniformity at init or the distribution of the logits. -/
def normalized (t : Valued) (l w v : Nat) : Option Row :=
  match t.nd w with
  | .co _ "div" [e, d] =>
    match t.nd d, t.val d with
    | .red _ [k] a true, .how .sum =>
      match t.nd e with
      | .co _ "exp" [b] =>
        match t.nd b with
        | .co _ "sub" [z, s] =>
          match t.nd s with
          | .stop _ h =>
            match t.nd h, t.val h with
            | .red _ [j] u false, .how .max =>
              if l == k && l == j && e == a && z == u &&
                  (t.labelsOf z).contains l && (t.labelsOf v).contains l then some ⟨l, v, w, z⟩
              else none
            | _, _ => none
          | _ => none
        | _ => none
      | _ => none
    | _, _ => none
  | _ => none

/-- The softmax may be either factor. The witness confers no uniqueness. -/
def weighted (t : Valued) (l a b : Nat) : Option Row :=
  match normalized t l a b with
  | some q => some q
  | none => normalized t l b a

def row (t : Valued) (i : Nat) : Option Row :=
  match t.nd i with
  | .red _ [l] m true =>
    match t.nd m, t.val i with
    | .co _ "mul" [w, v], .how .sum => weighted t l w v
    | _, _ => none
  | .ein ls [w, v] =>
    match t.summed ls [w, v] with
    | [l] => weighted t l w v
    | _ => none
  | _ => none

inductive Loop where
  | none | layer | memory
  deriving Repr, BEq

def loop : Node → Loop
  | .fold .. => .layer
  | .recur .. => .memory
  | _ => .none

structure Site where
  sources : Nat
  over : List Nat
  feature : Bool
  position : Bool
  horizon : Loop
  effective : Bool
  mixture : Option Row

def site (p : Program) (r : Array Nat) (i : Nat) : Site :=
  let ls := axes p.dag i
  ⟨r.getD i 0, ls, ls.any (p.features.getD · false), ls.any (!p.features.getD · false),
   loop (p.dag.nd i), p.hasCoherence && i == p.dag.term.root, row p.dag i⟩

/-- May-pairs for a consuming claim, never a proof that a cross term vanishes. The diagonal
    (including repeated operands) lives in the individual source masks. -/
def pairs (n : Nat) : List (Nat × Nat) :=
  (List.range n).flatMap fun j => (List.range j).map (·, j)

structure Report where
  sites : Array Site
  possible : List (Nat × Nat)

/-- Collapse to may-obligations only; a reduction through an opaque movement can
    involve every logical axis of each of these inputs. -/
def collect (r : Report) (test : Site → Bool) : Nat :=
  r.sites.toList.foldl (fun m s => m ||| (if test s then s.sources else 0)) 0

def Report.along (r : Report) := collect r (·.feature)
def Report.layers (r : Report) := collect r (·.horizon == .layer)
def Report.means (r : Report) := collect r (fun s => s.position || s.horizon == .memory)
def Report.across (r : Report) := if r.means == 0 then [] else r.possible

def analyse (p : Program) : Option Report :=
  let n := p.dag.term.nodes.size
  if p.dag.term.root + 1 == n && p.ports ≤ p.keys &&
      (List.range n).all (fun i => (edges p i).all (· < i) && (own p i).all (· < p.keys)) then
    let r := support p
    some ⟨Array.ofFn (n := n) (fun i => site p r i), pairs p.ports⟩
  else none

end TensorEngine.Core.Term.MeetCoverage
