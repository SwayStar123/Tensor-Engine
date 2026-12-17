/- The coordinates a term's scalar program sums and the input slots indexing each: the certificate's `sums`
   (`Core/CertData.lean`'s `GOp.decideSums`, read by `Core/Coherence.lean`, `Core/Slices.lean`, `Core/Product.lean`).
   A `red` sum or mean, or an `ein`'s dropped labels, sums each of its labels: a feature label its summand does not
   select (`sel`) is a coordinate, any other a count, as is a fold or a loop. A one-label sum of an operand reading one
   entry along it (a lookup input's column, an equality relation) sums nothing. Trusted: the labelling (`Labelling`). -/
import TensorEngine.Core.ScalarTerm

namespace TensorEngine.Core.Scalar

/-- A term's labels against the op's tensors: its feature labels and, per input, the label at each logical axis. -/
structure Labelling where
  features : List Nat
  axes : List (List Nat)
  deriving Inhabited

/-- The labels along which node `n` is nonzero at a selection's entries only, given its operands' (`st`). -/
def support (st : Array (List Nat)) (n : Node) : List Nat :=
  let at_ := fun i => st[i]?.getD []
  match n.op with
  | .sel a | .partialSel a => [a]
  | .co "mul" => n.args.flatMap at_
  | .co "div" | .co "neg" | .stop => at_ (n.args.headD st.size)
  | _ => []

def supports (ns : List Node) : Array (List Nat) := ns.foldl (fun st n => st.push (support st n)) #[]

/-- The labels node `j` sums: a `red` sum's or mean's, an `ein`'s operands' labels it drops. -/
def summedAt (p : Program) (j : Nat) (n : Node) : List Nat :=
  match n.op with
  | .red how axes .. => if how == "sum" || how == "mean" then axes else []
  | .ein =>
    let own := p.labels[j]?.getD []
    (n.args.flatMap fun a => p.labels[a]?.getD []).eraseDups.filter (!own.contains ·)
  | _ => []

/-- Node `a` is nonzero at one entry along `l` per other coordinate: an equality of the plain label `l` with a
    coordinate not along it, or a `where` of two such on a condition not along `l` (`fuel`: the DAG's depth). -/
def pick (p : Program) (l : Nat) : Nat → Nat → Bool
  | 0, _ => false
  | fuel + 1, a => match p.nodes[a]? with
    | some ⟨.relation "=" i j left right, _⟩ => (i == l && left == 0 && j != l) || (j == l && right == 0 && i != l)
    | some ⟨.co "where", [c, y, z]⟩ =>
      !(p.labels[c]?.getD []).contains l && pick p l fuel y && pick p l fuel z
    | _ => false

/-- Operand `a` of a sum over `l` alone reads one entry along it: an input of a lookup encoding (`lookup`) whose one
    feature label is `l`, read by a product (`many`), a `where` of zero off a `pick`, or a `pick`. -/
def single (p : Program) (lab : Labelling) (lookup : Nat → Bool) (l : Nat) (many : Bool) (a : Nat) : Bool :=
  match p.nodes[a]? with
  | some ⟨.input k _, _⟩ => many && (p.labels[a]?.getD []).filter lab.features.contains == [l] && lookup k
  | some ⟨.co "where", [m, _, f]⟩ =>
    (match p.nodes[f]? with
      | some ⟨.const q, _⟩ => q == 0
      | _ => false) && (p.labels[f]?.getD []).isEmpty && pick p l p.nodes.length m
  | _ => pick p l p.nodes.length a

/-- Whether node `j` sums nothing: one label, along which an operand reads one entry. -/
def picks (p : Program) (lab : Labelling) (lookup : Nat → Bool) (j : Nat) (n : Node) : Bool :=
  match summedAt p j n with
  | [l] => n.args.any (single p lab lookup l ((n.op matches .ein) && n.args.length > 1))
  | _ => false

/-- Label `l` summed at node `n` is a coordinate: a feature label its operands do not select. -/
def coordinate (lab : Labelling) (sup : Array (List Nat)) (n : Node) (l : Nat) : Bool :=
  lab.features.contains l && !(n.args.flatMap fun a => sup[a]?.getD []).contains l

/-- The labels node `j` sums as coordinates and as counts (none where it `picks`). -/
def sumsAt (p : Program) (lab : Labelling) (lookup : Nat → Bool) (j : Nat) (n : Node) : List Nat × List Nat :=
  if picks p lab lookup j n then ([], []) else (summedAt p j n).partition (coordinate lab (supports p.nodes) n)

/-- The coordinates its nodes sum. -/
def coordinates (p : Program) (lab : Labelling) (lookup : Nat → Bool) : List Nat :=
  (p.nodes.zipIdx.flatMap fun (n, j) => (sumsAt p lab lookup j n).1).eraseDups

/-- Whether it sums a count: a summed label that is no coordinate, a fold or a loop. -/
def counted (p : Program) (lab : Labelling) (lookup : Nat → Bool) : Bool :=
  p.nodes.zipIdx.any fun (n, j) => (n.op matches .fold | .loop) || !(sumsAt p lab lookup j n).2.isEmpty

/-- The input slots the labelling places label `l` at: (input, logical axis). -/
def slotsOf (lab : Labelling) (l : Nat) : List (Nat × Nat) :=
  lab.axes.zipIdx.flatMap fun (ax, k) => ax.zipIdx.filterMap fun (m, a) => if m == l then some (k, a) else none

/-- Per summed coordinate, its input slots; `[[]]` (nothing covers it) where a coordinate has none or a count is summed
    beside one. -/
def summedSlots (p : Program) (lab : Labelling) (lookup : Nat → Bool) : List (List (Nat × Nat)) :=
  let comps := (coordinates p lab lookup).map (slotsOf lab)
  if comps.any (·.isEmpty) || (!comps.isEmpty && counted p lab lookup) then [[]] else comps

end TensorEngine.Core.Scalar
