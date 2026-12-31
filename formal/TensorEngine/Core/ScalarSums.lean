/- The coordinates a term's scalar program sums and the input slots indexing each: the certificate's `sums`
   (`Core/CertData.lean`'s `GOp.decideSums`, read by `Core/Coherence.lean`, `Core/Slices.lean`, `Core/Product.lean`),
   and whether its parameter pairs each such coordinate (`paramSums`, the node's `psum`).
   A `red` sum or mean, or an `ein`'s dropped labels, sums each of its labels: a feature label its summand does not
   select (`sel`) short of the whole axis is a coordinate; a selected label is a count (the selection's members), as
   is a label of another sort, a fold or a loop. A one-label sum of an operand reading one entry along it (a lookup
   input's column, an equality relation) sums nothing. Proved only about this classification (`summedSlots_spec`),
   not against the term's value; trusted: the labelling (`Labelling`) and the declared lookup encodings. -/
import TensorEngine.Core.ScalarParity

namespace TensorEngine.Core.Scalar

/-- A term's labels against the op's tensors: its feature labels, the selections keeping the whole axis at every size
    (node numbers) and, per input, the label at each logical axis (none: not placed). -/
structure Labelling where
  features : List Nat
  whole : List Nat
  axes : List (List Nat)
  deriving Inhabited

/-- The labels along which node `n` (number `st.size`) is nonzero at the entries of a selection not among `whole`
    only, given its operands' (`st`). -/
def support (whole : List Nat) (st : Array (List Nat)) (n : Node) : List Nat :=
  let at_ := fun i => st[i]?.getD []
  match n.op with
  | .sel a | .partialSel a => if whole.contains st.size then [] else [a]
  | .co "mul" => n.args.flatMap at_
  | .co "div" | .co "neg" | .stop => at_ (n.args.headD st.size)
  | _ => []

def supports (whole : List Nat) (ns : List Node) : Array (List Nat) :=
  ns.foldl (fun st n => st.push (support whole st n)) #[]

/-- Label `l` is selected in node `n`'s operands (`supports`). -/
def selectedIn (sup : Array (List Nat)) (n : Node) (l : Nat) : Bool :=
  (n.args.flatMap fun a => sup[a]?.getD []).contains l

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

/-- Label `l` summed at node `n` is a coordinate: a feature label its operands do not select short of the whole axis. -/
def coordinate (p : Program) (lab : Labelling) (n : Node) (l : Nat) : Bool :=
  lab.features.contains l && !selectedIn (supports lab.whole p.nodes) n l

/-- The labels node `j` sums as coordinates and as counts (none where it `picks`); a label selected along its whole axis
    is both. -/
def sumsAt (p : Program) (lab : Labelling) (lookup : Nat → Bool) (j : Nat) (n : Node) : List Nat × List Nat :=
  if picks p lab lookup j n then ([], []) else
    let ls := summedAt p j n
    (ls.filter (coordinate p lab n), ls.filter fun l => !coordinate p lab n l || selectedIn (supports [] p.nodes) n l)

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

/-- A read of the parameter. -/
def isParam : Op → Bool
  | .param .. => true
  | _ => false

/-- Every read of its parameter (`param` node) lies along label `l`. -/
def paramAlong (p : Program) (l : Nat) : Bool :=
  p.nodes.zipIdx.all fun (n, j) => !isParam n.op || (p.labels[j]?.getD []).contains l

/-- An operation that keeps its operands' coordinates: an elementwise function, a product or a reduction (no
    selection, move, patch, concatenation, fold or loop, which may send one entry to several coordinates). -/
def keepsCoordinates : Op → Bool
  | .param .. | .co _ | .sharedMul | .clamp _ | .red .. | .ein => true
  | _ => false

/-- Per node, whether it reads the parameter (itself or through its operands). -/
def paramFed (p : Program) : Array Bool :=
  p.nodes.foldl (fun st n => st.push (isParam n.op || n.args.any fun a => st[a]?.getD false)) #[]

/-- Per node, whether node `j` reads it: `j` and its operands' cone (operands precede their users, `Program.valid`). -/
def cone (p : Program) (j : Nat) : Array Bool :=
  (List.range (j + 1)).reverse.foldl (fun m k =>
    if m[k]?.getD false then ((p.nodes[k]?.map (·.args)).getD []).foldl (fun m a => m.set! a true) m else m)
    ((Array.replicate p.nodes.length false).set! j true)

/-- Every node from a parameter read to node `j`, which sums the coordinates `ls`, keeps coordinates
    (`keepsCoordinates`) and, before `j`, carries every one of `ls` (sums none of them away). -/
def keptTo (p : Program) (j : Nat) (ls : List Nat) : Bool :=
  let fed := paramFed p
  let c := cone p j
  (List.range p.nodes.length).all fun k =>
    !(c[k]?.getD false && fed[k]?.getD false) ||
      (p.nodes[k]?.any fun n => keepsCoordinates n.op) && (k == j || ls.all (p.labels[k]?.getD []).contains)

/-- Its parameter pairs every coordinate it sums (`Core/Coherence.lean`'s CLT read): it sums no count, and a node
    summing a coordinate reads its parameter only along it, through operations keeping coordinates (`keptTo`), and is
    odd in it (`parities`), so negating the parameter's entries at one coordinate negates that coordinate's terms. -/
def paramSums (p : Program) (lab : Labelling) (lookup : Nat → Bool) : Bool :=
  let par := parities p.arity p.arity p.nodes
  !counted p lab lookup && p.nodes.zipIdx.all fun (n, j) =>
    let ls := (sumsAt p lab lookup j n).1
    ls.isEmpty || (keptTo p j ls && par[j]? == some .odd && ls.all (paramAlong p))

end TensorEngine.Core.Scalar
