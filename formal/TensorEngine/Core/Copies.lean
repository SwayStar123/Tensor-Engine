/- Sums over copies in an op's gradients (`claims.BROADCAST_BACKWARD_SUM`). An operand's gradient sums the output
   entries that read one entry of it (with one entry of the parameter, for an input: a weighted contraction is no
   copy) along every output feature label its coordinates do not fix (`fixedLabels`: its nodes' labels and those a
   regroup of fixed labels makes, read one to one); there are as many as the product of those labels' sizes
   (`Proofs/Core/Copies.lean`). Over a growing count, or read coherent, such a sum is a bound, not a reading
   (`solve.copy_cut_sites`); so is one the term does not show, of a grouped parameter's members, or of a parameter
   shared by a stream's layers. Trusted: the term's labelling (`vt`). Lean core only. -/
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Copies

open Term

/-- The labels some node may read other than one to one along: a move's by any action but `copy`, `radix` or `roll`,
    a scan's, a selection's, a table's and an opaque node's. -/
def reindexed (t : Term) : List Nat :=
  t.nodes.toList.flatMap fun n => match n with
    | .move ls es => if es.all fun (_, _, a) => match a with
        | .copy | .radix .. | .roll .. => true
        | _ => false
      then [] else ls ++ es.flatMap (·.2.1)
    | .fold .. | .recur .. | .sel .. | .table .. | .opaque .. => n.labels
    | _ => []

/-- The labels fixed by the coordinates of the nodes `src` picks (by index): theirs, and those a regroup (`radix`) of
    fixed labels makes, in node order; none `reindexed` reads. -/
def fixedLabels (t : Term) (src : Nat → Node → Bool) : List Nat :=
  let unsure := reindexed t
  (t.nodes.toList.zipIdx.foldl (init := []) fun acc (n, k) =>
    if src k n then acc ++ n.labels else match n with
      | .move _ es => acc ++ es.flatMap fun (_, _, a) => match a with
        | .radix ins outs => if ins.all fun l => acc.contains l && !unsure.contains l then outs else []
        | _ => []
      | _ => acc).filter (!unsure.contains ·)

/-- The output feature dims (`y`: dim and label) whose labels `fixed` leaves out. -/
def copyDims (fixed : List Nat) (y : Dims) : List String :=
  (y.filter fun d => !fixed.contains d.2).map (·.1)

/-- A parameter leaf of the valued term. -/
def isParam (v : Valued) (k : Nat) : Node → Bool
  | .leaf _ => v.vals[k]? == some .param
  | _ => false

/-- Per input, the dims its gradient sums copies along, and those of the parameter's own gradient. -/
def sums (v : Valued) (arity : Nat) (y : Dims) : List (List String) × List String :=
  let input := fun i k n => isParam v k n || match n with
    | .input j _ => j == i
    | _ => false
  ((List.range arity).map fun i => copyDims (fixedLabels v.term (input i)) y,
   copyDims (fixedLabels v.term (isParam v)) y)

/-- What the decisions read beside the term's copy dims (`sums`; none without a parsed term). -/
structure Facts where
  sums : Option (List (List String) × List String)
  param : Bool
  grouped : Bool       -- its parameter has group axes, read alike by every member (`member_axes`)
  coherent : Bool      -- its copies read coherent: declared (`ic`, `cc`, `bm`)
  shared : Bool        -- its parameter is shared by its stream's layers (not a block's own)

/-- A copy sum along `ds` that is a bound: a dim not of fixed size, or any one read coherent. -/
def bounded (f : Facts) (fixed : String → Bool) (ds : List String) : Bool :=
  ds.any (!fixed ·) || (f.coherent && !ds.isEmpty)

/-- A bounded copy sum cuts some input's gradient (`csum`). -/
def inputs (f : Facts) (fixed : String → Bool) : Bool :=
  match f.sums with
  | none => true
  | some (ins, _) => f.grouped || ins.any (bounded f fixed)

/-- A bounded copy sum cuts the parameter's own gradient (`osum`). -/
def own (f : Facts) (fixed : String → Bool) : Bool :=
  f.param && (f.shared || match f.sums with
    | none => true
    | some (_, ds) => bounded f fixed ds)

end TensorEngine.Core.Copies
