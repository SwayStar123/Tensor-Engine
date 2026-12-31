/- Sums over copies in an op's gradients (`claims.BROADCAST_BACKWARD_SUM`). An operand's gradient sums the output
   entries that read the same entries of it with no other factor telling them apart: along each output feature label
   its term copies it along (`copied`: a label a node has that an operand depending on it lacks, unless, in a product,
   another factor carries it, a weighted contraction; every label of a node read other than one to one); there are
   as many as the product of those labels' sizes (`Proofs/Core/Copies.lean`). Its rule reads such a sum as a CLT
   sum under its claim's premises, or coherent where declared (`ic`, `cc`, `bm`): an upper bound, not a reading
   (`solve.copy_cut_sites`); so is one the term does not show, of a grouped parameter's members, or of a parameter
   shared by a stream's layers. Trusted: the term's labelling (`vt`) and that `copied` over-approximates the labels
   an operand is copied along (not proved against `TermEval`). Lean core only. -/
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Copies

open Term

/-- A product of its operands: a contraction, or a multiplication or division. -/
def product : Node → Bool
  | .ein .. => true
  | .co _ fn _ => [some Fn.mul, some Fn.div].contains (Fn.ofName fn)
  | _ => false

/-- A move that reads each operand coordinate once: every edge copies, regroups or rolls untiled (a tiled roll repeats:
    `Term.lean`'s `gather`). -/
def oneToOne (es : List Movement) : Bool :=
  es.all fun (_, _, a) => match a with
    | .copy | .radix .. => true
    | .roll _ _ tile => !tile
    | _ => false

/-- Per node in order, whether it depends on the nodes `src` picks and the labels it copies them along (see above;
    a regroup's outputs of its operand's labels are none). -/
def copied (t : Term) (src : Nat → Node → Bool) : Array (Bool × List Nat) :=
  t.nodes.toList.zipIdx.foldl (init := #[]) fun st (n, k) =>
    let get := fun a => st.getD a (false, [])
    let labels := fun a => ((t.nodes[a]?).map Node.labels).getD []
    let fresh := fun a (made : List Nat) => n.labels.filter fun l => !(labels a).contains l && !made.contains l
    st.push <| if src k n then (true, []) else if !n.refs.any fun a => (get a).1 then (false, []) else match n with
      | .ein .. | .co .. | .red .. | .stop .. =>
        let others := fun i => if product n then (n.operands.eraseIdx i).flatMap labels else []
        (true, n.operands.zipIdx.flatMap fun (a, i) => if (get a).1 then (get a).2 ++ fresh a (others i) else [])
      | .move ls es => if !oneToOne es then (true, ls) else
        (true, (es.filter fun (a, _, _) => (get a).1).flatMap fun (a, _, x) => (get a).2 ++ fresh a (match x with
          | .radix ins outs => if ins.all (labels a).contains then outs else []
          | _ => []))
      | _ => (true, n.labels)

/-- The output feature dims (`y`: dim and label) along labels in `copies`. -/
def copyDims (copies : List Nat) (y : Dims) : List String :=
  (y.filter fun d => copies.contains d.2).map (·.1)

/-- A parameter leaf of the valued term. -/
def isParam (v : Valued) (k : Nat) : Node → Bool
  | .leaf _ => v.vals[k]? == some .param
  | _ => false

/-- Per input, the dims its gradient sums copies along, and those of the parameter's own gradient. -/
def sums (v : Valued) (arity : Nat) (y : Dims) : List (List String) × List String :=
  let along := fun src => match (copied v.term src)[v.term.root]? with
    | some (_, ls) => copyDims ls y
    | none => y.map (·.1)
  ((List.range arity).map fun i => along fun _ n => match n with
      | .input j _ => j == i
      | _ => false,
   along (isParam v))

/-- What the decisions read beside the term's copy dims (`sums`; none without a parsed term). -/
structure Facts where
  sums : Option (List (List String) × List String)
  param : Bool
  grouped : Bool       -- its parameter has group axes, read alike by every member (`member_axes`)
  coherent : Bool      -- its copies read coherent: declared (`ic`, `cc`, an init `bm` mean)
  shared : Bool        -- its parameter is shared by its stream's layers (not a block's own)

/-- A copy sum along `ds` read coherent: a bound. -/
def bounded (f : Facts) (ds : List String) : Bool := f.coherent && !ds.isEmpty

/-- A bounded copy sum cuts some input's gradient (`csum`). -/
def inputs (f : Facts) : Bool :=
  match f.sums with
  | none => true
  | some (ins, _) => f.grouped || ins.any (bounded f)

/-- A bounded copy sum cuts the parameter's own gradient (`osum`). -/
def own (f : Facts) : Bool :=
  f.param && (f.shared || match f.sums with
    | none => true
    | some (_, ds) => bounded f ds)

end TensorEngine.Core.Copies
