/- A term natural in a label: built only of box operations (contractions, sums, means and maxima, pointwise functions),
   it reads no coordinate as a value, so one program computes it at every extent and holds no constant specific to
   one. `TermBind.extentFault` witnesses a fixed label natural in its op's term off its literal
   (`Proofs/Core/TermNatural.lean`). -/
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Term

/-- The labels whose extents a size reads. -/
def Size.reads : Size → List Nat
  | .axis l | .round l _ => [l]
  | .add a b | .mul a b | .div a b => a.reads ++ b.reads
  | _ => []

/-- `t` reads feature label `l` only through its box: every node is an input, a leaf, a draw, a mask, a stop, a
    contraction, a pointwise function or a reduction (none reads a coordinate as a value, a mean its extent only as
    its count), no leaf or draw along `l` but a parameter (a buffer or table along it could hold an index's constant),
    no mask is on `l`, no label's extent reads it, and `l` carries no row facts (`many`, `cap`, `tiles`). -/
def natural (t : Valued) (l : Nat) : Bool :=
  let lab := labelOf t.term l
  lab.sort == .feature && lab.tiles.isEmpty && lab.cap.isNone && !lab.many &&
    !t.term.masks.any (·.1 == l) && t.term.labels.all (fun k => !k.extent.reads.contains l) &&
    (List.range t.term.nodes.size).all fun n => match t.nd n with
      | .leaf ls => !ls.contains l || (match t.val n with | .param => true | _ => false)
      | .draw ls => !ls.contains l
      | .input .. | .masked | .stop .. | .ein .. | .co .. | .red .. => true
      | _ => false

end TensorEngine.Core.Term
