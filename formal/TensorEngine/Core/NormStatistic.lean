/- A norm statistic's group from the op's bound valued term (`vt`), as `normalise.room_fields` read it: every summation
   of the term a `red` sum or mean of one group (`Val.how`) over one set of feature labels on dims; its entries per
   statistic where each dim is fixed (`Label.scale` 1) with a traced size (`Label.base`), or whether its only unknown
   is a fixed dim without one. Read by `Core/NormGroup.lean`; proved in `Proofs/Core/NormStatistic.lean`. What a size
   is rests on the trace. Lean core only. -/
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.NormStatistic

open Term

/-- Per `red` node of the term: its reduced labels and its value data. -/
def reductions (t : Valued) : List (List Nat × Option Val) :=
  t.term.nodes.toList.zipIdx.filterMap fun (n, j) => match n with
    | .red _ over _ _ => some (over, t.vals[j]?)
    | _ => none

/-- It sums outside its `red` nodes: a contraction summing labels away, a fold or a recurrence. -/
def otherSums (t : Valued) : Bool :=
  t.term.nodes.toList.any fun n => match n with
    | .ein ls args => !(t.summed ls args).isEmpty
    | .fold .. | .recur .. => true
    | _ => false

/-- Every summation is a reduction of a permutation of `ls` by a sum or mean of one group, and `ls` are feature labels
    on dims. -/
def oneGroup (t : Valued) (ls : List Nat) : Bool :=
  !otherSums t &&
    (reductions t).all (fun (o, v) => o.isPerm ls && (v == some (.how .sum) || v == some (.how .mean))) &&
    ls.all fun l => (labelOf t.term l).sort == .feature && (labelOf t.term l).scale != 0

/-- The labels its statistic reduces (`oneGroup`); none where it has no reduction or more than one group. -/
def over (t : Valued) : Option (List Nat) :=
  (reductions t).head?.bind fun (ls, _) => if oneGroup t ls then some ls else none

/-- The traced size of label `l`'s dim (0: none traced). -/
def size (t : Valued) (l : Nat) : Nat := (labelOf t.term l).base

/-- Every reduced dim is fixed with a traced size. -/
def known (t : Valued) (ls : List Nat) : Bool := ls.all fun l => (labelOf t.term l).scale == 1 && 0 < size t l

/-- Entries per statistic where every reduced dim is fixed with a traced size (0: not decided). -/
def entries (t : Valued) : Nat := match over t with
  | some ls => if known t ls then Valued.count (size t) ls else 0
  | none => 0

/-- Every reduced dim is fixed and one has no traced size: the group's only unknown. -/
def undeclared (t : Valued) : Bool := match over t with
  | some ls => (ls.all fun l => (labelOf t.term l).scale == 1) && ls.any fun l => size t l == 0
  | none => false

end TensorEngine.Core.NormStatistic
