/- Whether a term's root reads every entry of an op input, each at one output coordinate of the same example: a single
   radix move of the input that regroups only position and feature labels (no batch, no key) and copies every other
   label. The reshape's `index_maps.Map.covers` is this verdict. Soundness (`Proofs/Core/Radix.lean`, `fold_sound`):
   where the executed reshape keeps the entry count, the move is a bijection of the input's entries onto the output's
   that leaves every label outside the radix, the batch among them, at its coordinate. -/
import TensorEngine.Core.Term

namespace TensorEngine.Core.Term.Covering

/-- A label a covering fold may regroup: a position or a feature. -/
def regroupable (t : Term) (l : Nat) : Bool :=
  (labelOf t l).sort == .position || (labelOf t l).sort == .feature

/-- The radix move's labels: distinct, the regrouped ones regroupable, every output label either made by the radix
    (none of the input's) or copied from the input, every input label either regrouped or copied. -/
def foldOf (t : Term) (ls lsIn axes outs : List Nat) : Bool :=
  decide ls.Nodup && decide lsIn.Nodup && decide (axes ++ outs).Nodup && axes.all lsIn.contains &&
    outs.all (fun l => ls.contains l && !lsIn.contains l) && (axes ++ outs).all (regroupable t) &&
    ls.all (fun l => outs.contains l || lsIn.contains l && !axes.contains l) &&
    lsIn.all (fun l => axes.contains l || ls.contains l)

def fold (t : Term) (i : Nat) : Bool :=
  match node t t.root with
  | .move ls [(a, axes, .radix _ outs)] => match node t a with
    | .input j lsIn => j == i && foldOf t ls lsIn axes outs
    | _ => false
  | _ => false

end TensorEngine.Core.Term.Covering
