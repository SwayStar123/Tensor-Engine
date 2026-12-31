/- Split forward reads: an op whose forward is not one rule reading of its inputs. A parameter use's input may carry
   the parameter's own rows (`claims.LINEAR_INIT_COHERENT`: some input depends on its draw, `Dependence.dependents`), or
   its sum is read coherent at init (the declared `ic`); a stream update's writes may add a part identical in every
   block (`DepthTie.decide` does not show them mean zero). Elsewhere the forward is one reading: the inputs are
   invariant to the parameter's value and the writes flip together. Soundness: `Proofs/Core/Split.lean`. Lean core
   only. -/
import TensorEngine.Core.DepthTie

namespace TensorEngine.Core.Split

open Dependence

/-- Some input of `n` may depend on parameter `p`'s value: it is in `dependents`, or that closure did not settle. -/
def readsOwn (deps : Option (List String)) (n : Node) : Bool :=
  match deps with
  | some ts => n.ins.any ts.contains
  | none => true

/-- Per op, whether its forward reads may be split (`mean`: `DepthTie.decide`; `coherent`: its sum read coherent at
    init). -/
def decide (ns : List Node) (cs : List Carry) (mean : List Bool) (coherent : String → Bool) : List Bool :=
  ns.zipIdx.map fun (n, j) =>
    (n.param.any fun p => readsOwn (dependents ns cs p) n || coherent n.out) ||
      ((DepthTie.carryOf cs n).isSome && !mean.getD j false)

end TensorEngine.Core.Split
