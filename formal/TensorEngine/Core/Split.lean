/- Split forward reads: an op whose forward is not one rule reading of its inputs. A parameter use whose input may
   carry the parameter's own rows (`claims.LINEAR_INIT_COHERENT`; some input in `Dependence.dependents`) or whose sum
   is declared coherent at init (`ic`); an op updating a stream whose writes `DepthTie.decide` does not show mean zero
   (they may share a part identical in every block). Soundness: `Proofs/Core/Split.lean`. Lean core only. -/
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
      (n.stream.any (· != n.out) && !mean.getD j false)

end TensorEngine.Core.Split
