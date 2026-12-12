/- At init, if every summed coordinate has a parameter axis, flipping one coordinate's parameter entries negates
   those terms and fixes the inputs when the draw is fresh. Thus the terms are pairwise orthogonal. Trusted: the
   bound graph, slice-flip symmetry (`draw`) and parameter pairing (`psum`). Soundness: Proofs/Core/Coherence.lean. -/
import TensorEngine.Core.Dependence

namespace TensorEngine.Core.Coherence

open Dependence

/-- Read the sums of op `j` CLT at init. -/
def cltAt (ns : List Node) (a : Analysis) (j : Nat) : Bool :=
  (ns[j]?).any fun n => n.param.any fun p => n.psum && a.fresh n p

def decide (ns : List Node) (cs : List Carry) : List Bool × List Bool :=
  let a := analyse ns cs
  let ops := List.range ns.length
  (ops.map (cltAt ns a), ops.map (independentAt ns a))

end TensorEngine.Core.Coherence
