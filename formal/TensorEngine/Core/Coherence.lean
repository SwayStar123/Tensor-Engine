/- At init, if every summed coordinate has a parameter axis, flipping one coordinate's parameter entries negates
   those terms and fixes the inputs when the draw is fresh. Thus the terms are pairwise orthogonal. Trusted: the
   bound graph, sign symmetry (`draw`) and parameter pairing (`psum`). Soundness: Proofs/Core/Coherence.lean. -/
import TensorEngine.Core.Dependence

namespace TensorEngine.Core.Coherence

open Dependence

/-- Read the sums of op `j` CLT at init. -/
def cltAt (ns : List Node) (cs : List Carry) (j : Nat) : Bool :=
  (ns[j]?).any fun n => n.param.any fun p => n.psum && fresh ns cs n p

def decide (ns : List Node) (cs : List Carry) : List Bool :=
  (List.range ns.length).map (cltAt ns cs)

end TensorEngine.Core.Coherence
