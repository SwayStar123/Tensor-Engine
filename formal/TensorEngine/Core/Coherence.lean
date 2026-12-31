/- At init, if every summed coordinate has a parameter axis, flipping one coordinate's parameter entries negates
   those terms and fixes the inputs when the draw is fresh; or an input sliced along it (`Core/Slices.lean`) does the
   same for a block of terms. Thus the blocks are pairwise orthogonal. Parameter pairing (`psum`) is decided from the
   bound program (`Scalar.paramSums`). Trusted: the bound graph, slice-flip symmetry (`draw`) and the slice facts'
   per-op inputs. Soundness: Proofs/Core/Coherence.lean. -/
import TensorEngine.Core.Slices

namespace TensorEngine.Core.Coherence

open Dependence

/-- Read the sums of op `j` CLT at init. -/
def cltAt (ns : List Node) (a : Analysis) (j : Nat) : Bool :=
  (ns[j]?).any fun n => n.param.any fun p => n.psum && a.fresh n p

/-- Per op: its sums read CLT from above, and whether on both sides (no block holds two terms). -/
def decide (ns : List Node) (cs : List Carry) : List Bool × List Bool × List Bool :=
  let a := analyse ns cs
  let fs := Slices.facts ns cs a
  let ops := List.range ns.length
  (ops.map fun j => cltAt ns a j || (ns[j]?).any (Slices.slicedSum false a fs),
   ops.map fun j => cltAt ns a j || (ns[j]?).any (Slices.slicedSum true a fs),
   ops.map (independentAt ns a))

/-- Per op, whether its inputs are pairwise uncorrelated at init (`Slices.uncorrelated`). -/
def uncorrelated (ns : List Node) (cs : List Carry) : List Bool :=
  let a := analyse ns cs
  ns.map (Slices.uncorrelated a (Slices.facts ns cs a))

end TensorEngine.Core.Coherence
