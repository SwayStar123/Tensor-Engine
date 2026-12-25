/- At init, if every summed coordinate has a parameter axis, flipping one coordinate's parameter entries negates
   those terms and fixes the inputs when the draw is fresh; or an input sliced along it (`Core/Slices.lean`) does the
   same for a block of terms. Thus the blocks are pairwise orthogonal. A zero parameter there makes every term zero
   (each is odd in it). Read per summed coordinate, and again with each premised parameter read as a draw: that reading
   rests on the premises. An averaging op's sums are those inside its average (its averaged count is decided apart,
   `Core/Overlap.lean`). Trusted: the bound graph, slice-flip symmetry (`draw`), parameter pairing (`psum`: each term
   odd in the parameter), zero parameters (`pzero`), the premises' names and the slice facts' per-op inputs.
   Soundness: Proofs/Core/Coherence.lean. -/
import TensorEngine.Core.Slices

namespace TensorEngine.Core.Coherence

open Dependence

/-- Read the sums of op `j` CLT at init. -/
def cltAt (ns : List Node) (a : Analysis) (j : Nat) : Bool :=
  (ns[j]?).any fun n => n.param.any fun p => n.psum && a.fresh n p

/-- Op `j`'s sums are exactly zero at init: every term is odd in its parameter, which is zero. -/
def zeroAt (ns : List Node) (j : Nat) : Bool :=
  (ns[j]?).any fun n => n.psum && n.pzero

/-- One op's sums at init: all read CLT from above by a draw or slice (the certificate's reading), also from below (no
    block holds two terms), all exactly zero, and per summed coordinate (`Node.sums`) its terms read CLT from above or
    zero. -/
structure Reading where
  clt : Bool
  exact : Bool
  zero : Bool
  comps : List Bool
deriving BEq

def read (ns : List Node) (cs : List Carry) : List Reading :=
  let a := analyse ns cs
  let fs := Slices.facts ns cs a
  (List.range ns.length).map fun j =>
    let whole := cltAt ns a j || zeroAt ns j
    { clt := cltAt ns a j || (ns[j]?).any (Slices.slicedSum false a fs),
      exact := cltAt ns a j || (ns[j]?).any (Slices.slicedSum true a fs), zero := zeroAt ns j,
      comps := ((ns[j]?).map fun n => n.sums.map fun comp => whole || Slices.slicedComp false a fs n comp).getD [] }

/-- Per op: its sums read CLT from above, and whether on both sides; whether its draw is independent. -/
def decide (ns : List Node) (cs : List Carry) : List Bool × List Bool × List Bool :=
  let rs := read ns cs
  (rs.map (·.clt), rs.map (·.exact), (List.range ns.length).map (independentAt ns (analyse ns cs)))

/-- `n` with its premised parameter read as a draw: what its premise states. -/
def premised (n : Node) : Node := { n with draw := n.draw || n.premise.isSome }

/-- Per op, its reading and the premises it rests on: the plain one, or, where reading every premised parameter as a
    draw changes it, that reading on every premise. -/
def readings (ns : List Node) (cs : List Carry) : List (Reading × List String) :=
  (read ns cs).zip (read (ns.map premised) cs) |>.map fun (r, q) =>
    if q == r then (r, []) else (q, (ns.filterMap (·.premise)).eraseDups)

/-- Per op, whether its inputs are pairwise uncorrelated at init (`Slices.uncorrelated`). -/
def uncorrelated (ns : List Node) (cs : List Carry) : List Bool :=
  let a := analyse ns cs
  ns.map (Slices.uncorrelated a (Slices.facts ns cs a))

end TensorEngine.Core.Coherence
