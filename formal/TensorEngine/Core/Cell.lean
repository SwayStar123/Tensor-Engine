/- Quadrature rules on a dyadic cell of width w·2^−g, from interval enclosures (`Core/Program.lean`). Soundness:
   `Proofs/Core/Cell.lean`. Lean core only. -/
import TensorEngine.Core.Program

namespace TensorEngine.Core.Interval

/-- The midpoint rule: h·V ± (h³/24)·2·sup|J2|, V ∋ f(m), A the jet over the cell. -/
def midOf (g : Nat) (w : Int) (V : Ival) (A : IJ) : Ival :=
  let e := Ival.cdiv (A.d2.mag * (w * w * w)) (12 * Ival.pow2 (3 * g))
  ⟨(V.lo * w) >>> g - e, Ival.ce g (V.hi * w) + e⟩

/-- The flat rule: h·I, I ∋ f over the cell. -/
def flatOf (g : Nat) (w : Int) (I : Ival) : Ival := ⟨(I.lo * w) >>> g, Ival.ce g (I.hi * w)⟩

end TensorEngine.Core.Interval
