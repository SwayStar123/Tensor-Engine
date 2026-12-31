/- Exposure changes both data units by the same factor. Soundness: Proofs/Core/TimeUnits.lean. -/
import TensorEngine.Core.Scale

namespace TensorEngine.Core.Time

open TensorEngine.Rules

/-- Power of batch at fixed step count. -/
def unitDegree (x : Exp) : Rat := x.get "batch" + x.get "tokens"

def shiftMono (E x : Exp) : Exp :=
  let b := unitDegree x
  if b = 0 then x else Exp.add x (Exp.smul b E)

/-- Read a scale at batch and tokens multiplied by E. -/
def unitShift (E : Exp) (s : Scale) : Scale := s.map (List.map (shiftMono E))

/-- Exponents in the schedule's own coordinates: own batch B E, K = D / B, and the other axes net of the shift. -/
def own (E x : Exp) : Exp :=
  let u := unitDegree x
  let y := x - Exp.smul u E
  Exp.build ("batch" :: y.axes) fun a => if a == "batch" then u else y.get a

/-- At most `y` wherever the own batch, K and every other axis are at least one; under an exposure that moves batch
    or tokens itself only equal monomials are ordered. -/
def ownLe (E x y : Exp) : Bool :=
  x == y || E.get "batch" == 0 && E.get "tokens" == 0 && (own E x).le (own E y)

end TensorEngine.Core.Time
