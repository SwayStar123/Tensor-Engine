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

end TensorEngine.Core.Time
