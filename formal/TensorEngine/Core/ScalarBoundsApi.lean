import TensorEngine.Core.ScalarApi
import TensorEngine.Core.ScalarBounds

namespace TensorEngine.Core.ScalarApi

open Protocol Scalar

def bounds : Parser String := do
  let result ← match ← token with
    | "mul" => do
      let m ← Multiplier.mk <$> rat <*> rat <*> rat <*> rat <*> flag
      let s := scaled m (← range).sign (← flag)
      pure (String.join ([s.nn, s.pos, s.np, m.known, carriesStrict m].map bit))
    | "strict" => do pure (bit (strictImage (← flag) (← flag)))
    | "mean" => do pure (bit (evenPart (← rat) (← rat)))
    | "shift" => do
      let q := shiftedMean (← flag) (← rat) (← rat)
      pure (toString q.num ++ "/" ++ toString q.den)
    | "hazards" => do
      let xs ← repeatP (do
        match ← token with
        | "image" => Hazard.image <$> nat <*> nat
        | "sel" => Hazard.selection <$> flag
        | "max" => if ← flag then (Hazard.maximum ∘ some) <$> nat else pure (.maximum none)
        | "clamp" => pure Hazard.clamp
        | t => throw s!"unknown hazard {t}") (← nat)
      let (d, k) := hazards xs
      pure (bit d ++ bit k)
    | t => throw s!"unknown bound {t}"
  if !(← get).isEmpty then throw "trailing input"
  return result

end TensorEngine.Core.ScalarApi
