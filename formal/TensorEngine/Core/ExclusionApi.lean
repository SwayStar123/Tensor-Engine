import TensorEngine.Core.Difference
import TensorEngine.Core.ScaleCodec

namespace TensorEngine.Core.ExclusionApi

open Protocol ScaleCodec Exclusion

private def name : Parser String := do StateT.lift (unescape (← token))
private def names : Parser (List String) := do repeatP name (← nat)

private def domain : Parser Scale := do
  let s ← scale
  if !s.wf then throw "a malformed exclusion"
  pure s

private def cone : Parser Cone := do
  let c ← repeatP (do pure (← name, ← mono)) (← nat)
  if (keys c).eraseDups.length != c.length then throw "a repeated cone generator"
  pure c

def run : Parser String := do
  let _ ← token
  let answer ← match ← token with
    | "cone" => do
      let s ← domain
      let c ← cone
      StateT.lift ((intersect s c).map fun w => w.elim "none" showMono)
    | "remaining" => do
      let budget ← nat
      let d ← domain
      let e ← domain
      let c ← cone
      StateT.lift ((remaining c d e budget).map toString)
    | "point" => do pure (toString (point (← domain) (← mono)))
    | "signs" => do
      let groups ← repeatP (do repeatP rat (← nat)) (← nat)
      if groups.isEmpty || groups.any List.isEmpty then throw "a malformed exclusion"
      pure (toString (hits groups))
    | "covers" => do pure (toString (covers (← mono) (← names)))
    | "mixed" => do pure (toString (mixed (← mono) (← repeatP names (← nat)) (← repeatP names (← nat))))
    | op => throw s!"unknown exclusion query '{op}'"
  if !(← get).isEmpty then throw "trailing input"
  pure answer

end TensorEngine.Core.ExclusionApi
