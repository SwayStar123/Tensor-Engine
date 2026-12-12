import TensorEngine.Core.Lineage
import TensorEngine.Core.ScaleCodec

namespace TensorEngine.Core.LineageApi

open Protocol ScaleCodec Lineage

/-- Prefix syntax; the two source indices identify the tensor and its coordinate map. -/
def term : Nat → Parser Term
  | 0 => throw "incomplete lineage"
  | n+1 => do
    match ← token with
    | "s" =>
      let k ← nat
      let i ← nat
      let s ← scale
      if !s.wf then throw "malformed scale"
      return .source (k,i) s (← flag)
    | "*" => return .mul (← rat) (← mono) (← term n)
    | "+" => return .add (← term n) (← term n)
    | "b" => return .bend (← rat) (← rat) (← term n)
    | _ => throw "unknown lineage term"

def run : Parser String := do
  let _ ← token
  let write ← flag
  let size ← mono
  let t ← term (← get).length
  if !(← get).isEmpty then throw "trailing lineage"
  let some v := refute t size write | return "none"
  let name := match v.failure with
    | .share => "share"
    | .mean => "mean"
    | .write => "write"
  return name ++ " " ++ showMono v.ray

end TensorEngine.Core.LineageApi
