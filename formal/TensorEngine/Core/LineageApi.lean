import TensorEngine.Core.Lineage
import TensorEngine.Core.MomentApi
import TensorEngine.Core.ScaleCodec

namespace TensorEngine.Core.LineageApi

open Protocol ScaleCodec Lineage

/-- Prefix syntax; the two source indices identify the tensor and its coordinate map. -/
def term : Nat → Parser Term
  | 0 => throw "incomplete lineage"
  | n+1 => do
    match ← token with
    | "u" => return .opaque (← nat, ← nat)
    | "s" =>
      let k ← nat
      let i ← nat
      let s ← scale
      if !s.wf then throw "malformed scale"
      return .source (k,i) s (← flag) (← flag)
    | "*" => return .mul (← rat) (← mono) (← term n)
    | "+" => return .add (← term n) (← term n)
    | "b" =>
      let pw := (← MomentApi.term n).norm
      let slope := fun (p : Moment.Poly) => p[1]?.getD 0
      let linear := fun (p : Moment.Poly) => p.headD 0 == 0 && p.length ≤ 2
      if !(pw.at0 == 0 && linear pw.minus && linear pw.pos) then throw "nonlinear half-line"
      return .bend (slope pw.minus) (slope pw.pos) (← term n)
    | _ => throw "unknown lineage term"

def run : Parser String := do
  let verb ← token
  if verb == "lineage.energy" then
    let live ← ids
    let t ← term (← get).length
    if !(← get).isEmpty then throw "trailing lineage"
    return toString (energy t live)
  if verb == "lineage.opposed" then
    let a ← term (← get).length
    let b ← term (← get).length
    if !(← get).isEmpty then throw "trailing lineage"
    return toString (opposed a b)
  let write ← flag
  let size ← mono
  let fixed ← nat
  let t ← term (← get).length
  if !(← get).isEmpty then throw "trailing lineage"
  let showWitness := fun (v : Witness) =>
    let name := match v.failure with
      | .share => "share"
      | .mean => "mean"
      | .write => "write"
    name ++ " " ++ showMono v.ray
  return " ".intercalate ((refute t size fixed write).map showWitness)

end TensorEngine.Core.LineageApi
