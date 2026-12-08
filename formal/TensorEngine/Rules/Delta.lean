/- The change rule `rules.delta` and its per-channel use (`deltaChannels`). Lean core only. -/
import TensorEngine.Rules.Gen

namespace TensorEngine.Rules

/-- `rules._Emitted`: `m`'s terms followed by the terms it emits to other channels, which are collected, not sent. -/
def withEmits (m : RuleM (List Exp)) : RuleM (List Exp) := do
  let before := (← get).emits.length
  let ts ← m
  let s ← get
  set { s with emits := s.emits.take before }
  return ts ++ (s.emits.drop before).map (·.2)

/-- `rules.delta`: terms for the change of the output in channel `ctx.channel` (`dxs[i] = none`: input i has no
    change in this channel). -/
def delta (op : OpInfo) (xs : List Exp) (dxs : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) :
    RuleM (List Exp) := do
  if let some rs := Gen.deltaRules op.kind then return ← rs.runDelta op xs dxs p ctx
  throw s!"NotImplementedError {op.kind}"

/-- The four channels of the change-graph proof, in the order solve runs them
    (shared, local, prop, prop_grown); the parameter is live only in "shared" (`frozen`: no step), and each channel's
    own terms are followed by the terms the other channels' calls emitted to it (a random W rotates a shared change
    into a local one; a map acting on a propagated change routes its init and grown parts, `actingRoutes`). -/
def deltaChannels (op : OpInfo) (xs : List Exp) (dS dL dP dG : List (Option Exp)) (p : Option ParamScales)
    (ctx : Ctx) : RuleM (List Exp × List Exp × List Exp × List Exp) := do
  let before := (← get).emits.length
  let frozen := p.map fun q => ({ q with mu := none } : ParamScales)
  let tS ← delta op xs dS p { ctx with channel := "shared" }
  let tL ← delta op xs dL frozen { ctx with channel := "local" }
  let tP ← delta op xs dP frozen { ctx with channel := "prop" }
  let tG ← delta op xs dG frozen { ctx with channel := "prop_grown" }
  let emitted := (← get).emits.drop before
  let into (c : String) : List Exp := (emitted.filter (·.1 == c)).map (·.2)
  return (tS ++ into "shared", tL ++ into "local", tP ++ into "prop", tG ++ into "prop_grown")

/-- The sweep's extra channel for coefficient steps on init vectors. A rule that cannot preserve their direction
    sees them together with its shared input changes. The init-direction calls' emits are collected into their
    channels, as `deltaChannels` collects its calls'; `deltaChannels` collects none into "init_direction", as no
    route emits there (`actingRoutes` sends to prop / prop_grown, the rules' emits go to shared / local). -/
def deltaWithForwardDirection (op : OpInfo) (xs : List Exp) (dS dL dP dG dF : List (Option Exp))
    (p : Option ParamScales) (ctx : Ctx) : RuleM (List Exp × List Exp × List Exp × List Exp × List Exp) := do
  let frozen := p.map fun q => ({ q with mu := none } : ParamScales)
  let shared := if op.keepsForwardDirection then dS else
    List.zipWith (fun a b => Exp.maxList (a.toList ++ b.toList)) dS dF
  let (tS, tL, tP, tG) ← deltaChannels op xs shared dL dP dG
    (if op.forwardDirectionUpdate then frozen else p) ctx
  let before := (← get).emits.length
  let forwardCtx := { ctx with channel := "init_direction" }
  let through ← if op.keepsForwardDirection && dF.any Option.isSome then delta op xs dF frozen forwardCtx else pure []
  let own ← if op.forwardDirectionUpdate && (p.bind (·.mu)).isSome then
    delta op xs (List.replicate dF.length none) p forwardCtx else pure []
  let emitted := (← get).emits.drop before
  let into (c : String) : List Exp := (emitted.filter (·.1 == c)).map (·.2)
  return (tS ++ into "shared", tL ++ into "local", tP ++ into "prop", tG ++ into "prop_grown",
    through ++ own ++ into "init_direction")

end TensorEngine.Rules
