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

/-- `solve._delta_terms`: the delta terms of op's output in every change channel, in the order solve runs them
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

end TensorEngine.Rules
