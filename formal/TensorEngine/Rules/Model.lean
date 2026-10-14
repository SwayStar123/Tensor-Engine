/- The Lean model of the engine's per-op exponent rules (`tensor_engine/rules.py`), on exponent vectors (`Exp`).

   One function per rule, mirroring the Python case by case (same op kinds, same branches, same claims read
   with the same input names), so that a wiring bug in either shows up as a disagreement in
   `tests/test_rulecheck_differential*.py`, which compares this model with `rules.py` on every op of real
   derivations. One module per rule, so a proof imports only the rules it is about: `Forward.lean`
   (`primitive.forward` ↦ `forwardPrim`), `Delta.lean` (`delta`, `deltaChannels`), `Backward.lean` (`backward`) and
   this file (`forward`, `param_activation` ↦ `paramActivation`); their shared helpers are in `Gains.lean` and
   `Read.lean`, the records they read in `Op.lean`. The claims' coefficients are not restated: each rule imports the
   claims it reads from `Rules/Claims/`, generated from `tensor_engine/claims`. Only `Mono` evaluation is modelled
   (not the `Affine` linear-program pass, which runs the same Python code on symbolic exponents).

   Python name ↦ Lean name: `sum_gains` ↦ `sumGains`, `_effective_count` ↦ `effectiveCount`, `_prune` ↦ `prune`,
   `aligned_gain` ↦ `alignedGain`, `update_gains` ↦ `updateGains`, `propagation_gain` ↦ `propagationGain`,
   `_l2_shift` ↦ `l2Shift`, `_norm_output` ↦ `normOutput`, `_concat` / `concat_total` ↦ `concat` / `concatTotal`,
   `_product_delta` ↦ `productDelta`, `_residual_factor` ↦ `residualFactor`. Lean core only (linked into the
   `rulecheck` executable). -/
import TensorEngine.Rules.Claims.BroadcastBackwardSum
import TensorEngine.Rules.Claims.GainParamGradient
import TensorEngine.Rules.Delta
import TensorEngine.Rules.Forward

namespace TensorEngine.Rules

open Claims

/-- `rules.forward`: the primitive's forward terms, plus, for a pretrained weight with a random part
    (`pretrainedShape`), the primitive's change rule for a live update of the grown part's size (`mu = grown`, the
    random part's `sigma` kept) with no input changing: the grown part acts on the input as an update of that size
    would. The call is made in the shared channel (a parameter update's), whatever channel `ctx` was left in. -/
def forward (op : OpInfo) (xs : List Exp) (p : Option ParamScales) (ctx : Ctx) : RuleM (List Exp) := do
  let terms ← forwardPrim op xs p ctx
  match p with
  | some ⟨some σ, none, some g⟩ =>
    let extra ← delta op xs (xs.map fun _ => none) (some ⟨some σ, some g, none⟩) { ctx with channel := "shared" }
    pure (terms ++ extra)
  | _ => pure terms

/-- `rules.param_activation`: gradient entries of the effective parameter are (output grad) + this. -/
def paramActivation (op : OpInfo) (xs : List Exp) (a : Assumptions) (factor : Exp := Exp.one) : RuleM Exp := do
  if op.kind == "linear" || op.kind == "grouped" then return (← nth xs 0 "xs[0]").add factor
  let _ ← need op.paramName "op.param"
  let copies := op.outputSize.sub op.paramFanOut
  let one := Exp.one
  if op.kind == "bias" then
    return ← pick (← BROADCAST_BACKWARD_SUM.exponent [("copies", copies), ("mean", one), ("noise", one)]) a
  if op.kind == "norm" then
    return ← pick (← GAIN_PARAM_GRADIENT.exponent [("copies", copies), ("x", ← l2Shift op), ("mean", one),
                                                     ("noise", one)]) a
  if op.kind == "gain" then
    return ← pick (← GAIN_PARAM_GRADIENT.exponent [("copies", copies), ("x", ← nth xs 0 "xs[0]"), ("mean", one),
                                                     ("noise", one)]) a
  if op.kind == "lerp" then
    let x := (← nth xs 0 "xs[0]").max (← nth xs 1 "xs[1]")
    return ← pick (← GAIN_PARAM_GRADIENT.exponent [("copies", copies), ("x", x), ("mean", one), ("noise", one)]) a
  if op.kind == "residual" then
    let x := (← nth xs 0 "xs[0]").max (← nth xs 1 "xs[1]")
    let activation ← pick (← GAIN_PARAM_GRADIENT.exponent
      [("copies", copies), ("x", x), ("mean", one), ("noise", one)]) a
    return factor.add activation
  if op.kind == "pool" then
    return ← nth (← BLOCK_SOFTMAX_DERIVATIVE.exponent
      [("v", ← nth xs 0 "xs[0]"), ("size", ← need op.block "attrs[block].size")]) 0 "d_bias"
  if op.kind == "depth_read" then
    let n ← need op.depth "the depth stack's sources"
    let weight ← nth (← DEPTHMIX_UNIFORM_WEIGHTS.exponent [("sources", n)]) 0 "weight"
    let values ← maxOf xs
    let training := (values.add (← alignedGain op.outputSize "aligned")).add (← alignedGain n "aligned")
    let init := (values.add (← alignedGain op.outputSize "independent")).add (← alignedGain n "independent")
    return (← pick [training.add weight, init.add weight] a)
  if op.kind == "shortconv" then return ← nth xs 0 "xs[0]"
  if op.kind == "sink_softmax" then
    let keys ← need op.keys "attrs[keys]"
    let weight ← nth (← SINK_SOFTMAX_NORMALISATION.exponent [("keys", keys)]) 0 "weight"
    let common := (← effectiveCount keys (if a.gradientScale == "training" then "aligned" else "independent")).neg.smul (1 / 2)
    return weight.add (← pick (← CONVEX_MEAN_PLUS_NOISE.exponent
      [("size", keys), ("mean", Exp.one.add common), ("noise", Exp.one)]) a)
  throw s!"NotImplementedError {op.kind}"

end TensorEngine.Rules
