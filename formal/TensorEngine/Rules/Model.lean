/- Executable Lean model of `tensor_engine/rules.py` (`Mono` evaluation only), checked against it by
   `tests/test_rulecheck_differential*.py`. Rule-language kinds run the generated rule sets (`Rules/Gen.lean`,
   semantics `Rules/Lang.lean`); the others are hand-written. Split by rule: `Forward`, `Delta`, `Backward` and this
   file (`forward`, `paramActivation`); helpers in `Gains` / `Read`, records in `Op`. -/
import TensorEngine.Rules.Delta
import TensorEngine.Rules.Forward

namespace TensorEngine.Rules

open Claims

/-- `rules._Emitted`: `m`'s terms followed by the terms it emits to other channels, which are collected, not sent. -/
def withEmits (m : RuleM (List Exp)) : RuleM (List Exp) := do
  let before := (← get).emits.length
  let ts ← m
  let s ← get
  set { s with emits := s.emits.take before }
  return ts ++ (s.emits.drop before).map (·.2)

/-- `rules.forward`: the primitive's forward terms, plus, for a pretrained weight with a random part
    (`pretrainedShape`), the primitive's change rule for a live update of the grown part's size (`mu = grown`, the
    random part's `sigma` kept) with no input changing: the grown part acts on the input as an update of that size
    would. The call is made in the shared channel (a parameter update's), whatever channel `ctx` was left in; the terms
    it emits to other channels count too (`rules._Emitted`). -/
def forward (op : OpInfo) (xs : List Exp) (p : Option ParamScales) (ctx : Ctx) : RuleM (List Exp) := do
  let terms ← forwardPrim op xs p ctx
  match p with
  | some ⟨some σ, none, some g⟩ =>
    let extra ← withEmits (delta op xs (xs.map fun _ => none) (some ⟨some σ, some g, none⟩) { ctx with channel := "shared" })
    pure (terms ++ extra)
  | _ => pure terms

/-- `rules.param_activation`: gradient entries of the effective parameter are (output grad) + this. -/
def paramActivation (op : OpInfo) (xs : List Exp) (a : Assumptions) (factor : Exp := Exp.one) : RuleM Exp := do
  if let some rs := Gen.paramActivationRules op.kind then return ← rs.runParamActivation op xs a factor
  let _ ← need op.paramName "op.param"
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
