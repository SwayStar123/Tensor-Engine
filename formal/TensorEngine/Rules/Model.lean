/- Executable Lean model of `tensor_engine/rules.py` (`Mono` evaluation only), checked against it by
   `tests/test_rulecheck_differential*.py`. Every kind runs its generated rule set (`Rules/Gen.lean`, semantics
   `Rules/Lang.lean`). Split by rule: `Forward`, `Delta`, `Backward`, `ParamActivation` and this file (`forward`);
   records in `Op`; proof-only helpers in `Proofs/RuleCheck/ModelSpec.lean`. -/
import TensorEngine.Rules.Delta
import TensorEngine.Rules.Forward

namespace TensorEngine.Rules

/-- `rules.forward`: the primitive's forward terms, plus, for a pretrained weight with a random part
    (`ParamScales(sigma, None, grown)`), the primitive's change rule for a live update of the grown part's size (`mu = grown`, the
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

end TensorEngine.Rules
