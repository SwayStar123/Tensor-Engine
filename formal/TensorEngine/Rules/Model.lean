/- Executable Lean model of `tensor_engine/rules.py` (`Mono` evaluation only), checked against it by
   `tests/test_rulecheck_differential*.py`. Every kind runs its generated rule set (`Rules/Gen.lean`, semantics
   `Rules/Lang.lean`). Split by rule: `Forward`, `Delta`, `Backward`, `ParamActivation` and this file (`forward`);
   records in `Op`; proof-only helpers in `Proofs/RuleCheck/ModelSpec.lean`. -/
import TensorEngine.Rules.Delta
import TensorEngine.Rules.Forward

namespace TensorEngine.Rules

/-- The grown part's call a forward call also makes (`forward`; `Core/Cert.lean` replays the same): its live
    parameter scales and context. -/
def grownRun (p : Option ParamScales) (ctx : Ctx) : Option (ParamScales × Ctx) :=
  match p with
  | some ⟨some σ, none, some g⟩ => some (⟨some σ, some g, none⟩, { ctx with channel := "shared" })
  | _ => none

/-- `rules.forward`: the primitive's forward terms, plus, for a pretrained weight with a random part
    (`ParamScales(sigma, None, grown)`), the primitive's change rule for a live update of the grown part's size (`mu = grown`, the
    random part's `sigma` kept) with no input changing: the grown part acts on the input as an update of that size
    would. The call is made in the shared channel (a parameter update's), whatever channel `ctx` was left in; the terms
    it emits to other channels count too (`rules._Emitted`). -/
def forward (op : OpInfo) (xs : List Exp) (p : Option ParamScales) (ctx : Ctx) : RuleM (List Exp) := do
  let terms ← forwardPrim op xs p ctx
  match grownRun p ctx with
  | some (live, shared) =>
    let extra ← withEmits (delta op xs (xs.map fun _ => none) (some live) shared)
    pure (terms ++ extra)
  | none => pure terms

/-- `forward` run from given rule sets (`Core/Cert.lean`'s replay: the op's selected set `rs`, and its change rules `ds`
    for a grown part): terms and effects come from the one set the replay's claims are read from. -/
def forwardBy (rs : RuleSet) (ds : Option RuleSet) (op : OpInfo) (xs : List Exp) (p : Option ParamScales)
    (ctx : Ctx) : RuleM (List Exp) := do
  let terms ← rs.runForward op xs p ctx
  match grownRun p ctx, ds with
  | some (live, shared), some ds =>
    let extra ← withEmits (ds.runDelta op xs (xs.map fun _ => none) (some live) shared)
    pure (terms ++ extra)
  | some _, none => throw s!"NotImplementedError {op.kind}"
  | none, _ => pure terms

end TensorEngine.Rules
