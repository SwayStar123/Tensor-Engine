/- The optimizer step coefficients (`calculus.Optimizer.lr`, `eps`, `weight_decay` in the multiplier-free gauge) on a
   transform's step reading (`calculus.Transform.step_reading`, a certificate's `sx` line). lr and the update-radius
   weight decay run `Rules/StepRules.lean`, generated from `calculus.STEP_RULES` (tied to Python by generation and
   `tests/test_rulelang.py`'s freshness test); entry and eps decode the reading's (claim, power) pairs, which
   `step_reading` probes from the Python transform once and refuses where the pair does not reproduce it. Not
   generated: the init-radius decay and the overrides of `Optimizer.weight_decay` / `step_entry`. Lean core only. -/
import TensorEngine.Rules.Claims.AdamDamping
import TensorEngine.Rules.Claims.AdamStepBound
import TensorEngine.Rules.Claims.SgdMomentum
import TensorEngine.Rules.Claims.SignStep
import TensorEngine.Rules.StepRules

namespace TensorEngine.Rules.Step

/-- A parameter's step reading: the claim its transform's entry exponent is, the claim and power of what its damping
    is added to (none: undamped), whether its step is per unit of its weight's scale, and whether the engine sizes its
    step at its run's peak gradient (`Optimizer.step_gradient`, not rebuilt) or its eps at another gradient than the
    stored one (`ParamResult.eps_gradient`, which `Core/StepCoef.lean` reads at both gradient scales). -/
structure Reading where
  entry : String
  eps : Option (String × Rat)
  relative : Bool
  peak : Bool
  epsSized : Bool
deriving BEq, Repr

/-- The claims a step reading may name. -/
def claims : List Claim := [Claims.SGD_MOMENTUM, Claims.ADAM_STEP_BOUND, Claims.SIGN_STEP, Claims.ADAM_DAMPING]

/-- Claim `name`'s exponent at stored gradient `g`: its one term's. -/
def read (name : String) (env : List (String × Exp)) (among : List Claim := claims) : Except String Exp := do
  let some c := among.find? (·.name == name) | throw s!"no step claim {name}"
  match ← c.terms.mapM (c.termValue env) with
  | [t] => pure t
  | ts => throw s!"claim {name}: {ts.length} terms"

/-- `Transform.entry`: the step's entry exponent per unit lr. -/
def entry (r : Reading) (g : Exp) : Except String Exp := read r.entry [("grad", g)]

/-- A step rule's environment: no op, each name bound to one term (`rulelang.semantics.bound_term`). -/
def env (values : List (String × Exp)) : Env :=
  { op := { kind := "step" }, xs := [], p := none, ctx := {}, bound := values.map fun (n, v) => (n, [v]) }

/-- A step rule's one term at `values`. -/
def run (e : Expr) (values : List (String × Exp)) : Except String Exp := do
  match ← (eval (env values) e).run' {} with
  | [t] => pure t
  | ts => throw s!"a step rule: {ts.length} terms"

/-- `Optimizer.lr` (`calculus.STEP_LR`) at stored update `mu`. -/
def lr (r : Reading) (mu g : Exp) : Except String Exp := do run StepRules.lr [("update", mu), ("entry", ← entry r g)]

/-- `Transform.eps`: eps tracks the quantity it is added to (none: undamped). -/
def eps (r : Reading) (g : Exp) : Except String (Option Exp) :=
  match r.eps with
  | none => pure none
  | some (name, power) => do pure (some ((← read name [("grad", g)]).smul power))

/-- `Optimizer.weight_decay` at the update radius (`calculus.UPDATE_DECAY`). -/
def weightDecay (lr : Exp) : Except String Exp := run StepRules.weightDecay [("lr", lr)]

/-- `sx` fields: `<entry claim> <eps claim|-> <power> <relative 0|1> <peak 0|1> <eps sized 0|1>`. -/
def Reading.parse (rat : String → Except String Rat) : List String → Except String Reading
  | [entry, eps, power, relative, peak, epsSized] => do
    let power ← rat power
    pure ⟨entry, if eps == "-" then none else some (eps, power), relative == "1", peak == "1", epsSized == "1"⟩
  | ts => throw s!"bad step reading {ts}"

end TensorEngine.Rules.Step
