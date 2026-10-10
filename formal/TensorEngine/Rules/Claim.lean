/- The claims' exponent readings as data: the Lean model of `tensor_engine/claims/core.py`'s `Claim.terms`,
   `Claim.exponent`, `Claim.coef`, `Claim.value` and `rules._present`. The data itself
   (`TensorEngine/Rules/Claims.lean`) is GENERATED from the Python claims by `tests/gen_rulecheck_claims.py`, so
   the model and the engine read the same coefficients. Lean core only. -/
import TensorEngine.Rules.Exp

namespace TensorEngine.Rules

/-- One claim's exponent reading: output exponent = max over `terms` of sum coef * input exponent. -/
structure Claim where
  name : String
  terms : List (List (String × Rat))
  constants : List (String × Rat) := []

/-- One contribution to a complete nonlinear input. Parameter parts retain their provenance for diagnostics. -/
structure RequirementTerm where
  scale : Exp
  parameterPart : Option String := none

/-- The rules' monad: errors (a Python exception: missing input, unsupported case) and the context's side
    effects, recorded in call order: `require_le(expr, bound)` checks and `emit(channel, term)` terms. -/
structure Effects where
  requires : List (Exp × Exp) := []
  emits : List (String × Exp) := []
  nonlinear : List (String × String × String × List RequirementTerm) := []

abbrev RuleM := StateT Effects (Except String)

def requireLe (e bound : Exp) : RuleM Unit :=
  modify fun s => { s with requires := s.requires ++ [(e, bound)] }

def emit (channel : String) (e : Exp) : RuleM Unit :=
  modify fun s => { s with emits := s.emits ++ [(channel, e)] }

def requireNondegenerate (op : String) (output : String) (what : String) (terms : List Exp) : RuleM Unit :=
  modify fun s => { s with nonlinear := s.nonlinear ++ [(op, output, what, terms.map (fun scale => { scale }))] }

def requireNondegenerateTerms (op : String) (output : String) (what : String)
    (terms : List RequirementTerm) : RuleM Unit :=
  modify fun s => { s with nonlinear := s.nonlinear ++ [(op, output, what, terms)] }

def need {α} (x : Option α) (what : String) : RuleM α :=
  match x with
  | some v => pure v
  | none => throw s!"missing {what}"

namespace Claim

/-- One term: sum of coef * input over the term's (input, coef) pairs; a zero coefficient drops the input and a
    unit one adds it as is (as `Claim.exponent` does). -/
def termValue (c : Claim) (env : List (String × Exp)) (term : List (String × Rat)) : Except String Exp :=
  term.foldlM (init := Exp.one) fun m (name, coef) =>
    if coef == 0 then pure m
    else match env.find? (fun p => p.1 == name) with
      | some (_, v) => pure (m.add (if coef == 1 then v else v.smul coef))
      | none => throw s!"claim {c.name}: no value for input {name}"

/-- `Claim.exponent`: the output exponent's terms (their max is the exponent). -/
def exponent (c : Claim) (env : List (String × Exp)) : RuleM (List Exp) :=
  StateT.lift (c.terms.mapM (c.termValue env))

/-- `rules._present`: the terms whose inputs are all present (`none`: no change in this channel). -/
def present (c : Claim) (inputs : List (String × Option Exp)) : RuleM (List Exp) :=
  let env := inputs.filterMap fun (n, v) => v.map fun x => (n, x)
  let kept := c.terms.filter fun term => term.all fun (n, _) => env.any (·.1 == n)
  ({ c with terms := kept } : Claim).exponent env

/-- `Claim.coef`: coefficient of an input in a term (0 if absent). -/
def coef (c : Claim) (i : Nat) (name : String) : Rat :=
  match c.terms[i]? with
  | some term => match term.find? (fun p => p.1 == name) with
    | some p => p.2
    | none => 0
  | none => 0

/-- `Claim.value`: a named constant. -/
def value (c : Claim) (name : String) : RuleM Rat :=
  match c.constants.find? (fun p => p.1 == name) with
  | some p => pure p.2
  | none => throw s!"claim {c.name}: no constant {name}"

end Claim

end TensorEngine.Rules
