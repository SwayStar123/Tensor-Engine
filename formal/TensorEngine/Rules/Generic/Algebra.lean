/- The scale algebra the generic rule evaluator (`Rules/Generic/Eval.lean`, `evalG`) runs on: what a rule does to a
   scale. `Exp` (the one-ray model `Rules/Lang.lean`'s `eval` runs on) is an instance, with `eval`'s own operations;
   the verified core's scales with LP unknowns (`Core/Affine.lean`) are another, exact on every ray.
   The laws: `Proofs/Core/ScaleLaws.lean`. Lean core only. -/
import TensorEngine.Rules.Gains

namespace TensorEngine.Rules

/-- A rule's operations on scales. The orders and the nonlinear operations can fail (an order of scales carrying
    different unknowns, a ray search that gives no answer): `Except`. -/
class ScaleAlg (S : Type) where
  /-- A monomial (a size, an assumption's exponent) as a scale. -/
  ofExp : Exp → S
  add : S → S → S
  sub : S → S → S
  smul : Rat → S → S
  max : S → S → Except String S
  min : S → S → Except String S
  /-- `Mono.le` / `Envelope.le`: at most, on every ray. -/
  le : S → S → Except String Bool
  /-- `rules._prune`'s order: at most on every ray whatever the unknowns are (false where the two differ by one). -/
  pruneBelow : S → S → Except String Bool
  /-- The scales' own `saturate(x, cap)`; the evaluator takes the context's (`RuleMonad.saturated`). -/
  saturate : S → S → Except String S
  /-- Carries an LP unknown (`exponents.Affine`). -/
  unknown : S → Bool
  /-- `exponents.is_mono`. -/
  isMono : S → Bool
  /-- Is the monomial 1 (`claims.core.growing` reads its negation). -/
  isOne : S → Bool
  /-- `Mono.at` / `Envelope.at` on the ray of one axis. -/
  rate : String → S → Except String Rat

namespace ScaleAlg

variable {S : Type} [ScaleAlg S]

def one : S := ofExp Exp.one

/-- The max of the terms, `none` for none (`semantics._max`). -/
def maxList : List S → Except String (Option S)
  | [] => pure none
  | t :: ts => some <$> ts.foldlM max t

end ScaleAlg

/-- `eval`'s operations: componentwise `max` / `min`, exact on one ray (`Rules/Exp.lean`); `saturate` is `eval`'s. -/
instance : ScaleAlg Exp where
  ofExp e := e
  add := Exp.add
  sub := Exp.sub
  smul := Exp.smul
  max a b := pure (a.max b)
  min a b := pure (a.min b)
  le a b := pure (a.le b)
  pruneBelow a b := pure (pruneBelow a b)
  saturate x cap := pure (if x.le cap then x else cap)
  unknown _ := false
  isMono _ := true
  isOne e := e.isEmpty
  rate axis e := pure (e.get axis)

end TensorEngine.Rules
