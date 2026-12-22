/- Step leaves: piecewise-constant scalar functions phi x = slope * x + r x with low <= r x <= high (`Proofs/Core/Step.lean`
   on their real semantics), so a value is at most |slope| |x| + max |low| |high| and a change at most |slope| |dx| +
   (high - low), never bounded through phi'. `step.leaf <fn>` answers `slope low high`, `_` for no step leaf. -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.Step

structure Leaf where
  slope : Rat
  low : Rat
  high : Rat

def leaf : String → Option Leaf
  | "positive" | "negative" | "nonnegative" | "nonpositive" => some ⟨0, 0, 1⟩
  | "floor" => some ⟨1, -1, 0⟩
  | "ceil" => some ⟨1, 0, 1⟩
  | "round" => some ⟨1, -1/2, 1/2⟩
  | "trunc" => some ⟨1, -1, 1⟩
  | _ => none

def rat (q : Rat) : String := s!"{q.num} {q.den}"

def run : Protocol.Parser String := do
  let fn ← Protocol.token
  return match leaf fn with
    | some l => s!"{rat l.slope} {rat l.low} {rat l.high}"
    | none => "_"

end TensorEngine.Core.Step
