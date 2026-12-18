/- A spine of full-axis operations, with one shared numeric epsilon. Rows reduce across
   columns, columns across rows. The last column step is the only fixed-sum candidate. -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.Alternating

inductive Step
  | softmax | shift | rows | cols
  deriving DecidableEq

def rounds : Nat → List Step
  | 0 => []
  | k + 1 => .rows :: .cols :: rounds k

def schedule (k : Nat) : List Step := .softmax :: .shift :: .cols :: rounds (k - 1)

structure Facts where
  fixed : Bool
  uniform : Bool

/-- Copies across columns give constant softmax rows. Copies across rows need an exact column step. -/
def check (steps : List Step) (k : Nat) (base : Rat) (rows cols : Bool) : Option Facts :=
  if 0 < k ∧ 0 ≤ base ∧ steps = schedule k then
    let fixed := decide (base = 0)
    some ⟨fixed, cols || (rows && fixed)⟩
  else none

open Protocol in
def query : Parser String := do
  let k ← nat
  let base ← rat
  let rows ← flag
  let cols ← flag
  let steps ← repeatP (do
    match ← token with
    | "softmax" => pure Step.softmax
    | "shift" => pure Step.shift
    | "rows" => pure Step.rows
    | "cols" => pure Step.cols
    | t => throw s!"unknown step {t}") (← nat)
  if !(← get).isEmpty then throw "trailing input"
  let some f := check steps k base rows cols | return "_"
  return (if f.fixed then "1" else "0") ++ (if f.uniform then "1" else "0")

end TensorEngine.Core.Alternating
