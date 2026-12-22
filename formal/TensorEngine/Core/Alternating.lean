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

/-- The shared DAG in postorder. A positive operand is a distance back, zero the
    one scalar epsilon. Shapes: 0 full, 1 row statistic, 2 column statistic. -/
inductive Instruction
  | input (slot : Nat)
  | stop (arg : Nat)
  | co (fn : String) (args : List Nat)
  | red (how : String) (axis groups : Nat) (restricted : Bool) (arg : Nat)
  | other
  deriving DecidableEq

abbrev Node := Nat × Instruction

/-- Axis 1 reduces the columns within each row; axis 2 the rows within each column. -/
def normalize (a : Nat) : List Node :=
  [(a, .red "sum" a 1 false 1), (a, .co "add" [1, 0]), (0, .co "div" [3, 1])]

def lower : Step → List Node
  | .softmax => [(1, .red "max" 1 1 false 1), (1, .stop 1), (0, .co "sub" [3, 1]),
                 (0, .co "exp" [1]), (1, .red "sum" 1 1 false 1), (0, .co "div" [2, 1])]
  | .shift => [(0, .co "add" [1, 0])]
  | .rows => normalize 1
  | .cols => normalize 2

def program (k : Nat) : List Node := (0, .input 0) :: (schedule k).flatMap lower

structure Facts where
  fixed : Bool
  uniform : Bool

/-- Copies across columns give constant softmax rows. Copies across rows need an exact column step. -/
def check (nodes : List Node) (k : Nat) (base : Rat) (rows cols : Bool) : Option Facts :=
  if 0 < k ∧ 0 ≤ base ∧ nodes = program k then
    let fixed := decide (base = 0)
    some ⟨fixed, cols || (rows && fixed)⟩
  else none

open Protocol in
def query : Parser String := do
  let k ← nat
  let base ← rat
  let rows ← flag
  let cols ← flag
  let nodes ← repeatP (do
    let shape ← nat
    let ins ← match ← token with
      | "in" => Instruction.input <$> nat
      | "stop" => Instruction.stop <$> nat
      | "co" => Instruction.co <$> token <*> ids
      | "red" => Instruction.red <$> token <*> nat <*> nat <*> flag <*> nat
      | "_" => pure Instruction.other
      | t => throw s!"unknown instruction {t}"
    pure (shape, ins)) (← nat)
  if !(← get).isEmpty then throw "trailing input"
  let some f := check nodes k base rows cols | return "_"
  return (if f.fixed then "1" else "0") ++ (if f.uniform then "1" else "0")

end TensorEngine.Core.Alternating
