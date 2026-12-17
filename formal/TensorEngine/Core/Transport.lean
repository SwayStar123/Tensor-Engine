/- Unary coordinate transport. The encoder supplies the local storage contracts of the instructions,
   not the composed facts. A copy has constant (not necessarily unit) fibre size. -/
namespace TensorEngine.Core.Transport

inductive Step
  | view | copy | offset | stop
  deriving DecidableEq

structure Facts where
  unchanged : Bool
  single : Bool
  active : Bool

def analyse : List Step → Facts
  | [] => ⟨true, true, true⟩
  | s :: ss =>
    let r := analyse ss
    ⟨decide (s ≠ .offset) && r.unchanged, decide (s ≠ .copy) && r.single, decide (s ≠ .stop) && r.active⟩

def parse : String → Except String Step
  | "radix" | "drop" | "unit" | "identity" | "fold" | "roll" => pure .view
  | "bc" => pure .copy
  | "offset" => pure .offset
  | "stop" => pure .stop
  | s => throw s!"unknown transport {s}"

def answer (tokens : List String) : Except String String := do
  let r := analyse (← tokens.mapM parse)
  return s!"{r.unchanged} {r.single} {r.active && r.single}"

/-- Each part of a top-level Cat reads just its own operand. Require one part for each slot. -/
def separate (arity : Nat) (parts : List Nat) : Bool :=
  decide (parts = List.range arity)

end TensorEngine.Core.Transport
