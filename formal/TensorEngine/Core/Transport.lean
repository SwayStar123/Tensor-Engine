/- Unary coordinate transport. The encoder supplies the local storage contracts of the instructions,
   not the composed facts. A copy has constant (not necessarily unit) fibre size. -/
namespace TensorEngine.Core.Transport

inductive Step
  | radix | drop | unit | identity | roll | start | replace | bc | offset | stop
  deriving DecidableEq

structure Facts where
  unchanged : Bool
  single : Bool
  active : Bool

def analyse : List Step → Facts
  | [] => ⟨true, true, true⟩
  | s :: ss =>
    let r := analyse ss
    ⟨decide (s ≠ .offset) && r.unchanged, decide (s ≠ .bc) && r.single, decide (s ≠ .stop) && r.active⟩

def parse : String → Except String Step
  | "radix" => pure .radix
  | "drop" => pure .drop
  | "unit" => pure .unit
  | "identity" => pure .identity
  | "roll" => pure .roll
  | "start" => pure .start
  | "replace" => pure .replace
  | "bc" => pure .bc
  | "offset" => pure .offset
  | "stop" => pure .stop
  | s => throw s!"unknown transport {s}"

def answer (tokens : List String) : Except String String := do
  let r := analyse (← tokens.mapM parse)
  return s!"{r.unchanged} {r.single} {r.active && r.single}"

/-- Each part of a top-level Cat reads just its own operand. Require one part for each slot. -/
def separate (arity : Nat) (parts : List Nat) : Bool :=
  decide (parts = List.range arity)

/-- Nonzero labels identify the position axes in physical order. Zero marks feature slots,
    whose images are computed separately. A transpose can move a position past a feature
    even if the two axes have identical lengths. -/
def placed (axes : List Nat) := axes.zipIdx.filter fun p => p.1 != 0

def fixes (src dst : List Nat) : Bool := decide (placed src = placed dst)

end TensorEngine.Core.Transport
