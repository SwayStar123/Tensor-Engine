/- Obligations, not a nonzero inference. Uniform values and previous path flags belong to
   the current onset sweep. A fresh parameter exits the closed scalar calculation; absence of a
   pending obligation does not assert independence, support or a positive moment. -/
import TensorEngine.Core.ScalarApi

namespace TensorEngine.Core.Scalar.Support

open Protocol

structure Port where
  known : Bool
  reset : Bool
  chart : Bool
  direct : Bool
  pending : Bool
  deriving Inhabited

def Port.crosses (a : Port) := a.chart && (!a.reset || a.direct)

/-- A stored draw, or a zero start that has since moved under the sweep's step law.
    Neither condition can release a parameter currently held at zero. -/
def fresh (zeroParam zeroStart drawStart : Bool) : Op → Bool
  | .param .. => !zeroParam && (zeroStart || drawStart)
  | _ => false

/-- A mask can be deterministic, or retain an unsupported value on every live entry.
    A nonfresh stored parameter also needs an image law, not just its default start. -/
def needsKernel : Op → Bool
  | .draw | .param .. => true
  | _ => false

/-- An arithmetic or scalar application, including the shared-input product encoding. -/
def application : Op → Bool
  | .co _ | .clamp _ | .sharedMul => true
  | _ => false

structure Frame where
  program : Program
  ports : List Port
  zeroParam : Bool
  zeroStart : Bool
  drawStart : Array Bool
  sensitive : Bool

structure Verdict where
  chart : Bool
  pending : Bool
  closed : Bool
  boundary : Bool
  needImage : Bool

def decideFrame (f : Frame) : Verdict :=
  let closed := !f.ports.isEmpty && f.program.nodes.zipIdx.all fun (n,i) =>
    !fresh f.zeroParam f.zeroStart (f.drawStart.getD i true) n.op
  let known := f.ports.all (·.known)
  let chart := f.ports.any Port.crosses || (closed && known)
  let pending := closed && f.ports.all fun p => p.known || p.pending
  let site := f.program.nodes.getLast?.any fun n => application n.op
  let unbound := f.program.nodes.any fun n => needsKernel n.op
  ⟨chart, pending, closed, chart && f.sensitive && !known, pending && (unbound || (site && !known))⟩

/-- The arithmetic image and all executed points agree on zero, or have strict support. -/
def consistent (points : List Rat) : Bool :=
  points.all (· == 0) || points.all fun q => decide (Precision.half.halfUlp < q ∨ q < -Precision.half.halfUlp)

/-- Conditional error budget for a square: one bfloat16 unit roundoff times 1 + the
    upper bound. Binary16 has the smallest finite range among the supported dtypes. -/
def margin (lo hi : Rat) : Bool :=
  let error := (1 + hi) / 256
  decide (0 < lo - error ∧ hi + error < 65504 ^ 2)

def run : Parser String := do
  let answer ← match ← token with
    | "frame" => do
      let p ← ScalarApi.program
      let ps ← repeatP (Port.mk <$> flag <*> flag <*> flag <*> flag <*> flag) p.arity
      let z ← flag
      let zeroStart ← flag
      let draws ← repeatP flag p.nodes.length
      let r := decideFrame ⟨p, ps, z, zeroStart, draws.toArray, ← flag⟩
      pure (String.join ([r.chart, r.pending, r.closed, r.boundary, r.needImage].map ScalarApi.bit))
    | "image" => do pure (ScalarApi.bit (consistent (← boundedList rat)))
    | "margin" => do pure (ScalarApi.bit (margin (← rat) (← rat)))
    | _ => throw "unknown uniform support request"
  if !(← get).isEmpty then throw "trailing input"
  return answer

end TensorEngine.Core.Scalar.Support
