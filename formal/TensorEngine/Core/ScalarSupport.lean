/- Obligations, not a nonzero inference. Uniform values and previous path flags belong to
   the current onset sweep. A fresh parameter exits the closed scalar calculation; absence of a
   pending obligation does not assert independence, support or a positive moment.
   One law discharges chart debt (`Addend.clears`): the frame adds, to a value clear of it, one port times
   obligation-free factors, and that port is a draw contracted with an obligation-free input, the draw fresh for that
   input and for every other port (`Dependence.Analysis.fresh`). An output entry is then D + k G for each entry G of
   the draw it reads (k the frame's factor times G's coefficient in the contraction, D the rest), G independent of
   (D, k); off {k = 0} its law has no atom and full support (Proofs/Core/ScalarSupport.lean: `shape_sound`,
   `clears_sound`, `fresh_addend_null`, `fresh_addend_support`; their composition is not proved).
   Trusted: the wire is the model's and is sent only by a sweep at init (a stepped parameter depends on every draw);
   a draw's entries are independent Gaussians (the law the engine's init claims are proved for; another init law
   keeps this law only as far as it has a density positive everywhere); some k is not identically zero (the
   obligation-free factors, and the producer's input not known zero: the caller's known flag of the port). -/
import TensorEngine.Core.ScalarApi
import TensorEngine.Core.Dependence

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

/-- How a node reads a target leaf. `coef`: the op's multiplier, an obligation-free port, or their entrywise product;
    `clear`: any value not reading the target; `linear`: a `coef` times the target; `affine`: a sum of a value not
    reading the target and one that is `linear` or `affine`. -/
inductive Shape
  | coef | clear | linear | affine | other
  deriving DecidableEq, Inhabited

def Shape.free : Shape → Bool
  | .coef | .clear => true
  | _ => false

def Shape.reads : Shape → Bool
  | .linear | .affine => true
  | _ => false

/-- A product, entrywise or contracted: a contraction of two coefficients may cancel. -/
def Shape.mul (entrywise : Bool) : Shape → Shape → Shape
  | .coef, .coef => if entrywise then .coef else .clear
  | .coef, .linear | .linear, .coef => .linear
  | a, b => if a.free && b.free then .clear else .other

def Shape.add (a b : Shape) : Shape :=
  if a.free && b.free then .clear
  else if (a.free && b.reads) || (a.reads && b.free) then .affine else .other

def coefLeaf (clean : List Bool) (factor : Bool) : Op → Bool
  | .input k _ => clean.getD k false
  | .leaf .. => factor
  | _ => false

def shapeStep (target : Op → Bool) (clean : List Bool) (factor : Bool) (acc : Array Shape) (n : Node) : Shape :=
  let get := fun a => acc.getD a .other
  if target n.op then .linear else
  match n.op, n.args with
  | .co "neg", [x] => get x
  | .fold, x :: _ => get x
  | .co "mul", [x, y] => Shape.mul true (get x) (get y)
  | .ein, [x, y] => Shape.mul false (get x) (get y)
  | .co "add", [x, y] | .co "sub", [x, y] => Shape.add (get x) (get y)
  | op, args => if args.all fun a => (get a).free then (if coefLeaf clean factor op then .coef else .clear) else .other

/-- Each node's shape in `target`; `clean`: the ports with no obligation, `factors`: the nodes that are the op's
    multiplier. -/
def shapes (target : Op → Bool) (clean : List Bool) (factors : Array Bool) (p : Program) : Array Shape :=
  p.nodes.zipIdx.foldl (fun acc (n, i) => acc.push (shapeStep target clean (factors.getD i false) acc n)) #[]

def shape (target : Op → Bool) (clean : List Bool) (factors : Array Bool) (p : Program) : Shape :=
  (shapes target clean factors p).getD (p.nodes.length - 1) .other

def isSlot (j : Nat) : Op → Bool
  | .input k _ => k == j
  | _ => false

def isParam : Op → Bool
  | .param .. => true
  | _ => false

/-- A candidate fresh additive draw: the frame port it enters through, that port's producer and the bound graph. -/
structure Addend where
  slot : Nat
  factors : Array Bool                -- the frame's nodes that are its op's multiplier
  producer : Program
  producerFactors : Array Bool
  producerClean : List Bool           -- the producer's ports with no chart and no pending obligation
  param : Option String               -- the frame op's own parameter
  ports : List String                 -- the frame's input tensors
  nodes : List Dependence.Node
  carries : List Dependence.Carry

/-- The producer of the slot's tensor reading every other port too, and its parameter: a draw at every use that
    none of those tensors depends on, and not the frame's own. -/
def Addend.draw (a : Addend) : Option (Dependence.Node × String) := do
  let t ← a.ports[a.slot]?
  let m ← a.nodes.find? (·.out == t)
  let p ← m.param
  let n := { m with ins := m.ins ++ a.ports.eraseIdx a.slot }
  if (Dependence.analyse a.nodes a.carries).fresh n p && a.param != some p then some (n, p) else none

def Port.clean (a : Port) := !(a.known || a.chart || a.pending)

structure Frame where
  program : Program
  ports : List Port
  zeroParam : Bool
  zeroStart : Bool
  drawStart : Array Bool
  sensitive : Bool
  addend : Option Addend := none

/-- The frame's output is D + k G for a fresh draw G (module docstring). -/
def Addend.clears (f : Frame) (a : Addend) : Bool :=
  let clean := f.ports.map Port.clean
  clean.getD a.slot false && a.ports.length == f.ports.length &&
    shape (isSlot a.slot) clean a.factors f.program == .affine &&
    shape isParam a.producerClean a.producerFactors a.producer == .linear && a.draw.isSome

def Frame.cleared (f : Frame) : Bool := f.addend.any (·.clears f)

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
  let chart := (f.ports.any Port.crosses && !f.cleared) || (closed && known)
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

def names : Parser (List String) := do repeatP token (← nat)

def name : Parser (Option String) := do
  let t ← token
  return if t == "_" then none else some t

def graphNode : Parser Dependence.Node := do
  let out ← token
  let param ← name
  let draw ← flag
  let stream ← name
  return { ins := ← names, out, param, draw, zero := false, psum := false, stream }

def carry : Parser Dependence.Carry := do
  return ⟨← token, ← token, ← names, ← names⟩

def addend (p : Program) : Parser Addend := do
  let slot ← nat
  let factors ← repeatP flag p.nodes.length
  let producer ← ScalarApi.program
  let producerFactors ← repeatP flag producer.nodes.length
  let producerClean ← repeatP flag producer.arity
  let param ← name
  let ports ← repeatP token p.arity
  let nodes ← repeatP graphNode (← nat)
  let carries ← repeatP carry (← nat)
  return ⟨slot, factors.toArray, producer, producerFactors.toArray, producerClean, param, ports, nodes, carries⟩

def run : Parser String := do
  let answer ← match ← token with
    | "frame" => do
      let p ← ScalarApi.program
      let ps ← repeatP (Port.mk <$> flag <*> flag <*> flag <*> flag <*> flag) p.arity
      let z ← flag
      let zeroStart ← flag
      let draws ← repeatP flag p.nodes.length
      let sensitive ← flag
      let addend ← if ← flag then some <$> addend p else pure none
      let r := decideFrame ⟨p, ps, z, zeroStart, draws.toArray, sensitive, addend⟩
      pure (String.join ([r.chart, r.pending, r.closed, r.boundary, r.needImage].map ScalarApi.bit))
    | "image" => do pure (ScalarApi.bit (consistent (← boundedList rat)))
    | "margin" => do pure (ScalarApi.bit (margin (← rat) (← rat)))
    | _ => throw "unknown uniform support request"
  if !(← get).isEmpty then throw "trailing input"
  return answer

end TensorEngine.Core.Scalar.Support
