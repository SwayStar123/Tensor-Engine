/- Flip parity of a term's scalar projection (`tensor_engine/defn/parity.py`; the program of `Core/ScalarTerm.lean`):
   per source key, the output's parity under that key's sign flip (zero, odd, even or mixed) from the op's inputs'
   and its parameter's. Each instruction's kernel (`form`) has a law in its operands (`law`): jointly odd (sums,
   index moves, odd functions), odd in each operand and zero with one (products), odd in both and zero with the
   numerator (quotients), even and zero at zero (squares), any function of them, a constant, any function of the
   op's inputs (a recurrence), or unknown. A free slot (`choose`) is read fixed or flipped. An own-values key's
   operand is also mixed where a sum over a growing feature label or a broadcast along a feature label reads it
   (`spread`: only weakens). Soundness: `Proofs/Core/Flip.lean`. -/
import TensorEngine.Core.ScalarTerm

namespace TensorEngine.Core.Flip

open Scalar

inductive Par
  | zero
  | odd
  | even
  | mixed
  deriving DecidableEq, Inhabited

namespace Par

/-- Of a sum. -/
def merge : Par → Par → Par
  | zero, p => p
  | odd, zero => odd
  | even, zero => even
  | mixed, _ => mixed
  | odd, odd => odd
  | even, even => even
  | _, _ => mixed

/-- Of a product. -/
def mul : Par → Par → Par
  | zero, _ => zero
  | _, zero => zero
  | mixed, _ => mixed
  | _, mixed => mixed
  | odd, odd => even
  | even, even => even
  | _, _ => odd

/-- Of an even function vanishing at zero. -/
def square : Par → Par
  | odd => even
  | p => p

/-- Of a reciprocal: none claimed of a zero divisor's. -/
def inv : Par → Par
  | zero => mixed
  | p => p

/-- Even or zero: unchanged by the flip. -/
def fixed : Par → Bool
  | zero | even => true
  | _ => false

/-- An own-values key read through a sum or broadcast. -/
def blur : Par → Par
  | odd => mixed
  | p => p

end Par

def sums (ps : List Par) : Par := ps.foldr Par.merge .zero
def products (ps : List Par) : Par := ps.foldr Par.mul .even
def any (ps : List Par) : Par := if ps.all Par.fixed then .even else .mixed

inductive Law
  | input (k : Nat)
  | zero
  | fixed
  | odd
  | product
  | quotient
  | square
  | any
  | whole
  | unknown

/-- An instruction's kernel, read off its op and operand count (`Proofs/Core/Flip.lean`'s `Run` gives each its
    semantics). -/
inductive Form
  | input (k : Nat)
  | const (q : Rat)
  | fixed
  | unknown
  | add
  | sub
  | mul
  | div
  | sq
  | abs
  | act (fn : String)
  | ein
  | sum
  | moves
  | step
  | whole
  | other

def form (n : Node) : Form :=
  let one := n.args.length == 1
  let two := n.args.length == 2
  match n.op with
  | .input k _ | .param k _ => .input k
  | .const q => .const q
  | .mask | .epsilon | .leaf | .relation .. => .fixed
  | .unsupported => .unknown
  | .co fn =>
    if two && fn == "add" then .add
    else if two && fn == "sub" then .sub
    else if two && fn == "mul" then .mul
    else if two && fn == "div" then .div
    else if one && fn == "sq" then .sq
    else if one && fn == "abs" then .abs
    else if one then .act fn
    else .other
  | .sharedMul => if two then .mul else .other
  | .ein => .ein
  | .red how .. => if one && (how == "sum" || how == "mean") then .sum else .other
  | .patch | .copy | .radix | .cat | .stop | .alias => .moves
  | .fold => .step                    -- a fold runs as its step (`defn/run.py`)
  | .state | .loop => .whole
  | .sel _ | .partialSel _ | .clamp _ => .other

/-- One-operand functions odd in their operand (`Proofs/Core/Flip.lean`'s `Kernel` names them). -/
def oddFns : List String := ["neg", "identity", "tanh", "sin", "sign"]

/-- The instruction's law and the operands it reads. -/
def law (n : Node) : Law × List Nat :=
  match form n with
  | .input k => (.input k, [])
  | .const q => (if q == 0 then .zero else .fixed, [])
  | .fixed => (.fixed, [])
  | .unknown => (.unknown, [])
  | .add | .sub | .sum | .moves => (.odd, n.args)
  | .mul | .ein => (.product, n.args)
  | .div => (.quotient, n.args)
  | .sq | .abs => (.square, n.args)
  | .act fn => (if oddFns.contains fn then .odd else .any, n.args)
  | .step => (.odd, n.args.take 1)
  | .whole => (.whole, [])
  | .other => (.any, n.args)

/-- Whether node `i` reads operand `a` through a sum over a growing feature label or a broadcast along a feature
    label (`fl`: per label 0 not a feature, 1 a feature, 2 a feature whose sums grow; absent: 2). -/
def spread (labels : Array (List Nat)) (fl : Array Nat) (i : Nat) (n : Node) (a : Nat) : Bool :=
  let mine := labels[i]?.getD []
  let theirs := labels[a]?.getD []
  let grows := fun (l : Nat) => fl[l]?.getD 2 == 2
  let broadcast := mine.any fun l => !theirs.contains l && fl[l]?.getD 2 != 0
  match n.op with
  | .red _ over .. => over.any grows
  | .ein => broadcast || theirs.any fun l => !mine.contains l && grows l
  | .co _ | .sharedMul => broadcast
  | _ => false

structure Ctx where
  row : List Par              -- the inputs' parities, then the parameter's
  own : Bool
  labels : Array (List Nat)
  flags : Array Nat

def at_ (st : Array Par) (a : Nat) : Par := st[a]?.getD .mixed

def operands (c : Ctx) (st : Array Par) (n : Node) : List Par :=
  (law n).2.map fun a => if c.own && spread c.labels c.flags st.size n a then (at_ st a).blur else at_ st a

def transfer (c : Ctx) (st : Array Par) (n : Node) : Par :=
  let ps := operands c st n
  match (law n).1 with
  | .input k => c.row.getD k .mixed
  | .zero => .zero
  | .fixed => .even
  | .odd => sums ps
  | .product => products ps
  | .quotient => match ps with
    | [p, q] => p.mul q.inv
    | _ => .mixed
  | .square => match ps with
    | [p] => p.square
    | _ => .mixed
  | .any => any ps
  | .whole => any c.row
  | .unknown => .mixed

def facts (c : Ctx) (ns : List Node) : Array Par :=
  ns.foldl (fun st n => st.push (transfer c st n)) #[]

/-- The output's (last node's) parity. -/
def output (c : Ctx) (ns : List Node) : Par := at_ (facts c ns) (ns.length - 1)

/-- The output's parity with slot `k` free (a sign-symmetric draw no other op reads: flipping it with the key is also a
    symmetry): fixed if that gives a parity, else flipped. -/
def choose (c : Ctx) (k : Nat) (ns : List Node) : Par :=
  let fixed := output { c with row := c.row.set k .even } ns
  if fixed != .mixed then fixed else output { c with row := c.row.set k .odd } ns

end TensorEngine.Core.Flip
