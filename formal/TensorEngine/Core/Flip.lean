/- Flip parity of a term's scalar projection (`tensor_engine/defn/parity.py`; the program of `Core/ScalarTerm.lean`):
   per source key, the output's parity under that key's sign flip (zero, odd, even or mixed) from the op's inputs'
   and its parameter's. Each instruction's kernel (`form`) has a law in its operands (`law`): jointly odd (sums,
   index moves, odd functions), odd in each operand and zero with one (products), odd in both and zero with the
   numerator (quotients), even and zero at zero (squares), any function of them, a constant, or unknown. A zero is absorbed only beside finite factors and a nonzero divisor
   (`wild`). A free slot (`choose`) is read fixed or flipped (fixed on an own-values key where it is broadcast). An
   own-values key's operand is also mixed where a sum over a growing feature label or a broadcast along a feature
   label reads it (`spread`: only weakens). A recurrence's state, which starts at zero, holds the first of zero, odd,
   even that its body's `next` keeps (`choosePar`; else mixed); its loop, its `out`'s parity at that state (P490,
   R490). Soundness: `Proofs/Core/Flip.lean`. -/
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

/-- At least as wide: `merge` is the join. -/
instance : LE Par := ⟨fun p q => p.merge q = q⟩

instance : DecidableRel (α := Par) (· ≤ ·) := fun p q => inferInstanceAs (Decidable (p.merge q = q))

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
  | other

def form (n : Node) : Form :=
  let one := n.args.length == 1
  let two := n.args.length == 2
  match n.op with
  | .input k _ | .param k _ => .input k
  | .const q => .const q
  | .mask | .epsilon | .leaf .. | .draw | .relation .. => .fixed
  | .unsupported | .state | .loop => .unknown        -- a recurrence: `scan` reads it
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

/-- Whether a node's value is finite whenever its operands are (torch's arithmetic): not a quotient, a function
    other than the odd ones or an unread kernel. -/
def total (n : Node) : Bool :=
  match form n with
  | .div | .other | .unknown => false
  | .act fn => oddFns.contains fn
  | _ => true

/-- How the scans read a node: a recurrence's state, its loop (operands `[next, out]`), or a kernel. -/
inductive Role
  | state
  | loop
  | plain
  deriving DecidableEq

def role (n : Node) : Role :=
  match n.op with
  | .state => .state
  | .loop => .loop
  | _ => .plain

/-- Per node, the states it reads through operands other than a loop. -/
def reach (ns : List Node) : Array (List Nat) :=
  ns.foldl (fun r n => r.push (match role n with
    | .state => [r.size]
    | .loop => []
    | .plain => (n.args.flatMap fun a => r[a]?.getD []).eraseDups)) #[]

/-- Loops up to node `i` (inclusive). -/
def level (ns : List Node) (i : Nat) : Nat :=
  (ns.take (i + 1)).countP fun n => role n == .loop

/-- A loop's state and `next`, where its `next` reads exactly one state. -/
def closes (r : Array (List Nat)) (n : Node) : Option (Nat × Nat) :=
  match role n, n.args with
  | .loop, nx :: _ => match r[nx]?.getD [] with
    | [s] => some (s, nx)
    | _ => none
  | _, _ => none

/-- State `s`'s next: that of the first loop closing it, with no loop between them; none for any other state (it is
    read mixed). -/
def nextOf (ns : List Node) (s : Nat) : Option Nat :=
  let r := reach ns
  ((ns.findSome? fun n => (closes r n).filter (·.1 == s)).map (·.2)).filter fun nx => level ns nx == level ns s

/-- Per node, whether its value is finite (`total` over every operand), each state's read from `states`, a loop's
    from its `out`. -/
def finScan (states : Nat → Bool) (ns : List Node) : Array Bool :=
  ns.foldl (fun f n => f.push (match role n with
    | .state => states f.size
    | .loop => f[n.args.getD 1 f.size]?.getD false
    | .plain => total n && (law n).2.all fun a => f[a]?.getD false)) #[]

/-- `finScan` at the greatest fixpoint (R490 `chooseFin`): a state is finite where its `next` is with every state
    finite; if that reading does not keep itself, no state is. -/
def finite (ns : List Node) : Array Bool :=
  let assumed := finScan (fun _ => true) ns
  let keeps := fun (f : Array Bool) s => (nextOf ns s).any fun nx => f[nx]?.getD false
  let f := finScan (keeps assumed) ns
  if (List.range ns.length).all fun s => !keeps assumed s || keeps f s then f else finScan (fun _ => false) ns

structure Ctx where
  row : List Par              -- the inputs' parities, then the parameter's
  own : Bool
  labels : Array (List Nat)
  flags : Array Nat
  fin : Array Bool            -- `finite` of the program's nodes

def at_ (st : Array Par) (a : Nat) : Par := st[a]?.getD .mixed

def operands (c : Ctx) (st : Array Par) (n : Node) : List Par :=
  (law n).2.map fun a => if c.own && spread c.labels c.flags st.size n a then (at_ st a).blur else at_ st a

def rule (c : Ctx) (st : Array Par) (n : Node) : Par :=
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
  | .unknown => .mixed

/-- A product or quotient reading a zero operand beside a possibly infinite one, or a zero divisor: torch's `0 * inf`
    and `0 / 0` are NaN, so the zero is not absorbed. -/
def wild (c : Ctx) (st : Array Par) (n : Node) : Bool :=
  let zero := fun a => at_ st a == .zero
  let unbounded := fun a => !(c.fin[a]?.getD false)
  match law n with
  | (.product, args) => args.any zero && args.any unbounded
  | (.quotient, args) => args.any zero && (args.any unbounded || (args.getLast?.map zero).getD false)
  | _ => false

def transfer (c : Ctx) (st : Array Par) (n : Node) : Par :=
  if wild c st n then .mixed else rule c st n

/-- A node's parity from the earlier nodes', a state's read from `states`, a loop's its `out`'s (stacking moves
    entries). -/
def scanStep (c : Ctx) (states : Nat → Par) (st : Array Par) (n : Node) : Par :=
  match role n with
  | .state => states st.size
  | .loop => at_ st (n.args.getD 1 st.size)
  | .plain => transfer c st n

/-- Every node's parity (`scanStep`). -/
def scan (c : Ctx) (states : Nat → Par) (ns : List Node) : Array Par :=
  ns.foldl (fun st n => st.push (scanStep c states st n)) #[]

/-- The first of zero, odd, even that `N` keeps (`N p ≤ p`), else mixed: the least such where `N` is monotone. -/
def choosePar (N : Par → Par) : Par :=
  if N .zero ≤ .zero then .zero
  else if N .odd ≤ .odd then .odd
  else if N .even ≤ .even then .even
  else .mixed

def put (env : Nat → Par) (s : Nat) (p : Par) : Nat → Par := fun j => if j == s then p else env j

/-- The states' parities, solved loop by loop in closing order (`choosePar` of `next` per state, the solved ones
    fixed, the others mixed). -/
def solve (c : Ctx) (ns : List Node) : Nat → Par :=
  let r := reach ns
  ns.foldl (fun env n => match closes r n with
    | some (s, nx) =>
      if nextOf ns s == some nx then put env s (choosePar fun p => at_ (scan c (put env s p) ns) nx) else env
    | none => env) fun _ => .mixed

/-- Whether every state's parity holds its `next`'s (a state without one: mixed). -/
def posts (ns : List Node) (st : Array Par) : Bool :=
  (List.range ns.length).all fun s => match ns[s]?.map role, nextOf ns s with
    | some .state, some nx => at_ st nx ≤ at_ st s
    | some .state, none => at_ st s == .mixed
    | _, _ => true

/-- Every node's parity; the states' are checked to hold their `next`'s, else read mixed. -/
def factsRec (c : Ctx) (ns : List Node) : Array Par :=
  let st := scan c (solve c ns) ns
  if posts ns st then st else scan c (fun _ => .mixed) ns

/-- The output's (last node's) parity. -/
def outputRec (c : Ctx) (ns : List Node) : Par := at_ (factsRec c ns) (ns.length - 1)

/-- Whether slot `k` is read at a node missing one of the output's labels: broadcast along an axis it is not stored
    along. -/
def broadcast (c : Ctx) (k : Nat) (ns : List Node) : Bool :=
  let out := c.labels[ns.length - 1]?.getD []
  let reads := fun (n : Node) => match n.op with
    | .input j _ | .param j _ => j == k
    | _ => false
  (ns.zipIdx).any fun (n, i) => reads n && out.any fun l => !(c.labels[i]?.getD []).contains l

/-- The output's parity with slot `k` free (a sign-symmetric draw no other op reads: flipping it with the key is also a
    symmetry): fixed if that gives a parity, else flipped, but fixed on an own-values key where the draw is broadcast
    (the key flips one entry; the draw's flip, every entry it is broadcast to). -/
def choose (c : Ctx) (k : Nat) (ns : List Node) : Par :=
  let fixed := outputRec { c with row := c.row.set k .even } ns
  if c.own && broadcast c k ns || fixed != .mixed then fixed else outputRec { c with row := c.row.set k .odd } ns

end TensorEngine.Core.Flip
