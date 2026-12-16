/- `primcheck_term`: a primitive's term value and reverse-mode derivative (`TensorEngine/Core/TermEval.lean`) on Float,
   for `tests/test_lean_differential_term.py`. Protocol: `PrimCheck/Parse.lean`. One op:
     term <valued term> <k> <extent>[k] <data> dy  ->  every node's value, then vjpInput of each input node, then
                                                       vjpLeaf of each parameter or factor leaf
   The valued term is `Core/TermEvalApi.lean`'s wire, the extents one per label. Every tensor is over its node's label
   box, row-major in its label order: the data holds each input node's, then each parameter, factor or buffer leaf's,
   then each draw's (each in node order), and `dy` is the root's cotangent. A term `evaluable` refuses is an error.
   Each node's value and cotangent is tabulated once (`term`): `TermEval`'s closures recompute shared operands. -/
import PrimCheck.Parse
import TensorEngine.Core.TermEvalApi

open TensorEngine.Core.Term PrimCheck

/-- Every coordinate of the box over the labels `ls`, row-major. -/
def box (ext : Nat → Nat) : List Nat → List (List Nat)
  | [] => [[]]
  | l :: ls => (List.range (ext l)).flatMap fun k => (box ext ls).map (k :: ·)

/-- The row-major offset of the coordinates `xs` in the box over `ls`. -/
def offset (ext : Nat → Nat) (ls xs : List Nat) : Nat :=
  (ls.zip xs).foldl (fun acc (l, x) => acc * ext l + x) 0

def floats (n : Nat) : Parser (Array Float) := do
  let mut xs := #[]
  for _ in [0:n] do
    xs := xs.push (← float)
  pure xs

def supplied (t : Valued) (n : Nat) : Bool := match t.nd n, t.val n with
  | .leaf _, .param | .leaf _, .factor | .leaf _, .buffer => true
  | _, _ => false

def isInput (t : Valued) (n : Nat) : Bool := match t.nd n with
  | .input .. => true
  | _ => false

def isDraw (t : Valued) (n : Nat) : Bool := match t.nd n with
  | .draw _ => true
  | _ => false

/-- `f` over node `n`'s label box, row-major. -/
def tabulate (t : Valued) (ext : Nat → Nat) (n : Nat) (f : Tensor Float) : Array Float :=
  ((box ext (t.labelsOf n)).map fun xs => f (Coord.put (fun _ => 0) (t.labelsOf n) xs)).toArray

/-- Node `n`'s table as a tensor. -/
def lookup (t : Valued) (ext : Nat → Nat) (tables : Array (Array Float)) (n : Nat) : Tensor Float :=
  fun c => (tables.getD n #[]).getD (offset ext (t.labelsOf n) ((t.labelsOf n).map c)) 0

/-- `Valued.values` and `Valued.cotangents` with each node's tensor tabulated once over its box: the forward pass
    applies `step` to the finished tables, the reverse sweep adds each `send` contribution to its operand's table
    (what `addAt` adds), so `vjpInput` (one node per input) and `vjpLeaf` are the tables of their nodes. -/
def term : Parser (List Float) := do
  let t ← Valued.parse
  unless t.evaluable do throw "the term is not evaluable"
  let exts ← TensorEngine.Core.Protocol.repeatP nat (← nat)
  unless exts.length == t.term.labels.size do throw "one extent per label"
  let ext := fun l => exts.getD l 0
  let nodes := List.range t.term.nodes.size
  let size := fun n => (box ext (t.labelsOf n)).length
  let mut data : Array (Array Float) := Array.replicate nodes.length #[]
  for n in nodes.filter (isInput t) ++ nodes.filter (supplied t) ++ nodes.filter (isDraw t) do
    data := data.set! n (← floats (size n))
  let dy ← floats (size t.term.root)
  let inputNode := fun i => (nodes.find? fun n => match t.nd n with | .input j _ => j == i | _ => false).getD 0
  let read := fun n xs => (data.getD n #[]).getD (offset ext (t.labelsOf n) xs) 0
  let env : Env Float := ⟨ext, fun i => read (inputNode i), read, read⟩
  let vs := nodes.foldl (fun vs n => vs.push (tabulate t ext n (t.step env (lookup t ext vs) n))) #[]
  let init := (nodes.map fun n => Array.replicate (size n) 0).toArray.set! t.term.root dy
  let cs := nodes.foldr (fun n cs =>
    (t.send env (lookup t ext vs) n (lookup t ext cs n)).foldl (fun cs (a, f) =>
      cs.modify a fun g => (g.zip (tabulate t ext a f)).map fun (x, y) => x + y) cs) init
  let inputs := nodes.filter (isInput t) |>.flatMap fun n => (cs.getD n #[]).toList
  let leaves := nodes.filter (fun n => match t.val n with | .param | .factor => true | _ => false)
    |>.flatMap fun n => (cs.getD n #[]).toList
  pure (vs.toList.flatMap Array.toList ++ inputs ++ leaves)

def run : String → Parser (List Float)
  | "term" => term
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
