/- `primcheck_term`: a primitive's term value and reverse-mode derivative (`TensorEngine/Core/TermEval.lean`) on Float,
   for `tests/test_lean_differential_term.py`. Protocol: `PrimCheck/Parse.lean`. One op:
     term <valued term> <k> <extent>[k] <data> dy  ->  every node's value, then vjpInput of each input node, then
                                                       vjpLeaf of each parameter or factor leaf
   The valued term is `Core/TermEvalApi.lean`'s wire, the extents one per label. Every tensor is over its node's label
   box, row-major in its label order: the data holds each input node's, then each parameter, factor or buffer leaf's,
   then each draw's (each in node order), and `dy` is the root's cotangent. A term `evaluable` refuses is an error
   naming its first node `nodeOk` refuses; so is a max over an empty box.
   `valuesWith` / `cotangentsWith` keep each node's value and cotangent as its table over that node's box, which is
   exact: `nodeOk` makes each read only its node's labels. -/
import PrimCheck.Parse
import TensorEngine.Core.TermEvalApi

open TensorEngine.Core.Term PrimCheck

def term : Parser (List Float) := do
  let t ← Valued.parse
  unless t.evaluable do throw s!"the term is {t.refusal}"
  let exts ← TensorEngine.Core.Protocol.repeatP nat (← nat)
  unless exts.length == t.term.labels.size do throw "one extent per label"
  let ext := fun l => exts.getD l 0
  let nodes := List.range t.term.nodes.size
  -- run.py's max over no entry is −∞, which no real value is
  if nodes.any fun n => match t.nd n, t.val n with
      | .red _ over _ _, .how .max => over.any (ext · == 0)
      | _, _ => false then
    throw "a max over an empty box"
  let size := fun n => (box ext (t.labelsOf n)).length
  let mut data : Array (Array Float) := Array.replicate nodes.length #[]
  for n in t.inputNodes ++ t.suppliedNodes ++ t.drawNodes do
    data := data.set! n (values (← vector (size n))).toArray
  let dy := (values (← vector (size t.term.root))).toArray
  let read := fun n xs => (data.getD n #[]).getD (offset ext (t.labelsOf n) xs) 0
  let inputNode := fun i => (nodes.find? fun n => match t.nd n with | .input j _ => j == i | _ => false).getD 0
  let env : Env Float := ⟨ext, fun i => read (inputNode i), read, read⟩
  let store := tabulate t ext
  let load := lookup t ext
  let vs := t.valuesWith env #[] store load
  -- `vjpInput` (one node per input, `evaluable`) and `vjpLeaf` read these cotangents at their nodes
  let cs := t.cotangentsWith env #[] store load (load t.term.root dy)
  let leaves := nodes.filter fun n => match t.val n with | .param | .factor => true | _ => false
  -- a node nothing reached holds `#[]`, read as zeros
  let table := fun (ts : Array (Array Float)) n => (store n (load n (ts.getD n #[]))).toList
  pure (nodes.flatMap (table vs) ++ t.inputNodes.flatMap (table cs) ++ leaves.flatMap (table cs))

def run : String → Parser (List Float)
  | "term" => term
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
