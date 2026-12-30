/- A sufficient token-separable suffix of an explicit DAG. Check both the batch
   and position labels: a position-wise batch statistic would not qualify.
   No gradient is assumed independent of its own token's matrix product. -/
import TensorEngine.Core.TermEvalApi
import TensorEngine.Rules.Fields

namespace TensorEngine.Core.Token

open Term TensorEngine.Rules

def decode (s : String) : Option Valued := do
  let "term" :: ts := Protocol.tokens (← (TensorEngine.Rules.Protocol.pctDecode s).toOption) | none
  let ((t, _, _), []) ← (Valued.parseDims.run ts).toOption | none
  return t

structure Op where
  out : String
  ins : List String
  param : Option String
  loss : Bool
  law : String
  wire : String

/-- Only per-entry boundary laws. A supplied function can see other tokens. -/
def boundary (o : Op) : Bool :=
  if o.loss then ["cross_entropy", "mse", "value"].contains o.law else o.law == "-"

def atRow (b p : Nat) (ls : List Nat) : Bool := ls.take 2 == [b,p]

/-- Every input and every computed node carries the two row labels;
    supplied leaves are independent of the replaced matrix. -/
def keeps (b p : Nat) : Node → Bool
  | .leaf _ | .draw _ => true
  | .input _ ls | .ein ls _ | .co ls _ _ => atRow b p ls
  | .red ls ds _ _ => atRow b p ls && !ds.contains b && !ds.contains p
  | _ => false

/-- The panel is indexed by exactly one batch and one position. Another
    position (or a split batch or key) must never be treated as a feature. -/
def layout (t : Valued) (b p : Nat) : Bool :=
  (List.range t.term.labels.size).all fun l =>
    l == b || l == p || (labelOf t.term l).sort == .feature

def pointwise (t : Valued) : Bool :=
  match t.labelsOf t.term.root with
  | b :: p :: _ =>
    (labelOf t.term b).sort == .batch && (labelOf t.term p).sort == .position &&
    layout t b p && t.term.root < t.term.nodes.size &&
    (List.range t.term.nodes.size).all fun n =>
      t.nodeOk n && (t.nd n).refs.all (· < n) && (t.labelsOf n).Nodup && keeps b p (t.nd n)
  | _ => false

def localOp (o : Op) : Bool := (decode o.wire).any pointwise

/-- One reverse scan. A branch unrelated to the read may conservatively
    end the suffix. No stream feedback is admitted by the caller. -/
def suffixes (ops : List Op) : List Bool :=
  ops.foldr (fun o tail => (tail.headD true && localOp o) :: tail) []

def bucket (size : Nat) (p : String) : Nat := (hash p).toNat % size

/-- Stop after a second occurrence, even for a parameter used many times. -/
def once (p : String) : List String → Bool
  | [] => false
  | x :: xs => if p == x then !xs.contains p else once p xs

def table (size : Nat) (ps : List String) : Array (List String) :=
  ps.foldl (fun bs p => bs.modify (bucket size p) (p :: ·)) (Array.replicate size [])

def flags (ops : List Op) : List Bool :=
  if ops.all boundary && ops.any (·.loss) then
    let size := ops.length + 1
    let hits := table size (ops.filterMap (·.param))
    (ops.zip (suffixes ops)).map fun (o, ok) =>
      ok && o.param.any fun p => once p (hits.getD (bucket size p) [])
  else []

end TensorEngine.Core.Token
