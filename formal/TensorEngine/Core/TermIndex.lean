/- Index substitutions along a term's data edges. The outermost index of a coordinate is applied last.
   A join keeps a small union of alternatives, widening to unknown rather than listing paths. -/

namespace TensorEngine.Core.Term


/-- Extents as written, with sizes of labels and fractional crops. -/
inductive Size where
  | lit (n : Int)
  | dim (name : String)
  | axis (id : Nat)
  | round (id : Nat) (q : Rat)
  | add (a b : Size)
  | mul (a b : Size)
  | div (a b : Size)
  | unknown
  deriving Repr, Inhabited, DecidableEq, BEq

structure Frame where
  lo : Size
  hi : Size
  stride : Size
  dilation : Size
  kernel : Size
  deriving Repr, Inhabited, DecidableEq, BEq

/-- An operation on one coordinate. A bound coordinate ranges over all entries of its label. -/
inductive Action where
  | copy
  | bind
  | earlier (row : Nat)
  | table (row : Nat) (data : List (List Int))
  | affine (window : Nat) (tap : Option Nat) (frames : List Frame)
  | roll (out : Nat) (shift : Size) (tile : Bool)
  | pick (k : Int)
  | slice (out : Nat) (start stop step : Option Int)
  | gather (out : Nat) (ids : List Int)
  | part (out i : Nat) (axes : List Nat)
  | radix (axes outs : List Nat)
  | unknown
  deriving Repr, Inhabited, DecidableEq, BEq

/-- Which coordinate to substitute into the principal argument. -/
def Action.source (l : Nat) : Action → Nat
  | .earlier w | .table w _ | .affine w .. | .roll w .. | .slice w .. | .gather w .. | .part w .. => w
  | _ => l

inductive Expr where
  | output (l : Nat)
  | bound (l : Nat)
  | apply (l : Nat) (op : Action) (arg : Expr)
  | unknown
  deriving Repr, Inhabited, DecidableEq, BEq

abbrev Indices := List (Nat × List Expr)

def lookup (xs : Indices) (l : Nat) : List Expr := (xs.lookup l).getD [.unknown]

def substitute (xs : Indices) (l : Nat) (op : Action) : List Expr :=
  match op with
  | .copy => lookup xs l
  | .bind => [.bound l]
  | .unknown => [.unknown]
  | .pick k => [.apply l (.pick k) .unknown]
  | .radix _ outs =>
    if outs.all fun w => lookup xs w == [.output w] then [.apply l op .unknown] else [.unknown]
  | .affine _ tap _ =>
    if tap.all fun k => match lookup xs k with
        | [.bound _] | [.apply _ (.part ..) (.bound _)] => true
        | _ => false
    then
      (lookup xs (op.source l)).map (.apply l op ·)
    else [.unknown]
  | _ => (lookup xs (op.source l)).map (.apply l op ·)

def joinIndices (xs ys : Indices) : Indices := xs.map fun (l, es) =>
  let all := (es ++ lookup ys l).eraseDups
  (l, if all.length > 2 || all.contains .unknown then [.unknown] else all)

end TensorEngine.Core.Term
