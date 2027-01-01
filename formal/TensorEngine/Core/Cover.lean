/- The verified core's cover test for a fold between positions and features (`Map.covers` of a row-major reshape,
   `primitives/reshape.py`): the input's executed axes regrouped row-major into the output's, each axis seen by the read
   analysis' view (the position axis, a feature dim named once; an input recording no position axis, every lead axis
   but the first) or hidden in the entry (the batch, other lead axes, repeated dims). The axes split into consecutive
   groups whose extent products are equal at every shape; the fold covers where every group holding a seen input axis
   holds only seen output axes, so an output entry's seen coordinates fix its input entry's, or where the first axis
   is kept and every other output axis is seen. Soundness: `Proofs/Core/Cover.lean`. -/
import TensorEngine.Core.Reads

namespace TensorEngine.Core.Reads

/-- An executed axis: its extent, and whether the read analysis sees its coordinate. -/
structure Axis where
  extent : CExpr
  seen : Bool
  deriving Repr, Inhabited

/-- An extent as a coefficient times factors: a `mul` flattened, fixed parts in the coefficient. -/
def factorsOf : CExpr → Int × List CExpr
  | .const n => (n, [])
  | .dim _ n => (n, [])
  | .mul as => factorsList as
  | e => (1, [e])
where
  factorsList : List CExpr → Int × List CExpr
  | [] => (1, [])
  | a :: as => ((factorsOf a).1 * (factorsList as).1, (factorsOf a).2 ++ (factorsList as).2)

/-- The axes' extent product as a coefficient times factors. -/
def extentOf (axes : List Axis) : Int × List CExpr :=
  axes.foldr (fun a acc => ((factorsOf a.extent).1 * acc.1, (factorsOf a.extent).2 ++ acc.2)) (1, [])

/-- `bs` without one factor structurally equal to `e`. -/
def erase1 (e : CExpr) : List CExpr → Option (List CExpr)
  | [] => none
  | b :: bs => if e.beq b then some bs else (erase1 e bs).map (b :: ·)

/-- `bs` without the factors of `as` (none where one is missing): what `bs` holds beyond `as`, as multisets. -/
def minus : List CExpr → List CExpr → Option (List CExpr)
  | [], bs => some bs
  | a :: as, bs => (erase1 a bs).bind (minus as)

/-- The products are equal at every shape: equal coefficients, the same factors. -/
def same (p q : Int × List CExpr) : Bool :=
  p.1 == q.1 && match minus p.2 q.2 with | some [] => true | _ => false

/-- `p` divides `q` syntactically (only which side a group grows next depends on it). -/
def divides (p q : Int × List CExpr) : Bool :=
  p.1 != 0 && q.1 % p.1 == 0 && (minus p.2 q.2).isSome

/-- The axes in consecutive groups (`gx`, `gy` the open group) of equal products: each step adds an axis to the side
    whose product divides the other's and closes the group once they are `same`. -/
def groups (xs ys gx gy : List Axis) : Option (List (List Axis × List Axis)) :=
  match xs, ys with
  | [], [] => if gx.isEmpty && gy.isEmpty then some [] else none
  | x :: xs', ys =>
    if (gx.isEmpty && gy.isEmpty) || divides (extentOf gx) (extentOf gy) then
      let gx' := gx ++ [x]
      if same (extentOf gx') (extentOf gy) then ((gx', gy) :: ·) <$> groups xs' ys [] []
      else groups xs' ys gx' gy
    else match ys with
      | y :: ys' =>
        if divides (extentOf gy) (extentOf gx) then
          let gy' := gy ++ [y]
          if same (extentOf gx) (extentOf gy') then ((gx, gy') :: ·) <$> groups (x :: xs') ys' [] []
          else groups (x :: xs') ys' gx gy'
        else none
      | [] => none
  | [], y :: ys' =>
    let gy' := gy ++ [y]
    if same (extentOf gx) (extentOf gy') then ((gx, gy') :: ·) <$> groups [] ys' [] []
    else groups [] ys' gx gy'
termination_by xs.length + ys.length

/-- The first axis kept as its own group (the same extent on both sides, seen on the output where on the input) and
    every other output axis seen: an output entry's seen coordinates then fix its offset within the first axis, so
    its input entry's, whatever the extents (the fold is a bijection of equal totals). -/
def headKept : List Axis → List Axis → Bool
  | x :: _, y :: ys => x.extent.beq y.extent && (!x.seen || y.seen) && ys.all (·.seen)
  | _, _ => false

/-- A row-major fold of the axes `xs` into `ys` covers: every group with a seen input axis has only seen output
    axes, or `headKept`. -/
def foldCovers (xs ys : List Axis) : Bool :=
  headKept xs ys || match groups xs ys [] [] with
  | some gs => gs.all fun (gx, gy) => !gx.any (·.seen) || gy.all (·.seen)
  | none => false

end TensorEngine.Core.Reads
