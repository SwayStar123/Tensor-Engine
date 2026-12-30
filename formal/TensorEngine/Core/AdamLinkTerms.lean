/- Exact local SSA patterns. The dimensions, operands, labels, predicates,
   literals, moves and *values* are part of the match. No operation names,
   parameter names, model identifiers or precomputed template IDs on the wire. -/
import TensorEngine.Core.AdamCompile

namespace TensorEngine.Core.Term

deriving instance DecidableEq for Kind, Shows, Label, Test, Node, Term, Ix, Val, Valued

end TensorEngine.Core.Term

namespace TensorEngine.Core.AdamCompile.Link

open Term

/-- h is always the number of source heads per growing row. For scores d
    is the (contracted) head size, not the number of keys. -/
inductive Kernel where
  | split (h d : Nat)
  | join (h d : Nat)
  | norm (h d : Nat)
  | turn (h half : Nat) (scale base : Rat)
  | expand (h d copies : Nat)
  | score (h d : Nat)
  | causal (h : Nat)
  | attend (h d : Nat)
deriving Repr, DecidableEq

namespace Kernel

def layout : Kernel → List Shape × Shape
  | .split h d => ([.stream (h*d)], .heads h d)
  | .join h d => ([.heads h d], .stream (h*d))
  | .norm h d => ([.heads h d], .heads h d)
  | .turn h m .. => ([.heads h (m+m)], .heads h (m+m))
  | .expand h d g => ([.heads h d], .heads (h*g) d)
  | .score h d => ([.heads h d, .heads h d], .scores h)
  | .causal h => ([.scores h], .scores h)
  | .attend h d => ([.scores h, .heads h d], .heads h d)

def shape (k : Kernel) : Option Bool → Shape
  | none => k.layout.2
  | some b => k.layout.1.getD b.toNat (.fixed 0)

private def unit (s : Kind) : Label := {sort := s, base := 0, scale := 0, extent := .unknown}
private def fixed (d : Nat) : Label := {sort := .feature, base := d, scale := 1, extent := .lit d}
private def grow (d : Nat) (s : String) : Label :=
  {sort := .feature, base := d, scale := 2, extent := .dim s}

private def panel (h d : Nat) (s : String) :=
  #[unit .batch, unit .position, grow h s, fixed d]

/-- The names of dimension variables are immaterial; their base sizes,
    powers and uses are not. -/
def wire (name : Nat → String) : Kernel → Valued
  | .split h d =>
    ⟨⟨#[unit .batch, unit .position, grow (h*d) (name 2), grow h (name 3), fixed d],
      #[.input 0 [0,1,2], .move [0,1,3,4] [(0,[2],.radix [2] [3,4])]], 1, []⟩, #[.none,.none]⟩
  | .join h d =>
    ⟨⟨(panel h d (name 2)).push (grow (h*d) (name 4)),
      #[.input 0 [0,1,2,3], .move [0,1,4] [(0,[2,3],.radix [2,3] [4])]], 1, []⟩, #[.none,.none]⟩
  | .norm h d =>
    ⟨⟨panel h d (name 2), #[.input 0 [0,1,2,3], .co [0,1,2,3] "sq" [0],
      .red [0,1,2] [3] 1 false, .leaf [], .co [0,1,2] "add" [2,3],
      .co [0,1,2] "rsqrt" [4], .co [0,1,2,3] "mul" [0,5]], 6, []⟩,
      #[.none,.none,.how .mean,.buffer,.none,.none,.none]⟩
  | .turn h m s b =>
    let half := Size.div (.axis 3) (.lit 2)
    ⟨⟨(panel h (m+m) (name 2)).push {unit .feature with extent := half},
      #[.input 0 [0,1,2,3], .pred [1] (.coord 1), .leaf [], .co [1] "mul" [1,2],
        .leaf [], .pred [4] (.coord 4), .co [4] "neg" [5], .pred [] .other,
        .co [4] "div" [6,7], .co [4] "pow" [4,8], .move [3] [(9,[4],.roll 3 (.lit 0) true)],
        .co [1,3] "mul" [3,10], .co [1,3] "cos" [11], .co [0,1,2,3] "mul" [0,12],
        .move [0,1,2,3] [(0,[3],.roll 3 half false)], .pred [3] .other,
        .co [1,3] "sin" [11], .co [1,3] "neg" [16], .co [3,1] "where" [15,17,16],
        .co [0,1,2,3] "mul" [14,18], .co [0,1,2,3] "add" [13,19]], 20, []⟩,
      #[.none,.pred (.coord 1),.lit s,.none,.lit b,.pred (.coord 4),.none,.pred (.size 4),
        .none,.none,.none,.none,.none,.none,.none,
        .pred (.bin .lt (.coord 3) (.bin .div (.size 3) (.lit 2))),.none,.none,.none,.none,.none]⟩
  | .expand h d g =>
    ⟨⟨panel h d (name 2) ++ #[unit .feature, grow (h*g) (name 5)],
      #[.input 0 [0,1,2,3], .move [0,1,2,4,3] [(0,[],.copy)],
        .move [0,1,5,3] [(1,[2,4],.radix [2,4] [5])]], 2, []⟩, #[.none,.none,.none]⟩
  | .score h d =>
    ⟨⟨(panel h d (name 2)).push (unit .key),
      #[.input 0 [0,1,2,3], .input 1 [0,4,2,3], .ein [0,1,4,2] [0,1],
        .leaf [], .co [0,1,4,2] "mul" [2,3]], 4, []⟩, #[.none,.none,.none,.factor,.none]⟩
  | .causal h =>
    ⟨⟨#[unit .position, {unit .key with plain := true, nonempty := true}, unit .batch, grow h (name 3)],
      #[.pred [0,1] (.le 1 0), .input 0 [2,0,1,3], .masked, .co [2,0,1,3] "where" [0,1,2],
        .red [2,0,3] [1] 3 false, .stop [2,0,3] 4, .co [2,0,1,3] "sub" [3,5],
        .co [2,0,1,3] "exp" [6], .red [2,0,3] [1] 7 true, .co [2,0,1,3] "div" [7,8]], 9, []⟩,
      #[.pred (.bin .le (.coord 1) (.coord 0)),.none,.buffer,.none,.how .max,
        .none,.none,.none,.how .sum,.none]⟩
  | .attend h d =>
    ⟨⟨#[unit .batch, unit .position, unit .key, grow h (name 3), fixed d],
      #[.input 0 [0,1,2,3], .input 1 [0,2,3,4], .ein [0,1,3,4] [0,1]], 2, [(2,.window false)]⟩,
      #[.none,.none,.none]⟩

end Kernel

end TensorEngine.Core.AdamCompile.Link
