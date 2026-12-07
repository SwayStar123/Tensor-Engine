/- The verified core's mean-zero certificate for a residual write (`tensor_engine/write_parity.py` encodes the graph).

   A graph is a list of nodes, each op reading earlier ones: a leaf read from the environment (`key`: a parameter's
   draw, a data input, a noise draw, a fixed buffer, the other layers' copies), a leaf zero at init (`zero`), a leaf of
   unknown dependence on the whole environment (`top`: a buffer of unknown init), or an op with its declared sign
   facts: the input positions in each of which alone it is odd (`odd`), sets of positions jointly negating which
   negates it (`joint`), and whether it is defined at every input (`total`). `parities` reads every node's parity under
   negating a set of keys jointly (empty: no flip). `certify` answers `zero` where the target is zero wherever defined,
   else a candidate key set under whose joint flip the target is odd and every conditioning node even, the target's
   every node total.
   Soundness: `Proofs/Core/MeanZero.lean`. -/

namespace TensorEngine.Core.MeanZero

inductive Node where
  | key (k : String)
  | zero
  | top
  | op (inputs : List Nat) (odd : List Nat) (joint : List (List Nat)) (total : Bool)
  deriving Repr, Inhabited

/-- A node's parity under a flip: unchanged and zero wherever defined, unchanged, negated, or unknown. -/
inductive Par where
  | zero | even | odd | top
  deriving DecidableEq, Repr, Inhabited

/-- The positions of the odd inputs. -/
def oddAt (ps : List Par) : List Nat := (List.range ps.length).filter fun i => ps[i]? == some Par.odd

/-- The positions of the zero inputs. -/
def zeroAt (ps : List Par) : List Nat := (List.range ps.length).filter fun i => ps[i]? == some Par.zero

/-- An op's parity from where its odd inputs sit (`O`) and its zero ones (`Z`): unchanged if none is odd; negated
    or not by their count where each is an odd slot alone; negated where a joint set covers them and otherwise only
    zero inputs. -/
def baseOf (O Z odd : List Nat) (joint : List (List Nat)) : Par :=
  if O.isEmpty then .even
  else if O.all odd.contains then (if O.length % 2 == 1 then .odd else .even)
  else if joint.any (fun J => O.all J.contains && J.all fun j => O.contains j || Z.contains j) then .odd
  else .top

/-- A known parity is zero where a zero input sits in an odd slot, or a nonempty joint set holds only zero inputs
    (`z`). -/
def refine (b : Par) (z : Bool) : Par := if b != .top && z then .zero else b

/-- An op's parity from its inputs' (`ps`). -/
def opPar (ps : List Par) (odd : List Nat) (joint : List (List Nat)) : Par :=
  if ps.contains .top then .top
  else refine (baseOf (oddAt ps) (zeroAt ps) odd joint)
    ((zeroAt ps).any odd.contains || joint.any fun J => !J.isEmpty && J.all (zeroAt ps).contains)

/-- A node's parity, the earlier nodes' given (`ps`; an input outside them is unknown). -/
def nodePar (θ : List String) (ps : List Par) : Node → Par
  | .key k => if θ.contains k then .odd else .even
  | .zero => .zero
  | .top => .top
  | .op ins odd joint _ => opPar (ins.map fun j => ps.getD j .top) odd joint

def parities (θ : List String) (g : List Node) : List Par :=
  g.foldl (fun ps n => ps ++ [nodePar θ ps n]) []

/-- A node defined at every environment, the earlier nodes' `totals` given (an input outside them is not). -/
def totalOf (ts : List Bool) : Node → Bool
  | .op ins _ _ total => total && ins.all fun j => ts.getD j false
  | _ => true

/-- Per node, whether it and every node it reads is defined at every input. -/
def totals (g : List Node) : List Bool := g.foldl (fun ts n => ts ++ [totalOf ts n]) []

/-- The target `t` is odd (or zero) under negating the keys `θ` jointly, every conditioning node of `cs` unchanged (or
    zero), and `t` is defined at every input. -/
def holdsAt (g : List Node) (θ : List String) (t : Nat) (cs : List Nat) : Bool :=
  let ps := parities θ g
  (ps.getD t .top == .odd || ps.getD t .top == .zero)
    && cs.all (fun c => ps.getD c .top == .even || ps.getD c .top == .zero)
    && (totals g).getD t false

inductive Answer where
  | zero
  | odd (ks : List String)
  | none
  deriving DecidableEq, Repr

/-- `zero` where the target is zero at every input, else the first candidate key set it `holdsAt`, else `none`. -/
def certify (g : List Node) (t : Nat) (cs : List Nat) (candidates : List (List String)) : Answer :=
  if (parities [] g).getD t .top == .zero && (totals g).getD t false then .zero
  else match candidates.find? (holdsAt g · t cs) with
    | some ks => .odd ks
    | none => .none

end TensorEngine.Core.MeanZero
