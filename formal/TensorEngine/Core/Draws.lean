/- Draw independence (`tensor_engine/draws.py` reads the facts off the graph and the primitives' rules; soundness:
   `Proofs/Core/Draws.lean`). A draw is a parameter's, a source any random input of a value (a `Nat` each).

   `apart`: summands of pairwise disjoint sources, the streamed one (the layers before a stream) meeting no other
   nonempty set. `isPrivate`: an op's parameter is an untied sign-symmetric draw its inputs and the given readers do
   not read. `freshSum`: all but one random summand carry a private draw linearly at growing counts, read by no other
   factor (`fresh`, through the primitives' linear slots, sums of linear terms and affine maps). -/

namespace TensorEngine.Core.Draws

/-- Whether summands of these sources are independent, given the sources `seen` before them; `s` is streamed. -/
def apart (s : Nat) : List Nat → List (List Nat) → Bool
  | _, [] => true
  | seen, p :: ps =>
    !p.any seen.contains && (p.isEmpty || seen.isEmpty || !(p ++ seen).contains s) && apart s (seen ++ p) ps

structure Param where
  draw : Nat
  drawn : Bool        -- an untied, nonzero, sign-symmetric draw
  mapped : Bool       -- the op reads a map of it
  linear : Bool       -- a matrix the output is linear in
  dims : List Rat     -- the exponents of the draw's count along the output
  random : Bool       -- unknown at init
  zero : Bool         -- unmapped and zero at init

structure Op where
  count : List Rat    -- the exponents of the output's count
  args : List Nat
  linear : List Nat   -- the input slots the output is linear in
  sum : Bool          -- a sum of one additive map of each slot, fixed at init (`slot_sum`)
  affine : Bool       -- affine in its inputs at a fixed parameter
  zeroSum : Bool      -- zero at zero inputs and parameter
  zeroAffine : Bool   -- zero at zero inputs and the parameter as it is (`Param.zero`)
  param : Option Param

structure Node where
  reads : List Nat    -- the draws its value may read
  random : Bool       -- not fixed at init
  zero : Bool         -- zero at init
  op : Option Op

/-- A node's value, or its op's parameter term (`own`). -/
structure Term where
  node : Nat
  own : Bool
  deriving Inhabited

abbrev Graph := Array Node

def opAt (g : Graph) (k : Nat) : Option Op := g[k]?.bind (·.op)

def paramAt (g : Graph) (k : Nat) : Option Param := (opAt g k).bind (·.param)

def grows (qs : List Rat) : Bool := qs.any (0 < ·)

/-- Node `i` does not read draw `w` (an unknown node reads every draw). -/
def unreadAt (g : Graph) (w i : Nat) : Bool := (g[i]?.map fun n => !n.reads.contains w).getD false

def unread (g : Graph) (w : Nat) (t : Term) : Bool :=
  if t.own then (paramAt g t.node).any (·.draw != w) else unreadAt g w t.node

def random (g : Graph) (t : Term) : Bool :=
  if t.own then (paramAt g t.node).any (·.random) else (g[t.node]?.map (·.random)).getD true

def zero (g : Graph) (t : Term) : Bool :=
  if t.own then (paramAt g t.node).any (·.zero) else (g[t.node]?.map (·.zero)).getD false

/-- Op `k`'s parameter is a drawn one that its inputs and `readers` do not read. -/
def isPrivate (g : Graph) (k : Nat) (readers : List Nat) : Bool :=
  match opAt g k with
  | some o => o.param.any fun p => p.drawn && (o.args ++ readers).all (unreadAt g p.draw)
  | none => false

/-- The parameter term of node `k`'s op, if it has a parameter. -/
def ownTerm (o : Op) (k : Nat) : List Term := (o.param.map fun _ => ⟨k, true⟩).toList

/-- `t` carries a private draw linearly at growing counts that no term of `other` reads; `fuel` bounds the depth. -/
def fresh (g : Graph) : Nat → Term → List Term → Bool
  | 0, _, _ => false
  | fuel + 1, t, other =>
    match opAt g t.node with
    | none => false
    | some o =>
      let carried := o.param.any fun p => !p.mapped && (t.own || p.linear) && isPrivate g t.node [] && grows p.dims
        && other.all (unread g p.draw)
      grows o.count && (carried || !t.own && (
        if o.sum then
          o.zeroSum && (o.args.map (Term.mk · false) ++ ownTerm o t.node).all fun u => zero g u || fresh g fuel u other
        else if o.affine && o.param.all (!·.random) then
          o.zeroAffine && o.args.all fun i => zero g ⟨i, false⟩ || fresh g fuel ⟨i, false⟩ other
        else
          o.linear.any fun i => match o.args[i]? with
            | some a => fresh g fuel ⟨a, false⟩ (other ++ (o.args.eraseIdx i).map (Term.mk · false) ++ ownTerm o t.node)
            | none => false))

def live (g : Graph) (part : List Term) : Bool := part.any (random g)

/-- The factors of every live summand but the `i`th. -/
def restOf (g : Graph) (parts : List (List Term)) (i : Nat) : List Term := ((parts.eraseIdx i).filter (live g)).flatten

/-- A factor of `part` is fresh against `rest` and the part's other factors. -/
def proved (g : Graph) (rest part : List Term) : Bool :=
  (List.range part.length).any fun j => fresh g (g.size + 1) (part.getD j default) (rest ++ part.eraseIdx j)

/-- All but one live summand (a list of factors) are proved; with two or more, under a Gaussian init only. -/
def freshSum (g : Graph) (gaussian : Bool) (parts : List (List Term)) : Bool :=
  let alive := (List.range parts.length).filter fun i => live g (parts.getD i [])
  alive.length ≤ 1 || gaussian && (alive.filter fun i => !proved g (restOf g parts i) (parts.getD i [])).length ≤ 1

end TensorEngine.Core.Draws
