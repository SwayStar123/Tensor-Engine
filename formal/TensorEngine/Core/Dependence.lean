/- Forward dependence at init over a repeated graph. A stream carries its block's output back to the start, but the
   block's local parameters are fresh copies at the next layer. Trusted: the op and stream lines are the model's;
   distinct copies and fresh noise are independent draws, independent of the data. Proofs/Core/Dependence.lean proves
   invariance to changing a draw, not a law of draws. Lean core only. -/

namespace TensorEngine.Core.Dependence

structure Node where
  ins : List String
  out : String
  param : Option String
  draw : Bool
  zero : Bool                 -- output exactly zero at init or parameter without a sigma variable
  psum : Bool                 -- every summed coordinate (an averaged count aside) has a parameter axis, each term odd in it
  pzero : Bool := false       -- its parameter is exactly zero at init
  premise : Option String := none  -- its parameter is read as a draw under this stated premise (`Coherence.premised`)
  stream : Option String      -- the stream this op starts or updates
  odd : List (Option Nat) := []                  -- slots the output is odd in at init: an input, or its parameter
  carry : List (Nat × Option (Nat × Nat)) := []  -- output axis ← its parameter's slice (none) or input slot's axis
  sums : List (List (Nat × Nat)) := []            -- per summed coordinate, the input slots' axes it indexes
  blocks : List (Nat × Nat) := []                 -- output axis ← size of the coordinate classes it mixes (absent: 1)
  regroup : List Nat := []                        -- output axes whose carry regroups an input axis's coordinates
  joint : List (Nat × List (Nat × Nat)) := []     -- odd under all inputs' joint flip: output axis ← every slot's axis

structure Carry where
  start : String
  output : String
  own : List String           -- parameters local to the block
  block : List String         -- the block's ops, by output
deriving BEq

private def distinct (xs : List String) : Bool := xs.eraseDups.length == xs.length

/-- Each stream has one carry. Blocks are disjoint, and a local parameter is read only in its own block. -/
def wellFormed (ns : List Node) (cs : List Carry) : Bool :=
  let outputs := ns.map (·.out)
  distinct outputs && distinct (cs.map (·.start)) && distinct (cs.flatMap (·.own)) &&
    distinct (cs.flatMap (·.block)) &&
    (ns.all fun n => n.stream.isNone || cs.any fun c => some c.start == n.stream &&
      (n.out == c.start || c.block.contains n.out)) &&
    cs.all fun c => c.block.all outputs.contains && c.block.contains c.output &&
      (ns.any fun n => n.out == c.start && n.stream == some c.start) &&
      (ns.any fun n => n.out == c.output && n.stream == some c.start) &&
      ns.all fun n => !(n.param.any c.own.contains) || c.block.contains n.out

/-- Check the result independently of iteration order and fuel. -/
def closed (ns : List Node) (cs : List Carry) (seed : Node → Bool) (through : Carry → Bool) (ts : List String) : Bool :=
  (ns.all fun n => !(seed n || n.ins.any ts.contains) || ts.contains n.out) &&
    cs.all fun c => !(through c && ts.contains c.output) || ts.contains c.start

def closure (ns : List Node) (cs : List Carry) (seed : Node → Bool) (through : Carry → Bool) :
    Option (List String) :=
  let rec sweep : Nat → List String → List String
    | 0, ts => ts
    | fuel + 1, ts =>
      let outs := ns.foldl (fun acc n =>
        if seed n || n.ins.any acc.contains then acc.insert n.out else acc) ts
      let next := cs.foldl (fun acc c =>
        if through c && acc.contains c.output then acc.insert c.start else acc) outs
      if next.length == ts.length then next else sweep fuel next
  let ts := sweep (ns.length + cs.length) []
  if closed ns cs seed through ts then some ts else none

/-- Tensors a copy of `p` can affect before its block carries, or ever for a shared parameter. -/
def dependents (ns : List Node) (cs : List Carry) (p : String) : Option (List String) :=
  closure ns cs (·.param == some p) (!·.own.contains p)

/-- A zero at init may grow through gradients, even in a different layer: follow every carry. -/
def zeros (ns : List Node) (cs : List Carry) : Option (List String) :=
  closure ns cs (·.zero) (fun _ => true)

/-- Shared by the two forward decisions. Only parameters drawn at every use have an entry. -/
structure Analysis where
  valid : Bool
  grown : Option (List String)
  draws : List (String × List String)

def analyse (ns : List Node) (cs : List Carry) : Analysis :=
  let draws := ((ns.filterMap (·.param)).eraseDups).filterMap fun p =>
    if ns.all fun m => m.param != some p || (m.draw && !m.zero) then
      (dependents ns cs p).map (p, ·)
    else none
  ⟨wellFormed ns cs, zeros ns cs, draws⟩

/-- Every use reads a draw and no input of this use depends on the draw it reads. -/
def Analysis.fresh (a : Analysis) (n : Node) (p : String) : Bool :=
  a.valid && a.draws.any fun (q, ts) => p == q && n.ins.all (!ts.contains ·)

/-- The draw is fresh and none of the inputs may have grown from zero. -/
def independentAt (ns : List Node) (a : Analysis) (j : Nat) : Bool :=
  (ns[j]?).any fun n => n.param.any fun p =>
    a.fresh n p && a.grown.any fun ts => n.ins.all (!ts.contains ·)

end TensorEngine.Core.Dependence
