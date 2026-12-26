/- Coordinate lineage at init: one bound sum's summands as scalar terms over physical source entries (`key`: a draw
   or data id with its coordinate, the same key wherever the entry is read), and a finite mask check. A mask negates
   all its keys together; a summand flips alone under it when it is odd and every other summand even, by
   `Interval.Parity`'s calculus. Every summand flipping alone under an admissible mask makes the summands pairwise
   orthogonal (strict, `m = 0`). With `0 < m`, a `pool` leaf (a value pooled over at least `m` entries) is held fixed
   for parity, and the sum's second moment is bounded by `2nV + 4n²C/m` under a local sensitivity premise
   (`DILUTED_READS`). Summands come from a term graph (`Graph`: cells reading source keys and earlier cells) by
   substitution (`Graph.expand`), which keeps every key physical, so an entry read through `key` leaves shows up in
   every summand reading it; a pool's value and count are given, not computed from the graph. Lowering from a valued
   op term: `LineageLower`; the width-generic check: `LineageWidth`; their composition rests on the blocks' syntax
   (`Proofs/Core/LineageSite.lean`, `hb`), which no normaliser proves for a traced cone, so none is wired into the
   engine. Soundness: Proofs/Core/Lineage.lean. Lean core only. -/
import TensorEngine.Core.Parity

namespace TensorEngine.Core.Lineage

open TensorEngine.Core.Interval (Parity)

/-- A key's source: a draw, data (flippable under `INDEPENDENT_DATA`), or a read whose law is unknown. -/
inductive Source
  | draw | data | opaqueRead

def allowed (data : Bool) : Source → Bool
  | .draw => true
  | .data => data
  | .opaqueRead => false

/-- A scalar term over keys `K`: constants, values pooled over `count` entries, sums, products, odd and other
    functions. -/
inductive Term (K : Type)
  | key (a : K)
  | fixed (k : Nat)
  | pool (k count : Nat)
  | add (x y : Term K)
  | mul (x y : Term K)
  | oddFn (k : Nat) (x : Term K)
  | anyFn (k : Nat) (x : Term K)

variable {K : Type} {n : Nat}

def Term.keys : Term K → List K
  | .key a => [a]
  | .fixed _ | .pool _ _ => []
  | .add x y | .mul x y => x.keys ++ y.keys
  | .oddFn _ x | .anyFn _ x => x.keys

/-- Substitute a term for each key. -/
def Term.bind {L : Type} (f : K → Term L) : Term K → Term L
  | .key a => f a
  | .fixed k => .fixed k
  | .pool k c => .pool k c
  | .add x y => .add (x.bind f) (y.bind f)
  | .mul x y => .mul (x.bind f) (y.bind f)
  | .oddFn k x => .oddFn k (x.bind f)
  | .anyFn k x => .anyFn k (x.bind f)

/-- Parity under negating the keys `s`; a pool is held fixed only where dilution (`0 < m`) admits its fan. -/
def Term.par [DecidableEq K] (m : Nat) (s : List K) : Term K → Parity
  | .key a => if a ∈ s then .odd else .even
  | .fixed _ => .even
  | .pool _ count => if 0 < m ∧ m ≤ count then .even else .unknown
  | .add x y => (x.par m s).add (y.par m s)
  | .mul x y => (x.par m s).mul (y.par m s)
  | .oddFn _ x => x.par m s
  | .anyFn _ x => (x.par m s).apply

/-- One sum's summands, its keys' sources and optional extra masks per summand. -/
structure Row (K : Type) (n : Nat) where
  src : K → Source
  term : Fin n → Term K
  extra : Fin n → List (List K) := fun _ => []

variable [DecidableEq K]

def Row.candidates (r : Row K n) (i : Fin n) : List (List K) :=
  ((r.term i).keys.map fun a => [a]) ++ r.extra i

/-- Mask `s` is admissible and flips summand `i` alone. -/
def Row.pass (r : Row K n) (data : Bool) (m : Nat) (i : Fin n) (s : List K) : Bool :=
  s.all (fun a => allowed data (r.src a)) &&
    (List.finRange n).all fun j =>
      decide ((r.term j).par m s = if i = j then .odd else .even)

/-- Every summand flips alone under some candidate mask; a positive fan `m` covers the whole row. -/
def Row.check (r : Row K n) (data : Bool) (m : Nat) : Bool :=
  decide (0 < n ∧ (m = 0 ∨ n ≤ m)) &&
    (List.finRange n).all fun i => (r.candidates i).any (r.pass data m i)

/-- A term graph: cell `i` reads source keys (`inl`) and earlier cells (`inr j`, `j < i`). -/
abbrev Graph (K : Type) := List (Term (K ⊕ Nat))

/-- Every cell reads only earlier cells. -/
def Graph.closed (g : Graph K) : Bool :=
  (List.range g.length).all fun i => ((g.getD i (.fixed 0)).keys).all fun
    | .inl _ => true
    | .inr j => decide (j < i)

/-- Cell `i` as a term over source keys: each read of an earlier cell replaced by that cell's expansion. -/
def Graph.expand (g : Graph K) (i : Nat) : Term K :=
  (g.getD i (.fixed 0)).bind fun
    | .inl a => .key a
    | .inr j => if _h : j < i then g.expand j else .fixed 0
termination_by i

/-- The row of the cells `cells`, each expanded. -/
def Graph.row (g : Graph K) (src : K → Source) (cells : Fin n → Nat) : Row K n where
  src := src
  term i := g.expand (cells i)

/-- The graph is closed and the row of its cells `cells` checks. -/
def Graph.check (g : Graph K) (src : K → Source) (cells : Fin n → Nat) (data : Bool) (m : Nat) : Bool :=
  g.closed && (g.row src cells).check data m

end TensorEngine.Core.Lineage
