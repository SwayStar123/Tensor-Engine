/- A width-generic lineage check. A template (`Form b`) is one block's summand over keys (slot, input id): slot `p` is
   a row of a packed source bank, the input id selects fixed coefficients. Instantiated at block `i` (`inst`), a slot
   read is the projection Σ_j W[row(p, i), j]·x_j over the bank's columns, through an injective `Layout`; a pool's
   count `f` stands for `f·n`. Two parity checks of the template's slot shape (`test`: odd under the mask `s`, even
   under none) give the row check at every block count `n` and fan-in `d + 1` (`Proofs/Core/LineageWidth.lean`,
   `all_widths`), the mask of block `i` negating every column of the selected slots' rows at `i` (`liftMask`).
   `plug` places the bank in a larger key space and substitutes pool-free coefficient terms over other keys (shared
   inputs). Lean core only. -/
import TensorEngine.Core.Lineage

namespace TensorEngine.Core.Lineage.Width

abbrev Form (b : Nat) := Term (Fin b × Nat)
abbrev Entry (M d : Nat) := Fin M × Fin (d + 1)

variable {b n M d : Nat}

/-- Where slot `p`'s row sits at block `i`: injective by construction. -/
structure Layout (b n M : Nat) where
  row : Fin b × Fin n → Fin M
  inj : ∀ {x y}, row x = row y → x = y

/-- Ids of the fixed values: coefficient `coef u j` (input `u`, column `j`), block `i`'s literal `k` and pool `k`. -/
structure Codes (n d : Nat) where
  coef : Nat → Fin (d + 1) → Nat
  lit : Fin n → Nat → Nat
  pool : Fin n → Nat → Nat

/-- The template's slot reads, input ids dropped (an alias of one slot stays one key). -/
def shape (t : Form b) : Term (Fin b) :=
  t.bind fun a => .key a.1

/-- The two checks: admissible source, odd under `s`, even under no mask (`cap`: 0 strict, else the pool fan per
    block). -/
def test (t : Form b) (s : List (Fin b)) (src : Source) (data : Bool) (cap : Nat) : Bool :=
  allowed data src && decide ((shape t).par cap s = .odd ∧ (shape t).par cap [] = .even)

/-- `test` on cell `r` of a closed graph. -/
def site (g : Graph (Fin b × Nat)) (r : Nat) (s : List (Fin b)) (src : Source) (data : Bool) (cap : Nat) : Bool :=
  (g.closed && decide (r < g.length)) && test (g.expand r) s src data cap

/-- A nonempty sum (a fixed zero seed would lose oddness). -/
def total {A : Type} : (d : Nat) → (Fin (d + 1) → Term A) → Term A
  | 0, f => f 0
  | k + 1, f => .add (f 0) (total k fun j => f j.succ)

/-- The template at block `i`. -/
def inst (L : Layout b n M) (c : Codes n d) (i : Fin n) : Form b → Term (Entry M d)
  | .key a => total d fun j => .mul (.key (L.row (a.1, i), j)) (.fixed (c.coef a.2 j))
  | .fixed k => .fixed (c.lit i k)
  | .pool k f => .pool (c.pool i k) (f * n)
  | .add x y => .add (inst L c i x) (inst L c i y)
  | .mul x y => .mul (inst L c i x) (inst L c i y)
  | .oddFn k x => .oddFn k (inst L c i x)
  | .anyFn k x => .anyFn k (inst L c i x)

/-- Every column of the rows of the slots `s` at block `i`. -/
def liftMask (L : Layout b n M) (d : Nat) (s : List (Fin b)) (i : Fin n) : List (Entry M d) :=
  s.flatMap fun p => (List.finRange (d + 1)).map fun j => (L.row (p, i), j)

/-- The instantiated row, each block proposing its lifted mask. -/
def rows (L : Layout b n M) (c : Codes n d) (t : Form b) (s : List (Fin b)) (src : Source) :
    Row (Entry M d) n where
  src := fun _ => src
  term i := inst L c i t
  extra i := [liftMask L d s i]

variable {A G K : Type}

def poolFree : Term G → Bool
  | .pool _ _ => false
  | .key _ | .fixed _ => true
  | .add x y | .mul x y => poolFree x && poolFree y
  | .oddFn _ x | .anyFn _ x => poolFree x

/-- Keys placed by `f`, each fixed value `k` replaced by the term `F k` over the other part of the key space. -/
def plug (f : A ⊕ G → K) (F : Nat → Term G) : Term A → Term K
  | .key a => .key (f (.inl a))
  | .fixed k => (F k).bind fun u => .key (f (.inr u))
  | .pool k m => .pool k m
  | .add x y => .add (plug f F x) (plug f F y)
  | .mul x y => .mul (plug f F x) (plug f F y)
  | .oddFn k x => .oddFn k (plug f F x)
  | .anyFn k x => .anyFn k (plug f F x)

def sendMask (f : A ⊕ G → K) (a : List A) : List K :=
  a.map fun x => f (.inl x)

/-- Cells `cells` of a graph over `K`, each proposing block `i`'s lifted mask placed by `f`. -/
def marked (g : Graph K) (cells : Fin n → Nat) (kind : K → Source) (L : Layout b n M) (s : List (Fin b))
    (f : Entry M d ⊕ G → K) : Row K n where
  src := kind
  term i := g.expand (cells i)
  extra i := [sendMask f (liftMask L d s i)]

end TensorEngine.Core.Lineage.Width
