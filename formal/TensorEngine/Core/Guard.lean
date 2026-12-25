/- Dynamo shape guards proved true at every extent ≥ 2 (`tensor_engine/shape_guards.py`). Each extent x_i is written
   a_i m_i + b_i over a natural m_i, from x_i = m_i + 2. A floor quotient a // b is a constant k in a case where
   k b ≤ a < (k + 1) b, or (a and b at least 0) a natural of its own, as is each root, from the least value its operands
   are proved to give it, inner atoms first. A guard's terms become polynomials in those, a floor exact once every
   non-constant coefficient is an integer, a max or min once one side dominates, and a relation holds where its
   difference, or it less a root's r ^ n ≤ a, has no negative coefficient. Where that fails, a natural splits into its
   residues mod a denominator, into 0 and m' + 1, or at the threshold of a relation linear in it into each value below
   t and m' + t, within a work budget. A guard is accepted only where Python evaluates it without raising: each
   divisor proved at least 1, each modulus nonzero, each radicand at least 0. Soundness: `Proofs/Core/Guard.lean` (`always_sound`). Lean core only. -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.Guard

/-- A guard's term over the extents `x i`. -/
inductive Expr
  | const (q : Rat)
  | var (i : Nat)
  | add (a b : Expr)
  | mul (a b : Expr)
  | pow (a : Expr) (n : Nat)
  | floor (a : Expr)
  | ceil (a : Expr)
  | mod (a : Expr) (d : Int)       -- Python's a % d
  | max (a b : Expr)
  | min (a b : Expr)
  | fdiv (a b : Expr)      -- Python's a // b (0 at b = 0, where Python raises: `always` proves b ≥ 1)
  | root (a : Expr) (n : Nat)      -- Python's math.trunc(a ** (1 / n)), read exactly
  deriving DecidableEq

inductive Rel
  | le | lt | eq | ne

inductive Formula
  | top
  | rel (r : Rel) (a b : Expr)
  | and (p q : Formula)
  | or (p q : Formula)

/-- The largest r ≤ k with r ^ n ≤ q, else 0. -/
def rootBelow (q : Rat) (n : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => if ((k + 1 : Nat) : Rat) ^ n ≤ q then k + 1 else rootBelow q n k

def Expr.eval (x : Nat → Int) : Expr → Rat
  | .const q => q
  | .var i => x i
  | .add a b => a.eval x + b.eval x
  | .mul a b => a.eval x * b.eval x
  | .pow a n => a.eval x ^ n
  | .floor a => (a.eval x).floor
  | .ceil a => (a.eval x).ceil
  | .mod a d => a.eval x - d * (a.eval x / d).floor
  | .max a b => Max.max (a.eval x) (b.eval x)
  | .min a b => Min.min (a.eval x) (b.eval x)
  | .fdiv a b => (a.eval x / b.eval x).floor
  | .root a n => rootBelow (a.eval x) n (a.eval x).floor.toNat

/-- At least 0 at extents at least 0, by its form. -/
def Expr.natural : Expr → Bool
  | .const q => 0 ≤ q
  | .var _ | .root _ _ => true
  | .add a b | .mul a b | .fdiv a b | .min a b => a.natural && b.natural
  | .max a b => a.natural || b.natural
  | .pow a _ | .floor a | .ceil a => a.natural
  | .mod _ _ => false

/-- One past its largest extent index. -/
def Expr.span : Expr → Nat
  | .const _ => 0
  | .var i => i + 1
  | .add a b | .mul a b | .max a b | .min a b | .fdiv a b => Nat.max a.span b.span
  | .pow a _ | .floor a | .ceil a | .mod a _ | .root a _ => a.span

/-- Its floor quotients and roots, outermost first. -/
def Expr.quotients : Expr → List Expr
  | .const _ | .var _ => []
  | .fdiv a b => .fdiv a b :: (a.quotients ++ b.quotients)
  | .root a n => .root a n :: a.quotients
  | .add a b | .mul a b | .max a b | .min a b => a.quotients ++ b.quotients
  | .pow a _ | .floor a | .ceil a | .mod a _ => a.quotients

def Formula.span : Formula → Nat
  | .top => 0
  | .rel _ a b => Nat.max a.span b.span
  | .and p q | .or p q => Nat.max p.span q.span

def Formula.quotients : Formula → List Expr
  | .top => []
  | .rel _ a b => a.quotients ++ b.quotients
  | .and p q | .or p q => p.quotients ++ q.quotients

/-! ### Polynomials in the naturals m_i -/

abbrev Mono := List Nat       -- a product of m_i, sorted
abbrev Poly := List (Mono × Rat)

def Mono.eval (m : Nat → Nat) (v : Mono) : Rat := v.foldr (fun i acc => (m i : Rat) * acc) 1

def Poly.eval (m : Nat → Nat) (p : Poly) : Rat := p.foldr (fun t acc => t.2 * t.1.eval m + acc) 0

def Poly.scale (c : Rat) (p : Poly) : Poly := p.map fun t => (t.1, c * t.2)

def Poly.mul (p q : Poly) : Poly :=
  p.flatMap fun s => q.map fun t => ((s.1 ++ t.1).mergeSort, s.2 * t.2)

def Poly.pow (p : Poly) : Nat → Poly
  | 0 => [([], 1)]
  | n + 1 => (p.pow n).mul p

def Poly.insert (t : Mono × Rat) : Poly → Poly
  | [] => [t]
  | s :: p => if s.1 == t.1 then (s.1, s.2 + t.2) :: p else s :: Poly.insert t p

/-- Like monomials combined, zero coefficients dropped. -/
def Poly.collect (p : Poly) : Poly := (p.foldr Poly.insert []).filter (·.2 != 0)

/-- No negative coefficient: at least 0 at every m. -/
def Poly.nonneg (p : Poly) : Bool := p.all (0 ≤ ·.2)

/-- Also a positive constant term: positive at every m. -/
def Poly.pos (p : Poly) : Bool := p.nonneg && p.any fun t => t.1.isEmpty && 0 < t.2

/-! ### Translation under x_i = a_i m_i + b_i -/

/-- A split that may let the translation or check succeed: m_i by its residues mod d, into 0 and m_i' + 1, or into
    each value below t and m_i' + t. -/
inductive Hint
  | residue (i d : Nat)
  | shift (i : Nat)
  | cut (i t : Nat)
  | none

abbrev Subst := Nat → Nat × Int

/-- The extents at m. -/
def Subst.at (σ : Subst) (m : Nat → Nat) (i : Nat) : Int := (σ i).1 * m i + (σ i).2

/-- Shift the last natural of a monomial with a negative coefficient, or with a negative constant of one with a
    positive one (a quotient, numbered after the extents, before them). -/
def shiftHint (p : Poly) : Hint :=
  match p.find? (fun t => t.2 < 0 && !t.1.isEmpty) with
  | some (v, _) => .shift (v.getLastD 0)
  | Option.none =>
    if p.any (fun t => t.1.isEmpty && t.2 < 0) then
      match p.find? (!·.1.isEmpty) with
      | some (v, _) => .shift (v.getLastD 0)
      | Option.none => .none
    else .none

/-- Where p = c m_i + e changes sign, at t ≥ 2: a cut there. -/
def cutHint (p : Poly) : Hint :=
  match p.filter (!·.1.isEmpty) with
  | [([i], c)] =>
    let e := (p.filter (·.1.isEmpty)).foldr (fun t acc => t.2 + acc) 0
    let t := if 0 < c then (-e / c).ceil else (e / -c).floor + 1
    if 2 ≤ t then .cut i t.toNat else .none
  | _ => .none

/-- The natural standing for x_i. -/
def varPoly (σ : Subst) (i : Nat) : Poly := [([i], ((σ i).1 : Rat)), ([], ((σ i).2 : Rat))]

/-- e's index in the list. -/
def position (e : Expr) : List Expr → Option Nat
  | [] => Option.none
  | t :: ts => if t = e then some 0 else (position e ts).map (· + 1)

/-- ⌊p⌋ for a collected p whose non-constant coefficients are integers: those terms and the constant's floor. -/
def floorPoly (p : Poly) : Except Hint Poly :=
  match p.find? (fun t => !t.1.isEmpty && t.2.den != 1) with
  | some (i :: _, c) => .error (.residue i c.den)
  | some _ => .error .none
  | Option.none =>
    let c := (p.filter (·.1.isEmpty)).foldr (fun t acc => t.2 + acc) 0
    .ok ((p.filter (!·.1.isEmpty)) ++ [([], (c.floor : Rat))])

def powLimit := 16

/-- a - k b and (k + 1) b - a - 1: both at least 0 put a // b at k. -/
def bounds (a b : Poly) (k : Int) : Poly × Poly :=
  ((a ++ b.scale (-(k : Rat))).collect, (b.scale ((k : Rat) + 1) ++ a.scale (-1) ++ [([], -1)]).collect)

/-- a // b as the constant k, tried at each of b's positive terms' ratios of a's coefficient to it; else a split. -/
def quotient (a b : Poly) : Except Hint Poly :=
  let ks := (b.filter (0 < ·.2)).map fun t => (((a.find? (·.1 == t.1)).map (·.2)).getD 0 / t.2).floor
  match ks.find? fun k => (bounds a b k).1.nonneg && (bounds a b k).2.nonneg with
  | some k => .ok [([], (k : Rat))]
  | Option.none => .error (match ks with
    | k :: _ => if (bounds a b k).1.nonneg then shiftHint (bounds a b k).2 else shiftHint (bounds a b k).1
    | [] => .none)

/-- Under σ, the quotient atoms[j] standing for the natural base + j; any other quotient resolved. -/
def translate (σ : Subst) (base : Nat) (atoms : List Expr) : Expr → Except Hint Poly
  | .const q => .ok [([], q)]
  | .var i => .ok (varPoly σ i)
  | .fdiv a b => match position (.fdiv a b) atoms with
    | some j => .ok (varPoly σ (base + j))
    | Option.none => do quotient (← translate σ base atoms a).collect (← translate σ base atoms b).collect
  | .root a n => match position (.root a n) atoms with
    | some j => .ok (varPoly σ (base + j))
    | Option.none => .error .none
  | .add a b => return (← translate σ base atoms a) ++ (← translate σ base atoms b)
  | .mul a b => return (← translate σ base atoms a).mul (← translate σ base atoms b)
  | .pow a n => do
    if n > powLimit then throw .none
    return ((← translate σ base atoms a).pow n).collect
  | .floor a => do floorPoly (← translate σ base atoms a).collect
  | .ceil a => do return (← floorPoly ((← translate σ base atoms a).scale (-1)).collect).scale (-1)
  | .mod a d => do
    if d == 0 then throw .none
    let p ← translate σ base atoms a
    return p ++ (← floorPoly (p.scale (1 / (d : Rat))).collect).scale (-(d : Rat))
  | .max a b => do
    let p ← translate σ base atoms a
    let q ← translate σ base atoms b
    let d := (p ++ q.scale (-1)).collect
    if d.nonneg then pure p else if (d.scale (-1)).nonneg then pure q
    else .error (match shiftHint d with | .none => shiftHint (d.scale (-1)) | h => h)
  | .min a b => do
    let p ← translate σ base atoms a
    let q ← translate σ base atoms b
    let d := (p ++ q.scale (-1)).collect
    if d.nonneg then pure q else if (d.scale (-1)).nonneg then pure p
    else .error (match shiftHint d with | .none => shiftHint (d.scale (-1)) | h => h)

/-- r ^ n ≤ a, as a polynomial at least 0, for each root atom r of a under σ. -/
def facts (σ : Subst) (base : Nat) (atoms : List Expr) : List Poly :=
  (List.range atoms.length).filterMap fun j => match atoms[j]? with
    | some (Expr.root a n) => match translate σ base atoms a with
      | .ok p => some (p ++ ((varPoly σ (base + j)).pow n).scale (-1)).collect
      | .error _ => Option.none
    | _ => Option.none

/-- d, and d less each fact: each at most d. -/
def lowered (hs : List Poly) (d : Poly) : List Poly := d :: hs.map fun h => (d ++ h.scale (-1)).collect

/-- b - a, collected. -/
def difference (σ : Subst) (base : Nat) (atoms : List Expr) (a b : Expr) : Except Hint Poly := do
  return ((← translate σ base atoms b) ++ (← translate σ base atoms a).scale (-1)).collect

/-- The formula proved at every m under σ (`.ok`), or a split to try. -/
def check (σ : Subst) (base : Nat) (atoms : List Expr) : Formula → Except Hint Unit
  | .top => .ok ()
  | .rel r a b => do
    let d ← difference σ base atoms a b
    let hs := facts σ base atoms
    let proved := match r with
      | .le => (lowered hs d).any Poly.nonneg
      | .lt => (lowered hs d).any Poly.pos
      | .eq => d.isEmpty
      | .ne => (lowered hs d).any Poly.pos || (lowered hs (d.scale (-1))).any Poly.pos
    if proved then .ok () else .error (match cutHint d, shiftHint d with
      | .none, .none => shiftHint (d.scale (-1))
      | .none, h | h, _ => h)
  | .and p q => do check σ base atoms p; check σ base atoms q
  | .or p q => match check σ base atoms p with
    | .ok () => .ok ()
    | .error h => match check σ base atoms q with
      | .ok () => .ok ()
      | .error _ => .error h

def Subst.residue (σ : Subst) (i d r : Nat) : Subst :=
  fun j => if j = i then ((σ i).1 * d, (σ i).1 * r + (σ i).2) else σ j

def Subst.zero (σ : Subst) (i : Nat) : Subst := fun j => if j = i then (0, (σ i).2) else σ j

def Subst.succ (σ : Subst) (i : Nat) : Subst := fun j => if j = i then ((σ i).1, (σ i).1 + (σ i).2) else σ j

def Subst.fix (σ : Subst) (i r : Nat) : Subst := fun j => if j = i then (0, ((σ i).1 * r : Nat) + (σ i).2) else σ j

def Subst.lift (σ : Subst) (i t : Nat) : Subst :=
  fun j => if j = i then ((σ i).1, ((σ i).1 * t : Nat) + (σ i).2) else σ j

/-- Check under σ, else split as hinted: d residue cases share the budget, as do the two shift cases and the t + 1
    cut cases. -/
def prove (f : Formula) (base : Nat) (atoms : List Expr) : Nat → Nat → Subst → Bool
  | 0, _, _ => false
  | fuel + 1, budget, σ => match check σ base atoms f with
    | .ok () => true
    | .error (.residue i d) =>
      2 ≤ d && d ≤ budget && (List.range d).all fun r => prove f base atoms fuel (budget / d) (σ.residue i d r)
    | .error (.shift i) =>
      2 ≤ budget && prove f base atoms fuel (budget / 2) (σ.zero i) && prove f base atoms fuel (budget / 2) (σ.succ i)
    | .error (.cut i t) =>
      t + 1 ≤ budget && (List.range t).all (fun r => prove f base atoms fuel (budget / (t + 1)) (σ.fix i r)) &&
        prove f base atoms fuel (budget / (t + 1)) (σ.lift i t)
    | .error .none => false

def budget := 4096

def fuel := 64

/-- Extents from 2, atom j from low j. -/
def start (base : Nat) (low : Nat → Int) : Subst := fun i => if i < base then (1, 2) else (1, low (i - base))

/-- Proved at every extents ≥ 2, with no atoms. -/
def holds (base : Nat) (f : Formula) : Bool := prove f base [] fuel budget (start base fun _ => 0)

/-- At least 0 at every extents ≥ 2: by its form, or proved with no atoms. -/
def nonneg (base : Nat) (a : Expr) : Bool := a.natural || holds base (.rel .le (.const 0) a)

/-- Proved at every extents ≥ 2, each atom j a natural from low j. -/
def proves (base : Nat) (atoms : List Expr) (low : Nat → Int) (f : Formula) : Bool :=
  prove f base atoms fuel budget (start base low)

/-- An atom proved at least k ≥ 1 under the lows: a quotient of a ≥ k b, b ≥ 1; a root of a ≥ k ^ n. -/
def bound (base : Nat) (atoms : List Expr) (low : Nat → Int) : Expr → Nat → Bool
  | .fdiv a b, k => proves base atoms low (.rel .le (.mul (.const k) b) a) &&
      proves base atoms low (.rel .le (.const 1) b)
  | .root a n, k => 1 ≤ n && proves base atoms low (.rel .le (.const (k ^ n : Nat)) a)
  | _, _ => false

def lowLimit := 8

/-- The largest k ≤ limit an atom is proved at least, else 0. -/
def lower (base : Nat) (atoms : List Expr) (low : Nat → Int) (t : Expr) : Nat → Nat
  | 0 => 0
  | k + 1 => if bound base atoms low t (k + 1) then k + 1 else lower base atoms low t k

/-- The low of atom i in (index, low) pairs, else 0. -/
def lookup (l : List (Nat × Int)) (i : Nat) : Int := ((l.find? (·.1 == i)).map (·.2)).getD 0

/-- The atoms' lows, the last listed first: each proved under those found before it. -/
def lows (base : Nat) (atoms : List Expr) : List Nat → List (Nat × Int)
  | [] => []
  | j :: js =>
    let l := lows base atoms js
    (j, (lower base atoms (lookup l) (atoms.getD j (.const 0)) lowLimit : Int)) :: l

/-- Python evaluates it at every extents ≥ 2 without raising: each divisor b proved at least 1 (`one b`), each
    modulus nonzero, each root of an n ≥ 1 and a radicand proved at least 0. -/
def Expr.safe (base : Nat) (one : Expr → Bool) : Expr → Bool
  | .const _ | .var _ => true
  | .add a b | .mul a b | .max a b | .min a b => a.safe base one && b.safe base one
  | .pow a _ | .floor a | .ceil a => a.safe base one
  | .mod a d => d != 0 && a.safe base one
  | .fdiv a b => a.safe base one && b.safe base one && one b
  | .root a n => 1 ≤ n && a.safe base one && nonneg base a

def Formula.safe (base : Nat) (one : Expr → Bool) : Formula → Bool
  | .top => true
  | .rel _ a b => a.safe base one && b.safe base one
  | .and p q | .or p q => p.safe base one && q.safe base one

/-- Proved true at every extents ≥ 2, Python raising at none (`Formula.safe`, each divisor proved at least 1 as `f`
    is): with each quotient (its operands proved at least 0) and root a natural of its own, inner atoms first (an
    atom's operands hold the atoms after it), or with each quotient resolved to a constant per case. -/
def always (f : Formula) : Bool :=
  let base := f.span
  let atoms := f.quotients
  let low := lookup (lows base atoms (List.range atoms.length))
  atoms.all (fun t => match t with
    | .fdiv a b => nonneg base a && nonneg base b
    | .root a n => 1 ≤ n && nonneg base a
    | _ => false) &&
  f.safe base (fun b => proves base atoms low (.rel .le (.const 1) b)) && proves base atoms low f ||
  f.safe base (fun b => holds base (.rel .le (.const 1) b)) && holds base f

/-! ### Protocol: `guard <formula>`, prefix tokens; answers `true` (proved) or `unknown` -/

open Protocol

def expr : Nat → Parser Expr
  | 0 => throw "too deep"
  | k + 1 => do
    match ← token with
    | "c" => return .const (← rat)
    | "v" => return .var (← nat)
    | "+" => return .add (← expr k) (← expr k)
    | "*" => return .mul (← expr k) (← expr k)
    | "^" => return .pow (← expr k) (← nat)
    | "floor" => return .floor (← expr k)
    | "ceil" => return .ceil (← expr k)
    | "mod" => return .mod (← expr k) (← int)
    | "max" => return .max (← expr k) (← expr k)
    | "min" => return .min (← expr k) (← expr k)
    | "//" => return .fdiv (← expr k) (← expr k)
    | "root" => return .root (← expr k) (← nat)
    | t => throw s!"unknown term '{t}'"

def formula : Nat → Parser Formula
  | 0 => throw "too deep"
  | k + 1 => do
    match ← token with
    | "top" => return .top
    | "le" => return .rel .le (← expr k) (← expr k)
    | "lt" => return .rel .lt (← expr k) (← expr k)
    | "eq" => return .rel .eq (← expr k) (← expr k)
    | "ne" => return .rel .ne (← expr k) (← expr k)
    | "and" => return .and (← formula k) (← formula k)
    | "or" => return .or (← formula k) (← formula k)
    | t => throw s!"unknown formula '{t}'"

def depthLimit := 256

def run : Parser String := do
  let f ← formula depthLimit
  if !(← get).isEmpty then throw "trailing input"
  pure (if always f then "true" else "unknown")

end TensorEngine.Core.Guard
