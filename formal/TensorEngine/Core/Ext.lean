/- AX's extent expressions: an axis extent as an integer expression in runtime counts (a graph input's extent, a
   parameter slot's leaf), with floors and residues by positive literals. `eqv` decides equality for every count
   (sound: `Proofs/Core/Ext.lean`), seeing through `max` / `min` as canonical opaque atoms. -/

namespace TensorEngine.Core.Ext

/-- `var`: a runtime count; `fdiv` / `fmod` by a literal (`Int.fdiv` / `Int.fmod`; a zero literal is never typed). -/
inductive Ext where
  | lit (z : Int)
  | var (id : String)
  | add (a b : Ext)
  | mul (a b : Ext)
  | fdiv (a : Ext) (n : Nat)
  | fmod (a : Ext) (n : Nat)
  | max (a b : Ext)
  | min (a b : Ext)
  deriving Repr, Inhabited, DecidableEq

namespace Ext

def eval (ρ : String → Int) : Ext → Int
  | lit z => z
  | var i => ρ i
  | add a b => a.eval ρ + b.eval ρ
  | mul a b => a.eval ρ * b.eval ρ
  | fdiv a n => Int.fdiv (a.eval ρ) n
  | fmod a n => Int.fmod (a.eval ρ) n
  | max a b => Max.max (a.eval ρ) (b.eval ρ)
  | min a b => Min.min (a.eval ρ) (b.eval ρ)

def sub (a b : Ext) : Ext := .add a (.mul (.lit (-1)) b)

def prod (es : List Ext) : Ext := es.foldr .mul (.lit 1)

def sum (es : List Ext) : Ext := es.foldr .add (.lit 0)

end Ext

/-- A monomial: its variables, sorted, with multiplicity. A polynomial: terms (coefficient, monomial). -/
abbrev Mono := List String

abbrev Poly := List (Int × Mono)

def Mono.eval (ρ : String → Int) : Mono → Int
  | [] => 1
  | x :: m => ρ x * Mono.eval ρ m

def Poly.eval (ρ : String → Int) : Poly → Int
  | [] => 0
  | (c, m) :: p => c * Mono.eval ρ m + Poly.eval ρ p

def strLe (a b : String) : Bool := !decide (b < a)

def monoLe (a b : Mono) : Bool := !decide (b < a)

def Mono.mul (a b : Mono) : Mono := (a ++ b).mergeSort strLe

def Poly.mul (p q : Poly) : Poly := p.flatMap fun s => q.map fun t => (s.1 * t.1, Mono.mul s.2 t.2)

/-- Adds a term, merging it into the term of the same monomial. -/
def Poly.addTerm (t : Int × Mono) : Poly → Poly
  | [] => [t]
  | s :: p => if s.2 == t.2 then (s.1 + t.1, s.2) :: p else s :: Poly.addTerm t p

/-- The normal form: equal monomials merged, zero terms dropped, terms sorted by monomial. -/
def Poly.canon (p : Poly) : Poly :=
  ((p.foldr Poly.addTerm []).filter fun t => t.1 != 0).mergeSort fun s t => monoLe s.2 t.2

/-- The constant term, and the other terms. -/
def Poly.const : Poly → Int
  | [] => 0
  | (c, m) :: p => (if m.isEmpty then c else 0) + Poly.const p

def Poly.rest (p : Poly) : Poly := p.filter fun t => !t.2.isEmpty

/-- `⌊p/n⌋` as a polynomial when `n` divides every non-constant coefficient: `⌊p/n⌋ = (p - c)/n + ⌊c/n⌋`. -/
def Poly.fdiv (p : Poly) (n : Nat) : Option Poly :=
  if 0 < n ∧ ∀ t ∈ p.rest, (n : Int) ∣ t.1 then
    some (p.rest.map (fun t => (t.1 / (n : Int), t.2)) ++ [(Int.fdiv p.const n, [])])
  else none

/-- `p mod n` as a constant polynomial, under the same divisibility. -/
def Poly.fmod (p : Poly) (n : Nat) : Option Poly :=
  if 0 < n ∧ ∀ t ∈ p.rest, (n : Int) ∣ t.1 then some [(Int.fmod p.const n, [])] else none

/-- The variable standing for the `k`-th `max` / `min` atom of a comparison (`#` repeated `k + 1` times). -/
def atomName (k : Nat) : String := String.ofList (List.replicate (k + 1) '#')

def isAtom (x : String) : Bool := x.toList.head? == some '#'

namespace Ext

/-- The operands of a nested chain of `max` (`isMax`) or of `min`. -/
def leaves (isMax : Bool) : Ext → List Ext
  | max a b => if isMax then a.leaves isMax ++ b.leaves isMax else [max a b]
  | min a b => if isMax then [min a b] else a.leaves isMax ++ b.leaves isMax
  | e => [e]

def bound (isMax : Bool) (a b : Ext) : Ext := if isMax then max a b else min a b

/-- The `max` / `min` of `x` and the list. -/
def fold (isMax : Bool) (x : Ext) : List Ext → Ext
  | [] => x
  | y :: ys => bound isMax x (fold isMax y ys)

/-- A variable's expression: an atom is its table entry (a closed expression). -/
def atomExt (T : List Ext) (x : String) : Ext := if isAtom x then T.getD (x.toList.length - 1) (lit 0) else var x

end Ext

def Mono.toExt (T : List Ext) : Mono → Ext
  | [] => .lit 1
  | x :: m => .mul (Ext.atomExt T x) (Mono.toExt T m)

def Poly.toExt (T : List Ext) : Poly → Ext
  | [] => .lit 0
  | (c, m) :: p => .add (.mul (.lit c) (Mono.toExt T m)) (Poly.toExt T p)

namespace Ext

/-- The value of a variable when atoms are the table's expressions. -/
def env (T : List Ext) (ρ : String → Int) (x : String) : Int := (atomExt T x).eval ρ

/-- The operands a `max` / `min` argument contributes: an atom contributes its own operands. -/
def arg (isMax : Bool) (T : List Ext) (p : Poly) : List Ext :=
  match p.canon with
  | [(1, [x])] => (atomExt T x).leaves isMax
  | q => [Poly.toExt T q]

def byRepr (a b : Ext) : Bool := !decide ((repr b).pretty < (repr a).pretty)

/-- A certified lower bound of an expression above `lb`: a sum adds, a product of nonnegative bounds multiplies, a
    `max` takes the greatest known bound and a `min` the least; floors have none. -/
def lower (lb : String → Int) : Ext → Option Int
  | lit z => some z
  | var x => if 0 ≤ lb x then some (lb x) else none
  | add a b => (lower lb a).bind fun x => (lower lb b).map (x + ·)
  | mul a b =>
    match a, b with
    | lit c, lit d => some (c * d)
    | _, _ => (lower lb a).bind fun x => (lower lb b).bind fun y => if 0 ≤ x ∧ 0 ≤ y then some (x * y) else none
  | max a b =>
    match lower lb a, lower lb b with
    | some x, some y => some (Max.max x y)
    | some x, none => some x
    | none, some y => some y
    | none, none => none
  | min a b => (lower lb a).bind fun x => (lower lb b).map (Min.min x)
  | fdiv _ _ => none
  | fmod _ _ => none

/-- The lower bounds with the table's atoms bounded by their entries (a negative value: none). -/
def lbT (lb : String → Int) (T : List Ext) (x : String) : Int :=
  if isAtom x then
    match T[x.toList.length - 1]? with
    | some k => (lower lb k).getD (-1)
    | none => -1
  else lb x

/-- A variable's lower bound in a residue class `r`: a count is at least 1; a split variable stands for the quotient `q`
    of `L·q + r`, at least 1 when `r = 0` and at least 0 otherwise. -/
def lbv (S : List String) (r : String → Int) (x : String) : Int := if x ∈ S then (if r x == 0 then 1 else 0) else 1

/-- `d ≥ 0` is certified: every variable has a lower bound `lb x ≥ 0` (a negative `lb x` means none), every non-constant
    coefficient is `≥ 0`, and `d` is `≥ 0` at the lower bounds. -/
def nonneg (lb : String → Int) (d : Poly) : Bool :=
  d.all (fun t => t.2.all (fun x => decide (0 ≤ lb x)) && (t.2.isEmpty || decide (0 ≤ t.1))) &&
    decide (0 ≤ Poly.eval lb d)

/-- `p ≥ q` is certified at every point above the lower bounds. -/
def geq (lb : String → Int) (p q : Poly) : Bool := nonneg lb (p ++ q.map fun t => (-t.1, t.2)).canon

/-- `max` / `min` of two polynomials as a polynomial: the dominating one where `geq` certifies it; else one atom, keyed
    by the sorted, deduplicated operands (so nested same-kind chains and operand order do not matter), added to the
    table. -/
def boundPoly (lb : String → Int) (isMax : Bool) (p q : Poly) (T : List Ext) : Option (Poly × List Ext) :=
  if geq (lbT lb T) p q then some (if isMax then p else q, T)
  else if geq (lbT lb T) q p then some (if isMax then q else p, T)
  else
    match ((arg isMax T p ++ arg isMax T q).mergeSort byRepr).eraseDups with
    | [] => none
    | x :: xs =>
      let k := fold isMax x xs
      if T.idxOf k < T.length then some ([(1, [atomName (T.idxOf k)])], T)
      else some ([(1, [atomName T.length])], T ++ [k])

/-- The integer polynomial an expression equals, over its variables and the table's atoms; the table grows by the
    atoms met. -/
def norm (lb : String → Int) : Ext → List Ext → Option (Poly × List Ext)
  | lit z, T => some ([(z, [])], T)
  | var x, T => some ([(1, [x])], T)
  | add a b, T => (norm lb a T).bind fun r => (norm lb b r.2).map fun s => (r.1 ++ s.1, s.2)
  | mul a b, T => (norm lb a T).bind fun r => (norm lb b r.2).map fun s => (Poly.mul r.1 s.1, s.2)
  | fdiv a n, T => (norm lb a T).bind fun r => (Poly.fdiv r.1 n).map fun q => (q, r.2)
  | fmod a n, T => (norm lb a T).bind fun r => (Poly.fmod r.1 n).map fun q => (q, r.2)
  | max a b, T => (norm lb a T).bind fun r => (norm lb b r.2).bind fun s => boundPoly lb true r.1 s.1 s.2
  | min a b, T => (norm lb a T).bind fun r => (norm lb b r.2).bind fun s => boundPoly lb false r.1 s.1 s.2

def vars : Ext → List String
  | lit _ => []
  | var x => [x]
  | add a b | mul a b | max a b | min a b => a.vars ++ b.vars
  | fdiv a _ | fmod a _ => a.vars

/-- The variables under a floor or residue (by 1 neither splits anything). -/
def fvars : Ext → List String
  | lit _ | var _ => []
  | add a b | mul a b | max a b | min a b => a.fvars ++ b.fvars
  | fdiv a n | fmod a n => if n == 1 then a.fvars else a.vars

/-- A residue modulus after which every floor is a polynomial: nested floors multiply, siblings share. -/
def modulus : Ext → Nat
  | lit _ | var _ => 1
  | add a b | mul a b | max a b | min a b => Nat.lcm a.modulus b.modulus
  | fdiv a n | fmod a n => n * a.modulus

/-- Each variable of `S` becomes `L·x + r x`. -/
def subst (L : Nat) (S : List String) (r : String → Int) : Ext → Ext
  | lit z => lit z
  | var x => if x ∈ S then add (mul (lit L) (var x)) (lit (r x)) else var x
  | add a b => add (a.subst L S r) (b.subst L S r)
  | mul a b => mul (a.subst L S r) (b.subst L S r)
  | fdiv a n => fdiv (a.subst L S r) n
  | fmod a n => fmod (a.subst L S r) n
  | max a b => max (a.subst L S r) (b.subst L S r)
  | min a b => min (a.subst L S r) (b.subst L S r)

/-- Every residue assignment `x ↦ [0, L)` of the variables. -/
def assigns (L : Nat) : List String → List (List (String × Int))
  | [] => [[]]
  | x :: xs => (List.range L).flatMap fun k => (assigns L xs).map fun a => (x, Int.ofNat k) :: a

def lookup (a : List (String × Int)) (x : String) : Int := ((a.find? (·.1 == x)).map (·.2)).getD 0

/-- A premise is refuted in a class when its two sides differ by a nonzero constant there. -/
def refuted (lb : String → Int) (p : Ext × Ext) : Bool :=
  match ((norm lb (sub p.1 p.2) []).map (·.1.canon)) with
  | some [(c, [])] => c != 0
  | _ => false

/-- Equal for every assignment of counts (each at least 1) satisfying the premises (equations `p.1 = p.2`): syntactically, or equal polynomials on every
    residue class mod `L` (the modulus of all the expressions) that no premise refutes. `max` / `min` are atoms, keyed
    by their normalised operands. Refuses (false) past `cap` classes. -/
def eqv (cap : Nat) (ps : List (Ext × Ext)) (e e' : Ext) : Bool :=
  let es := e :: e' :: ps.flatMap fun p => [p.1, p.2]
  let L := es.foldl (fun l x => Nat.lcm l x.modulus) 1
  let S := (es.flatMap Ext.fvars).eraseDups
  e == e' ||
    (es.all (fun x => x.vars.all fun v => !isAtom v) && 0 < L && L ^ S.length ≤ cap &&
      (assigns L S).all fun a =>
        let sub := subst L S (lookup a)
        let lb := lbv S (lookup a)
        ps.any (fun p => refuted lb (sub p.1, sub p.2)) ||
          match norm lb (sub e) [] with
          | some (p, T) =>
            match norm lb (sub e') T with
            | some (q, _) => p.canon == q.canon
            | none => false
          | none => false)

end Ext

end TensorEngine.Core.Ext
