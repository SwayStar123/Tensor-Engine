/- AX's extent expressions: an axis extent as an integer expression in runtime counts (a graph input's extent, a
   parameter slot's leaf), with floors and residues by positive literals. `eqv` decides equality for every count
   (sound: `Proofs/Core/Ext.lean`); `max` / `min` are outside it, equal only syntactically. -/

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

namespace Ext

/-- The integer polynomial an expression equals, where it has one. -/
def norm : Ext → Option Poly
  | lit z => some [(z, [])]
  | var x => some [(1, [x])]
  | add a b => (norm a).bind fun p => (norm b).map (p ++ ·)
  | mul a b => (norm a).bind fun p => (norm b).map (Poly.mul p)
  | fdiv a n => (norm a).bind (Poly.fdiv · n)
  | fmod a n => (norm a).bind (Poly.fmod · n)
  | max _ _ => none
  | min _ _ => none

def vars : Ext → List String
  | lit _ => []
  | var x => [x]
  | add a b | mul a b | max a b | min a b => a.vars ++ b.vars
  | fdiv a _ | fmod a _ => a.vars

def divisors : Ext → List Nat
  | lit _ | var _ => []
  | add a b | mul a b | max a b | min a b => a.divisors ++ b.divisors
  | fdiv a n | fmod a n => n :: a.divisors

/-- Each variable `x` becomes `L·x + r x`. -/
def subst (L : Nat) (r : String → Int) : Ext → Ext
  | lit z => lit z
  | var x => add (mul (lit L) (var x)) (lit (r x))
  | add a b => add (a.subst L r) (b.subst L r)
  | mul a b => mul (a.subst L r) (b.subst L r)
  | fdiv a n => fdiv (a.subst L r) n
  | fmod a n => fmod (a.subst L r) n
  | max a b => max (a.subst L r) (b.subst L r)
  | min a b => min (a.subst L r) (b.subst L r)

/-- Every residue assignment `x ↦ [0, L)` of the variables. -/
def assigns (L : Nat) : List String → List (List (String × Int))
  | [] => [[]]
  | x :: xs => (List.range L).flatMap fun k => (assigns L xs).map fun a => (x, Int.ofNat k) :: a

def lookup (a : List (String × Int)) (x : String) : Int := ((a.find? (·.1 == x)).map (·.2)).getD 0

/-- Equal for every count: syntactically, or equal polynomials on every residue class mod `L`, the product of all the
    literal divisors (with multiplicity, for nested floors). Refuses (false) past `cap` classes. -/
def eqv (cap : Nat) (e e' : Ext) : Bool :=
  let L := (e.divisors ++ e'.divisors).prod
  let vs := (e.vars ++ e'.vars).eraseDups
  e == e' ||
    (0 < L && L ^ vs.length ≤ cap &&
      (assigns L vs).all fun a =>
        match (e.subst L (lookup a)).norm, (e'.subst L (lookup a)).norm with
        | some p, some q => p.canon == q.canon
        | _, _ => false)

end Ext

end TensorEngine.Core.Ext
