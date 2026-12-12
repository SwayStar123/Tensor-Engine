/- Compare a product of positive rationals to rational powers with one. Clear the exponents' denominators,
   then compare the numerator and denominator by squaring in outward-rounded binary intervals. If 64 bits do
   not separate them, check for exact equality by gcd refinement before spending more precision. -/

namespace TensorEngine.Core.SignLog

abbrev Factor := Nat × Nat

def common : List (Rat × Rat) → Nat
  | [] => 1
  | t :: ts => t.2.den.lcm (common ts)

def factor (d : Nat) (top : Bool) (t : Rat × Rat) : Factor :=
  let n := t.2.num.natAbs * (d / t.2.den)
  (if top == (t.2.num ≥ 0) then t.1.num.natAbs else t.1.den, n)

/-- A mantissa times 2^e. The ends have independent shifts: even the relative width can be enormous. -/
structure Bound where
  m : Nat
  e : Nat

def Bound.below (x y : Bound) : Bool :=
  if x.e ≤ y.e then x.m < y.m <<< min (y.e - x.e) (x.m.log2 + 1)
  else x.e - y.e ≤ y.m.log2 && x.m <<< (x.e - y.e) < y.m

def Bound.round (p : Nat) (up : Bool) (m e : Nat) : Bound :=
  let k := m.log2 + 1 - p
  if k = 0 then ⟨m, e⟩ else ⟨(m >>> k) + (if up then 1 else 0), e + k⟩

abbrev Box := Bound × Bound

def point (x : Nat) : Box := (⟨x, 0⟩, ⟨x, 0⟩)

def mul (p : Nat) (x y : Box) : Box :=
  (Bound.round p false (x.1.m * y.1.m) (x.1.e + y.1.e),
   Bound.round p true (x.2.m * y.2.m) (x.2.e + y.2.e))

def power (p x n : Nat) : Box :=
  if n = 0 then point 1
  else if n = 1 then (Bound.round p false x 0, Bound.round p true x 0)
  else
    let a := power p x (n / 2)
    let square := mul p a a
    if n % 2 = 0 then square else mul p square (point x)
termination_by n
decreasing_by omega

def enclose (p : Nat) : List Factor → Box
  | [] => point 1
  | (x, n) :: xs => mul p (power p x n) (enclose p xs)

/-- Propose the part free of b and the multiplicity, stripping powers b^(2^k) in descending order. -/
def strip (n b : Nat) : Nat → Nat × Nat
  | 0 => (n, 0)
  | fuel + 1 =>
    if n % b != 0 then (n, 0) else
      let (m, k) := strip n (b * b) fuel
      if m % b = 0 then (m / b, 2 * k + 1) else (m, 2 * k)

/-- Each collision shrinks the product by at least two and adds at most two pending entries. -/
def refineBase : Nat → List Nat → List Nat → List Nat
  | 0, _, _ => []
  | _, [], bs => bs
  | fuel + 1, x :: xs, bs =>
    if x ≤ 1 then refineBase fuel xs bs else
      match bs.find? (fun b => 1 < x.gcd b) with
      | none => refineBase fuel xs (x :: bs)
      | some b =>
        let g := x.gcd b
        let a := (strip x g (x.log2 + 1)).1
        let c := (strip b g (b.log2 + 1)).1
        refineBase fuel (g :: a :: c :: xs) (bs.erase b)

def propose (xs ys : List Factor) : List Nat :=
  let ns := (xs ++ ys).map Prod.fst
  refineBase (ns.map (fun x => 3 * (x.log2 + 1))).sum ns []

/-- Check each division by multiplication, crediting only checked powers to the total exponent. -/
def extract (b : Nat) : List Factor → Nat × List Factor
  | [] => (0, [])
  | (x, n) :: xs =>
    let (e, rest) := extract b xs
    let (m, k) := strip x b (x.log2 + 1)
    if x = m * b ^ k then (k * n + e, (m, n) :: rest) else (e, (x, n) :: rest)

def tie : List Nat → List Factor → List Factor → Bool
  | [], xs, ys => xs.all (·.1 == 1) && ys.all (·.1 == 1)
  | b :: bs, xs, ys =>
    let (a, left) := extract b xs
    let (c, right) := extract b ys
    a == c && tie bs left right

def compareAt (p : Nat) (xs ys : List Factor) : Option Int :=
  let x := enclose p xs
  let y := enclose p ys
  if y.2.below x.1 then some 1 else if x.2.below y.1 then some (-1) else none

def search (xs ys : List Factor) (p : Nat) : Nat → Except String Int
  | 0 => .error "undecided at precision 32768 bits"
  | fuel + 1 =>
    match compareAt p xs ys with
    | some s => .ok s
    | none =>
      if p == 64 && tie (propose xs ys) xs ys then .ok 0
      else search xs ys (2 * p) fuel

end TensorEngine.Core.SignLog

namespace TensorEngine.Core

open SignLog

/-- Sign of ∑ q log r. Ten passes from 64 to 32768 bits cover 16900 bits of cancellation even after
    clearing sixteen 16-bit denominators. -/
def signLog (ts : List (Rat × Rat)) : Except String Int :=
  if ts.all (fun t => 0 < t.1) then
    let d := common ts
    let xs := ts.map (factor d true)
    let ys := ts.map (factor d false)
    if xs.any (fun x => 4096 < x.2.log2) then .error "exponent too large"
    else search xs ys 64 10
  else .error "expected positive bases"

end TensorEngine.Core
