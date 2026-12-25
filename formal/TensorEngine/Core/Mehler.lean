/- Certified enclosures of h(ρ) = Σ_k a_k ρ^k (a_k ≥ 0) from interval coefficients a_k (k < n) and interval totals
   M_j = Σ_k k^(j) a_k (k^(j) = k (k − 1) ⋯ (k − j + 1)), by test polynomials φ(k) = Σ_j c_j k^(j).
   A certificate (a direction, a cutoff K, a tail order r and the c_j) is accepted when σ ρ^k ≤ σ φ(k) exactly at
   the integers n ≤ k ≤ K (σ = 1 above, −1 below) and from K on σ φ(K + t) = Σ_i C(t, i) Δ^i(σφ)(K) clears the first
   r terms of Bonferroni's bound of the geometric tail, s |ρ|^K Σ_(i<r) C(t, i) (|ρ| − 1)^i ≥ σ ρ^(K+t) (s = −1 only
   below at ρ ≥ 0, where an even r gives a minorant of ρ^k; otherwise an odd r gives a majorant of |ρ|^k): each
   Δ^i(σφ)(K) is at least its term, and nonnegative past them. An accepted certificate bounds h by
   Σ_(k<n) a_k (ρ^k − φ(k)) + Σ_j c_j M_j, each interval read at the end its coefficient's sign picks.
   A certificate past `cutoffLimit` or `orderLimit` is rejected; so is a request with an interval's ends reversed.
   Soundness: `Proofs/Core/Mehler.lean` (`sound`). Lean core only. -/

namespace TensorEngine.Core.Mehler

/-- The falling factorial k^(j). -/
def fall (k : Nat) : Nat → Nat
  | 0 => 1
  | j + 1 => (k - j) * fall k j

/-- f 0 + ⋯ + f (n − 1). -/
def sumTo (f : Nat → Rat) : Nat → Rat
  | 0 => 0
  | n + 1 => sumTo f n + f n

/-- Coefficient j of a list, 0 past its end. -/
def coef (c : List Rat) (j : Nat) : Rat := c.getD j 0

/-- φ(k) = Σ_j c_j k^(j). -/
def ev (c : List Rat) (k : Nat) : Rat := sumTo (fun j => coef c j * (fall k j : Rat)) c.length

/-- The coefficients of φ(k + 1) − φ(k), since (k + 1)^(j + 1) − k^(j + 1) = (j + 1) k^(j). -/
def dif (c : List Rat) : List Rat := (List.range (c.length - 1)).map fun j => ((j + 1 : Nat) : Rat) * coef c (j + 1)

/-- Δ^i φ as a polynomial. -/
def difs : Nat → List Rat → List Rat
  | 0, p => p
  | i + 1, p => difs i (dif p)

structure Cert where
  up : Bool
  cutoff : Nat
  order : Nat
  coeffs : List Rat

/-- σ: 1 above, −1 below. -/
def sgnI (up : Bool) : Int := if up then 1 else -1

def sgn (up : Bool) : Rat := (sgnI up : Rat)

def absQ (x : Rat) : Rat := if x < 0 then -x else x

/-- The tail bounds |ρ|^k from above, not −ρ^k from below at ρ ≥ 0. -/
def plus (ρ : Rat) (c : Cert) : Bool := c.up || ρ < 0

/-- The term i of the tail's bound at K: s |ρ|^K (|ρ| − 1)^i for i < r. -/
def lead (ρ : Rat) (c : Cert) (i : Nat) : Rat :=
  if i < c.order then sgn (plus ρ c) * absQ ρ ^ c.cutoff * (absQ ρ - 1) ^ i else 0

def scaled (c : Cert) : List Rat := c.coeffs.map (sgn c.up * ·)

/-- σ ρ^k ≤ φ(k) (σ φ the polynomial p) at the integers n ≤ k ≤ K, from k with ρ^k = pn / pd, cross-multiplied so
    that no number is normalised. -/
def windowFrom (ρ : Rat) (n : Nat) (p : List Rat) (σ : Int) (K : Nat) (k : Nat) (pn : Int) (pd : Nat) : Bool :=
  if K < k then true
  else (k < n || σ * pn * ((ev p k).den : Int) ≤ (ev p k).num * (pd : Int)) &&
    windowFrom ρ n p σ K (k + 1) (pn * ρ.num) (pd * ρ.den)
termination_by K + 1 - k

def window (ρ : Rat) (n : Nat) (c : Cert) : Bool :=
  windowFrom ρ n (scaled c) (sgnI c.up) c.cutoff 0 1 1

/-- The order's parity (odd: a majorant) fits the side, and Δ^i(σφ)(K) ≥ the bound's term i, for every i. -/
def tail (ρ : Rat) (c : Cert) : Bool :=
  let p := scaled c
  (c.order % 2 == 1) == plus ρ c && (List.range (max p.length c.order)).all fun i => lead ρ c i ≤ ev (difs i p) c.cutoff

/-- The cutoffs and tail orders the core checks (a request's work grows with both). -/
def cutoffLimit : Nat := 1 <<< 16

def orderLimit : Nat := 256

def accepted (ρ : Rat) (as : List (Rat × Rat)) (ms : List (Rat × Rat)) (c : Cert) : Bool :=
  c.coeffs.length ≤ ms.length && c.order ≤ orderLimit && c.cutoff ≤ cutoffLimit && window ρ as.length c && tail ρ c

/-- The end of an interval a term x · (a number in it) is bounded by, above (below). -/
def endOf (x : Rat) (iv : Rat × Rat) (up : Bool) : Rat := if (0 < x) == up then iv.2 else iv.1

/-- Σ_(k<n) a_k (ρ^k − φ(k)) + Σ_j c_j M_j at the ends bounding it above (below). -/
def bound (ρ : Rat) (as ms : List (Rat × Rat)) (c : Cert) : Rat :=
  sumTo (fun k =>
    let x := ρ ^ k - ev c.coeffs k
    x * endOf x (as.getD k (0, 0)) c.up) as.length +
  sumTo (fun j => coef c.coeffs j * endOf (coef c.coeffs j) (ms.getD j (0, 0)) c.up) c.coeffs.length

def larger (a b : Rat) : Rat := if a ≤ b then b else a

def smaller (a b : Rat) : Rat := if a ≤ b then a else b

/-- The bounds of the accepted certificates of one direction. -/
def ends (ρ : Rat) (as ms : List (Rat × Rat)) (certs : List Cert) (up : Bool) : List Rat :=
  ((certs.filter (·.up == up)).filter (accepted ρ as ms)).map (bound ρ as ms)

def inverted (xs : List (Rat × Rat)) : Bool := xs.any fun p => p.2 < p.1

/-- The enclosure from the accepted certificates (the greatest lower bound and the least upper one); a side with
    none accepted is refused. -/
def answer (ρ : Rat) (as ms : List (Rat × Rat)) (certs : List Cert) : Except String (Rat × Rat) :=
  if 1 < absQ ρ then .error "|rho| exceeds 1"
  else if inverted as || inverted ms then .error "an interval has its lower end above its upper"
  else match ends ρ as ms certs false, ends ρ as ms certs true with
  | l :: ls, u :: us => .ok (ls.foldl larger l, us.foldl smaller u)
  | [], _ => .error "no accepted lower certificate"
  | _, [] => .error "no accepted upper certificate"

end TensorEngine.Core.Mehler
