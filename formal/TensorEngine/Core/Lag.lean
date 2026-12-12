/- A secant certificate for the endpoints of the lag lift, tight at small q. No lag truncation:
   the spread 1 - Σ vₖ² is greatest in the infinite-history limit (Proofs/Core/Lag.lean). -/
import TensorEngine.Core.Dyadic
import TensorEngine.Core.Moment

namespace TensorEngine.Core.Lag

open Interval Ival

/-- A range and a divided difference on the same cell. -/
structure Jet where
  val : Ival
  slope : Ival

def Jet.const (a : Rat) : Jet := ⟨ofRat a a, zero⟩

def Jet.add (x y : Jet) : Jet := ⟨x.val.add y.val, x.slope.add y.slope⟩

def Jet.mul (x y : Jet) : Jet :=
  ⟨x.val.mul y.val, (x.slope.mul y.val).add (x.val.mul y.slope)⟩

def horner (x : Jet) : Moment.Poly → Jet
  | [] => .const 0
  | a :: p => (Jet.const a).add (x.mul (horner x p))

/-- Accumulate A(u) = p(√u)²/u, keeping the squared singular value as u A(u). -/
def energy (f : Moment.Poly) (u : Jet) : Nat → Jet
  | 0 => .const 1
  | n + 1 =>
    let a := energy f u n
    let y := horner (u.mul a) f
    a.mul (y.mul y)

/-- Σ vₖ² in the limit, from h₀ = a, hₖ = c rᵏ for k > 0. -/
def power (a c r : Rat) : Rat :=
  (a^4 + c^4 * r^4 / (1 - r^4)) / (a^2 + c^2 * r^2 / (1 - r^2))^2

structure Ends where
  low : Ival
  high : Ival
  stationary : Ival

def ends (d : Ival) (p : Rat) : Ends :=
  let s := one.add (d.mul (ofRat (1 - p) (1 - p)))
  ⟨⟨min one.lo s.lo, min one.hi s.hi⟩, ⟨max one.lo s.lo, max one.hi s.hi⟩, s⟩

/-- L_t - 1 ∈ d (1 - Σ vₖ²), d = -q secant(A)/A(q). -/
def check (a c r : Rat) (f : Moment.Poly) (n : Nat) (l h : Rat) : Option Ends :=
  let j := energy f ⟨ofRat 0 h, one⟩ n
  if a ≠ 0 ∧ r^2 < 1 ∧ 0 ≤ l ∧ l ≤ h ∧ j.val.pos = true then
    some (ends (((ofRat l h).neg.mul j.slope).mul j.val.inv) (power a c r))
  else none

end TensorEngine.Core.Lag
