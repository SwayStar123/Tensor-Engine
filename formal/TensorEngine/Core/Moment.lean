/- A decision procedure for Gaussian moments of piecewise polynomials: for f given on the two half-lines by rational
   polynomials, the exact value of E f(Z), Z ~ N(0, v), as a rational list `m` with
   E f(Z) = Σ_k m_k τ^k κ_k, τ = √v, κ_k = 1 (k even), 1/√(2π) (k odd) (`Proofs/Core/Moment.lean`, `Moment.sound`).
   Lean core only. -/

namespace TensorEngine.Core.Moment

/-- A polynomial in ascending coefficient order. -/
abbrev Poly := List Rat

namespace Poly

def add : Poly → Poly → Poly
  | [], q => q
  | p, [] => p
  | a :: p, b :: q => (a + b) :: add p q

def scale (c : Rat) (p : Poly) : Poly := p.map (c * ·)

def mul : Poly → Poly → Poly
  | [], _ => []
  | a :: p, q => add (scale a q) (0 :: mul p q)

/-- p(−z). -/
def flip : Poly → Poly
  | [] => []
  | a :: p => a :: scale (-1) (flip p)

/-- Drops trailing zero coefficients. -/
def trim : Poly → Poly
  | [] => []
  | a :: p =>
    match trim p with
    | [] => if a = 0 then [] else [a]
    | r => a :: r

end Poly

/-- A function on ℝ, piecewise polynomial: `pos` for z > 0, `minus` for z < 0, the value `at0` at 0. -/
structure PW where
  pos : Poly
  minus : Poly
  at0 : Rat

namespace PW

def const (q : Rat) : PW := ⟨[q], [q], q⟩

def add (a b : PW) : PW := ⟨a.pos.add b.pos, a.minus.add b.minus, a.at0 + b.at0⟩

def mul (a b : PW) : PW := ⟨a.pos.mul b.pos, a.minus.mul b.minus, a.at0 * b.at0⟩

def neg (a : PW) : PW := ⟨a.pos.scale (-1), a.minus.scale (-1), -a.at0⟩

def pow (a : PW) : Nat → PW
  | 0 => const 1
  | n + 1 => a.mul (a.pow n)

end PW

/-- The family: z, constants, relu, |z|, leaky relu at slope s, the relu derivative's indicator 1{z > 0}, sign;
    closed under sums, products, negation and powers. -/
inductive Term
  | var
  | const (q : Rat)
  | relu
  | abs
  | leaky (s : Rat)
  | reluD
  | sign
  | add (a b : Term)
  | mul (a b : Term)
  | neg (a : Term)
  | pow (a : Term) (n : Nat)

namespace Term

def norm : Term → PW
  | var => ⟨[0, 1], [0, 1], 0⟩
  | const q => .const q
  | relu => ⟨[0, 1], [], 0⟩
  | abs => ⟨[0, 1], [0, -1], 0⟩
  | leaky s => ⟨[0, 1], [0, s], 0⟩
  | reluD => ⟨[1], [], 0⟩
  | sign => ⟨[1], [-1], 0⟩
  | add a b => (norm a).add (norm b)
  | mul a b => (norm a).mul (norm b)
  | neg a => (norm a).neg
  | pow a n => (norm a).pow n

end Term

/-- E[Z^k 1{Z>0}] = τ^k · (k−1)!! · (1/2 if k even, 1/√(2π) if odd): the double factorial (k−1)!!. -/
def dd : Nat → Nat
  | 0 => 1
  | 1 => 1
  | k + 2 => (k + 1) * dd k

/-- The coefficients m_k = q_k · (i-1)!! with i = k+j (the Gaussian moment weight) of τ^(k+j) κ_(k+j), from index j. -/
def momList (j : Nat) : Poly → Poly
  | [] => []
  | a :: q => (a * dd j * (if j % 2 = 0 then 1 / 2 else 1)) :: momList (j + 1) q

/-- The normal form of E f(Z): the half-line polynomial q(z) = p₊(z) + p₋(−z), whose moments on z > 0 are summed. -/
def PW.moments (w : PW) : List Rat := momList 0 (Poly.trim (w.pos.add w.minus.flip))

/-- The value at 0 is the mean of the one-sided limits ((p₊(0) + p₋(0))/2) of the formula: needed only when the variance is 0. -/
def PW.mid (w : PW) : Bool := w.at0 * 2 == w.pos.headD 0 + w.minus.headD 0

/-- The decider: the normal form of E t(Z). -/
def moments (t : Term) : List Rat := t.norm.moments

end TensorEngine.Core.Moment
