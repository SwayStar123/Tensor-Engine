/- An enclosure of atan on dyadic intervals: a Newton guess of the angle, certified by `sinCosPt` on both sides
   (tan θ₋ ≤ t ≤ tan θ₊ with cos > 0), atan being increasing. Soundness: `Proofs/Core/Atan.lean`. Lean core only. -/
import TensorEngine.Core.Elementary

namespace TensorEngine.Core.Interval

namespace Ival

/-- An upper bound of π/2. -/
def halfPiHi : Int := (pi.hi + 1) / 2

/-- Newton's iteration θ ← θ − (sin θ − t cos θ) cos θ toward atan t, t = a·2^−P, θ at precision P kept in [−2, 2]
    (a guess, checked by its user). -/
def atanNewton (a : Int) : Nat → Int → Int
  | 0, θ => θ
  | k + 1, θ =>
    let SC := sinCosPt θ P
    atanNewton a k (max (-pow2 (P + 1)) (min (pow2 (P + 1))
      (θ - ((SC.1.lo * pow2 P - a * SC.2.lo) * SC.2.lo) >>> (2 * W))))

/-- sin θ ≤ t cos θ with cos θ > 0 at θ = g·2^−P ∈ [0, 2], t = a·2^−P: then θ ≤ atan t. -/
def atanBelow (a : Nat) (g : Int) : Bool :=
  nonneg g && leB g (pow2 (P + 1)) && !nonneg (-(sinCosPt g P).2.lo) &&
    leB ((sinCosPt g P).1.hi * pow2 P) (a * (sinCosPt g P).2.lo)

/-- t cos θ ≤ sin θ with cos θ > 0 at θ = g·2^−P ∈ [0, 2]: then atan t ≤ θ. -/
def atanAbove (a : Nat) (g : Int) : Bool :=
  nonneg g && leB g (pow2 (P + 1)) && !nonneg (-(sinCosPt g P).2.lo) &&
    leB (a * (sinCosPt g P).2.hi) ((sinCosPt g P).1.lo * pow2 P)

/-- The Newton guess of atan(a·2^−P), a ≥ 0, from t (t ≤ 1) or π/2 − 1/t. -/
def atanGuess (a : Nat) : Int :=
  atanNewton a 7 (if a ≤ Nat.pow 2 P then (a : Int) else halfPiHi - pow2 (2 * P) / a)

/-- atan at t = a·2^−P ≥ 0: the guess ± 4 ulps where certified, else 0 ≤ atan t ≤ π/2. -/
def atanPos (a : Nat) : Ival :=
  ⟨if atanBelow a (atanGuess a - 4) then atanGuess a - 4 else 0,
    if atanAbove a (atanGuess a + 4) then atanGuess a + 4 else halfPiHi⟩

/-- atan at a point (atan is odd). -/
def atanPt (a : Int) : Ival := if nonneg a then atanPos a.natAbs else neg (atanPos a.natAbs)

/-- atan on an interval (atan is increasing). -/
def atan (I : Ival) : Ival := ⟨(atanPt I.lo).lo, (atanPt I.hi).hi⟩

end Ival

end TensorEngine.Core.Interval
