/- Dyadic intervals [lo, hi]·2^−p with outward-rounded arithmetic that reduces in the kernel (`Int`/`Nat` only).
   The public precision is `P = 64`; the enclosures of `Core/Elementary.lean` work internally at `W = 128`.
   Soundness: `Proofs/Core/Dyadic.lean`. Lean core only. -/

namespace TensorEngine.Core.Interval

/-- The public precision. -/
def P : Nat := 64

/-- The guard precision of the transcendental enclosures (2P, so t² of a P-point is exact). -/
def W : Nat := 128

/-- The interval [lo·2^−p, hi·2^−p], with p fixed by context (`P` unless stated). -/
structure Ival where
  lo : Int
  hi : Int

namespace Ival

/-- 2^p as an integer (GMP `Nat.pow` in the kernel). -/
def pow2 (p : Nat) : Int := Int.ofNat (Nat.pow 2 p)

/-- 0 ≤ a, by one match (cheaper in the kernel than `Int.decLe`). -/
def nonneg : Int → Bool
  | .ofNat _ => true
  | .negSucc _ => false

/-- a ≤ b. -/
def leB (a b : Int) : Bool := nonneg (b - a)

/-- ⌈n / 2^p⌉. -/
def ce (p : Nat) (n : Int) : Int := -((-n) >>> p)

/-- ⌈a / b⌉ for b > 0. -/
def cdiv (a b : Int) : Int := -((-a) / b)

/-- ⌈a / b⌉ on naturals (b > 0). -/
def ceDivN (a b : Nat) : Nat := (a + (b - 1)) / b

/-- ⌈a / 2^q⌉ on naturals. -/
def ceShiftN (q a : Nat) : Nat := (a + (Nat.pow 2 q - 1)) >>> q

/-- The point n at precision p. -/
def ofIntAt (p : Nat) (n : Int) : Ival := ⟨n * pow2 p, n * pow2 p⟩

/-- The point n. -/
def ofInt (n : Int) : Ival := ofIntAt P n

/-- The point 0. -/
def zero : Ival := ⟨0, 0⟩

/-- The point 1. -/
def one : Ival := ofInt 1

/-- An outward enclosure of [a, b]. -/
def ofRat (a b : Rat) : Ival := ⟨a.num * pow2 P / a.den, cdiv (b.num * pow2 P) b.den⟩

def add (I J : Ival) : Ival := ⟨I.lo + J.lo, I.hi + J.hi⟩

def neg (I : Ival) : Ival := ⟨-I.hi, -I.lo⟩

def sub (I J : Ival) : Ival := ⟨I.lo - J.hi, I.hi - J.lo⟩

/-- Exact multiplication by a natural number. -/
def mulNat (I : Ival) (n : Nat) : Ival := ⟨I.lo * n, I.hi * n⟩

/-- Division by a positive natural number. -/
def divNat (I : Ival) (n : Nat) : Ival := ⟨I.lo / n, cdiv I.hi n⟩

/-- Product at precision p: the extreme corner products by the signs of the endpoints, rounded outward. -/
def mulAt (p : Nat) (I J : Ival) : Ival :=
  if nonneg I.lo then
    if nonneg J.lo then ⟨(I.lo * J.lo) >>> p, ce p (I.hi * J.hi)⟩
    else if nonneg (-J.hi) then ⟨(I.hi * J.lo) >>> p, ce p (I.lo * J.hi)⟩
    else ⟨(I.hi * J.lo) >>> p, ce p (I.hi * J.hi)⟩
  else if nonneg (-I.hi) then
    if nonneg J.lo then ⟨(I.lo * J.hi) >>> p, ce p (I.hi * J.lo)⟩
    else if nonneg (-J.hi) then ⟨(I.hi * J.hi) >>> p, ce p (I.lo * J.lo)⟩
    else ⟨(I.lo * J.hi) >>> p, ce p (I.lo * J.lo)⟩
  else if nonneg J.lo then ⟨(I.lo * J.hi) >>> p, ce p (I.hi * J.hi)⟩
  else if nonneg (-J.hi) then ⟨(I.hi * J.lo) >>> p, ce p (I.lo * J.lo)⟩
  else
    let a := I.lo * J.hi
    let b := I.hi * J.lo
    let c := I.lo * J.lo
    let d := I.hi * J.hi
    ⟨(if leB a b then a else b) >>> p, ce p (if leB c d then d else c)⟩

/-- The tight square at precision p. -/
def sqAt (p : Nat) (I : Ival) : Ival :=
  if nonneg I.lo then ⟨(I.lo * I.lo) >>> p, ce p (I.hi * I.hi)⟩
  else if nonneg (-I.hi) then ⟨(I.hi * I.hi) >>> p, ce p (I.lo * I.lo)⟩
  else if leB (-I.lo) I.hi then ⟨0, ce p (I.hi * I.hi)⟩
  else ⟨0, ce p (I.lo * I.lo)⟩

/-- 1/x on a positive interval at precision p. -/
def invPos (p : Nat) (I : Ival) : Ival := ⟨pow2 (2 * p) / I.hi, cdiv (pow2 (2 * p)) I.lo⟩

/-- `inv` is sound when this holds: 0 < lo or hi < 0. -/
def invOk (I : Ival) : Bool := !nonneg (-I.lo) || !nonneg I.hi

/-- 1/x at precision p (the dummy [0, 0] when `invOk` fails). -/
def invAt (p : Nat) (I : Ival) : Ival :=
  if !nonneg (-I.lo) then invPos p I else if !nonneg I.hi then neg (invPos p (neg I)) else ⟨0, 0⟩

/-- Newton's iteration for ⌊√n⌋ from above, stopping when it stops decreasing (`bif` on `Nat.blt` reduces faster
    in the kernel than a decidable `if`). -/
def isqrtIter (n : Nat) : Nat → Nat → Nat
  | 0, r => r
  | f + 1, r => bif Nat.blt ((r + n / r) / 2) r then isqrtIter n f ((r + n / r) / 2) else r

/-- A multiple of 8 above the bit length of n < 2^512, by binary search on shifts (`Nat.log2` does not reduce fast
    in the kernel). -/
def bitLen (n : Nat) : Nat :=
  let a := bif Nat.beq (n >>> 256) 0 then 0 else 256
  let b := bif Nat.beq (n >>> (a + 128)) 0 then a else a + 128
  let c := bif Nat.beq (n >>> (b + 64)) 0 then b else b + 64
  let d := bif Nat.beq (n >>> (c + 32)) 0 then c else c + 32
  let e := bif Nat.beq (n >>> (d + 16)) 0 then d else d + 16
  (bif Nat.beq (n >>> (e + 8)) 0 then e else e + 8) + 8

/-- An integer near √n, by Newton from 2^⌈bitLen/2⌉ (its use is checked, so only accuracy depends on it). -/
def isqrt (n : Nat) : Nat := isqrtIter n 64 (Nat.pow 2 ((bitLen n + 1) / 2))

/-- A lower bound of √n. -/
def isqrtLo (n : Nat) : Nat := if isqrt n * isqrt n ≤ n then isqrt n else 0

/-- An upper bound of √n. -/
def isqrtHi (n : Nat) : Nat :=
  if n ≤ isqrt n * isqrt n then isqrt n else if n ≤ (isqrt n + 1) * (isqrt n + 1) then isqrt n + 1 else n + 1

/-- √x at precision p (Mathlib's √, 0 on negatives). -/
def sqrtAt (p : Nat) (I : Ival) : Ival :=
  ⟨if nonneg (-I.lo) then 0 else isqrtLo (I.lo * pow2 p).toNat, isqrtHi (I.hi * pow2 p).toNat⟩

/-- From precision p + q down to precision p. -/
def roundDown (q : Nat) (I : Ival) : Ival := ⟨I.lo >>> q, ce q I.hi⟩

def mul : Ival → Ival → Ival := mulAt P

def sq : Ival → Ival := sqAt P

def inv : Ival → Ival := invAt P

def sqrt : Ival → Ival := sqrtAt P

/-- π ∈ [3.14159265358979323846, 3.14159265358979323847] (Mathlib's `pi_gt_d20`, `pi_lt_d20`). -/
def pi : Ival := ofRat 3.14159265358979323846 3.14159265358979323847

/-- 0 < every member. -/
def pos (I : Ival) : Bool := !nonneg (-I.lo)

/-- Every member is < c. -/
def hiLt (I : Ival) (c : Rat) : Bool := !leB (c.num * pow2 P) (I.hi * c.den)

/-- Every member is > c. -/
def loGt (I : Ival) (c : Rat) : Bool := !leB (I.lo * c.den) (c.num * pow2 P)

/-- I ⊆ J. -/
def subset (I J : Ival) : Bool := leB J.lo I.lo && leB I.hi J.hi

/-- The largest endpoint magnitude. -/
def mag (I : Ival) : Int := max I.lo.natAbs I.hi.natAbs

end Ival

end TensorEngine.Core.Interval
