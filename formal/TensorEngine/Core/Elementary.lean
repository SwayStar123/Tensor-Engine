/- Enclosures of exp, tanh, sin, cos, softplus and erf on dyadic intervals, computed at the guard precision `W`
   and rounded to `P`. The inner loops run on nonnegative magnitudes in `Nat`, which the kernel reduces several
   times faster than `Int`. Soundness: `Proofs/Core/Elementary.lean`. Lean core only. -/
import TensorEngine.Core.Dyadic

namespace TensorEngine.Core.Interval

namespace Ival

/-- s squarings at precision q of [l, h], l ≥ 0 (loops take the precision as a parameter: their equation lemmas
    blow up for the literal `W`). -/
def sqIter (q : Nat) : Nat → Nat → Nat → Ival
  | 0, l, h => ⟨l, h⟩
  | s + 1, l, h => sqIter q s ((l * l) >>> q) (ceShiftN q (h * h))

/-- The number of squarings for exp(±m·2^−p): m·2^−(p+s) < 2^−12. -/
def expShift (m p : Nat) : Nat := (m >>> p).log2 + 13

/-- The even part 720 + 360y² + 30y⁴ + y⁶ of 720 Σ_{i ≤ 6} y^i/i!, scaled by 2^{6e}, at y = m·2^−e. -/
def expEven (m e : Nat) : Nat :=
  720 * Nat.pow 2 (6 * e) + 360 * (m * m) * Nat.pow 2 (4 * e) + 30 * (m * m * m * m) * Nat.pow 2 (2 * e) +
    m * m * m * m * m * m

/-- The odd part 720y + 120y³ + 6y⁵, scaled likewise. -/
def expOdd (m e : Nat) : Nat :=
  720 * m * Nat.pow 2 (5 * e) + 120 * (m * m * m) * Nat.pow 2 (3 * e) + 6 * (m * m * m * m * m) * Nat.pow 2 e

/-- exp(a·2^−p) at precision W: the degree-6 Taylor sum at y = a·2^−(p+s) ± the remainder bound
    |y|^7·8/(7!·7) (`Real.exp_bound`), in Nat (a lower bound truncated at 0 stays one since exp > 0), squared s
    times. -/
def expPt (a : Int) (p : Nat) : Ival :=
  let m := a.natAbs
  let e := p + expShift m p
  let n := (if nonneg a then expEven m e + expOdd m e else expEven m e - expOdd m e) * Nat.pow 2 W
  let d := 720 * Nat.pow 2 (6 * e)
  let r := ceDivN (m * m * m * m * m * m * m * 8 * Nat.pow 2 W) (35280 * Nat.pow 2 (7 * e))
  sqIter W (expShift m p) (n / d - r) (ceDivN n d + r)

/-- exp on an interval at input precision p, output precision W (exp is increasing). -/
def expW (p : Nat) (I : Ival) : Ival :=
  if nonneg (I.lo - I.hi) then expPt I.lo p else ⟨(expPt I.lo p).lo, (expPt I.hi p).hi⟩

def exp (I : Ival) : Ival := roundDown (W - P) (expW P I)

/-- tanh x = 2/(1 + e^{−2x}) − 1 (tanh is increasing, so the interval formula is tight). -/
def tanh (I : Ival) : Ival :=
  roundDown (W - P) (sub (mulNat (invAt W (add (ofIntAt W 1) (expW P ⟨-2 * I.hi, -2 * I.lo⟩))) 2) (ofIntAt W 1))

/-- 5040·2^{7e}·(y − y³/3! + y⁵/5! − y⁷/7!) at y = a·2^−e. -/
def sinPoly (a : Int) (e : Nat) : Int :=
  5040 * a * pow2 (6 * e) - 840 * (a * a * a) * pow2 (4 * e) + 42 * (a * a * a * a * a) * pow2 (2 * e) -
    a * a * a * a * a * a * a

/-- 720·2^{6e}·(1 − y²/2! + y⁴/4! − y⁶/6!) at y = a·2^−e. -/
def cosPoly (a : Int) (e : Nat) : Int :=
  720 * pow2 (6 * e) - 360 * (a * a) * pow2 (4 * e) + 30 * (a * a * a * a) * pow2 (2 * e) - a * a * a * a * a * a

/-- n/d at precision W, widened by r. -/
def ratW (n : Int) (d r : Nat) : Ival := ⟨n * pow2 W / d - r, cdiv (n * pow2 W) d + r⟩

/-- s doublings at precision q of [S] ∋ sin y, [C] ∋ cos y: sin 2y = 2 sin y cos y, cos 2y = 1 − 2 sin² y. -/
def dblIter (q : Nat) : Nat → Ival → Ival → Ival × Ival
  | 0, S, C => (S, C)
  | s + 1, S, C => dblIter q s (mulNat (mulAt q S C) 2) (sub (ofIntAt q 1) (mulNat (sqAt q S) 2))

/-- (sin, cos)(a·2^−p) at precision W: the degree-7 Taylor sums at y = a·2^−(p+s) ± the remainder bound
    |y|^8·9/(8!·8) (`Complex.exp_bound` at iy), doubled s times. -/
def sinCosPt (a : Int) (p : Nat) : Ival × Ival :=
  let m := a.natAbs
  let e := p + expShift m p
  let r := ceDivN (m * m * m * m * m * m * m * m * 9 * Nat.pow 2 W) (322560 * Nat.pow 2 (8 * e))
  dblIter W (expShift m p) (ratW (sinPoly a e) (5040 * Nat.pow 2 (7 * e)) r)
    (ratW (cosPoly a e) (720 * Nat.pow 2 (6 * e)) r)

/-- f on I from C ∋ f at its midpoint (precision W), f 1-Lipschitz: C ± the half-width. -/
def lipMid (I C : Ival) : Ival :=
  roundDown (W - P) ⟨C.lo - (I.hi - I.lo) * pow2 (W - P - 1), C.hi + (I.hi - I.lo) * pow2 (W - P - 1)⟩

def sin (I : Ival) : Ival := lipMid I (sinCosPt (I.lo + I.hi) (P + 1)).1

def cos (I : Ival) : Ival := lipMid I (sinCosPt (I.lo + I.hi) (P + 1)).2

/-- Newton's iteration l ← l + y·e^{−l} − 1 toward log(y·2^−W), l at precision P (a guess, checked by its user). -/
def logNewton (y : Int) : Nat → Int → Int
  | 0, l => l
  | k + 1, l => logNewton y k (l + ((expPt (-l) P).lo * y) >>> (2 * W - P) - pow2 P)

/-- softplus(a·2^−P) = max(a, 0) + log y, y = 1 + e^{−|a|} ∈ [1, 2]: the log's Newton guess ± 2 ulps where exp
    certifies it, else 0 ≤ log y ≤ y − 1. -/
def softplusPt (a : Int) : Ival :=
  let Y := add (ofIntAt W 1) (expPt (-(a.natAbs : Int)) P)
  let l := logNewton Y.lo 7 0
  let lo := if leB (expPt (l - 2) P).hi Y.lo then l - 2 else 0
  let hi := if leB Y.hi (expPt (l + 2) P).lo then l + 2 else ce (W - P) Y.hi - pow2 P
  ⟨max a 0 + lo, max a 0 + hi⟩

/-- softplus x = log(1 + e^x) (increasing). -/
def softplus (I : Ival) : Ival := ⟨(softplusPt I.lo).lo, (softplusPt I.hi).hi⟩

/-- 2/√π at precision W (checked against `pi_gt_d20`, `pi_lt_d20`). -/
def twoDivSqrtPi : Ival := ⟨383967533763538142976709002171614043722, 383967533763538142977320105481466756863⟩

/-- 2/√π at precision P, the coefficient of erf′. -/
def erfC : Ival := roundDown (W - P) twoDivSqrtPi

/-- Below 3 the series, from 3 on the continued fraction. -/
def erfSplit : Nat := 3 * Nat.pow 2 P

/-- Depth of the continued fraction. -/
def cfDepth : Nat := 30

/-- The series stops once its next term is at most 2^−(P+10). -/
def taylorEps : Nat := Nat.pow 2 (W - P - 10)

/-- The Maclaurin loop state for t ≥ 0 and k even: [xl, xh] ∋ t^{2k+1}/k!, [pl, ph] ∋ Σ_{j<k even} x_j/(2j+1),
    [ql, qh] ∋ Σ_{j<k odd} x_j/(2j+1), all scaled by 2^q (`TInv`). -/
structure TState where
  k : Nat
  xl : Nat
  xh : Nat
  pl : Nat
  ph : Nat
  ql : Nat
  qh : Nat

/-- Two terms of the series (x_{k+1} = x_k t²/(k+1)), with t² = t2·2^−q at precision q. -/
def taylorStep (q t2 : Nat) (S : TState) : TState :=
  let xl1 := ((S.xl * t2) >>> q) / (S.k + 1)
  let xh1 := ceDivN (ceShiftN q (S.xh * t2)) (S.k + 1)
  { k := S.k + 2
    xl := ((xl1 * t2) >>> q) / (S.k + 2)
    xh := ceDivN (ceShiftN q (xh1 * t2)) (S.k + 2)
    pl := S.pl + S.xl / (2 * S.k + 1)
    ph := S.ph + ceDivN S.xh (2 * S.k + 1)
    ql := S.ql + xl1 / (2 * S.k + 3)
    qh := S.qh + ceDivN xh1 (2 * S.k + 3) }

/-- Steps until the next even term is at most eps (or the fuel runs out). -/
def taylorLoop (q t2 eps : Nat) : Nat → TState → TState
  | 0, S => S
  | f + 1, S => if ceDivN S.xh (2 * S.k + 1) ≤ eps then S else taylorLoop q t2 eps f (taylorStep q t2 S)

/-- The final series state at t = a·2^−P. -/
def taylorState (a : Nat) : TState :=
  taylorLoop W (a * a) taylorEps 100 ⟨0, a * Nat.pow 2 (W - P), a * Nat.pow 2 (W - P), 0, 0, 0, 0⟩

/-- T_k(t) ∈ [pl − qh, ph − ql]. -/
def taylorSum (S : TState) : Ival := ⟨(S.pl : Int) - S.qh, (S.ph : Int) - S.ql⟩

/-- erf t ∈ [(2/√π) T_{2m}(t), (2/√π) T_{2m+1}(t)] at t = a·2^−P, precision W. -/
def erfTaylor (a : Nat) : Ival :=
  ⟨(mulAt W twoDivSqrtPi (taylorSum (taylorState a))).lo,
    (mulAt W twoDivSqrtPi
      (add (taylorSum (taylorState a)) ⟨0, ceDivN (taylorState a).xh (2 * (taylorState a).k + 1)⟩)).hi⟩

/-- The backward continued fraction ρ_k = (k+1)/(2(t + ρ_{k+1})) at precision q from [rl, rh] ∋ ρ_k to ρ_0. -/
def cfLoop (q t : Nat) : Nat → Nat → Nat → Nat × Nat
  | 0, rl, rh => (rl, rh)
  | k + 1, rl, rh =>
    cfLoop q t k ((k + 1) * (Nat.pow 2 (2 * q) / (2 * (t + rh)))) ((k + 1) * ceDivN (Nat.pow 2 (2 * q)) (2 * (t + rl)))

/-- [rl, rh] ∋ 2^W ρ_0 at t = a·2^−P, from 0 ≤ ρ_N ≤ (N+1)/(2t). -/
def cfState (a : Nat) : Nat × Nat :=
  cfLoop W (a * Nat.pow 2 (W - P)) cfDepth 0 ((cfDepth + 1) * ceDivN (Nat.pow 2 (2 * W)) (2 * (a * Nat.pow 2 (W - P))))

/-- 1/(t + ρ_0) at precision W. -/
def cfInv (a : Nat) : Ival :=
  ⟨((Nat.pow 2 (2 * W) / (a * Nat.pow 2 (W - P) + (cfState a).2) : Nat) : Int),
    ceDivN (Nat.pow 2 (2 * W)) (a * Nat.pow 2 (W - P) + (cfState a).1)⟩

/-- erf t = 1 − e^{−t²}/(√π (t + ρ_0)) at t = a·2^−P > 0, precision W. -/
def erfCf (a : Nat) : Ival :=
  sub (ofIntAt W 1) (divNat (mulAt W (mulAt W twoDivSqrtPi (expPt (-(a * a : Nat)) (2 * P))) (cfInv a)) 2)

/-- erf at a nonnegative point, precision W. -/
def erfPos (a : Nat) : Ival := if a < erfSplit then erfTaylor a else erfCf a

/-- erf at a point, precision W (erf is odd). -/
def erfPt (a : Int) : Ival := if nonneg a then erfPos a.natAbs else neg (erfPos a.natAbs)

/-- erf on an interval (erf is increasing). -/
def erf (I : Ival) : Ival := roundDown (W - P) ⟨(erfPt I.lo).lo, (erfPt I.hi).hi⟩

end Ival

end TensorEngine.Core.Interval
