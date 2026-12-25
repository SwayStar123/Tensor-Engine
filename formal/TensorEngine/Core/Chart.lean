/- Sparse interval polynomials in t = |x| (tail) or 1/|x| (germ), t ≥ 1.
   A radius is stored without rounding roots: t^gap ≥ threshold. -/
import TensorEngine.Core.ScalarTerm
import TensorEngine.Core.MehlerApi

namespace TensorEngine.Core.Chart

structure Radius where
  gap : Rat := 1
  threshold : Rat := 1
  deriving Inhabited

def Radius.meet (a b : Radius) : Radius :=
  ⟨min a.gap b.gap, max a.threshold b.threshold⟩

/-- (c ± b) t^h. Zero radii on the coefficients give exact polynomial arithmetic. -/
structure Term where
  h : Rat
  c : Rat
  b : Rat := 0
  deriving Inhabited

def Term.mag (a : Term) := a.c.abs + a.b

def Term.mul (a d : Term) : Term :=
  ⟨a.h + d.h, a.c*d.c, a.c.abs*d.b + d.c.abs*a.b + a.b*d.b⟩

abbrev Poly := List Term

def put (a : Term) (p : Poly) : Poly :=
  if a.c = 0 ∧ a.b = 0 then p else a :: p

def insert (a : Term) : Poly → Poly
  | [] => put a []
  | d :: ds =>
    if d.h < a.h then put a (d :: ds)
    else if a.h = d.h then put ⟨d.h, a.c+d.c, a.b+d.b⟩ ds
    else d :: insert a ds

def plus : Poly → Poly → Poly
  | [], q => q
  | a :: p, q => insert a (plus p q)

def times : Poly → Poly → Poly
  | [], _ => []
  | a :: p, q => plus (q.map a.mul) (times p q)

def norm : Poly → Rat
  | [] => 0
  | a :: p => a.mag + norm p

def top (d : Rat) : Poly → Rat
  | [] => d
  | a :: p => max a.h (top d p)

structure Patch where
  p : Poly
  r : Radius := {}
  deriving Inhabited

def point (c : Rat) : Patch := ⟨put ⟨0, c, 0⟩ [], {}⟩
def noise (h b : Rat) : Patch := ⟨put ⟨h, 0, b⟩ [], {}⟩
def Patch.add (x y : Patch) : Patch := ⟨plus x.p y.p, x.r.meet y.r⟩
def Patch.mul (x y : Patch) : Patch := ⟨times x.p y.p, x.r.meet y.r⟩
def Patch.neg (x : Patch) := (point (-1)).mul x

def Patch.pow (x : Patch) (n : Nat) : Patch :=
  if n = 0 then point 1 else
  let half := x.pow (n / 2)
  let square := half.mul half
  if n % 2 = 0 then square else square.mul x
termination_by n
decreasing_by omega

structure Peak where
  h : Rat
  positive : Bool
  lo : Rat
  hi : Rat
  r : Radius

/-- Absorb the whole tail in half the distance of the leading interval from zero. -/
def Patch.peak (x : Patch) : Option Peak := do
  let a :: p := x.p | none
  let gap := a.h - top (a.h-1) p
  let l := (a.c.abs - a.b)/2
  if 0 < gap ∧ 0 < l then
    some ⟨a.h, decide (0 < a.c), l, a.mag + l, x.r.meet ⟨gap, norm p / l⟩⟩
  else none

def Patch.rectify (x : Patch) (absolute : Bool) : Patch :=
  match x.peak with
  | some k =>
    if k.positive then { x with r := k.r }
    else if absolute then { x.neg with r := x.neg.r.meet k.r } else ⟨[], k.r⟩
  | none => ⟨(noise (top 0 x.p) (norm x.p)).p, x.r⟩

def Patch.order (x : Patch) := match x.p with
  | [] => 0
  | a :: _ => top a.h x.p

def window (h l u : Rat) (r : Radius) : Patch :=
  ⟨[⟨h, (u+l)/2, (u-l)/2⟩], r⟩

def Patch.inv (x : Patch) : Option Patch := do
  let k ← x.peak
  let z := window (-k.h) k.hi⁻¹ k.lo⁻¹ k.r
  return if k.positive then z else z.neg

def Patch.power (x : Patch) (b : Rat) : Option Patch := do
  if x.p.isEmpty then return x
  let k ← x.peak
  let n := b.ceil.toNat
  guard (b ≤ n)
  return window (k.h*b) ((max 1 k.lo⁻¹)^n)⁻¹ ((max 1 k.hi)^n) k.r

def unitBall := noise 0 1

def Patch.bound (x : Patch) : Patch := ⟨(noise x.order (norm x.p)).p, x.r⟩

/-- Substitute into |tanh u - u| ≤ u² or |tanh u - sign u| ≤ 1/u². -/
def Patch.tanh (x : Patch) : Patch :=
  if x.order < 0 then x.add (x.pow 2 |>.bound)
  else if x.order = 0 then x.bound
  else match x.peak with
    | none => unitBall
    | some k =>
      (point (if k.positive then 1 else -1)).add { noise (-(k.h+k.h)) (k.lo⁻¹^2) with r := k.r }

def Patch.sigmoid (x : Patch) : Patch :=
  let half := point (1/2)
  half.add (half.mul (half.mul x).tanh)

def Patch.sin (x : Patch) : Patch :=
  if x.order < 0 then
    (x.add ((point (-1/6)).mul (x.pow 3))).add ((point 3).mul (x.pow 4)).bound
  else unitBall

def Patch.cos (x : Patch) : Patch :=
  if x.order < 0 then (point 1).add x.bound else unitBall

def Patch.gelu (x : Patch) : Patch :=
  if x.order < 0 then ((point (1/2)).mul x).add (x.pow 2).bound
  else (x.rectify false).add unitBall

def Patch.softplus (x : Patch) : Patch :=
  if x.order < 0 then (window 0 (1/2) 1 {}).add x.bound
  else (x.rectify false).add unitBall

def Patch.exp (x : Patch) : Option Patch := do
  if x.p.isEmpty then return { point 1 with r := x.r }
  if x.order < 0 then
    let z := (point 1).add ((point 2).mul x.bound)
    return { z with r := z.r.meet ⟨-x.order, norm x.p⟩ }
  let k ← x.peak
  guard (!k.positive)
  return window 0 0 1 k.r

/-- An odd leaf φ: φ'(0) in `slope`, |φ'(s) - φ'(0)| ≤ curve·min(1, s²), |φ u| ≤ lip·|u| and, if it saturates
    (`far`), |φ u - level| ≤ u^-decay for u > 0. -/
structure Odd where
  slope : Patch
  curve : Rat
  lip : Rat
  far : Option (Patch × Nat)

/-- Near zero φ u = φ'(0) u ± curve·u²; at order zero |φ u| ≤ lip·|u|; far ±level ± |u|^-decay, else lip·|u|. -/
def Patch.odd (φ : Odd) (x : Patch) : Patch :=
  if x.order < 0 then (φ.slope.mul x).add ((point φ.curve).mul (x.pow 2)).bound
  else match φ.far, x.peak, decide (0 < x.order) with
    | some (level, g), some k, true =>
      (if k.positive then level else level.neg).add { noise (-(k.h * g)) (k.lo⁻¹ ^ g) with r := k.r }
    | _, _, _ => ((point φ.lip).mul x).bound

/-- 2/√π ∈ [1.12837, 1.12839]: erf'(0). -/
def twoDivSqrtPi : Patch := window 0 (112837/100000) (112839/100000) {}

/-- erf: φ'(0) = 2/√π, |erf' s - 2/√π| ≤ 2 min(1, s²), saturating at ±1 within u^-2. -/
def erf : Odd := ⟨twoDivSqrtPi, 2, 2, some (point 1, 2)⟩
/-- asinh: slope 1, |asinh' s - 1| ≤ min(1, s²); its logarithmic tail has only the bound |asinh u| ≤ |u|. -/
def asinh : Odd := ⟨point 1, 1, 1, none⟩

/-- π/2 ∈ [1.57079, 1.5708]. -/
def halfPi : Patch := window 0 (157079/100000) (157080/100000) {}

/-- atan: slope 1, |atan' s - 1| ≤ min(1, s²), saturating at ±π/2 within u^-1. -/
def atan : Odd := ⟨point 1, 1, 1, some (halfPi, 1)⟩

/-- erf' = (2/√π) e^(-u²): 2/√π ± 2u² near zero, at most 2u^-2 far (u² e^(-u²) ≤ 1). -/
def Patch.erfSlope (x : Patch) : Patch :=
  if x.order < 0 then twoDivSqrtPi.add ((point 2).mul (x.pow 2)).bound
  else match x.peak, decide (0 < x.order) with
    | some k, true => { noise (-(k.h + k.h)) (2 * k.lo⁻¹ ^ 2) with r := k.r }
    | _, _ => noise 0 2

/-- log v ∈ [1 - 1/v, v - 1] at v > 0, so log v = (v - 1/v)/2 ± (v + 1/v - 2)/2: an enclosure with no
    leading-order claim (where v → 1, grows or decays it has no peak, so a chart query refuses). -/
def Patch.log (x : Patch) : Option Patch := do
  let y ← x.inv
  let half := point (1/2)
  return (half.mul (x.add y.neg)).add (half.mul ((x.add y).add (point (-2)))).bound

inductive Unary
  | neg | rect (absolute : Bool) | inv | natPow (n : Nat) | power (q : Rat)
  | exp | sin | cos | tanh | sigmoid | silu | gelu | softplus
  | erf | erfSlope | asinh | atan | log

inductive Binary
  | add | sub | mul | div

inductive Code
  | input
  | const (q : Rat)
  | unary (op : Unary) (i : Nat)
  | binary (op : Binary) (i j : Nat)

/-- Resolver for the scalar projection. A pow exponent must be a literal node. -/
def decode (nodes : Array Scalar.Node) (n : Scalar.Node) : Option Code :=
  match n.op, n.args with
  | .input .., [] => some .input
  | .const q, [] => some (.const q)
  | .co fn, [i] =>
    match fn with
    | "neg" => some (.unary .neg i)
    | "abs" => some (.unary (.rect true) i)
    | "relu" => some (.unary (.rect false) i)
    | "sq" => some (.unary (.natPow 2) i)
    | "identity" => some (.unary (.natPow 1) i)
    | "sqrt" | "sqrt0" => some (.unary (.power (1/2)) i)
    | "rsqrt" => some (.unary (.power (-1/2)) i)
    | "reciprocal" => some (.unary .inv i)
    | "exp" => some (.unary .exp i)
    | "sin" => some (.unary .sin i)
    | "cos" => some (.unary .cos i)
    | "tanh" => some (.unary .tanh i)
    | "sigmoid" => some (.unary .sigmoid i)
    | "silu" => some (.unary .silu i)
    | "gelu" => some (.unary .gelu i)
    | "softplus" => some (.unary .softplus i)
    | "erf" => some (.unary .erf i)
    | "erf_slope" => some (.unary .erfSlope i)
    | "asinh" => some (.unary .asinh i)
    | "atan" => some (.unary .atan i)
    | "log" => some (.unary .log i)
    | _ => none
  | .co fn, [i, j] =>
    match fn with
    | "add" => some (.binary .add i j)
    | "sub" => some (.binary .sub i j)
    | "mul" => some (if i = j then .unary (.natPow 2) i else .binary .mul i j)
    | "div" => some (.binary .div i j)
    | "pow" => do
      let some ⟨.const q,[]⟩ := nodes[j]? | none
      return .unary (if q = (q.num.natAbs : Rat) then .natPow q.num.natAbs else .power q) i
    | _ => none
  | _, _ => none

structure Algebra (α : Type) where
  input : α
  const : Rat → α
  unary : Unary → α → Option α
  binary : Binary → α → α → Option α

def step {α} (a : Algebra α) (st : Array (Option α)) : Code → Option α
  | .input => some a.input
  | .const q => some (a.const q)
  | .unary op i => (st[i]?.join).bind (a.unary op)
  | .binary op i j => (st[i]?.join).bind fun x => (st[j]?.join).bind (a.binary op x)

def eval {α} (a : Algebra α) (p : List Code) :=
  (p.foldl (fun st n => st.push (step a st n)) #[]).back?.join

structure Sides where
  pos : Option Patch
  neg : Option Patch

structure Summary where
  tail : Sides
  germ : Sides
  sign : Scalar.Sign := {}
  continuous : Bool := true
  /-- Uniform bounds on every value. -/
  lo : Option Rat := none
  hi : Option Rat := none

def Sides.get (x : Sides) (neg : Bool) := if neg then x.neg else x.pos

def Summary.get (x : Summary) (near neg : Bool) :=
  (if near then x.germ else x.tail).get neg

def tabulate (f : Bool → Bool → Option Patch) (s : Scalar.Sign := {}) (c := true) : Summary :=
  { tail := ⟨f false false, f false true⟩, germ := ⟨f true false, f true true⟩, sign := s, continuous := c }

def Summary.map (x : Summary) (f : Patch → Option Patch) (s : Scalar.Sign := {}) : Summary :=
  tabulate (fun n b => (x.get n b).bind f) s x.continuous

def Summary.zip (x y : Summary) (f : Patch → Patch → Patch) (s : Scalar.Sign) : Summary :=
  tabulate (fun n b => (x.get n b).bind fun a => (y.get n b).map (f a)) s
    (x.continuous && y.continuous)

def Summary.neg (x : Summary) := x.map (some ∘ Patch.neg) x.sign.flip
def Summary.add (x y : Summary) := x.zip y Patch.add (x.sign.add y.sign)
def Summary.mul (x y : Summary) := x.zip y Patch.mul (x.sign.mul y.sign)

def Summary.inv (x : Summary) : Option Summary :=
  if x.sign.nonzero && x.continuous then some (x.map Patch.inv x.sign) else none

def nn : Scalar.Sign := { nn := true }

def Summary.power (x : Summary) (q : Rat) : Option Summary :=
  if 0 < q ∧ x.sign.nn then some (x.map (fun p => p.power q) { nn with pos := x.sign.pos }) else none

def Summary.sigmoid (x : Summary) := x.map (some ∘ Patch.sigmoid) Scalar.positive

/-- log on a positive continuous argument: bounded on compacts (its floor there), a chart where its argument has one. -/
def Summary.log (x : Summary) : Option Summary :=
  if x.sign.pos && x.continuous then some (x.map Patch.log {}) else none

def unary (op : Unary) (x : Summary) : Option Summary :=
  match op with
  | .neg => some x.neg
  | .rect b => some (x.map (fun p => some (p.rectify b)) nn)
  | .natPow n => some (x.map (fun p => some (p.pow n)) (if n % 2 = 0 then nn else {}))
  | .inv => x.inv
  | .power q => if q < 0 then x.inv.bind (·.power (-q)) else x.power q
  | .tanh => some (x.map (some ∘ Patch.tanh))
  | .sigmoid => some x.sigmoid
  | .silu => some (x.mul x.sigmoid)
  | .gelu => some (x.map (some ∘ Patch.gelu))
  | .softplus => some { x.map (some ∘ Patch.softplus) nn with continuous := false }
  | .exp => some (x.map Patch.exp Scalar.positive)
  | .sin => some (x.map (some ∘ Patch.sin))
  | .cos => some (x.map (some ∘ Patch.cos))
  | .erf => some (x.map (some ∘ Patch.odd erf))
  | .asinh => some (x.map (some ∘ Patch.odd asinh))
  | .atan => some (x.map (some ∘ Patch.odd atan))
  | .erfSlope => some (x.map (some ∘ Patch.erfSlope) Scalar.positive)
  | .log => x.log

def binary (op : Binary) (x y : Summary) : Option Summary :=
  match op with
  | .add => some (x.add y)
  | .sub => some (x.add y.neg)
  | .mul => some (x.mul y)
  | .div => y.inv.map x.mul

def Summary.floor (x : Summary) : Option Rat := x.lo.or (if x.sign.nn then some 0 else none)
def Summary.ceil (x : Summary) : Option Rat := x.hi.or (if x.sign.np then some 0 else none)
def Summary.magnitude (x : Summary) : Option Rat :=
  x.floor.bind fun l => x.ceil.map fun h => max l.abs h.abs

/-- A uniform rational floor is a uniform sign: a computed argument's domain is read off its bounds. -/
def Summary.bound (x : Summary) (b : Option Rat × Option Rat) : Summary :=
  { x with
    lo := b.1
    hi := b.2
    sign := ⟨x.sign.nn || b.1.any (decide <| 0 ≤ ·), x.sign.np || b.2.any (decide <| · ≤ 0),
      x.sign.pos || b.1.any (decide <| 0 < ·), x.sign.neg || b.2.any (decide <| · < 0)⟩ }

def unaryBounds (op : Unary) (x : Summary) : Option Rat × Option Rat :=
  match op with
  | .neg => (x.ceil.map (-·), x.floor.map (-·))
  | .tanh | .sin | .cos => (some (-1), some 1)
  | .sigmoid => (some 0, some 1)
  | .natPow n =>
    if n ≤ 16 then ((x.floor.filter (decide <| 0 ≤ ·)).map (· ^ n), x.magnitude.map (· ^ n)) else (none, none)
  | _ => (none, none)

def binaryBounds (op : Binary) (x y : Summary) : Option Rat × Option Rat :=
  match op with
  | .add => (x.floor.bind fun a => y.floor.map (a + ·), x.ceil.bind fun a => y.ceil.map (a + ·))
  | .sub => (x.floor.bind fun a => y.ceil.map (a - ·), x.ceil.bind fun a => y.floor.map (a - ·))
  | .mul =>
    let m := x.magnitude.bind fun a => y.magnitude.map (a * ·)
    let l := (x.floor.filter (decide <| 0 ≤ ·)).bind fun a => (y.floor.filter (decide <| 0 ≤ ·)).map (a * ·)
    (l.or (m.map (-·)), m)
  | .div => (none, none)

def calculus : Algebra Summary where
  input := tabulate fun n b => some ⟨[⟨if n then -1 else 1, if b then -1 else 1, 0⟩], {}⟩
  const q := (tabulate (fun _ _ => some (point q)) (Scalar.literal .exact q)).bound (some q, some q)
  unary op x := (unary op x).map (·.bound (unaryBounds op x))
  binary op x y := (binary op x y).map (·.bound (binaryBounds op x y))

def Patch.below (x : Patch) (h : Rat) : Bool :=
  decide (0 < x.r.gap) && (x.p.isEmpty || decide (x.order ≤ h))

def Patch.attains (x : Patch) (h : Rat) :=
  x.peak.any fun k => decide (k.h = h ∧ 0 < k.r.gap)

structure Result where
  degree : Rat
  growth : Rat
  pos : Bool
  neg : Bool

def check (x : Summary) (s : Rat) (a b p n : Patch) (h d g : Rat) : Option Result :=
  if (s ≠ 0 ∧ 0 ≤ d ∧ d ≤ g ∧ (0 < s → g = d) ∧ (s < 0 → d = 0 ∨ x.continuous)) ∧
      (if s < 0 then -d else d) = h ∧ a.below g ∧ b.below g ∧
      p.below h ∧ n.below h ∧ (p.attains h ∨ n.attains h) then
    some ⟨d, g, p.attains h, n.attains h⟩
  else none

/-- A side with only an upper bound can obstruct, but never supply, the lower witness. -/
def decideAt (x : Summary) (s : Rat) : Option Result := do
  let a ← x.tail.pos
  let b ← x.tail.neg
  let y := if s < 0 then x.germ else x.tail
  let p ← y.pos
  let n ← y.neg
  let h := if p.p.isEmpty then n.order else if n.p.isEmpty then p.order else max p.order n.order
  let d := if s < 0 then -h else h
  let g := if s < 0 then max d (max a.order b.order) else d
  check x s a b p n h d g

def exponent (x : Summary) (s : Rat) : Option Rat := (decideAt x s).map (s * ·.degree)

structure Reply where
  charts : Summary
  witness : Result
  value : Rat

def compute (p : List Code) (s : Rat) : Option Reply := do
  let x ← eval calculus p
  let k ← decideAt x s
  return ⟨x, k, s*k.degree⟩

/-- Preflight support sizes, before forming even the first power. A monomial stays sparse.
    Count uncollected products and include the temporary Taylor patches. -/
def budget : Algebra Nat where
  input := 1
  const _ := 1
  unary op n := do
    let m ← match op with
      | .natPow k => do
        if n ≤ 1 then pure 1 else
          guard (k ≤ 8)
          pure (n ^ k)
      | .sin => do
        guard (n ^ 4 ≤ 256)
        pure (n + n ^ 3 + 1)
      | .tanh | .sigmoid | .silu | .gelu => do
        guard (n ^ 2 ≤ 256)
        -- tanh adds one error monomial to x at zero, or to a constant at infinity.
        pure <| match op with
          | .tanh => n + 1
          | .silu => n * (n + 2)
          | _ => n + 2
      | .erf | .asinh | .atan => do
        guard (n ^ 2 ≤ 256)
        pure (n + 2)
      | .log => pure (n + 3)
      | .rect _ | .neg => pure n
      | .softplus => pure (n + 1)
      | .inv | .power _ => pure 1
      | .cos | .exp | .erfSlope => pure 2
    guard (m ≤ 256)
    return m
  binary op n m := do
    let k := match op with
      | .add | .sub => n + m
      | .div => n
      | .mul => n * m
    guard (k ≤ 256)
    return k

/-- Limit the input to each arithmetic operation, including radii and interval endpoints.
    Unbounded natural powers are cheap only on exact unit monomials. -/
def fits (x : Rat) : Bool := x.num.natAbs.log2 < 16384 && x.den.log2 < 16384

def Summary.allPatches (x : Summary) (f : Patch → Bool) : Bool :=
  [x.tail.pos, x.tail.neg, x.germ.pos, x.germ.neg].all fun p => p.all f

def Summary.small (x : Summary) : Bool :=
  x.lo.all fits && x.hi.all fits && x.allPatches fun p => fits p.r.gap && fits p.r.threshold &&
    p.p.all fun a => fits a.c && fits a.b && fits a.h

def bounded : Algebra Summary where
  input := calculus.input
  const := calculus.const
  binary op x y := do
    guard (x.small && y.small)
    calculus.binary op x y
  unary op x := do
    guard x.small
    match op with
    | .natPow n =>
      guard (n ≤ 16 || x.allPatches fun p => p.p.length ≤ 1 &&
        p.p.all fun a => a.b == 0 && a.c.abs == 1)
    | .power q => guard (q.abs ≤ 16)
    | _ => pure ()
    calculus.unary op x

structure Degrees where
  value : Rat
  slope : Rat

inductive Profile
  | unit
  | bounded (near : Degrees)
  | growing (far : Degrees)
  | free (near far : Degrees)

/-- A signed point law may only use its own half-line as a lower witness. -/
def supported (sign : Option Bool) (k : Result) : Bool :=
  match sign with
  | none => true
  | some neg => if neg then k.neg else k.pos

def degrees (v d : List Code) (sign : Option Bool) (s : Rat) : Option Degrees := do
  let a ← compute v s
  let b ← compute d s
  guard (supported sign a.witness && supported sign b.witness)
  return ⟨a.witness.degree, b.witness.degree⟩

/-- Only convex two-piece exponents are maxima of the two monomials. Otherwise
    require a non-growing argument. Every mode separately needs the unit-law proof. -/
def profile (v d : List Code) (sign : Option Bool) : Profile :=
  match degrees v d sign (-1), degrees v d sign 1 with
  | some a, some b =>
    if a.value ≤ b.value ∧ a.slope ≤ b.slope then .free a b else .bounded a
  | some a, none => .bounded a
  | none, some b => .growing b
  | none, none => .unit

/-- Local Jacobian entries. References are absolute slots of the primal, not copies of subtrees. -/
inductive Factor
  | ref (i : Nat)
  | lit (q : Rat)
  | one (op : Unary) (a : Factor)
  | two (op : Binary) (a b : Factor)

open Factor in
def localSlope (op : Unary) (i k : Nat) : Option Factor :=
  let x := ref i
  let y := ref k
  match op with
  | .neg => some (lit (-1))
  | .inv => some (one .neg (one (.natPow 2) y))
  | .natPow n => some (two .mul (lit n) (one (.natPow (n-1)) x))
  | .power q => some (two .mul (lit q) (one (.power (q-1)) x))
  | .exp => some y
  | .sin => some (one .cos x)
  | .cos => some (one .neg (one .sin x))
  | .tanh => some (two .sub (lit 1) (one (.natPow 2) y))
  | .sigmoid => some (two .mul y (two .sub (lit 1) y))
  | .silu =>
    let s := one .sigmoid x
    some (two .add s (two .mul x (two .mul s (two .sub (lit 1) s))))
  | .erf => some (one .erfSlope x)
  | .asinh => some (one (.power (-1/2)) (two .add (lit 1) (one (.natPow 2) x)))
  | .atan => some (two .div (lit 1) (two .add (lit 1) (one (.natPow 2) x)))
  | .erfSlope => some (two .mul (lit (-2)) (two .mul x y))
  | .log => some (two .div (lit 1) x)
  | .rect _ | .gelu | .softplus => none

open Factor in
def partials (op : Binary) (i j k : Nat) : Factor × Factor :=
  match op with
  | .add => (lit 1, lit 1)
  | .sub => (lit 1, lit (-1))
  | .mul => (ref j, ref i)
  | .div => (two .div (lit 1) (ref j), two .div (one .neg (ref k)) (ref j))

def Factor.emit (p : Array Code) : Factor → Array Code × Nat
  | .ref i => (p, i)
  | .lit q => (p.push (.const q), p.size)
  | .one op a =>
    let (u,i) := a.emit p
    (u.push (.unary op i), u.size)
  | .two op a b =>
    let (u,i) := a.emit p
    let (v,j) := b.emit u
    (v.push (.binary op i j), v.size)

structure Tape where
  program : Array Code
  /-- Slot zero accumulates all the input occurrences, slot i+1 the uses of instruction i. -/
  bars : Array (Option Nat)

def Tape.send (t : Tape) (i : Nat) (a : Factor) : Tape :=
  let e := match t.bars[i]?.join with
    | none => a
    | some j => Factor.two .add (.ref j) a
  let (p,r) := e.emit t.program
  ⟨p, t.bars.setIfInBounds i (some r)⟩

def Tape.pull (t : Tape) (k : Nat) (c : Code) : Option Tape := do
  let r ← t.bars[k+1]?.join
  match c with
  | .input => return t.send 0 (.ref r)
  | .const _ => return t
  | .unary op i =>
    let a ← localSlope op i k
    return t.send (i+1) (.two .mul (.ref r) a)
  | .binary op i j =>
    let (a,b) := partials op i j k
    return (t.send (i+1) (.two .mul (.ref r) a)).send (j+1) (.two .mul (.ref r) b)

def activity : Algebra Bool :=
  ⟨true, fun _ => false, fun _ a => some a, fun _ a b => some (a || b)⟩

def table {α} (a : Algebra α) (p : List Code) :=
  p.foldl (fun st n => st.push (step a st n)) #[]

def sweep (live : Array (Option Bool)) (p : List Code) (n : Nat) (seed : Tape) : Option Tape :=
  (p.zipIdx n).foldr (fun (c,k) rest => do
    let t ← rest
    if ← live[k]?.join then t.pull k c else return t) (some seed)

def seed (v : List Code) : Tape :=
  ⟨v.toArray.push (.const 1), (Array.replicate v.length none).push (some v.length)⟩

def derivative (v : List Code) : Option (List Code) := do
  let t ← sweep (table activity v) v 0 (seed v)
  let r ← t.bars[0]?.join
  return (t.program.push (.unary (.natPow 1) r)).toList

/-- Preflight every slot, including unused partials, before unbounded arithmetic. -/
def admitted (p : List Code) :=
  (table budget p).all Option.isSome && (table bounded p).all (·.any Summary.small)

def checkedProfile (v : List Code) (sign : Option Bool) : Option (Profile × List Code) := do
  guard (!v.isEmpty && (table activity v).all Option.isSome)
  let d ← derivative v
  guard (admitted d && (table calculus d).all Option.isSome)
  return (profile v d sign, d)

/-- Exact laws are independent of leading powers at zero and infinity. -/
structure Line where
  slope : Rat
  bias : Rat

def Line.neg (x : Line) : Line := ⟨-x.slope, -x.bias⟩
def Line.add (x y : Line) : Line := ⟨x.slope + y.slope, x.bias + y.bias⟩
def Line.mul (x y : Line) : Option Line :=
  if x.slope = 0 ∨ y.slope = 0 then
    some ⟨x.slope*y.bias + x.bias*y.slope, x.bias*y.bias⟩
  else none

def Line.inv (x : Line) : Option Line :=
  if x.slope = 0 ∧ x.bias ≠ 0 then some ⟨0, x.bias⁻¹⟩ else none

def lines : Algebra Line where
  input := ⟨1, 0⟩
  const q := ⟨0, q⟩
  unary op x := match op with
    | .neg => some x.neg
    | .inv => x.inv
    | .natPow n => if n = 1 then some x else none
    | _ => none
  binary op x y := match op with
    | .add => some (x.add y)
    | .sub => some (x.add y.neg)
    | .mul => x.mul y
    | .div => y.inv.bind x.mul

def weights : Algebra Rat where
  input := 1
  const _ := 0
  unary op d := match op with
    | .neg | .rect _ => some d
    | .inv => some (-d)
    | .natPow n => some (d*n)
    | .power q => some (d*q)
    | _ => if d = 0 then some 0 else none
  binary op d e := match op with
    | .add | .sub => if d = e then some d else none
    | .mul => some (d+e)
    | .div => some (d-e)

/-- Stop a projection at the first missing law or oversized rational. -/
def project {α} (a : Algebra α) (small : α → Bool) (p : List Code) : Option α := do
  let st ← p.foldlM (fun st c => do
    let x ← step a st c
    guard (small x)
    return st.push (some x)) #[]
  st.back?.join

def action (p : List Code) : Option (Option Line × Option Rat) := do
  guard (!p.isEmpty && (table calculus p).all Option.isSome)
  let line := project lines (fun l => fits l.slope && fits l.bias) p
  return (line, if line.any (fun l => l.bias == 0) then some 1 else project weights fits p)

open Protocol

def readNode : Parser Scalar.Node := do
  match ← token with
  | "x" => return ⟨.input 0 {}, []⟩
  | "q" => return ⟨.const (← rat), []⟩
  | "f" => return ⟨.co (← token), ← ids⟩
  | _ => throw "invalid chart node"

open MehlerApi (showRat)

def showPatch : Option Patch → String
  | none => "_"
  | some x => " ".intercalate ([toString x.p.length, showRat x.r.gap, showRat x.r.threshold] ++
    x.p.flatMap fun a => [showRat a.h, showRat a.c, showRat a.b])

def readCode : Parser (Option (List Code)) := do
  let nodes ← repeatP readNode (← nat)
  let some p := nodes.mapM (decode nodes.toArray) | return none
  return if admitted p then some p else none

def runAction : Parser String := do
  let some p ← readCode | return "_ _"
  if !(← get).isEmpty then throw "trailing input"
  let some (m,d) := action p | return "_ _"
  let showQ := fun q => (Option.map showRat q).getD "_"
  let affine := m.map fun l => showRat l.slope ++ " " ++ showRat l.bias
  return affine.getD "_" ++ " " ++ showQ d

def Profile.show (r : Profile) : String :=
  let emit := fun (mode : String) (a b : Degrees) =>
    let outer := fun (x y : Rat) => if x = y then "_" else showRat y
    " ".intercalate [mode, showRat a.value, showRat a.slope, outer a.value b.value, outer a.slope b.slope]
  match r with
  | .unit => emit "unit" ⟨0,0⟩ ⟨0,0⟩
  | .bounded a => emit "bounded" a a
  | .growing a => emit "growing" a a
  | .free a b => emit "free" a b

/-- Only the extension is transmitted: a reference to a primal slot preserves sharing. -/
def showCode : Code → String
  | .const q => "q " ++ showRat q
  | .unary (.natPow n) i => s!"pow {i} {showRat n}"
  | .unary (.power q) i => s!"pow {i} {showRat q}"
  | .unary op i =>
    let name := match op with
      | .neg => "neg" | .sin => "sin" | .cos => "cos" | .sigmoid => "sigmoid" | .erfSlope => "erf_slope"
      | _ => "_"
    s!"{name} 1 {i}"
  | .binary op i j =>
    let name := match op with
      | .add => "add" | .sub => "sub" | .mul => "mul" | .div => "div"
    s!"{name} 2 {i} {j}"
  | .input => "_"

/-- Constructor capability for proposing cuts. Only checkedProfile licenses a specific composition. -/
def runLeaf : Parser String := do
  let fn ← token
  if !(← get).isEmpty then throw "trailing input"
  let some (.unary op i) := decode #[] ⟨.co fn, [0]⟩ | return "_"
  return if (localSlope op i 1).isSome then "slope" else "value"

def runProfile : Parser String := do
  let pos ← flag
  let neg ← flag
  if pos && neg then return "_"
  let sign := if pos || neg then some neg else none
  let some v ← readCode | return "_"
  let some (result,d) := checkedProfile v sign | return "_"
  -- A dtype projection of the emitted tape may veto, never supply, a witness.
  if !(← get).isEmpty then
    let some rounded ← readCode | return "_"
    if !(← get).isEmpty then throw "trailing input"
    if !(result matches .unit) && (profile v rounded sign).show != result.show then return "_"
  let ext := d.drop v.length
  return " ".intercalate (result.show :: toString ext.length :: ext.map showCode)

def run : Parser String := do
  let s ← rat
  let some p ← readCode | return "_"
  if !(← get).isEmpty then throw "trailing input"
  let some r := compute p s | return "_"
  let k := r.witness
  let x := r.charts
  return " ".intercalate [showRat r.value, showRat k.degree, showRat k.growth, toString k.pos, toString k.neg,
    showPatch x.tail.pos, showPatch x.tail.neg, showPatch x.germ.pos, showPatch x.germ.neg]

end TensorEngine.Core.Chart
