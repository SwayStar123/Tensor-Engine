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

/-- Weight of the larger operand, as a function of its signed lead. -/
def Patch.share (x : Patch) : Patch :=
  if x.p.isEmpty then { point (1/2) with r := x.r }
  else match x.peak with
    | some k => { point (if k.positive then 1 else 0) with r := k.r }
    | none => unitBall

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

inductive Unary
  | neg | selfMul | rect (absolute : Bool) | inv | natPow (n : Nat) | power (q : Rat)
  | exp | sin | cos | tanh | sigmoid | silu | gelu | softplus | sign

inductive Binary
  | add | sub | mul | div | extreme (upper : Bool) | share | maskMul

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
    | _ => none
  | .co fn, [i, j] =>
    match fn with
    | "add" => some (.binary .add i j)
    | "sub" => some (.binary .sub i j)
    | "mul" => some (if i = j then .unary .selfMul i else .binary .mul i j)
    | "div" => some (.binary .div i j)
    | "max" => some (.binary (.extreme true) i j)
    | "min" => some (.binary (.extreme false) i j)
    | "share" => some (.binary .share i j)
    | "mask_mul" => some (.binary .maskMul i j)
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

def Sides.get (x : Sides) (neg : Bool) := if neg then x.neg else x.pos

def Summary.get (x : Summary) (near neg : Bool) :=
  (if near then x.germ else x.tail).get neg

def tabulate (f : Bool → Bool → Option Patch) (s : Scalar.Sign := {}) (c := true) : Summary :=
  ⟨⟨f false false, f false true⟩, ⟨f true false, f true true⟩, s, c⟩

def Summary.map (x : Summary) (f : Patch → Option Patch) (s : Scalar.Sign := {}) : Summary :=
  tabulate (fun n b => (x.get n b).bind f) s x.continuous

def Summary.zip (x y : Summary) (f : Patch → Patch → Patch) (s : Scalar.Sign) : Summary :=
  tabulate (fun n b => (x.get n b).bind fun a => (y.get n b).map (f a)) s
    (x.continuous && y.continuous)

def Summary.neg (x : Summary) := x.map (some ∘ Patch.neg) x.sign.flip
def Summary.add (x y : Summary) := x.zip y Patch.add (x.sign.add y.sign)
/-- The exact product's sign: charts are real arithmetic, so no product underflows to zero. -/
def signTimes (a b : Scalar.Sign) : Scalar.Sign :=
  { a.mul b with pos := (a.pos && b.pos) || (a.neg && b.neg), neg := (a.pos && b.neg) || (a.neg && b.pos) }

def Summary.mul (x y : Summary) := x.zip y Patch.mul (signTimes x.sign y.sign)

def Summary.inv (x : Summary) : Option Summary :=
  if x.sign.nonzero && x.continuous then some (x.map Patch.inv x.sign) else none

def nn : Scalar.Sign := { nn := true }

def Summary.power (x : Summary) (q : Rat) : Option Summary :=
  if 0 < q ∧ x.sign.nn then
    some (x.map (fun p => p.power q) (if x.sign.pos then Scalar.positive else nn))
  else none

def Summary.sigmoid (x : Summary) := x.map (some ∘ Patch.sigmoid) Scalar.positive

def unary (op : Unary) (x : Summary) : Option Summary :=
  match op with
  | .sign => some (tabulate (fun _ _ => none) {} false)
  | .neg => some x.neg
  | .rect b => some (x.map (fun p => some (p.rectify b)) nn)
  | .selfMul => some (x.map (fun p => some (p.pow 2)) (if x.sign.nonzero then Scalar.positive else nn))
  | .natPow n => some (x.map (fun p => some (p.pow n))
      (if n % 2 = 1 then x.sign else if n = 0 || x.sign.nonzero then Scalar.positive else nn))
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

def Summary.extreme (x y : Summary) (upper : Bool) : Summary :=
  let d := (x.add y.neg).map (fun p => some (p.rectify false)) nn
  if upper then y.add d else x.add d.neg

def Summary.share (x y : Summary) : Summary :=
  { (x.add y.neg).map (some ∘ Patch.share) nn with continuous := false }

def binary (op : Binary) (x y : Summary) : Option Summary :=
  match op with
  | .add => some (x.add y)
  | .sub => some (x.add y.neg)
  | .mul | .maskMul => some (x.mul y)
  | .div => y.inv.map x.mul
  | .extreme b => some (x.extreme y b)
  | .share => some (x.share y)

def calculus : Algebra Summary where
  input := tabulate fun n b => some ⟨[⟨if n then -1 else 1, if b then -1 else 1, 0⟩], {}⟩
  const q := tabulate (fun _ _ => some (point q)) (Scalar.literal .exact q)
  unary := unary
  binary := binary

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
      | .selfMul => pure (n*n)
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
      | .sign => pure 1
      | .rect _ | .neg => pure n
      | .softplus => pure (n + 1)
      | .inv | .power _ => pure 1
      | .cos | .exp => pure 2
    guard (m ≤ 256)
    return m
  binary op n m := do
    let k := match op with
      | .add | .sub => n + m
      | .extreme b => n + m + (if b then m else n)
      | .share => n + m
      | .div => n
      | .mul | .maskMul => n * m
    guard (k ≤ 256)
    return k

/-- Limit the input to each arithmetic operation, including radii and interval endpoints.
    Unbounded natural powers are cheap only on exact unit monomials. -/
def fits (x : Rat) : Bool := x.num.natAbs.log2 < 16384 && x.den.log2 < 16384

def Summary.allPatches (x : Summary) (f : Patch → Bool) : Bool :=
  [x.tail.pos, x.tail.neg, x.germ.pos, x.germ.neg].all fun p => p.all f

def Summary.small (x : Summary) : Bool :=
  x.allPatches fun p => fits p.r.gap && fits p.r.threshold &&
    p.p.all fun a => fits a.c && fits a.b && fits a.h

def bounded : Algebra Summary where
  input := calculus.input
  const := calculus.const
  binary op x y := do
    guard (x.small && y.small)
    binary op x y
  unary op x := do
    guard x.small
    match op with
    | .natPow n =>
      guard (n ≤ 16 || x.allPatches fun p => p.p.length ≤ 1 &&
        p.p.all fun a => a.b == 0 && a.c.abs == 1)
    | .power q => guard (q.abs ≤ 16)
    | _ => pure ()
    unary op x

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
  | .selfMul | .rect _ | .gelu | .softplus | .sign => none

open Factor in
def partials (op : Binary) (i j k : Nat) : Option (Factor × Factor) :=
  match op with
  | .add => some (lit 1, lit 1)
  | .sub => some (lit 1, lit (-1))
  | .mul => some (ref j, ref i)
  | .div => some (two .div (lit 1) (ref j), two .div (one .neg (ref k)) (ref j))
  | .extreme b =>
    let l := two .share (ref i) (ref j)
    let r := two .share (ref j) (ref i)
    some (if b then (l,r) else (r,l))
  | .share | .maskMul => none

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

/-- At a competitive boundary mask a lost cotangent, even if it overflowed. -/
def cotangentOp : Binary → Binary
  | .extreme _ => .maskMul
  | _ => .mul

/-- A zero power ignores even a nonfinite incoming cotangent. -/
def unaryCotangentOp : Unary → Binary
  | .natPow 0 => .maskMul
  | _ => .mul

/-- Divide the incoming cotangent itself, not a pre-rounded reciprocal. -/
def leftAction (op : Binary) (r j : Nat) (a : Factor) : Factor :=
  match op with
  | .div => .two .div (.ref r) (.ref j)
  | _ => .two (cotangentOp op) (.ref r) a

/-- At a kink the executed pullback is only a precision veto, never an analytic slope. -/
def pullFactor (veto : Bool) (op : Unary) (i k : Nat) : Option Factor :=
  if veto && (op matches .rect true) then some (.one .sign (.ref i)) else localSlope op i k

def Tape.pull (t : Tape) (k : Nat) (c : Code) (veto : Bool) : Option Tape := do
  let r ← t.bars[k+1]?.join
  match c with
  | .input => return t.send 0 (.ref r)
  | .const _ => return t
  | .unary op i =>
    let a ← pullFactor veto op i k
    return t.send (i+1) (.two (unaryCotangentOp op) (.ref r) a)
  | .binary op i j =>
    let (a,b) ← partials op i j k
    return (t.send (i+1) (leftAction op r j a)).send (j+1) (.two (cotangentOp op) (.ref r) b)

def activity : Algebra Bool :=
  ⟨true, fun _ => false, fun _ a => some a, fun _ a b => some (a || b)⟩

def table {α} (a : Algebra α) (p : List Code) :=
  p.foldl (fun st n => st.push (step a st n)) #[]

/-- A repeated operand has the same value chart as a square, but receives
    two products on the reverse tape, not a pre-doubled local slope. -/
def Code.pullback : Code → Code
  | .unary .selfMul i => .binary .mul i i
  | c => c

def sweep (veto : Bool) (live : Array (Option Bool)) (p : List Code) (n : Nat) (seed : Tape) :
    Option Tape :=
  (p.zipIdx n).foldr (fun (c,k) rest => do
    let t ← rest
    if ← live[k]?.join then t.pull k c.pullback veto else return t) (some seed)

def seed (v : List Code) : Tape :=
  ⟨v.toArray.push (.const 1), (Array.replicate v.length none).push (some v.length)⟩

def reverseSlope (v : List Code) (veto : Bool) : Option (List Code) := do
  let t ← sweep veto (table activity v) v 0 (seed v)
  let r ← t.bars[0]?.join
  return (t.program.push (.unary (.natPow 1) r)).toList

/-- A factored jet represents z^b g(z), b = 0 or 1. Its second slot is the Euler
    derivative z g'(z), extended by zero. No derivative of |z| at zero is needed. -/
structure Jet where
  lifted : Bool
  fixed : Bool
  g : Factor
  e : Factor

namespace Jet
open Factor

def constant (q : Rat) : Jet := ⟨false, true, lit q, lit 0⟩

def binary (op : Binary) (a b : Jet) : Option Jet :=
  let fixed := a.fixed && b.fixed
  let g := two op a.g b.g
  match op with
  | .add | .sub =>
    if a.lifted = b.lifted then some ⟨a.lifted, fixed, g, two op a.e b.e⟩ else none
  | .mul =>
    if a.lifted && b.lifted then none else
    some ⟨a.lifted || b.lifted, fixed, g, two .add (two .mul a.e b.g) (two .mul a.g b.e)⟩
  | .div =>
    if b.lifted then none else
    some ⟨a.lifted, fixed, g, two .div (two .sub a.e (two .mul g b.e)) b.g⟩
  | .extreme _ | .share | .maskMul => none

def unary (op : Unary) (a : Jet) (k : Nat) : Option Jet :=
  match op with
  | .rect true =>
    if a.lifted && a.fixed then some ⟨false, false, ref k, ref k⟩ else none
  | .neg => some { a with g := one .neg a.g, e := one .neg a.e }
  | .inv => binary .div (constant 1) a
  | .natPow 1 => some a
  | _ => none

structure State where
  program : Array Code
  jets : Array Jet

def read (s : State) : Code → Option Jet
  | .input => some { constant 1 with lifted := true }
  | .const q => some (constant q)
  | .unary op i => s.jets[i]?.bind fun a => unary op a s.jets.size
  | .binary op i j => s.jets[i]?.bind fun a => s.jets[j]?.bind (binary op a)

/-- Store both components once; downstream instructions use only slot references. -/
def push (s : State) (a : Jet) : State :=
  let (p,i) := a.g.emit s.program
  let (q,j) := a.e.emit p
  ⟨q, s.jets.push { a with g := ref i, e := ref j }⟩

def advance (s : State) (c : Code) := (read s c).map (push s)

def slope (v : List Code) : Option (List Code) := do
  let s ← v.foldlM advance ⟨v.toArray, #[]⟩
  let a ← s.jets.back?
  guard a.lifted
  return ((two .add a.g a.e).emit s.program).1.toList

end Jet

def derivative (v : List Code) := reverseSlope v false <|> Jet.slope v

/-- Preflight every slot, including unused partials, before unbounded arithmetic. -/
def admitted (p : List Code) :=
  (table budget p).all Option.isSome && (table bounded p).all (·.any Summary.small)

/-- A signed input lives on one half-line: read it as ±|x|, so the line's charts and
    signs are those of that half-line. Every original slot moves up by three. -/
def Code.lift : Code → Code
  | .input => .unary (.natPow 1) 2
  | .const q => .const q
  | .unary op i => .unary op (i+3)
  | .binary op i j => .binary op (i+3) (j+3)

def onSide (sign : Option Bool) (p : List Code) : List Code :=
  match sign with
  | none => p
  | some neg => [.input, .unary (.rect true) 0, if neg then .unary .neg 1 else .unary (.natPow 1) 1] ++
      p.map Code.lift

/-- The tape differentiates the program as written; the half-line reading lifts both. -/
def checkedProfile (v : List Code) (sign : Option Bool) : Option (Profile × List Code) := do
  guard (!v.isEmpty && (table activity v).all Option.isSome)
  let d ← derivative v
  let line := onSide sign d
  guard (admitted line && (table calculus line).all Option.isSome)
  -- A factored jet is proved on the whole line only.
  guard ((reverseSlope v false).isSome || (table calculus d).all Option.isSome)
  return (profile (onSide sign v) line sign, d)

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
    | .extreme _ | .share | .maskMul => none

def weights : Algebra Rat where
  input := 1
  const _ := 0
  unary op d := match op with
    | .neg | .rect _ => some d
    | .inv => some (-d)
    | .selfMul => some (d+d)
    | .natPow n => some (d*n)
    | .power q => some (d*q)
    | _ => if d = 0 then some 0 else none
  binary op d e := match op with
    | .add | .sub | .extreme _ => if d = e then some d else none
    | .share | .maskMul => none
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

/-- A live input row is required even at a fresh draw. A reused or degenerate
    map cannot re-establish a lost support certificate. -/
inductive Carrier
  | source
  | draw (random zero mapped tied restricted linear : Bool) (parents : List Nat)
  | transport (nonzero : Bool) (inputs : List (Nat × Bool))

/-- None: unsupported. Some false: live row premise only. Some true: conditional
    linear image of a draw, still subject to the Gaussian and nonzero row laws. -/
def Carrier.check (st : Array (Option Bool)) : Carrier → Option Bool
  | .source => some false
  | .draw r z m t b l [j] =>
    if r && !z && !m && !t && !b && l then st[j]?.join.map (fun _ => true) else none
  | .transport true [(i, true)] => st[i]?.join
  | _ => none

/-- Extend the verified table at a compact frontier of already processed parents. -/
def carriers (prior : Array (Option Bool)) (cs : List Carrier) :=
  cs.foldl (fun st c => st.push (c.check st)) prior

/-- A flat chart only certifies its own marginal support. Do not deduplicate
    occurrences at a join or clear a mark on a temporarily zero edge. -/
structure Site where
  flat : Bool
  parents : List Nat

def extendSites (st : Array Bool) (s : Site) : Option (Array Bool) := do
  guard (s.parents.all (· < st.size))
  let inherited := s.parents.any fun i => st[i]?.getD false
  guard (!inherited || s.parents.length == 1)
  return st.push (s.flat || inherited)

def joins (sites : List Site) := (sites.foldlM extendSites #[]).isSome

open Protocol

def readCarrier : Parser Carrier := do
  match ← token with
  | "x" => return .source
  | "d" => return .draw (← flag) (← flag) (← flag) (← flag) (← flag) (← flag) (← ids)
  | "t" =>
    let nz ← flag
    return .transport nz (← repeatP (Prod.mk <$> nat <*> flag) (← nat))
  | _ => throw "invalid chart carrier"

def runCarrier : Parser String := do
  let prior ← repeatP (do
    match ← token with
    | "0" => pure none
    | "s" => pure (some false)
    | "1" => pure (some true)
    | _ => throw "invalid carrier frontier") (← nat)
  let cs ← repeatP readCarrier (← nat)
  if !(← get).isEmpty then throw "trailing input"
  let table := carriers prior.toArray cs
  return String.join ((table.toList.drop prior.length).map fun
    | none => "0"
    | some false => "s"
    | some true => "1")

def runJoins : Parser String := do
  let sites ← repeatP (Site.mk <$> flag <*> ids) (← nat)
  if !(← get).isEmpty then throw "trailing input"
  return if joins sites then "1" else "0"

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

def readCode (sign : Option Bool := none) : Parser (Option (List Code)) := do
  let nodes ← repeatP readNode (← nat)
  let some p := nodes.mapM (decode nodes.toArray) | return none
  return if admitted (onSide sign p) then some p else none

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
      | .sign => "sign"
      | .neg => "neg" | .sin => "sin" | .cos => "cos" | .sigmoid => "sigmoid"
      | _ => "_"
    s!"{name} 1 {i}"
  | .binary op i j =>
    let name := match op with
      | .add => "add" | .sub => "sub" | .mul => "mul" | .div => "div"
      | .extreme b => if b then "max" else "min"
      | .share => "share"
      | .maskMul => "mask_mul"
    s!"{name} 2 {i} {j}"
  | .input => "_"

/-- Constructor capability for proposing cuts. Only checkedProfile licenses a specific composition. -/
def runLeaf : Parser String := do
  let fn ← token
  if !(← get).isEmpty then throw "trailing input"
  let some (.unary op i) := decode #[] ⟨.co fn, [0]⟩ | return "_"
  return if (localSlope op i 1).isSome then "slope" else "value"

/-- The input's half-line from its floor and ceiling flags; none when both hold. -/
def readSide : Parser (Option (Option Bool)) := do
  let pos ← flag
  let neg ← flag
  return if pos && neg then none else some (if pos || neg then some neg else none)

def runProfile : Parser String := do
  let some sign ← readSide | return "_"
  let some v ← readCode sign | return "_"
  let some (result,d) := checkedProfile v sign | return "_"
  -- A dtype projection of the emitted tape may veto, never supply, a witness.
  if !(← get).isEmpty then
    let some rounded ← readCode sign | return "_"
    if !(← get).isEmpty then throw "trailing input"
    if !(result matches .unit) && (profile (onSide sign v) (onSide sign rounded) sign).show != result.show then
      return "_"
  let showTape := fun (t : List Code) =>
    let ext := t.drop v.length
    toString ext.length :: ext.map showCode
  -- A factored derivative can hide overflow or underflow in reverse accumulation.
  let extra ← if (reverseSlope v false).isSome then pure ["0"] else do
    let some r := reverseSlope v true | return "_"
    let line := onSide sign r
    if !(admitted line && (table calculus line).all Option.isSome) then return "_"
    pure (showTape r)
  return " ".intercalate (result.show :: showTape d ++ extra)

def run : Parser String := do
  let some sign ← readSide | return "_"
  let s ← rat
  let some p ← readCode sign | return "_"
  if !(← get).isEmpty then throw "trailing input"
  let some r := compute (onSide sign p) s | return "_"
  let k := r.witness
  let x := r.charts
  return " ".intercalate [showRat r.value, showRat k.degree, showRat k.growth, toString k.pos, toString k.neg,
    toString x.sign.nn,
    showPatch x.tail.pos, showPatch x.tail.neg, showPatch x.germ.pos, showPatch x.germ.neg]

end TensorEngine.Core.Chart
