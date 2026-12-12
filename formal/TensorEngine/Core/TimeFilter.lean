/- The orders of a momentum filter over a training run (verified core).

   A step reads the gradient k steps back with weight h_k: finitely many heads h_0 … h_{L-1}, then geometric tails
   h_k = Σ_j c_j r_j^k. Every coefficient is a rational function of the gaps g_i = 1 - beta_i, which run on clocks
   g_i = c_i B^b K^s (`Order`), c_i the base gaps. `lead` reads one coefficient's leading part, at the base gaps where
   given and at every gap in (0, 1) where not; `report` the filter's sum over the run, its squared-weight ratio
   Σ h² / (Σ h)², nonnegativity when certified, tail memories, and whether a run-long tail might matter
   to the sum. Soundness: `Proofs/Core/TimeFilter.lean`. -/
import TensorEngine.Core.TimeOrder

namespace TensorEngine.Core.Time

/-- Exponent of the batch K^x at which the two orders meet, when they cross. -/
def Order.meeting (x y : Order) : Rat := (y.steps - x.steps) / (x.batch - y.batch)

inductive ClockKind where
  | fixed | fast | slow | beyond
deriving DecidableEq, Repr

/-- Only comparable orders have a single averaging order. A batch-only gap crosses but never moves at fixed B. -/
inductive Clock where
  | growing | batch | crossing
  | read (kind : ClockKind) (average : Order)
deriving DecidableEq, Repr

def classify (x : Order) : Clock :=
  if !x.le .zero then .growing else
  match top x .horizon with
  | .error _ => if x.steps = 0 then .batch else .crossing
  | .ok o =>
    let kind : ClockKind := if x == .zero then .fixed else if x == .horizon then .slow
      else if x == o then .fast else .beyond
    .read kind o

/-- Σ a g₁^i g₂^j, as ((i, j), a). -/
abbrev Poly := List ((Nat × Nat) × Rat)

namespace Poly

/-- Like monomials added, zero ones dropped. -/
def normal (p : Poly) : Poly :=
  (p.map (·.1)).eraseDups.filterMap fun k =>
    let a := ((p.filter (·.1 == k)).map (·.2)).sum
    if a = 0 then none else some (k, a)

def add (p q : Poly) : Poly := normal (p ++ q)

def mul (p q : Poly) : Poly :=
  normal (p.flatMap fun (k, a) => q.map fun (l, b) => ((k.1 + l.1, k.2 + l.2), a * b))

def neg (p : Poly) : Poly := p.map fun (k, a) => (k, -a)

/-- The value at rational gaps. -/
def atBase (p : Poly) (g : Rat × Rat) : Rat := (p.map fun (k, a) => a * g.1 ^ k.1 * g.2 ^ k.2).sum

def choose : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n k + choose n (k + 1)

/-- Pascal's triangle up to column k, one row at a time. -/
private def row (k : Nat) : Nat → Array Nat
  | 0 => Array.ofFn fun i : Fin (k + 1) => if i.val == 0 then 1 else 0
  | n + 1 =>
    let a := row k n
    Array.ofFn fun i : Fin (k + 1) =>
      if i.val == 0 then 1 else a.getD (i.val - 1) 0 + a.getD i.val 0

private def binom (n k : Nat) : Nat := (row k n).getD k 0

@[csimp] private theorem choose_eq_binom : choose = binom := by
  suffices h : ∀ n k i : Nat, i ≤ k → choose n i = (row k n).getD i 0 from
    funext fun n => funext fun k => h n k k (Nat.le_refl k)
  intro n
  induction n with
  | zero =>
    intro k i hi
    cases i <;> simp [choose, row, Array.getD]
  | succ n ih =>
    intro k i hi
    cases i with
    | zero => simp [choose, row, Array.getD]
    | succ i =>
      rw [choose, ih k i (by omega), ih k (i + 1) hi]
      simp [row, Array.getD, show i < k by omega]

/-- p's Bernstein coefficients on the unit square, at its degrees. -/
def bernstein (p : Poly) : List Rat :=
  let m := (p.map (·.1.1)).foldl Nat.max 0
  let n := (p.map (·.1.2)).foldl Nat.max 0
  (List.range (m + 1)).flatMap fun i => (List.range (n + 1)).map fun j =>
    (p.map fun (k, a) =>
      if k.1 ≤ i && k.2 ≤ j then
        a * mkRat (choose i k.1) (choose m k.1) * mkRat (choose j k.2) (choose n k.2) else 0).sum

/-- The sign on the open unit square, where the Bernstein coefficients certify one. -/
def signOnBox (p : Poly) : Sgn :=
  let cs := p.bernstein
  if cs.all (0 ≤ ·) && cs.any (0 < ·) then .pos
  else if cs.all (· ≤ 0) && cs.any (· < 0) then .neg
  else .unknown

end Poly

/-- A rational function of the gaps. -/
structure Gaps where
  num : Poly
  den : Poly
deriving Repr, Inhabited

namespace Gaps

def const (a : Rat) : Gaps := ⟨[((0, 0), a)], [((0, 0), 1)]⟩

def add (f g : Gaps) : Gaps :=
  if f.den == g.den then ⟨f.num.add g.num, f.den⟩ else ⟨(f.num.mul g.den).add (g.num.mul f.den), f.den.mul g.den⟩

def mul (f g : Gaps) : Gaps := ⟨f.num.mul g.num, f.den.mul g.den⟩

def div (f g : Gaps) : Gaps := ⟨f.num.mul g.den, f.den.mul g.num⟩

def pow (f : Gaps) : Nat → Gaps
  | 0 => const 1
  | n + 1 => (pow f n).mul f

/-- 1 - f. -/
def complement (f : Gaps) : Gaps := ⟨f.den.add f.num.neg, f.den⟩

end Gaps

/-- The gaps' clocks and base values (`none`: not given, every base gap in (0, 1)). -/
structure Clocks where
  first : Order
  second : Order
  base : Option (Rat × Rat)
deriving Repr, Inhabited

namespace Clocks

/-- The order of g₁^i g₂^j. -/
def order (c : Clocks) (k : Nat × Nat) : Order := (c.first.smul k.1).add (c.second.smul k.2)

/-- Gaps stay at most their base values at every batch and step count ≥ 1, and the base gaps are in (0, 1]. -/
def check (c : Clocks) : Except Refusal Unit :=
  if !c.first.le .zero then .error (.growing 1)
  else if !c.second.le .zero then .error (.growing 2)
  else if c.base.any fun g => !(0 < g.1 && g.1 ≤ 1 && 0 < g.2 && g.2 ≤ 1) then .error .pole
  else .ok ()

/-- p's parts by order, each with its sign: exact at the base gaps (a vanishing part dropped), else on the box. -/
def parts (c : Clocks) (p : Poly) : List Lead :=
  (p.map fun m => c.order m.1).eraseDups.filterMap fun o =>
    let part : Poly := p.filter fun m => c.order m.1 == o
    match c.base with
    | none => some ⟨o, part.signOnBox⟩
    | some g =>
      let a := part.atBase g
      if a = 0 then none else some ⟨o, if 0 < a then .pos else .neg⟩

/-- p's leading part (`none`: zero). -/
def polyLead (c : Clocks) (p : Poly) : Except Refusal (Option Lead) :=
  match c.parts p.normal with
  | [] => .ok none
  | ps => some <$> Lead.sum ps

/-- Even a term known to vanish must be defined. -/
def denominator (c : Clocks) (f : Gaps) : Except Refusal Lead := do
  let some den ← c.polyLead f.den | throw .pole
  if den.sign.exact then return den else throw .pole

/-- f's leading part (`none`: zero). -/
def lead (c : Clocks) (f : Gaps) : Except Refusal (Option Lead) := do
  let den ← c.denominator f
  let some num ← c.polyLead f.num | return none
  some <$> num.div den

end Clocks

/-- h_k = heads[k] for k < L, Σ_j c_j r_j^k from L = heads.length on (tails: (c_j, r_j)). -/
structure Filter where
  heads : List Gaps
  tails : List (Gaps × Gaps)
deriving Repr, Inhabited

/-- A tail's coefficient and the order of its gap 1 - r. -/
structure Tail where
  coefficient : Lead
  gap : Order
  raw : Gaps × Gaps
deriving Repr, Inhabited

namespace Filter

/-- Tails start at positive lags: a zero ratio kills every weight, regardless of the coefficient's order. -/
def tail (c : Clocks) (j : Nat) (t : Gaps × Gaps) : Except Refusal (Option Tail) := do
  let some gap ← c.lead t.2.complement | throw (.ratio j)
  let some ratio ← c.lead t.2 | do
    let _ ← c.denominator t.1
    return none
  if !(gap.sign == .pos && gap.order.le .zero && ratio == ⟨.zero, .pos⟩) then throw (.ratio j)
  return (← c.lead t.1).map (⟨·, gap.order, t⟩)

/-- c r^L / (1 - r) over a run of K steps: the sum stops at K (a gap below 1 / K counts as 1 / K). -/
def runSum (x : Lead) (gap : Order) : Except Refusal Lead := do
  return ⟨x.order.sub (← top gap .horizon), x.sign⟩

/-- The infinite sum of a fixed-memory tail. Moving tails stay in the finite sum. -/
def principal (L : Nat) (t : Tail) : Gaps :=
  if t.gap == .zero then (t.raw.1.mul (t.raw.2.pow L)).div t.raw.2.complement else .const 0

/-- A fixed tail's remainder is smaller than every power of K, but keeps its batch degree. -/
def remainder (floor : Rat) (t : Tail) : Except Refusal Lead :=
  if t.gap == .zero then .ok ⟨⟨t.coefficient.order.batch, floor - 1⟩, .unknown⟩
  else runSum t.coefficient t.gap

/-- Read the heads and fixed-memory tails together, before taking orders. -/
def total (heads : List Gaps) (c : Clocks) (tails : List Tail) : Except Refusal Lead := do
  let terms := heads ++ tails.map (principal heads.length)
  let head ← c.lead (terms.foldl .add (.const 0))
  let floor := tails.foldl (fun m t => min m t.coefficient.order.steps) (head.map (·.order.steps) |>.getD 0)
  Lead.sum (head.toList ++ (← tails.mapM (remainder floor)))

/-- Products of tails: 1 - r_i r_j has the order of the larger gap. -/
def products (tails : List Tail) : Except Refusal (List Tail) := do
  let pairs ← tails.zipIdx.mapM fun (s, i) => tails.zipIdx.mapM fun (t, j) => do
    let x := if i == j then s.coefficient.square else s.coefficient.mul t.coefficient
    return ⟨x, ← top s.gap t.gap, s.raw.1.mul t.raw.1, s.raw.2.mul t.raw.2⟩
  return pairs.flatten

/-- Prefer the sum of squares certificate (the diagonal stays nonnegative); otherwise combine fixed terms. -/
def squares (raw : List Gaps) (c : Clocks) (heads : List Lead) (tails : List Tail) : Except Refusal Lead := do
  let pairs ← products tails
  let plain := Lead.sum (heads.map .square ++ (← pairs.mapM fun t => runSum t.coefficient t.gap))
  match plain with
  | .ok q => if q.sign == .pos then return q else total (raw.map fun x => x.mul x) c pairs
  | .error _ => total (raw.map fun x => x.mul x) c pairs

/-- A negative answer certifies that no tail of run-long memory contributes at leading order. -/
def carrier (s : Lead) (tails : List Tail) : Except Refusal Bool := do
  if !s.sign.exact then throw (.cancels s.order)
  let sums ← tails.mapM fun t => do
    let a ← runSum t.coefficient t.gap
    return !(Order.horizon.below t.gap || a.order.below s.order)
  return sums.any id

/-- A true answer certifies nonnegative weights. False means a part (head or tail coefficient)
    is negative, not necessarily a weight. An unknown sign can prevent either answer. -/
def nonneg (heads : List Lead) (tails : List Tail) : Option Bool :=
  let signs := heads.map (·.sign) ++ tails.map (·.coefficient.sign)
  if signs.contains .neg then some false
  else if signs.contains .unknown then none else some true

/-- Whether a tail's memory grows with the run: its gap vanishes as the steps grow, or stays of order one at every
    batch; `none` where it moves with the batch alone. -/
def moves (t : Tail) : Option Bool :=
  if t.gap.steps < 0 then some true else if t.gap == .zero then some false else none

structure Report where
  total : Except Refusal Lead
  ratio : Except Refusal Order          -- Σ h² / (Σ h)²
  nonneg : Option Bool
  moves : List (Option Bool)
  carried : Except Refusal Bool         -- a run-long tail may contribute at leading order

def report (c : Clocks) (f : Filter) : Except Refusal Report := do
  c.check
  if f.heads.isEmpty then throw .empty
  let heads ← f.heads.filterMapM c.lead
  let tails ← f.tails.zipIdx.filterMapM fun (t, j) => tail c j t
  let total := total f.heads c tails
  return {
    total
    ratio := do
      let s ← total
      let q ← squares f.heads c heads tails
      if !(s.sign.exact && q.sign == .pos) then throw (.cancels (if s.sign.exact then q.order else s.order))
      return q.order.sub (s.order.smul 2)
    nonneg := nonneg heads tails
    moves := tails.map moves
    carried := total.bind fun s => carrier s tails }

end Filter

end TensorEngine.Core.Time
