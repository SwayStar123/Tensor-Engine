/- The orders of a momentum filter over a training run (verified core).

   A step reads the gradient k steps back with weight h_k: finitely many heads h_0 … h_{L-1}, then geometric tails
   h_k = Σ_j c_j r_j^k. Every coefficient is a rational function of the gaps g_i = 1 - beta_i, which run on clocks
   g_i = c_i B^b K^s (`Order`), c_i the base gaps. `lead` reads one coefficient's leading part, at the base gaps where
   given and at every gap in (0, 1) where not; `report` the filter's sum over the run, its squared-weight ratio
   Σ h² / (Σ h)², the signs of its weights, whose memory grows with the run, and whether a tail as long as the run
   carries the sum. Soundness: `Proofs/Core/TimeFilter.lean`. -/
import TensorEngine.Core.TimeOrder

namespace TensorEngine.Core.Time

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

/-- f's leading part (`none`: zero). -/
def lead (c : Clocks) (f : Gaps) : Except Refusal (Option Lead) := do
  let some den ← c.polyLead f.den | throw .pole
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
deriving DecidableEq, Repr, Inhabited

namespace Filter

/-- Tail `j`'s leading parts (`none`: its coefficient is zero): refused where r is not in (0, 1) as the run grows. -/
def tail (c : Clocks) (j : Nat) (t : Gaps × Gaps) : Except Refusal (Option Tail) := do
  let some gap ← c.lead t.2.complement | throw (.ratio j)
  let some ratio ← c.lead t.2 | throw (.ratio j)
  if !(gap.sign == .pos && gap.order.le .zero && ratio == ⟨.zero, .pos⟩) then throw (.ratio j)
  return (← c.lead t.1).map (⟨·, gap.order⟩)

/-- c r^L / (1 - r) over a run of K steps: the sum stops at K (a gap below 1 / K counts as 1 / K). -/
def runSum (x : Lead) (gap : Order) : Except Refusal Lead := do
  return ⟨x.order.sub (← top gap .horizon), x.sign⟩

/-- Σ_k h_k over the run. -/
def total (heads : List Gaps) (c : Clocks) (tails : List Tail) : Except Refusal Lead := do
  let head ← c.lead (heads.foldl .add (.const 0))
  Lead.sum (head.toList ++ (← tails.mapM fun t => runSum t.coefficient t.gap))

/-- Σ_k h_k² over the run: the heads' squares and each pair's c_i c_j (r_i r_j)^k, 1 - r_i r_j of the larger gap's
    order. -/
def squares (heads : List Lead) (tails : List Tail) : Except Refusal Lead := do
  let pairs ← tails.zipIdx.mapM fun (s, i) => tails.zipIdx.mapM fun (t, j) => do
    let x := if i == j then s.coefficient.square else s.coefficient.mul t.coefficient
    runSum x (← top s.gap t.gap)
  Lead.sum (heads.map .square ++ pairs.flatten)

/-- Whether every weight is nonnegative as the run grows (`some true`), one part is negative (`some false`), or a sign
    is not known. -/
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
  carried : Except Refusal Bool         -- a tail as long as the run is of the sum's order

def report (c : Clocks) (f : Filter) : Except Refusal Report := do
  c.check
  let heads ← f.heads.filterMapM c.lead
  let tails ← f.tails.zipIdx.filterMapM fun (t, j) => tail c j t
  let total := total f.heads c tails
  return {
    total
    ratio := do
      let s ← total
      let q ← squares heads tails
      if !(s.sign.exact && q.sign == .pos) then throw (.cancels (if s.sign.exact then q.order else s.order))
      return q.order.sub (s.order.smul 2)
    nonneg := nonneg heads tails
    moves := tails.map moves
    carried := do
      let s ← total
      tails.anyM fun t => return t.gap.le .horizon && (← runSum t.coefficient t.gap).order == s.order }

end Filter

end TensorEngine.Core.Time
