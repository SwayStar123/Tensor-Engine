/- Whether a step's numerator is bounded by its denominator (verified core).

   A step reads weights a_k (numerator) and b_k ≥ 0 (denominator) over the history. When Σ_k a_k² / b_k converges,
   Cauchy-Schwarz gives (Σ_{k<t} a_k x_k)² ≤ c Σ_{k<t} b_k x_k² for every history; when it diverges, or some
   a_k ≠ 0 = b_k, no constant exists. `stepBound` decides these on rational filters.
   Soundness: `Proofs/Core/StepBound.lean`. -/
import TensorEngine.Core.TimeFilter

namespace TensorEngine.Core.Time

/-- `Filter` at rational coefficients: h_k = heads[k] for k < heads.length, Σ_j c_j r_j^k from there on. -/
structure RFilter where
  heads : List Rat
  tails : List (Rat × Rat)
deriving Repr, Inhabited

def tailSum (ts : List (Rat × Rat)) (k : Nat) : Rat := (ts.map fun t => t.1 * t.2 ^ k).sum

def RFilter.weight (f : RFilter) (k : Nat) : Rat :=
  if k < f.heads.length then f.heads.getD k 0 else tailSum f.tails k

/-- The function's value at rational gaps (`none`: a vanishing denominator). -/
def Gaps.atBase (f : Gaps) (g : Rat × Rat) : Option Rat :=
  let d := f.den.atBase g
  if d = 0 then none else some (f.num.atBase g / d)

def Filter.atBase (g : Rat × Rat) (f : Filter) : Option RFilter := do
  let heads ← f.heads.mapM (·.atBase g)
  let tails ← f.tails.mapM fun (c, r) => do return (← c.atBase g, ← r.atBase g)
  return ⟨heads, tails⟩

/-- Adds a tail to a ratio-distinct list, summing the coefficients of equal ratios. -/
def addTail (t : Rat × Rat) : List (Rat × Rat) → List (Rat × Rat)
  | [] => [t]
  | s :: ss => if s.2 = t.2 then (s.1 + t.1, s.2) :: ss else s :: addTail t ss

/-- Equal ratios merged, zero coefficients dropped, and zero ratios (which vanish from lag one) when there is a head. -/
def RFilter.normal (f : RFilter) : RFilter :=
  ⟨f.heads, (f.tails.foldr addTail []).filter fun t => t.1 != 0 && (t.2 != 0 || f.heads.isEmpty)⟩

def magnitude (r : Rat) : Rat := if r < 0 then -r else r

/-- The first tail with the largest key. -/
def peak (key : Rat × Rat → Rat) : List (Rat × Rat) → Option (Rat × Rat)
  | [] => none
  | t :: ts => some (ts.foldl (fun best s => if key best < key s then s else best) t)

/-- Nonnegative heads, tails with positive coefficients and ratios in (0, 1): every weight is nonnegative. -/
def RFilter.positive (f : RFilter) : Bool :=
  f.heads.all (fun x => decide (0 ≤ x)) && f.tails.all fun t => decide (0 < t.1 ∧ 0 < t.2 ∧ t.2 < 1)

inductive StepBound where
  | bounded (c : Rat)          -- (Σ_{k<t} a_k x_k)² ≤ c Σ_{k<t} b_k x_k² for every t and x; b ≥ 0
  | unsupported (k : Nat)      -- a_k ≠ 0 = b_k
  | growing (r rho : Rat)      -- Σ a_k² / b_k diverges: a numerator ratio r with r² ≥ rho, rho the denominator's
  | undecided
deriving DecidableEq, Repr

/-- Σ_{k<K} a_k² / b_k; a zero a_k adds nothing. -/
def partialRatio (a b : RFilter) (K : Nat) : Rat := ((List.range K).map fun k => a.weight k ^ 2 / b.weight k).sum

/-- The bound past the heads: Σ_j m c_j² (r_j² / ρ)^K / (d (1 - r_j² / ρ)) for the denominator's top tail (d, ρ). -/
def tailRatio (a : RFilter) (K : Nat) (top : Rat × Rat) : Rat :=
  a.tails.length * (a.tails.map fun t => t.1 ^ 2 * (t.2 ^ 2 / top.2) ^ K / (top.1 * (1 - t.2 ^ 2 / top.2))).sum

/-- The largest ratio magnitude (zero for none). -/
def topMagnitude (ts : List (Rat × Rat)) : Rat :=
  match peak (magnitude ·.2) ts with
  | some t => magnitude t.2
  | none => 0

/-- The verdict on normalised filters. -/
def verdict (a b : RFilter) : StepBound :=
  let K := max a.heads.length b.heads.length
  if !b.positive then .undecided else
  match (List.range K).find? fun k => a.weight k != 0 && b.weight k == 0 with
  | some k => .unsupported k
  | none =>
    if a.tails.isEmpty then .bounded (partialRatio a b K) else
    match peak (·.2) b.tails with
    | none =>
      match (List.range a.tails.length).find? fun i => a.weight (K + i) != 0 with
      | some i => .unsupported (K + i)
      | none => .undecided
    | some top =>
      if topMagnitude a.tails ^ 2 < top.2 then .bounded (partialRatio a b K + tailRatio a K top)
      else match a.tails.filter fun t => magnitude t.2 == topMagnitude a.tails with
        | [t] => .growing t.2 top.2
        | _ => .undecided

def stepBound (a b : RFilter) : StepBound := verdict a.normal b.normal

/-- Equal as rational functions of the gaps. -/
def Gaps.equiv (f g : Gaps) : Bool := ((f.num.mul g.den).add (g.num.mul f.den).neg).isEmpty

/-- The gap g₁ or g₂, as a rational function. -/
def Gaps.gap (j : Nat) : Gaps := ⟨[(if j == 0 then (1, 0) else (0, 1), 1)], [((0, 0), 1)]⟩

/-- Homogeneous of degree 1: every numerator monomial one degree above the denominator's. -/
def Gaps.degreeOne (f : Gaps) : Bool :=
  match f.den with
  | [] => false
  | ((i, j), _) :: _ => f.den.all (fun m => m.1.1 + m.1.2 == i + j) &&
      f.num.all fun m => m.1.1 + m.1.2 == i + j + 1

/-- The EMA in gap g_j, as `Filter.ema` encodes it: heads [g], tails [(g, 1 - g)]. -/
def Filter.isEma (j : Nat) (f : Filter) : Bool :=
  let g := Gaps.gap j
  f.heads.length == 1 && f.tails.length == 1 && f.heads.all g.equiv &&
    f.tails.all fun (c, r) => g.equiv c && g.complement.equiv r

/-- Claim `step_bound` (d)'s shape: the denominator the EMA in g₂, the numerator's coefficients and
    1 - (tail ratios) homogeneous of degree 1. -/
def Filter.homogeneous (p : Filter × Filter) : Bool :=
  p.2.isEma 1 && p.1.heads.all Gaps.degreeOne && p.1.tails.all fun (c, r) => c.degreeOne && r.complement.degreeOne

/-- The pair's numerator is bounded by its denominator at the base gaps. -/
def Filter.boundedAt (g : Rat × Rat) (p : Filter × Filter) : Bool :=
  match p.1.atBase g, p.2.atBase g with
  | some a, some b => match stepBound a b with
    | .bounded _ => true
    | _ => false
  | _, _ => false

end TensorEngine.Core.Time
