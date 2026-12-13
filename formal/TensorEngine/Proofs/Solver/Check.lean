/- The solver's certificates over the reals: what `check`, `pruningCheck`, `searchCheck`, `envelopeOk` and `uniqueOk` accept
(`Core/Lp.lean`, `Core/Solver.lean`: exact rational arithmetic, run by the verified core) means about every real point.

`tensor_engine/solve.py` maximises the exponents lexicographically: for each variable in order, a linear
program `max x_t s.t. A x ≤ b` with the pinned variables and every earlier variable fixed at their solved
values. A `Certificate` records one such lexicographic solve (one scaling axis of one derivation): the rows,
the pinned variables, the solved point `x*` and, per step, the target variable and dual multipliers `y ≥ 0`
(one per row in their support). `check` verifies, in exact arithmetic, that `x*` satisfies every row and that
each step's duals bound its target by `x*_t` (weak LP duality). The soundness theorem
(`lp_certificate_identity_holds`, Proofs/Solver.lean) turns `check c = true` into `LexMax`: `x*` is feasible
and lexicographically maximal over the reals. `envelopeOk` checks an envelope rule (min / max of power laws,
`solve._couplings`) against the certified optima (`envelope_certificate_identity_holds`). -/
import Mathlib.Basic.Real.Basic
import TensorEngine.Core.Solver

namespace TensorEngine.Solver

/-- Value of a form at a point over the reals. -/
def evalR (f : Form) (x : Nat → ℝ) : ℝ := (f.map fun e => (e.2 : ℝ) * x e.1).sum

/-- Every row holds at `x`. -/
def Feasible (rows : List Row) (x : Nat → ℝ) : Prop := ∀ r ∈ rows, evalR r.form x ≤ (r.bound : ℝ)

/-- `x*` satisfies every row, and for each `k`, `x*` maximises `order[k]` over all real points that satisfy
every row and agree with `x*` on the `pins` and on `order[0 .. k-1]`: lexicographic maximality. -/
def LexMax (rows : List Row) (pins order : List Nat) (xstar : Nat → ℝ) : Prop :=
  Feasible rows xstar ∧
    ∀ (k : Nat) (hk : k < order.length) (x : Nat → ℝ), Feasible rows x →
      (∀ j ∈ pins ++ order.take k, x j = xstar j) → x order[k] ≤ xstar order[k]


/-- The feasible union represented by a pruning state, under its base LP rows. -/
def PruningFeasible (rows : List Row) (state : List PruningDesideratum) (x : Nat → ℝ) : Prop :=
  Feasible rows x ∧ ∀ d ∈ state, ∃ r ∈ d, evalR r.form x ≤ (r.bound : ℝ)

/-- Two pruning states represent the same feasible union under the base LP rows. -/
def PruningEquivalent (rows : List Row) (before after : List PruningDesideratum) : Prop :=
  ∀ x, PruningFeasible rows before x ↔ PruningFeasible rows after x

/-- Some alternative of every disjunction holds at a real point. -/
def DisjOk (ds : List (List Row)) (x : Nat → ℝ) : Prop :=
  ∀ d ∈ ds, ∃ r ∈ d, evalR r.form x ≤ (r.bound : ℝ)

/-! `SearchFeasible` is the real semantics of the retained rows, disjunctions, and pins; `SearchSound` states
infeasibility or lexicographic maximality. -/
def SearchFeasible (s : SearchCertificate) (x : Nat → ℝ) : Prop :=
  Feasible s.rows x ∧ DisjOk s.disjunctions x ∧
    ∀ p ∈ s.pinValues, x p.1 = (p.2 : ℝ)

def LexLEReal : List Nat → (Nat → ℝ) → (Nat → ℝ) → Prop
  | [], _, _ => True
  | i :: order, x, y => x i < y i ∨ (x i = y i ∧ LexLEReal order x y)

def SearchSound (s : SearchCertificate) : Prop :=
  match s.result with
  | none => ∀ x, ¬SearchFeasible s x
  | some result =>
      SearchFeasible s (fun i => ((result.getD i 0 : Rat) : ℝ)) ∧
        ∀ x, SearchFeasible s x → LexLEReal s.objectives x (fun i => ((result.getD i 0 : Rat) : ℝ))

def FeasibleS (u : Uniqueness) (x : Nat → ℝ) : Prop := Feasible u.lp.rows x ∧ DisjOk u.disjunctions x

/-- `y` is a lexicographic maximum over `S` for `order`, the variables `fixed` held at `y`'s values. -/
def LexMaxS (u : Uniqueness) (fixed order : List Nat) (y : Nat → ℝ) : Prop :=
  FeasibleS u y ∧ ∀ (k : Nat) (hk : k < order.length) (x : Nat → ℝ), FeasibleS u x →
    (∀ j ∈ fixed ++ order.take k, x j = y j) → x order[k] ≤ y order[k]

/-- A gauge direction as a real point. -/
def dirR (g : Gauge) (j : Nat) : ℝ := ((pointAt g.dir j : ℚ) : ℝ)

/-- `x` moved along the directions of the pairs `(c, g)`: `x + Σ c g`. -/
def orbitFrom (x : Nat → ℝ) : List (ℝ × Gauge) → Nat → ℝ
  | [], j => x j
  | (c, g) :: rest, j => orbitFrom x rest j + c * dirR g j

/-- `x*` moved along nonnegative multiples `cs` of the gauge directions (the i-th multiple moves along the i-th). -/
def Uniqueness.orbit (u : Uniqueness) (cs : List ℝ) (j : Nat) : ℝ :=
  orbitFrom (fun i => ((u.lp.at i : ℚ) : ℝ)) (cs.zip u.gauge) j

/-- What `uniqueOk` certifies (over the reals; `xs` is `x*`). -/
def Uniqueness.Sound (u : Uniqueness) : Prop :=
  let xs : Nat → ℝ := fun i => ((u.lp.at i : ℚ) : ℝ)
  -- the engine's point is the lexicographic maximum over S in its order (S: the rows and the desiderata, a union where a
  -- desideratum has several alternatives), and satisfies the desiderata
  LexMaxS u u.lp.pins u.lp.order xs ∧ DisjOk u.disjunctions xs ∧
  -- every bound: over the points of S agreeing with x* on the pins and `extra`, the form is at most its value at x*
  (∀ b ∈ u.bounds, ∀ x : Nat → ℝ, FeasibleS u x → (∀ j ∈ u.lp.pins ++ b.extra, x j = xs j) →
      evalR b.form x ≤ evalR b.form xs) ∧
  -- every objective has such a bound with no extra fixing or with the pivots before it fixed
  (∀ t ∈ u.lp.order, ∃ b ∈ u.bounds, b.form = [(t, 1)] ∧
      (b.extra = [] ∨ b.extra = u.pivots.take (u.pivots.idxOf t))) ∧
  (∀ p ∈ u.pivots, p ∈ u.lp.order) ∧
  -- every pivot is moved by a symmetry, determined from below too, or a trade-off
  (∀ p ∈ u.pivots, (∃ g ∈ u.gauge, g.pivot = p) ∨
      (∃ b ∈ u.bounds, b.form = [(p, -1)] ∧ b.extra = u.pivots.take (u.pivots.idxOf p)) ∨
      (∃ w ∈ u.tradeoffs, w.pivot = p)) ∧
  -- a symmetry: moving along it stays in S, with the pins and the other pivots fixed and its pivot lowered; every row
  -- of two or more variables that is not frozen keeps its slack exactly
  (∀ g ∈ u.gauge, (∀ t : ℝ, 0 ≤ t → FeasibleS u (fun i => xs i + t * ((pointAt g.dir i : ℚ) : ℝ))) ∧
      (∀ t : ℝ, 0 ≤ t → ∀ j ∈ u.lp.pins ++ u.pivots, j ≠ g.pivot → xs j + t * ((pointAt g.dir j : ℚ) : ℝ) = xs j) ∧
      pointAt g.dir g.pivot < 0 ∧ (∃ i ∈ u.lp.order, 0 < pointAt g.dir i) ∧ (∀ j ∈ u.lp.loss, pointAt g.dir j = 0) ∧
      (∀ i < u.lp.rows.length, 2 ≤ (row u.lp.rows i).form.length → i ∉ u.lp.frozen →
        evalR (row u.lp.rows i).form (fun j => ((pointAt g.dir j : ℚ) : ℝ)) = 0)) ∧
  -- a trade-off: a point of S agreeing with x* on the pins and the other pivots, raising its partner and lowering its
  -- pivot; so every order maximising the partner first (with only the pins fixed) ends above x*
  (∀ w ∈ u.tradeoffs,
      (∃ y : Nat → ℝ, FeasibleS u y ∧ (∀ j ∈ u.lp.pins ++ u.pivots.filter (· ≠ w.pivot), y j = xs j) ∧
        xs w.partner < y w.partner ∧ y w.pivot < xs w.pivot) ∧
      (∀ (rest : List Nat) (z : Nat → ℝ), LexMaxS u u.lp.pins (w.partner :: rest) z →
        (∀ j ∈ u.lp.pins, z j = xs j) → xs w.partner < z w.partner)) ∧
  -- each face bound holds over the lexicographic optimal face
  (∀ b ∈ u.face, ∀ x : Nat → ℝ, Feasible u.lp.rows x → (∀ j ∈ u.lp.pins ++ u.lp.order, x j = xs j) →
      evalR b.form x ≤ evalR b.form xs) ∧
  -- fixed-pivot corollary: every priority order over the other objectives has x*
  -- as its lexicographic maximum over S, and every lexicographic maximum agreeing with x* there has x*'s values
  (∀ order : List Nat, (∀ t ∈ order, t ∈ u.lp.order ∧ t ∉ u.pivots) →
      LexMaxS u (u.lp.pins ++ u.pivots) order xs ∧
        ∀ y : Nat → ℝ, LexMaxS u (u.lp.pins ++ u.pivots) order y → (∀ j ∈ u.lp.pins ++ u.pivots, y j = xs j) →
          ∀ t ∈ order, y t = xs t) ∧
  -- the gauge orbit: x* moved along nonnegative multiples of all the directions together stays in S, keeps the pins and the
  -- tensors the loss reads, and keeps the slack of every row of two or more variables that is not frozen exactly
  (∀ cs : List ℝ, (∀ c ∈ cs, 0 ≤ c) → FeasibleS u (u.orbit cs) ∧
      (∀ j ∈ u.lp.pins ++ u.lp.loss, u.orbit cs j = xs j) ∧
      (∀ i < u.lp.rows.length, 2 ≤ (row u.lp.rows i).form.length → i ∉ u.lp.frozen →
        evalR (row u.lp.rows i).form (u.orbit cs) = evalR (row u.lp.rows i).form xs)) ∧
  -- the gauge is fixed by maximising the pivots first: any priority order that lists the pivots first, in the engine's
  -- relative order, and then objectives in any order (every objective somewhere), has x* as its lexicographic maximum
  -- over S, and every lexicographic maximum over S of such an order has x*'s values on every objective
  (∀ rest : List Nat, (∀ t ∈ rest, t ∈ u.lp.order) → (∀ t ∈ u.lp.order, t ∈ u.pivots ∨ t ∈ rest) →
      ∀ y : Nat → ℝ, LexMaxS u u.lp.pins (u.pivots ++ rest) y → (∀ j ∈ u.lp.pins, y j = xs j) →
        ∀ t ∈ u.lp.order, y t = xs t)

/-! ### Negative controls of the checkers

`max x₀` then `max x₁` over `x₀ ≤ 1`, `x₀ + x₁ ≤ 2` (no pins): `x* = (1, 1)`. The checker of a certificate accepts it, and
rejects each way of making the data wrong. Two small solves for the uniqueness checker: one with a gauge (a chain
`x₀ ≤ 0`, `x₀ + x₁ ≤ 0`: `x₁` is unbounded alone, but not once the pivot `x₀` is fixed) and one that needs a case split
(`x₀ ≤ 0`, `x₀ + x₁ ≤ 0`, and `x₀ ≥ 0` or `x₁ ≤ 0`: `x₁` is at most 0 in each case). (The generated files hold only the
data of their derivations; the controls are run here once, on the generic checkers.) -/

namespace Controls

def pruningLp : Certificate where
  names := ["x", "y"]
  rows := [⟨[(0, 1)], 0⟩]
  baseRowCount := 1
  pins := []
  point := [0, 0]
  steps := []

def pruningBaseRows : List Row := [⟨[(0, 1)], 0⟩]

def pruningTrace : PruningTrace where
  before := [[⟨[(0, 1)], 0⟩, ⟨[(0, 1)], 0⟩]]
  after := []
  steps := [.duplicate 0 0 1, .always 0 0 [(0, 1)]]

theorem accepts_pruning_trace : pruningCheck pruningBaseRows pruningLp pruningTrace = true := by decide +kernel

theorem rejects_pruning_omitted_step :
    pruningCheck pruningBaseRows pruningLp { pruningTrace with steps := pruningTrace.steps.take 1 } = false := by decide +kernel

theorem rejects_pruning_wrong_position :
    pruningCheck pruningBaseRows pruningLp { pruningTrace with steps := [.duplicate 1 0 1, .always 0 0 [(0, 1)]] } = false := by
  decide +kernel

def retargetedPruningTrace : PruningTrace where
  before := [[⟨[(0, 1)], 0⟩, ⟨[(1, 1)], 0⟩]]
  after := [[⟨[(1, 1)], 0⟩]]
  steps := [.alternative 0 0 1 [(0, 1)]]

theorem rejects_pruning_retargeted : pruningCheck pruningBaseRows pruningLp retargetedPruningTrace = false := by decide +kernel

theorem rejects_pruning_foreign_lp :
    pruningCheck pruningBaseRows { pruningLp with rows := [⟨[(1, 1)], 0⟩] } pruningTrace = false := by decide +kernel

def selectedRowLp : Certificate :=
  { pruningLp with rows := [⟨[(0, 1)], 0⟩, ⟨[(1, 1)], 0⟩], baseRowCount := 2 }

def selectedRowTrace : PruningTrace where
  before := [[⟨[(1, 1)], 0⟩]]
  after := []
  steps := [.always 0 0 [(1, 1)]]

/-- A claimed two-row prefix cannot enlarge the independently supplied one-row base assumptions. -/
theorem rejects_pruning_enlarged_base_prefix :
    selectedRowLp.rows.length = 2 ∧ selectedRowLp.baseRowCount = 2 ∧ pruningBaseRows.length = 1 ∧
      pruningCheck pruningBaseRows selectedRowLp selectedRowTrace = false := by
  decide +kernel

theorem rejects_pruning_wrong_dual :
    pruningCheck pruningBaseRows pruningLp { pruningTrace with steps := [.duplicate 0 0 1, .always 0 0 []] } = false := by
  decide +kernel

theorem rejects_pruning_wrong_final_state :
    pruningCheck pruningBaseRows pruningLp { pruningTrace with after := pruningTrace.before } = false := by decide +kernel

/-- The certificate: `x₀ ≤ 1` bounds `x₀` by its dual `y = (1)`; then `x₀ + x₁ ≤ 2`, with `x₀` fixed, bounds `x₁`. -/
def lp : Certificate where
  names := ["x0", "x1"]
  rows := [⟨[(0, 1)], 1⟩, ⟨[(0, 1), (1, 1)], 2⟩]
  baseRowCount := 2
  pins := []
  point := [1, 1]
  steps := [⟨0, [(0, 1)]⟩, ⟨1, [(1, 1)]⟩]

theorem accepts_certificate : check lp = true := by decide +kernel

/-- Raising `x*` makes it violate a row. -/
theorem rejects_raised : check { lp with point := lp.point.set 1 (5/4) } = false := by decide +kernel

/-- Lowering `x*` leaves the step's dual bound above it (not the maximum). -/
theorem rejects_lowered : check { lp with point := lp.point.set 1 (3/4) } = false := by decide +kernel

/-- The chain `x₀ ≤ 0`, `x₀ + x₁ ≤ 0`, `x* = (0, 0)`. -/
def chain : Certificate where
  names := ["x0", "x1"]
  rows := [⟨[(0, 1)], 0⟩, ⟨[(0, 1), (1, 1)], 0⟩]
  baseRowCount := 2
  pins := []
  point := [0, 0]
  steps := [⟨0, [(0, 1)]⟩, ⟨1, [(1, 1)]⟩]

/-- `x₀` is at its maximum alone; `x₁` only once `x₀` is fixed, which a gauge direction `(-1, 1)` frees: `x₀` is the
pivot. -/
def gauged : Uniqueness where
  lp := chain
  disjunctions := []
  lex := [⟨[(0, 1)], [], .leaf [(0, 1)]⟩, ⟨[(1, 1)], [0], .leaf [(1, 1)]⟩]
  pivots := [0]
  bounds := [⟨[(0, 1)], [], .leaf [(0, 1)]⟩, ⟨[(1, 1)], [0], .leaf [(1, 1)]⟩]
  gauge := [⟨0, dense 2 [(0, -1), (1, 1)]⟩]
  tradeoffs := []
  face := []

theorem accepts_gauge : uniqueOk gauged = true := by decide +kernel

/-- Without the pivot fixed, `x₁` is unbounded: the multipliers leave a free coefficient on `x₀`. -/
theorem rejects_unfixed_bound :
    uniqueOk { gauged with bounds := ⟨[(0, 1)], [], .leaf [(0, 1)]⟩ :: ⟨[(1, 1)], [], .leaf [(1, 1)]⟩ :: [] } = false := by
  decide +kernel

/-- A direction that lowers `x₀` but does not move `x₁` changes the slack of `x₀ + x₁ ≤ 0`: not a symmetry. -/
theorem rejects_non_symmetry :
    uniqueOk { gauged with gauge := [⟨0, dense 2 [(0, -1)]⟩] } = false := by decide +kernel

/-- A pivot that nothing explains. -/
theorem rejects_unexplained_pivot : uniqueOk { gauged with gauge := [] } = false := by decide +kernel

/-- An objective without a bound. -/
theorem rejects_missing_bound : uniqueOk { gauged with bounds := gauged.bounds.take 1 } = false := by decide +kernel

/-- `x₁` at most 0 needs a case split: `x₀ ≥ 0` (then `x₀ = 0`) or `x₁ ≤ 0`. -/
def split : Uniqueness where
  lp := chain
  disjunctions := [[⟨[(0, -1)], 0⟩, ⟨[(1, 1)], 0⟩]]
  lex := [⟨[(0, 1)], [], .leaf [(0, 1)]⟩, ⟨[(1, 1)], [0], .leaf [(1, 1)]⟩]
  pivots := []
  bounds := [⟨[(0, 1)], [], .leaf [(0, 1)]⟩,
    ⟨[(1, 1)], [], .split 0 [.leaf [(1, 1), (2, 1)], .leaf [(2, 1)]]⟩]
  gauge := []
  tradeoffs := []
  face := []

theorem accepts_split : uniqueOk split = true := by decide +kernel

/-- A split that leaves an alternative uncovered. -/
theorem rejects_missing_case :
    uniqueOk { split with bounds := [⟨[(0, 1)], [], .leaf [(0, 1)]⟩,
      ⟨[(1, 1)], [], .split 0 [.leaf [(1, 1), (2, 1)]]⟩] } = false := by decide +kernel

/-- Multipliers of the wrong case. -/
theorem rejects_wrong_case :
    uniqueOk { split with bounds := [⟨[(0, 1)], [], .leaf [(0, 1)]⟩,
      ⟨[(1, 1)], [], .split 0 [.leaf [(2, 1)], .leaf [(1, 1), (2, 1)]]⟩] } = false := by decide +kernel

/-- `x₀ ≤ 1`, `x₀ + x₁ ≤ 2` and (`x₀ ≤ 0` or `x₁ ≤ 0`), the order `x₀, x₁`: the rows alone are maximised by `(1, 1)`, which
violates the desideratum, so the maximum over the union is `x* = (1, 0)` (the piece `x₁ ≤ 0`), which is not the maximum of the
rows: its steps' multipliers are empty. The maximality of `x₁` given `x₀ = 1` is a case split (the case `x₀ ≤ 0` is empty).
Lowering `x₀` to 0 lets `x₁` rise to 2 (the piece `x₀ ≤ 0`): a trade-off, so `x₀` is a pivot that is a choice. -/
def branched : Uniqueness where
  lp :=
    { names := ["x0", "x1"]
      rows := [⟨[(0, 1)], 1⟩, ⟨[(0, 1), (1, 1)], 2⟩]
      baseRowCount := 2
      pins := []
      point := [1, 0]
      steps := [⟨0, []⟩, ⟨1, []⟩] }
  disjunctions := [[⟨[(0, 1)], 0⟩, ⟨[(1, 1)], 0⟩]]
  lex := [⟨[(0, 1)], [], .leaf [(0, 1)]⟩, ⟨[(1, 1)], [0], .split 0 [.empty [(2, 1)], .leaf [(2, 1)]]⟩]
  pivots := [0]
  bounds := [⟨[(0, 1)], [], .leaf [(0, 1)]⟩, ⟨[(1, 1)], [0], .split 0 [.empty [(2, 1)], .leaf [(2, 1)]]⟩]
  gauge := []
  tradeoffs := [⟨0, 1, dense 2 [(1, 2)]⟩]
  face := []

theorem accepts_branched : uniqueOk branched = true := by decide +kernel

/-- The rows alone do not certify it. -/
theorem check_rejects_branched : check branched.lp = false := by decide +kernel

/-- A case split that does not cover the alternative `x₁ ≤ 0`. -/
theorem rejects_branched_missing_case :
    uniqueOk { branched with lex := [⟨[(0, 1)], [], .leaf [(0, 1)]⟩,
      ⟨[(1, 1)], [0], .split 0 [.empty [(2, 1)]]⟩] } = false := by decide +kernel

/-- A maximality bound with no split: the rows allow `x₁ = 1` once `x₀ = 1`, so no multipliers prove `x₁ ≤ 0`. -/
theorem rejects_branched_without_the_split :
    uniqueOk { branched with lex := [⟨[(0, 1)], [], .leaf [(0, 1)]⟩,
      ⟨[(1, 1)], [0], .leaf [(1, 0), (1, 1)]⟩] } = false := by decide +kernel

/-- A maximality bound that is not the bound of the objective given the earlier ones. -/
theorem rejects_wrong_lex_fixing :
    uniqueOk { gauged with lex := [⟨[(0, 1)], [], .leaf [(0, 1)]⟩, ⟨[(1, 1)], [], .leaf [(1, 1)]⟩] } = false := by
  decide +kernel

/-- A missing maximality bound. -/
theorem rejects_missing_lex : uniqueOk { gauged with lex := gauged.lex.take 1 } = false := by decide +kernel

/-- A point that is not the maximum: `x₁ = 0` is raised by lowering `x₀`, and `x₀ = -1` is not the lexicographic maximum
(the multipliers prove no such bound). -/
theorem rejects_non_maximum :
    uniqueOk { gauged with lp := { chain with point := [-1, 1] } } = false := by decide +kernel

/-- `x*` as a trade-off point does not raise its partner. -/
theorem rejects_self_tradeoff :
    uniqueOk { gauged with tradeoffs := [⟨0, 1, chain.point⟩] } = false := by decide +kernel

/- The search root pins `p = 1`.  These adversarial leaves instead carry `p = 0`; checking only their pin
indices would let a certificate for a different LP request pass. -/
def wrongPinnedFeasibleSearch : SearchCertificate where
  rows := [⟨[(0, 1), (1, -1)], 0⟩]
  pins := [1]
  pinValues := [(1, 1)]
  objectives := [0]
  disjunctions := []
  tree := .leaf {
    names := ["x", "p"]
    rows := [⟨[(0, 1), (1, -1)], 0⟩]
    baseRowCount := 1
    pins := [1]
    point := [0, 0]
    steps := [⟨0, [(0, 1)]⟩] }
  result := some [0, 1]

theorem rejects_feasible_leaf_with_wrong_pin : searchCheck wrongPinnedFeasibleSearch = false := by decide +kernel

def wrongPinnedInfeasibleSearch : SearchCertificate where
  rows := [⟨[(1, 1)], -1⟩]
  pins := [1]
  pinValues := [(1, 1)]
  objectives := [0]
  disjunctions := []
  tree := .leaf {
    names := ["x", "p"]
    rows := [⟨[(1, 1)], -1⟩]
    baseRowCount := 1
    pins := [1]
    point := [0, 0]
    steps := []
    infeasible := [(0, 1)] }
  result := none

theorem rejects_infeasible_leaf_with_wrong_pin : searchCheck wrongPinnedInfeasibleSearch = false := by decide +kernel

/- Two shifted disjunctions, `x ≤ 0 ∨ y ≤ 0` and `x ≤ 1/2 ∨ y ≤ 1/2`, over the unit box: one split on the pair covers
their union with two cases (`x ≤ 0, x ≤ 1/2` and `y ≤ 0, y ≤ 1/2`), not four. -/
def mergedLeaf0 : Certificate where
  names := ["x", "y"]
  baseRowCount := 4
  rows := [⟨[(0, 1)], 1⟩, ⟨[(1, 1)], 1⟩, ⟨[(0, -1)], 0⟩, ⟨[(1, -1)], 0⟩, ⟨[(0, 1)], 0⟩, ⟨[(0, 1)], 1/2⟩]
  pins := []
  point := [0, 1]
  steps := [⟨0, [(4, 1)]⟩, ⟨1, [(1, 1)]⟩]

def mergedLeaf1 : Certificate where
  names := ["x", "y"]
  baseRowCount := 4
  rows := [⟨[(0, 1)], 1⟩, ⟨[(1, 1)], 1⟩, ⟨[(0, -1)], 0⟩, ⟨[(1, -1)], 0⟩, ⟨[(1, 1)], 0⟩, ⟨[(1, 1)], 1/2⟩]
  pins := []
  point := [1, 0]
  steps := [⟨0, [(0, 1)]⟩, ⟨1, [(4, 1)]⟩]

def mergedSearch : SearchCertificate where
  rows := [⟨[(0, 1)], 1⟩, ⟨[(1, 1)], 1⟩, ⟨[(0, -1)], 0⟩, ⟨[(1, -1)], 0⟩]
  pins := []
  pinValues := []
  objectives := [0, 1]
  disjunctions := [[⟨[(0, 1)], 0⟩, ⟨[(1, 1)], 0⟩], [⟨[(0, 1)], 1/2⟩, ⟨[(1, 1)], 1/2⟩]]
  tree := .split [0, 1] [.leaf mergedLeaf0, .leaf mergedLeaf1]
  result := some [1, 0]

theorem accepts_merged_split : searchCheck mergedSearch = true := by decide +kernel

/- `x ≤ 0 ∨ y ≤ 0` and `x + y ≤ 1/2 ∨ 2y ≤ 1/2` over the unit box: the `k`-th alternatives differ by the
nonconstant row `y ≤ 1/2` (`clean` cancels `x`), so one split on the pair is exhaustive. -/
def formShiftLeaf0 : Certificate where
  names := ["x", "y"]
  baseRowCount := 4
  rows := mergedSearch.rows ++ [⟨[(0, 1)], 0⟩, ⟨[(0, 1), (1, 1)], 1/2⟩]
  pins := []
  point := [0, 1/2]
  steps := [⟨0, [(4, 1)]⟩, ⟨1, [(5, 1)]⟩]

def formShiftLeaf1 : Certificate where
  names := ["x", "y"]
  baseRowCount := 4
  rows := mergedSearch.rows ++ [⟨[(1, 1)], 0⟩, ⟨[(1, 2)], 1/2⟩]
  pins := []
  point := [1, 0]
  steps := [⟨0, [(0, 1)]⟩, ⟨1, [(4, 1)]⟩]

def formShiftSearch : SearchCertificate where
  rows := mergedSearch.rows
  pins := []
  pinValues := []
  objectives := [0, 1]
  disjunctions := [[⟨[(0, 1)], 0⟩, ⟨[(1, 1)], 0⟩], [⟨[(0, 1), (1, 1)], 1/2⟩, ⟨[(1, 2)], 1/2⟩]]
  tree := .split [0, 1] [.leaf formShiftLeaf0, .leaf formShiftLeaf1]
  result := some [1, 0]

theorem accepts_form_shifted_split : searchCheck formShiftSearch = true := by decide +kernel

/- `x ≤ 0 ∨ y ≤ 0` and `y ≤ 1/2 ∨ x ≤ 1/2` are not one shift apart: `(0, 1)` holds both with no common case.  A
split on the pair with consistent leaves claims max `y` is `1/2`; only `shiftedOk` rejects it. -/
def unshiftedLeaf0 : Certificate where
  names := ["x", "y"]
  baseRowCount := 4
  rows := mergedSearch.rows ++ [⟨[(0, 1)], 0⟩, ⟨[(1, 1)], 1/2⟩]
  pins := []
  point := [0, 1/2]
  steps := [⟨1, [(5, 1)]⟩, ⟨0, [(4, 1)]⟩]

def unshiftedLeaf1 : Certificate where
  names := ["x", "y"]
  baseRowCount := 4
  rows := mergedSearch.rows ++ [⟨[(1, 1)], 0⟩, ⟨[(0, 1)], 1/2⟩]
  pins := []
  point := [1/2, 0]
  steps := [⟨1, [(4, 1)]⟩, ⟨0, [(5, 1)]⟩]

def unshiftedSearch : SearchCertificate where
  rows := mergedSearch.rows
  pins := []
  pinValues := []
  objectives := [1, 0]
  disjunctions := [[⟨[(0, 1)], 0⟩, ⟨[(1, 1)], 0⟩], [⟨[(1, 1)], 1/2⟩, ⟨[(0, 1)], 1/2⟩]]
  tree := .split [0, 1] [.leaf unshiftedLeaf0, .leaf unshiftedLeaf1]
  result := some [0, 1/2]

/-- `searchCheck` on a one-split tree with the split's `shiftedOk` conjunct dropped. -/
def searchCheckUnshifted (s : SearchCertificate) : Bool :=
  match s.tree, s.result with
  | .split group children, some result =>
      s.pins == s.pinValues.map (·.1) && group.all (List.range s.disjunctions.length).contains &&
        children.length == (s.disjunctions.getD (group.headD 0) []).length &&
        (List.range children.length).all (fun k => match children[k]? with
          | some child => searchTreeOk s.disjunctions s.pins s.pinValues s.objectives 1 s.rows.length []
              (s.rows ++ group.map (altRow s.disjunctions · k)) child
          | none => false) &&
        s.rows.all (searchHoldsAt · (result.getD · 0)) && searchDisjOk s.disjunctions (result.getD · 0) &&
        s.pinValues.all (fun p => result.getD p.1 0 == p.2) && leavesLE s.objectives (result.getD · 0) 2 s.tree
  | _, _ => false

/-- The control is meaningful: the forged search passes every other conjunct, so the checker is unsound without
`shiftedOk`. -/
theorem unshifted_search_passes_all_but_shiftedOk : searchCheckUnshifted unshiftedSearch = true := by decide +kernel

/-- Only `shiftedOk` rejects the wrong claim of `unshiftedSearch`: `searchCheck` is unsound without it. -/
theorem rejects_merged_split_of_unshifted_disjunctions : searchCheck unshiftedSearch = false := by decide +kernel

/- A split listing `x ≤ 0 ∨ y ≤ 0` twice, with leaves for the repeated rows: sound, but `shiftedOk` asks for no
repeats. -/
def repeatedLeaf0 : Certificate where
  names := ["x", "y"]
  baseRowCount := 4
  rows := mergedSearch.rows ++ [⟨[(0, 1)], 0⟩, ⟨[(0, 1)], 0⟩]
  pins := []
  point := [0, 1]
  steps := [⟨0, [(4, 1)]⟩, ⟨1, [(1, 1)]⟩]

def repeatedLeaf1 : Certificate where
  names := ["x", "y"]
  baseRowCount := 4
  rows := mergedSearch.rows ++ [⟨[(1, 1)], 0⟩, ⟨[(1, 1)], 0⟩]
  pins := []
  point := [1, 0]
  steps := [⟨0, [(0, 1)]⟩, ⟨1, [(4, 1)]⟩]

def repeatedSearch : SearchCertificate where
  rows := mergedSearch.rows
  pins := []
  pinValues := []
  objectives := [0, 1]
  disjunctions := [[⟨[(0, 1)], 0⟩, ⟨[(1, 1)], 0⟩]]
  tree := .split [0, 0] [.leaf repeatedLeaf0, .leaf repeatedLeaf1]
  result := some [1, 0]

theorem repeated_search_passes_all_but_shiftedOk : searchCheckUnshifted repeatedSearch = true := by decide +kernel

theorem rejects_repeated_split_member : searchCheck repeatedSearch = false := by decide +kernel

end Controls

end TensorEngine.Solver
