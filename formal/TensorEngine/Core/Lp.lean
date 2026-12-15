/- The solver's LP certificate checker, executable and Mathlib-free: the verified core's (`Core/Verdict.lean`, compiled
   by `tools/build_core.py`) and the kernel's (`Proofs/Solver/Check.lean` states `LexMax` over the reals; the
   `solver` request runs `check` on every derivation's data, `Core/SolverData.lean`). Soundness: `lp_certificate_identity_holds`
   (`Proofs/Solver.lean`). -/

namespace TensorEngine.Solver

/-- A linear form `Σ a_i x_i`, as (variable index, coefficient) entries. -/
abbrev Form := List (Nat × Rat)

/-- One LP row: `form · x ≤ bound`. -/
structure Row where
  form : Form
  bound : Rat
deriving BEq, ReflBEq, LawfulBEq, DecidableEq

/-- One lexicographic step: maximise `target`, certified by dual multipliers (row index, `y_r ≥ 0`). -/
structure Step where
  target : Nat
  dual : List (Nat × Rat)

/-- One lexicographic solve. `point` is `x*` (by variable index; missing entries are 0). Step `k` fixes the
`pins` and the targets of steps `0 .. k-1` at their values in `x*`. `names` documents the variables (the
checker ignores it). -/
structure Certificate where
  names : List String
  rows : List Row
  /-- Claimed prefix length of the base LP assumptions, checked against separately supplied base rows. -/
  baseRowCount : Nat
  pins : List Nat
  point : List Rat
  steps : List Step
  /-- Rows built from the previous solve's exact scales (a norm's input scale): a symmetry of the derivation moves
  them (`gaugeOk` does not ask them to stay exact); `check` ignores this. -/
  frozen : List Nat := []
  /-- The bound variables of the tensors the loss reads: a symmetry of the derivation does not move them. -/
  loss : List Nat := []
  /-- Farkas multipliers for an infeasible leaf of a retained case search. Ordinary LP certificates leave this empty. -/
  infeasible : List (Nat × Rat) := []

/-- `x*` as a function of the variable index. -/
def Certificate.at (c : Certificate) (i : Nat) : Rat := c.point.getD i 0

/-- The variables maximised, in order. -/
def Certificate.order (c : Certificate) : List Nat := c.steps.map (·.target)

/-! ### The checker (exact rational arithmetic; evaluated by the kernel) -/

/-- Value of a form at a rational point. -/
def eval (f : Form) (x : Nat → Rat) : Rat := (f.map fun e => e.2 * x e.1).sum

/-- Add one entry to a form, merging it with an entry of the same index. -/
def addTerm (e : Nat × Rat) : Form → Form
  | [] => [e]
  | d :: f => if d.1 = e.1 then (d.1, d.2 + e.2) :: f else d :: addTerm e f

/-- The form with one entry per index. -/
def normalize (f : Form) : Form := f.foldr addTerm []

/-- Normal form without zero entries (needed when a certificate decomposition cancels a variable). -/
def clean (f : Form) : Form := (normalize f).filter (fun e => e.2 != 0)

/-- Row `r` (a row past the end reads as the valid row `0 ≤ 0`). -/
def row (rows : List Row) (r : Nat) : Row := rows.getD r ⟨[], 0⟩

/-- `Σ_r y_r row_r`, as a (non-normalised) form. -/
def combine (rows : List Row) (dual : List (Nat × Rat)) : Form :=
  dual.flatMap fun d => (row rows d.1).form.map fun e => (e.1, d.2 * e.2)

/-- `Σ_r y_r b_r`. -/
def dualBound (rows : List Row) (dual : List (Nat × Rat)) : Rat :=
  (dual.map fun d => d.2 * (row rows d.1).bound).sum

/-- The step's duals are nonnegative; `Σ y_r row_r - x_target` has zero coefficients off the fixed
variables; and the resulting bound on the target, `Σ y_r b_r - (that form at x*)`, is at most `x*_target`. -/
def stepOk (rows : List Row) (fixed : List Nat) (x : Nat → Rat) (s : Step) : Bool :=
  let f := normalize (combine rows s.dual ++ [(s.target, -1)])
  s.dual.all (fun d => decide (0 ≤ d.2)) &&
    f.all (fun e => fixed.contains e.1 || e.2 == 0) &&
    decide (dualBound rows s.dual - eval f x ≤ x s.target)

/-- Every step, with the pins and the earlier targets fixed. -/
def stepsOk (rows : List Row) (x : Nat → Rat) : List Nat → List Step → Bool
  | _, [] => true
  | fixed, s :: rest => stepOk rows fixed x s && stepsOk rows x (fixed ++ [s.target]) rest

/-- `x*` satisfies every row, and every step is certified. -/
def check (c : Certificate) : Bool :=
  decide (c.baseRowCount ≤ c.rows.length) && c.infeasible.isEmpty &&
    c.rows.all (fun r => decide (eval r.form c.at ≤ r.bound)) && stepsOk c.rows c.at c.pins c.steps

/-! ### Bounds over a union of polyhedra -/

/-- An upper bound on a linear form, certified by dual multipliers (row index, `y_r ≥ 0`). -/
structure Bound where
  form : Form
  dual : List (Nat × Rat)

/-- `Σ y_r row_r - form` vanishes off `fixed`, and the resulting bound on the form is at most its value at `x`. -/
def boundOk (rows : List Row) (fixed : List Nat) (x : Nat → Rat) (b : Bound) : Bool :=
  let f := normalize (combine rows b.dual ++ b.form.map fun e => (e.1, -e.2))
  b.dual.all (fun d => decide (0 ≤ d.2)) &&
    f.all (fun e => fixed.contains e.1 || e.2 == 0) &&
    decide (dualBound rows b.dual - eval f x ≤ eval b.form x)

/-- A bound proof: multipliers over the rows reached so far (`leaf`), an inconsistency of them (`empty`: the case
is impossible), or a case split over the alternatives of a disjunction (`split`: one child per alternative, each with
that alternative's row added). -/
inductive Proof where
  | leaf (dual : List (Nat × Rat))
  | empty (dual : List (Nat × Rat))
  | split (disj : Nat) (children : List Proof)

/-- `Σ y_r row_r` has zero coefficients off `fixed` and its bound is below its value at `x`: no point of the rows
agrees with `x` on `fixed`. -/
def emptyOk (rows : List Row) (fixed : List Nat) (x : Nat → Rat) (dual : List (Nat × Rat)) : Bool :=
  let f := normalize (combine rows dual)
  dual.all (fun d => decide (0 ≤ d.2)) &&
    f.all (fun e => fixed.contains e.1 || e.2 == 0) &&
    decide (dualBound rows dual - eval f x < 0)

/-- The proof bounds ``form`` by its value at `x` over the points of the rows (grown by the alternatives the
splits chose) that agree with `x` on `fixed`, with ``fuel`` levels of splits. -/
def proofOk (ds : List (List Row)) (x : Nat → Rat) (fixed : List Nat) (form : Form) :
    Nat → List Row → Proof → Bool
  | 0, _, _ => false
  | _ + 1, rows, .leaf dual => boundOk rows fixed x ⟨form, dual⟩
  | _ + 1, rows, .empty dual => emptyOk rows fixed x dual
  | fuel + 1, rows, .split d children =>
    match ds[d]? with
    | none => false
    | some alts => children.length == alts.length &&
        (List.range alts.length).all fun i =>
          match alts[i]?, children[i]? with
          | some a, some c => proofOk ds x fixed form fuel (rows ++ [a]) c
          | _, _ => false

end TensorEngine.Solver
