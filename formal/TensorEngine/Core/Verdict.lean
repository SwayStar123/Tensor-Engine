/- A coefficient's verdict from a derivation certificate's LP (`Core/Chain.lean` reports it): the LP with each rejected
   row masked to `0 ≤ 0`, restricted to the coefficient's step and the steps it reads, must check; a step's bound is
   its duals over the rows or a case-split proof over the desiderata's alternatives (`Cert.proofs`). Soundness:
   `Proofs/Core/Verdict.lean`. Lean core only. -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Cert

open TensorEngine.Solver

/-- Step `j`'s proof, if it carries one in place of duals. -/
def Cert.proofAt (c : Cert) (j : Nat) : Option Proof := c.proofs.lookup j

/-- The rows reached at each leaf of a proof (the rows grown by the alternatives its splits chose) and the leaf's
multipliers. -/
def _root_.TensorEngine.Solver.Proof.leaves (ds : List (List Row)) : Nat → List Row → Proof → List (List Row × List (Nat × Rat))
  | 0, _, _ => []
  | _ + 1, rows, .leaf dual => [(rows, dual)]
  | _ + 1, rows, .empty dual => [(rows, dual)]
  | fuel + 1, rows, .split d children =>
    ((ds.getD d []).zip children).flatMap fun (alt, child) => child.leaves ds fuel (rows ++ [alt])

/-- The disjunctions a proof splits on. -/
def _root_.TensorEngine.Solver.Proof.used : Nat → Proof → List Nat
  | 0, _ => []
  | _ + 1, .leaf _ => []
  | _ + 1, .empty _ => []
  | fuel + 1, .split d children => d :: children.flatMap (·.used fuel)

/-- The rows and multipliers at each leaf of step `j`'s bound: its duals, or its proof's. -/
def Cert.leaves (c : Cert) (ds : List (List Row)) (j : Nat) : List (List Row × List (Nat × Rat)) :=
  match c.proofAt j with
  | some p => p.leaves ds (ds.length + 2) c.lp.rows
  | Option.none => ((c.lp.steps[j]?).map fun s => [(c.lp.rows, s.dual)]).getD []

/-- The variables a leaf's multiplier combination has a nonzero coefficient on. -/
def Cert.stepVars (c : Cert) (ds : List (List Row)) (j : Nat) : List Nat :=
  (c.leaves ds j).flatMap fun (rows, dual) => (clean (combine rows dual)).map (·.1)

/-- The rows (by index; the alternatives a split added come after the listed ones) a step's multipliers weigh. -/
def Cert.stepRows (c : Cert) (ds : List (List Row)) (j : Nat) : List Nat :=
  (c.leaves ds j).flatMap fun (_, dual) => dual.filterMap fun (i, y) => if y != 0 then some i else Option.none

/-- The steps whose targets step `j` reads (a nonzero coefficient on a fixed variable). -/
def reads (c : Cert) (ds : List (List Row)) (j : Nat) : List Nat :=
  match c.lp.steps[j]? with
  | some s => ((c.stepVars ds j).filter (· != s.target)).filterMap c.lp.order.idxOf?
  | Option.none => []

partial def reach (c : Cert) (ds : List (List Row)) (todo seen : List Nat) : List Nat :=
  match todo with
  | [] => seen
  | j :: rest => if seen.contains j then reach c ds rest seen else reach c ds (reads c ds j ++ rest) (j :: seen)

/-- Step `k` and the steps it reads, transitively (their indices, ascending). -/
def closure (c : Cert) (ds : List (List Row)) (k : Nat) : List Nat := (reach c ds [k] []).mergeSort (· ≤ ·)

/-- The rows with each rejected one replaced by `0 ≤ 0`. -/
def masked (rows : List Row) (errors : List (Option Rejection)) : List Row :=
  (rows.zip errors).map fun (r, e) => if e.isSome then ⟨[], 0⟩ else r

/-- The pins with a nonzero coefficient in a multiplier combination in the closure. -/
def pinReads (c : Cert) (ds : List (List Row)) (k : Nat) : List Nat :=
  c.lp.pins.filter ((closure c ds k).flatMap (c.stepVars ds)).contains

/-- The closure's steps, each with its proof. -/
def closureSteps (c : Cert) (ds : List (List Row)) (k : Nat) : List (Step × Option Proof) :=
  (closure c ds k).filterMap fun j => (c.lp.steps[j]?).map fun s => (s, c.proofAt j)

/-- Coefficient `k`'s LP: the masked rows, the steps in the closure and exactly the pins they read. -/
def sub (c : Cert) (ds : List (List Row)) (rows : List Row) (k : Nat) : Certificate :=
  { c.lp with rows, pins := pinReads c ds k, steps := (closureSteps c ds k).map (·.1) }

/-- Every step, with the pins and the earlier targets fixed: its duals check, or its proof bounds its target by `x*`
over the points of the rows and the disjunctions `ds`. -/
def stepsOkP (ds : List (List Row)) (rows : List Row) (x : Nat → Rat) : List Nat → List (Step × Option Proof) → Bool
  | _, [] => true
  | fixed, (s, p) :: rest =>
    (match p with
      | some proof => proofOk ds x fixed [(s.target, 1)] (ds.length + 2) rows proof
      | Option.none => stepOk rows fixed x s) &&
      stepsOkP ds rows x (fixed ++ [s.target]) rest

/-- `check`, each step by its duals or its proof. -/
def checkP (ds : List (List Row)) (lp : Certificate) (steps : List (Step × Option Proof)) : Bool :=
  check { lp with steps := [] } && stepsOkP ds lp.rows lp.at lp.pins steps

/-- The first row `x*` violates. -/
def violated (lp : Certificate) : Option Nat :=
  lp.rows.findIdx? fun r => !decide (Solver.eval r.form lp.at ≤ r.bound)

/-- A coefficient needs feasibility, a justification of each pin it reads, a checked masked LP and the recipe. -/
def verdict (c : Cert) (ds : List (List Row)) (errors : List (Option Rejection)) (recipe : Option Rejection)
    (why : Nat → Option Rejection) (k : Nat) : Option Rejection :=
  match violated c.lp with
  | some i => some ⟨"infeasible", s!"x* violates row {i}"⟩
  | Option.none =>
    let lp := sub c ds (masked c.lp.rows errors) k
    match lp.pins.findSome? why with
    | some reason => some reason
    | Option.none =>
      if checkP ds lp (closureSteps c ds k) && (c.lp.steps[k]?).any (fun t => lp.order.contains t.target) then recipe
      else
        let used := ((closure c ds k).flatMap (c.stepRows ds)).mergeSort (· ≤ ·)
        match used.find? (errors.getD · none |>.isSome) with
        | some i => some (((errors.getD i none).getD (.other "")).prefixed s!"row {i}: ")
        | Option.none => some ⟨"LP", "the LP certificate does not check"⟩

end TensorEngine.Core.Cert
