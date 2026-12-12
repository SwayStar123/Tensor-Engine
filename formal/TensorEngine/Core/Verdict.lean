/- A coefficient's verdict from a derivation certificate's LP (`Core/Chain.lean` reports it): the LP with each rejected
   row masked to `0 ≤ 0`, restricted to the coefficient's step and the steps it reads, must check. Soundness:
   `Proofs/Core/Verdict.lean`. Lean core only. -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Cert

open TensorEngine.Solver

/-- The steps whose targets step `j`'s duals read (a nonzero coefficient on a fixed variable). -/
def reads (lp : Certificate) (j : Nat) : List Nat :=
  match lp.steps[j]? with
  | some s => ((normalize (combine lp.rows s.dual)).filter fun e => e.2 != 0 && e.1 != s.target).filterMap
      fun e => lp.order.idxOf? e.1
  | Option.none => []

partial def reach (lp : Certificate) (todo seen : List Nat) : List Nat :=
  match todo with
  | [] => seen
  | j :: rest => if seen.contains j then reach lp rest seen else reach lp (reads lp j ++ rest) (j :: seen)

/-- Step `k` and the steps it reads, transitively (their indices, ascending). -/
def closure (lp : Certificate) (k : Nat) : List Nat := ((reach lp (reads lp k) []).insert k).mergeSort (· ≤ ·)

/-- The rows with each rejected one replaced by `0 ≤ 0`. -/
def masked (rows : List Row) (errors : List (Option Rejection)) : List Row :=
  (rows.zip errors).map fun (r, e) => if e.isSome then ⟨[], 0⟩ else r

/-- The pins with a nonzero coefficient in a dual combination in the closure. -/
def pinReads (c : Cert) (k : Nat) : List Nat :=
  let used := (closure c.lp k).flatMap fun j =>
    match c.lp.steps[j]? with
    | some s => (clean (combine c.lp.rows s.dual)).map (·.1)
    | Option.none => []
  c.lp.pins.filter used.contains

/-- Coefficient `k`'s LP: the masked rows, the steps in the closure and exactly the pins they read. -/
def sub (c : Cert) (rows : List Row) (k : Nat) : Certificate :=
  { c.lp with rows, pins := pinReads c k, steps := (closure c.lp k).filterMap (c.lp.steps[·]?) }

/-- The first row `x*` violates. -/
def violated (lp : Certificate) : Option Nat :=
  lp.rows.findIdx? fun r => !decide (Solver.eval r.form lp.at ≤ r.bound)

/-- A coefficient needs feasibility, a justification of each pin it reads, a checked masked LP and the recipe. -/
def verdict (c : Cert) (errors : List (Option Rejection)) (recipe : Option Rejection)
    (why : Nat → Option Rejection) (k : Nat) : Option Rejection :=
  match violated c.lp with
  | some i => some ⟨"infeasible", s!"x* violates row {i}"⟩
  | Option.none =>
    let lp := sub c (masked c.lp.rows errors) k
    match lp.pins.findSome? why with
    | some reason => some reason
    | Option.none =>
      if check lp && (c.lp.steps[k]?).any (fun t => lp.order.contains t.target) then recipe
      else
        let used := (lp.steps.flatMap (·.dual.map (·.1))).mergeSort (· ≤ ·)
        match used.find? (errors.getD · none |>.isSome) with
        | some i => some (((errors.getD i none).getD (.other "")).prefixed s!"row {i}: ")
        | Option.none => some ⟨"LP", "the LP certificate does not check"⟩

end TensorEngine.Core.Cert
