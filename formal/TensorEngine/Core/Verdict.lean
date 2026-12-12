/- A coefficient's verdict from a derivation certificate's LP (`Core/Cert.lean` reports it): the LP with each rejected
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

/-- Coefficient `k`'s LP: the masked rows, step `k` and the steps it reads, no pins. -/
def sub (c : Cert) (rows : List Row) (k : Nat) : Certificate :=
  { c.lp with rows, pins := [], steps := (closure c.lp k).filterMap (c.lp.steps[·]?) }

/-- The first row `x*` violates. -/
def violated (lp : Certificate) : Option Nat :=
  lp.rows.findIdx? fun r => !decide (Solver.eval r.form lp.at ≤ r.bound)

/-- A pinned variable coefficient `k`'s steps read. -/
def pinRead (c : Cert) (k : Nat) : Option Nat :=
  (closure c.lp k).findSome? fun j => (c.lp.steps[j]?).bind fun s =>
    ((normalize (combine c.lp.rows s.dual)).find? fun e => e.2 != 0 && c.lp.pins.contains e.1).map (·.1)

/-- Why coefficient `k` is not certified (`none`: it is): a row `x*` violates, a pin its steps read, the first
    rejected row its LP's duals read, the LP, or `recipe` (`unmet c`, computed once per report). -/
def verdict (c : Cert) (errors : List (Option Rejection)) (recipe : Option Rejection) (k : Nat) : Option Rejection :=
  match violated c.lp with
  | some i => some ⟨"infeasible", s!"x* violates row {i}"⟩
  | Option.none =>
    let lp := sub c (masked c.lp.rows errors) k
    if check lp then recipe
    else match pinRead c k with
      | some v =>
        some ⟨"pinned", s!"reads pinned variable {v} (a previous solve's value: no chained certificate)"⟩
      | Option.none =>
        let used := (lp.steps.flatMap (·.dual.map (·.1))).mergeSort (· ≤ ·)
        match used.find? (errors.getD · none |>.isSome) with
        | some i => some (((errors.getD i none).getD (.other "")).prefixed s!"row {i}: ")
        | Option.none => some ⟨"LP", "the LP certificate does not check"⟩

end TensorEngine.Core.Cert
