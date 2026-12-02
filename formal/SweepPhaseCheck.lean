/- `sweepphasecheck`: runs `Fixpoint.sweepPhase` (the model of `solve.least_swept`'s sweep phase, theorem
   `sweep_phase_terminates`) on finite maps read from stdin, one per line, and prints each run's trace; compared with
   the shipped loop by `tests/test_sweep_phase.py`.
   Query: `leaves N start K` then per state i < N: `next count l1 ... lcount` (its sweep's result, its support).
   Answer: per K' = 1..K `settled|counted|none state s1 ... sm`, the states swept in order (the settled one included).
   The trace rides in the state, `(state, swept so far)`, so the phase is the theorem's `sweepPhase` itself. -/
import TensorEngine.Proofs.Fixpoint.Defs

open TensorEngine.Fixpoint

/-- A finite map as data: its result and support per state. -/
structure Table where
  next : Array Nat
  support : Array (List Nat)

/-- The table's sweep on `(state, swept so far)`: a fixed point stays, so the model's `sweep s = s` is the table's. -/
def Table.sweep (t : Table) (p : Nat × List Nat) : Nat × List Nat :=
  if t.next[p.1]! = p.1 then p else (t.next[p.1]!, p.1 :: p.2)

def Table.leaves (t : Table) (p : Nat × List Nat) : Finset Nat :=
  (t.support[p.1]!).toFinset

def render (name : String) (r : Nat × List Nat) (last : Option Nat) : String :=
  let swept := r.2.reverse ++ (last.map (fun s => [s])).getD []
  " ".intercalate (name :: toString r.1 :: swept.map toString)

def answer (line : String) : String :=
  let nums := (line.splitOn " ").filterMap String.toNat?
  match nums with
  | leaves :: n :: start :: kMax :: rest =>
    let rec entries : Nat → List Nat → List (Nat × List Nat) → List (Nat × List Nat)
      | 0, _, acc => acc.reverse
      | i + 1, next :: c :: tail, acc => entries i (tail.drop c) ((next, tail.take c) :: acc)
      | _, _, acc => acc.reverse
    let rows := entries n rest []
    let t : Table := ⟨rows.map (·.1) |>.toArray, rows.map (·.2) |>.toArray⟩
    let run (k : Nat) : String :=
      match sweepPhase t.sweep t.leaves k (k * (leaves + 1) + 1) 0 (t.support[start]!).toFinset (start, []) with
      | none => "none"
      | some (r, settled) => render (if settled then "settled" else "counted") r (if settled then some r.1 else none)
    " | ".intercalate ((List.range kMax).map fun i => run (i + 1))
  | _ => "malformed"

partial def loop (stdin stdout : IO.FS.Stream) : IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then return
  let line := line.trimAsciiEnd.toString
  if !line.isEmpty then
    stdout.putStrLn (answer line)
  loop stdin stdout

def main : IO Unit := do
  let stdout ← IO.getStdout
  loop (← IO.getStdin) stdout
  stdout.flush
