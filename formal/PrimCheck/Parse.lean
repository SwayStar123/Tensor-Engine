/- Shared by the `primcheck*` executables: the token parser and the stdin/stdout loop.

   Protocol (bit-exact): one case per line on stdin, whitespace-separated tokens, the op name first.
   Naturals are decimal; every float is the decimal value of its IEEE-754 binary64 bit pattern (UInt64).
   For each case one line is printed: the outputs' bit patterns, row-major, or `error: <message>`.
   Each executable supplies `run : String → Parser (List Float)` (the op name to its parser and
   evaluation) and `def main := PrimCheck.mainWith run`. -/

namespace PrimCheck

abbrev Parser := StateT (List String) (Except String)

def token : Parser String := do
  match ← get with
  | [] => throw "unexpected end of input"
  | t :: ts => set ts; pure t

def nat : Parser Nat := do
  let t ← token
  match t.toNat? with
  | some n => pure n
  | none => throw s!"expected a natural number, got '{t}'"

def float : Parser Float := do
  let n ← nat
  if n ≥ 2 ^ 64 then throw s!"{n} is not a 64-bit pattern"
  pure (Float.ofBits (UInt64.ofNat n))

def vector (n : Nat) : Parser (Fin n → Float) := do
  let mut xs : Array Float := #[]
  for _ in [0:n] do
    xs := xs.push (← float)
  let arr := xs
  pure fun i => arr.getD i.val 0

def matrix (m n : Nat) : Parser (Fin m → Fin n → Float) := do
  let flat ← vector (m * n)
  pure fun i j => flat ⟨i.val * n + j.val, by
    have hi := i.isLt; have hj := j.isLt
    calc i.val * n + j.val < i.val * n + n := by omega
      _ = (i.val + 1) * n := by rw [Nat.succ_mul]
      _ ≤ m * n := Nat.mul_le_mul_right n hi⟩

def flatten {m n : Nat} (y : Fin m → Fin n → Float) : List Float :=
  (List.finRange m).flatMap fun i => (List.finRange n).map (y i)

def values {n : Nat} (y : Fin n → Float) : List Float :=
  (List.finRange n).map y

def evalLine (run : String → Parser (List Float)) (line : String) : String :=
  let toks := (line.splitOn " ").filter (· ≠ "")
  match ((token >>= run).run toks) with
  | .ok (ys, []) => String.intercalate " " (ys.map fun y => toString y.toBits.toNat)
  | .ok (_, rest) => s!"error: {rest.length} unused tokens"
  | .error e => s!"error: {e}"

partial def loop (run : String → Parser (List Float)) (stdin : IO.FS.Stream) (stdout : IO.FS.Stream) :
    IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then return
  let line := line.trimAsciiEnd.toString
  if !line.isEmpty then
    stdout.putStrLn (evalLine run line)
    stdout.flush
  loop run stdin stdout

def mainWith (run : String → Parser (List Float)) : IO Unit := do
  loop run (← IO.getStdin) (← IO.getStdout)

end PrimCheck
