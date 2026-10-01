/- `primcheck`: evaluates the executable primitive definitions (`TensorEngine/Ops.lean`) on Float.

   Used by `tests/test_lean_differential.py` to compare them with `tensor_engine/torch_ops.py`.
   Protocol (bit-exact): one case per line on stdin, whitespace-separated tokens. Naturals are
   decimal; every float is the decimal value of its IEEE-754 binary64 bit pattern (UInt64). For each
   case one line is printed: the outputs' bit patterns, row-major, or `error: <message>`.

     linear   m n factor W[m*n] x[n]              -> y[m]
     linearT  m n factor W[m*n] x[m]              -> y[n]
     rmsnorm  n eps hasGain(0|1) [g[n]] x[n]      -> y[n]
     contract Tq Tk d factor a[Tq*d] b[Tk*d]      -> S[Tq*Tk]
     softmax  T s[T*T]                            -> P[T*T]   (causal, one head)
     attend   Tq Tk d p[Tq*Tk] v[Tk*d]            -> o[Tq*d]
     rope     T h base x[T*(h+h)]                 -> y[T*(h+h)] (position t = row index)
-/
import TensorEngine.Ops

open TensorEngine.Ops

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

def run : Parser (List Float) := do
  match ← token with
  | "linear" =>
    let m ← nat; let n ← nat; let k ← float
    let w ← matrix m n; let x ← vector n
    pure (values (linear k w x))
  | "linearT" =>
    let m ← nat; let n ← nat; let k ← float
    let w ← matrix m n; let x ← vector m
    pure (values (linearT k w x))
  | "rmsnorm" =>
    let n ← nat; let eps ← float; let hasGain ← nat
    if hasGain == 1 then
      let g ← vector n; let x ← vector n
      pure (values (rmsnormGain eps g x))
    else
      let x ← vector n
      pure (values (rmsnorm eps x))
  | "contract" =>
    let tq ← nat; let tk ← nat; let d ← nat; let k ← float
    let a ← matrix tq d; let b ← matrix tk d
    pure (flatten (contract k a b))
  | "softmax" =>
    let t ← nat; let s ← matrix t t
    pure (flatten (causalSoftmax s))
  | "attend" =>
    let tq ← nat; let tk ← nat; let d ← nat
    let p ← matrix tq tk; let v ← matrix tk d
    pure (flatten (attendMap p v))
  | "rope" =>
    let t ← nat; let h ← nat; let base ← float
    let x ← matrix t (h + h)
    pure (flatten fun (pos : Fin t) => rope base pos.val h (x pos))
  | op => throw s!"unknown op '{op}'"

def evalLine (line : String) : String :=
  let toks := (line.splitOn " ").filter (· ≠ "")
  match (run.run toks) with
  | .ok (ys, []) => String.intercalate " " (ys.map fun y => toString y.toBits.toNat)
  | .ok (_, rest) => s!"error: {rest.length} unused tokens"
  | .error e => s!"error: {e}"

partial def loop (stdin : IO.FS.Stream) (stdout : IO.FS.Stream) : IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then return
  let line := line.trimAsciiEnd.toString
  if !line.isEmpty then
    stdout.putStrLn (evalLine line)
    stdout.flush
  loop stdin stdout

def main : IO Unit := do
  loop (← IO.getStdin) (← IO.getStdout)
