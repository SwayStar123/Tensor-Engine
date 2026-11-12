/- `attnnetcheck`: runs the Float attention network of `TensorEngine/Proofs/AttentionLimit/NetFloat.lean` (input and
   output layout there) for `tests/test_claims_attention_limit.py`. -/
import TensorEngine.Proofs.AttentionLimit.NetFloat

def toF (s : String) : Float := Float.ofBits s.toNat!.toUInt64

open TensorEngine.Programs.AttnNet.Gen in
def main : IO Unit := do
  let stdin ← IO.getStdin
  let line ← stdin.getLine
  let toks := (line.trimAscii.toString.splitOn " ").filter (· ≠ "")
  let arr := toks.toArray
  let S := arr[0]!.toNat!
  let n := arr[1]!.toNat!
  let T := arr[2]!.toNat!
  let eta := toF arr[3]!
  let fl (off len : Nat) : Array Float := (Array.range len).map fun i => toF arr[off + i]!
  let y := fl 4 S
  let H := fl (4 + S) (S * n)
  let o := 4 + S + S * n
  let wq := fl o (n * n)
  let wk := fl (o + n * n) (n * n)
  let wv := fl (o + 2 * n * n) (n * n)
  let wo := fl (o + 3 * n * n) (n * n)
  let v := fl (o + 4 * n * n) n
  for l in runFloat S n T eta y H wq wk wv wo v do
    IO.println l

