/- The executed attention network and one SGD step, generic over the scalar type and written with the executed ops of
   `TensorEngine.Ops` / `Ops/Attention.lean` only (Lean core: no Mathlib), so that it can be EVALUATED on Float and
   compared with `tensor_engine.torch_ops` + torch autograd (tests/test_claims_attention_limit.py runs it with
   `lake env lean --run`). `Net.lean` states the same network over ℝ (the one the proofs are about); `NetGenEq.lean`
   proves the two agree over ℝ. Input: one line of decimal IEEE-754 bit patterns, output: one line per step.

   Layout of the input: S n T, then η, the labels y (S), the tokens H (S x n), W_Q, W_K, W_V, W_O (n x n each), v (n).
   Output of step t = 0..T: f (S), scores (S x S), attention weights (S x S), dP = attendBackP (S x S). Loss
   Σ_p (f_p − y_p)²/2 (ℓ_p' = f − y_p), SGD learning rate η n. -/
import TensorEngine.Ops
import TensorEngine.Ops.Attention

namespace TensorEngine.Programs.AttnNet.Gen

open TensorEngine.Ops

section Network

variable {α : Type} [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Max α] [Scalar α]

structure Weights (α : Type) (n : Nat) where
  WQ : Fin n → Fin n → α
  WK : Fin n → Fin n → α
  WV : Fin n → Fin n → α
  WO : Fin n → Fin n → α
  v : Fin n → α

variable {S n : Nat}

/-- 1/√n. -/
def isq (n : Nat) : α := 1 / Scalar.sqrt (Scalar.ofNat n)
/-- 1/n. -/
def invn (n : Nat) : α := 1 / Scalar.ofNat n

def gQ (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → Fin n → α := fun p => linear (isq n) W.WQ (H p)
def gK (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → Fin n → α := fun p => linear (isq n) W.WK (H p)
def gV (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → Fin n → α := fun p => linear (isq n) W.WV (H p)
def gSc (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → Fin S → α := contract (invn n) (gQ W H) (gK W H)
def gP (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → Fin S → α := causalSoftmax (gSc W H)
def gA (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → Fin n → α := attendMap (gP W H) (gV W H)
def gY (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → Fin n → α := fun p => linear (isq n) W.WO (gA W H p)
def gF (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → α :=
  fun p => linear (invn n) (fun _ : Fin 1 => W.v) (gY W H p) 0

variable (dl : Fin S → α → α)

def gbY (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → Fin n → α :=
  fun p i => dl p (gF W H p) / Scalar.ofNat n * W.v i
def gbA (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → Fin n → α :=
  fun p => linearT (isq n) W.WO (gbY dl W H p)
def gbV (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → Fin n → α := attendBackV (gP W H) (gbA dl W H)
def gbPm (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → Fin S → α := attendBackP (gbA dl W H) (gV W H)
def gbSc (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → Fin S → α := causalSoftmaxBack (gSc W H) (gbPm dl W H)
def gbQ (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → Fin n → α := contractBackA (invn n) (gbSc dl W H) (gK W H)
def gbK (W : Weights α n) (H : Fin S → Fin n → α) : Fin S → Fin n → α := contractBackB (invn n) (gbSc dl W H) (gQ W H)

/-- Gradient entries (sums over positions by `sumFin`). -/
def ggWQ (W : Weights α n) (H : Fin S → Fin n → α) : Fin n → Fin n → α :=
  fun i j => sumFin S fun p => gbQ dl W H p i * H p j * isq n
def ggWK (W : Weights α n) (H : Fin S → Fin n → α) : Fin n → Fin n → α :=
  fun i j => sumFin S fun p => gbK dl W H p i * H p j * isq n
def ggWV (W : Weights α n) (H : Fin S → Fin n → α) : Fin n → Fin n → α :=
  fun i j => sumFin S fun p => gbV dl W H p i * H p j * isq n
def ggWO (W : Weights α n) (H : Fin S → Fin n → α) : Fin n → Fin n → α :=
  fun i j => sumFin S fun p => gbY dl W H p i * gA W H p j * isq n
def ggv (W : Weights α n) (H : Fin S → Fin n → α) : Fin n → α :=
  fun i => sumFin S fun p => dl p (gF W H p) * gY W H p i * invn n

/-- One SGD step with learning rate η n on every weight. -/
def gStep (η : α) (W : Weights α n) (H : Fin S → Fin n → α) : Weights α n where
  WQ := fun i j => W.WQ i j - η * Scalar.ofNat n * ggWQ dl W H i j
  WK := fun i j => W.WK i j - η * Scalar.ofNat n * ggWK dl W H i j
  WV := fun i j => W.WV i j - η * Scalar.ofNat n * ggWV dl W H i j
  WO := fun i j => W.WO i j - η * Scalar.ofNat n * ggWO dl W H i j
  v := fun i => W.v i - η * Scalar.ofNat n * ggv dl W H i

end Network

/-! ### Float evaluation -/

private def toF (s : String) : Float := Float.ofBits s.toNat!.toUInt64
private def fromF (x : Float) : String := toString x.toBits

/-- Run T SGD steps on Float; the output line of step t: f, scores, attention weights, dP. -/
def runFloat (S n T : Nat) (eta : Float) (y : Array Float) (H : Array Float) (wq wk wv wo v : Array Float) :
    Array String := Id.run do
  let mat (a : Array Float) : Fin n → Fin n → Float := fun i j => a[i.val * n + j.val]!
  let tok : Fin S → Fin n → Float := fun p j => H[p.val * n + j.val]!
  let dl : Fin S → Float → Float := fun p f => f - y[p.val]!
  let mut W : Weights Float n := ⟨mat wq, mat wk, mat wv, mat wo, fun i => v[i.val]!⟩
  let mut out : Array String := #[]
  for t in [0:T + 1] do
    let f := gF W tok
    let sc := gSc W tok
    let P := gP W tok
    let dP := gbPm dl W tok
    let mut line : Array String := #[]
    for p in List.finRange S do
      line := line.push (fromF (f p))
    for p in List.finRange S do
      for q in List.finRange S do
        line := line.push (fromF (sc p q))
    for p in List.finRange S do
      for q in List.finRange S do
        line := line.push (fromF (P p q))
    for p in List.finRange S do
      for q in List.finRange S do
        line := line.push (fromF (dP p q))
    out := out.push (" ".intercalate line.toList)
    if t < T then
      -- materialise the new weights (the step is a closure over the old ones)
      let nw := gStep dl eta W tok
      let m (g : Fin n → Fin n → Float) : Array Float := Id.run do
        let mut a := Array.mkEmpty (n * n)
        for i in List.finRange n do
          for j in List.finRange n do
            a := a.push (g i j)
        return a
      let wq' := m nw.WQ
      let wk' := m nw.WK
      let wv' := m nw.WV
      let wo' := m nw.WO
      let v' : Array Float := (List.finRange n).toArray.map nw.v
      W := ⟨mat wq', mat wk', mat wv', mat wo', fun i => v'[i.val]!⟩
  return out

end TensorEngine.Programs.AttnNet.Gen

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

