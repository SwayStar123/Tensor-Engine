/- Executable Sinkhorn projection, mirroring `tensor_engine.torch_ops.sinkhorn`. -/
import TensorEngine.Ops

namespace TensorEngine.Ops

variable {α : Type}

def maxFin [Zero α] [Max α] (n : Nat) (x : Fin n → α) : α :=
  match List.finRange n with
  | [] => 0
  | i :: is => is.foldl (fun acc j => max acc (x j)) (x i)

def softmaxRow [Zero α] [Add α] [Sub α] [Div α] [Max α] [Scalar α] {n : Nat}
    (x : Fin n → α) : Fin n → α :=
  fun j => Scalar.exp (x j - maxFin n x) / sumFin n (fun k => Scalar.exp (x k - maxFin n x))

def sinkhornSoftmax [Zero α] [Add α] [Sub α] [Div α] [Max α] [Scalar α] {n : Nat}
    (eps : α) (x : Fin n → Fin n → α) : Fin n → Fin n → α :=
  fun i j => softmaxRow (x i) j + eps

def sinkhornRows [Zero α] [Add α] [Div α] {n : Nat} (eps : α)
    (x : Fin n → Fin n → α) : Fin n → Fin n → α :=
  fun i j => x i j / (sumFin n (x i) + eps)

def sinkhornCols [Zero α] [Add α] [Div α] {n : Nat} (eps : α)
    (x : Fin n → Fin n → α) : Fin n → Fin n → α :=
  fun i j => x i j / (sumFin n (fun k => x k j) + eps)

def sinkhornRounds [Zero α] [Add α] [Div α] {n : Nat} (eps : α) :
    Nat → (Fin n → Fin n → α) → Fin n → Fin n → α
  | 0, x => x
  | rounds + 1, x => sinkhornRounds eps rounds (sinkhornCols eps (sinkhornRows eps x))

/-- Softmax plus eps, a column step, then `iters - 1` row/column rounds. -/
def sinkhorn [Zero α] [Add α] [Sub α] [Div α] [Max α] [Scalar α] {n : Nat}
    (iters : Nat) (eps : α) (logits : Fin n → Fin n → α) : Fin n → Fin n → α :=
  sinkhornRounds eps (iters - 1) (sinkhornCols eps (sinkhornSoftmax eps logits))

end TensorEngine.Ops
