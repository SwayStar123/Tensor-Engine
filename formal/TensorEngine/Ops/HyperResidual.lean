/- Executable hyper-residual stream mixing, mirroring `tensor_engine/torch_ops.py`. -/
import TensorEngine.Ops

namespace TensorEngine.Ops

variable {α : Type}

/-- `torch_ops.hyper_update` for one flattened feature vector. The mixing matrix is indexed
    `[source, target]`, so output stream `k` contracts its first axis. -/
def hyperUpdate [Zero α] [Add α] [Mul α] {n d : Nat} (factor : α)
    (stream : Fin n → Fin d → α) (mixing : Fin n → Fin n → α)
    (write : Fin n → α) (branch : Fin d → α) : Fin n → Fin d → α :=
  fun k c => sumFin n (fun j => mixing j k * stream j c) + factor * (write k * branch c)

end TensorEngine.Ops
