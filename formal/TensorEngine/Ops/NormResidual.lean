/- Backward of the normalised residual (nGPT, `normResidual` in `Ops/Elementwise.lean`), mirroring
   `tensor_engine/torch_ops.py`: it goes through the RMS norm's backward (`Ops/Norm.lean`). Lean core only; evaluated
   by `primcheck_elementwise`. -/
import TensorEngine.Ops.Elementwise
import TensorEngine.Ops.Norm

namespace TensorEngine.Ops

variable {α : Type}

/-- Backward of `normResidual` w.r.t. the stream, for the gradient `dy` at its output: with h the pre-norm mix and
    u = `rmsnormVjp eps dy h` the gradient at h (the RMS norm's backward, `TensorEngine/Ops/Norm.lean`),
    dx_i = u_i (1 - factor step_i). -/
def normResidualVjpX [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] {n : Nat}
    (eps factor : α) (step x br dy : Fin n → α) : Fin n → α :=
  fun i => rmsnormVjp eps dy (normResidualMix factor step x br) i * (1 - factor * step i)

/-- Backward of `normResidual` w.r.t. the branch: dbranch_i = u_i (factor step_i). -/
def normResidualVjpBranch [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] {n : Nat}
    (eps factor : α) (step x br dy : Fin n → α) : Fin n → α :=
  fun i => rmsnormVjp eps dy (normResidualMix factor step x br) i * (factor * step i)

/-- Backward of `normResidual` w.r.t. one entry of the learned step (before summing over the entries it is
    broadcast across): dstep_i = u_i (factor (branch_i - x_i)). -/
def normResidualVjpStep [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] {n : Nat}
    (eps factor : α) (step x br dy : Fin n → α) : Fin n → α :=
  fun i => rmsnormVjp eps dy (normResidualMix factor step x br) i * (factor * (br i - x i))

end TensorEngine.Ops
