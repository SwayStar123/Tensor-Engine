/- Executable definitions of area Attention's ops, mirroring `tensor_engine/torch_ops.py` (same conventions as
   `TensorEngine/Ops.lean`: generic over the scalar type, Lean core only, so the `primcheck_attention` exe
   links without Mathlib). Bridged to ℝ in `TensorEngine/OpsReal/Attention.lean`; evaluated on Float by
   `PrimCheck/Attention.lean` and compared with torch_ops by `tests/test_lean_differential_attention.py`.

   Backward maps: the vector-Jacobian products torch autograd computes for `torch_ops.contract`,
   `primitives.softmax.causal_softmax` and `primitives.attend.attend`, in torch's operation order within a term:
   * `contract` = einsum(a, b) * factor: autograd first scales the incoming gradient (dS * factor), then
     contracts it with the other operand (einsum backward).
   * `causal_softmax` = softmax(masked_fill(s, -inf)): torch's softmax backward is
     P * (dP - sum_j dP_j P_j) (`_softmax_backward_data`); masked keys have P = 0, so their gradient is
     0, as masked_fill's backward makes it.
   * `attend` = (p * v.unsqueeze(1)).sum(2): mul backward gives g * v (summed over the broadcast value
     dims) for p and g * p (summed over the queries) for v.
   `OpsReal/Attention.lean` proves each is the adjoint of its forward op's derivative (the gradient
   of <dOut, op(...)>), and that the softmax map is also its Jacobian-vector product (the softmax
   Jacobian is symmetric). -/
import TensorEngine.Ops

namespace TensorEngine.Ops

variable {α : Type}

/-- Backward of `contract` to its first input (queries): da_qc = sum_k (dS_qk * factor) * b_kc, a sum over
    the Tk keys. -/
def contractBackA [Zero α] [Add α] [Mul α] {Tq Tk d : Nat} (factor : α) (dS : Fin Tq → Fin Tk → α)
    (b : Fin Tk → Fin d → α) : Fin Tq → Fin d → α :=
  fun q c => sumFin Tk fun k => (dS q k * factor) * b k c

/-- Backward of `contract` to its second input (keys): db_kc = sum_q (dS_qk * factor) * a_qc, a sum over
    the Tq queries. -/
def contractBackB [Zero α] [Add α] [Mul α] {Tq Tk d : Nat} (factor : α) (dS : Fin Tq → Fin Tk → α)
    (a : Fin Tq → Fin d → α) : Fin Tk → Fin d → α :=
  fun k c => sumFin Tq fun q => (dS q k * factor) * a q c

/-- Backward of one query row of `causal_softmax`: dS_k = P_k * (dP_k - sum_j dP_j * P_j), P the row's
    weights. (Also the row's Jacobian applied to a change of the scores: the Jacobian is symmetric.) -/
def causalSoftmaxBackRow [Zero α] [Add α] [Sub α] [Mul α] [Div α] [Max α] [Scalar α] {T : Nat} (q : Fin T)
    (s dP : Fin T → α) : Fin T → α :=
  fun k => causalSoftmaxRow q s k * (dP k - sumFin T fun j => dP j * causalSoftmaxRow q s j)

/-- Backward of `causal_softmax` for one head: row q is `causalSoftmaxBackRow`. -/
def causalSoftmaxBack [Zero α] [Add α] [Sub α] [Mul α] [Div α] [Max α] [Scalar α] {T : Nat}
    (s dP : Fin T → Fin T → α) : Fin T → Fin T → α :=
  fun q => causalSoftmaxBackRow q (s q) (dP q)

/-- Backward of `attend` to the weights: dp_qk = sum_c g_qc * v_kc, a sum over the value dims. -/
def attendBackP [Zero α] [Add α] [Mul α] {Tq Tk d : Nat} (g : Fin Tq → Fin d → α) (v : Fin Tk → Fin d → α) :
    Fin Tq → Fin Tk → α :=
  fun q k => sumFin d fun c => g q c * v k c

/-- Backward of `attend` to the values: dv_kc = sum_q g_qc * p_qk, a sum over the queries. -/
def attendBackV [Zero α] [Add α] [Mul α] {Tq Tk d : Nat} (p : Fin Tq → Fin Tk → α) (g : Fin Tq → Fin d → α) :
    Fin Tk → Fin d → α :=
  fun k c => sumFin Tq fun q => g q c * p q k

end TensorEngine.Ops
