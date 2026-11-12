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
   * `primitives.sink_softmax.sink_softmax` = softmax(cat([masked scores, sink]))[..., :-1] (causal): the same
     softmax backward over the keys and the sink slot, whose incoming gradient is 0; the sink logit's gradient is
     the slot's entry, summed over the queries. Forward and backward are compared with torch autograd.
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

/-- The shift torch's softmax subtracts from a row with a sink slot: the max of the unmasked scores and the sink logit. -/
def sinkMax [Max α] {T : Nat} (q : Fin T) (s : Fin T → α) (b : α) : α :=
  max (rowMax q s) b

/-- Denominator of one causal row of `primitives.sink_softmax.sink_softmax`: sum_{j <= q} exp(s_j - m) + exp(b - m). -/
def causalSinkDenom [Zero α] [Add α] [Sub α] [Max α] [Scalar α] {T : Nat} (q : Fin T) (s : Fin T → α) (b : α) : α :=
  sumFin T (fun j => if j ≤ q then Scalar.exp (s j - sinkMax q s b) else 0) + Scalar.exp (b - sinkMax q s b)

/-- One causal query row of `primitives.sink_softmax.sink_softmax` (softmax over the keys k <= q and a sink slot of
    logit b, the slot's weight dropped): exp(s_k - m) / `causalSinkDenom` for k <= q, 0 for masked keys. -/
def causalSinkRow [Zero α] [Add α] [Sub α] [Div α] [Max α] [Scalar α] {T : Nat} (q : Fin T) (s : Fin T → α)
    (b : α) : Fin T → α :=
  fun k => (if k ≤ q then Scalar.exp (s k - sinkMax q s b) else 0) / causalSinkDenom q s b

/-- The dropped sink slot's weight of that row. -/
def causalSinkWeight [Zero α] [Add α] [Sub α] [Div α] [Max α] [Scalar α] {T : Nat} (q : Fin T) (s : Fin T → α)
    (b : α) : α :=
  Scalar.exp (b - sinkMax q s b) / causalSinkDenom q s b

/-- `sink_softmax` for one head (causal): row q is `causalSinkRow`. -/
def causalSinkSoftmax [Zero α] [Add α] [Sub α] [Div α] [Max α] [Scalar α] {T : Nat} (s : Fin T → Fin T → α)
    (b : α) : Fin T → Fin T → α :=
  fun q => causalSinkRow q (s q) b

/-- Backward of one row of `sink_softmax` to the scores: torch's softmax backward over the keys and the sink slot,
    whose incoming gradient is 0 (its weight is dropped): dS_k = P_k * (dP_k - sum_j dP_j * P_j). -/
def causalSinkBackRow [Zero α] [Add α] [Sub α] [Mul α] [Div α] [Max α] [Scalar α] {T : Nat} (q : Fin T)
    (s : Fin T → α) (b : α) (dP : Fin T → α) : Fin T → α :=
  fun k => causalSinkRow q s b k * (dP k - sumFin T fun j => dP j * causalSinkRow q s b j)

/-- Backward of one row of `sink_softmax` to the sink logit: the same map at the sink slot, P_sink * (0 - sum_j dP_j *
    P_j). -/
def causalSinkBackSink [Zero α] [Add α] [Sub α] [Mul α] [Div α] [Max α] [Scalar α] {T : Nat} (q : Fin T)
    (s : Fin T → α) (b : α) (dP : Fin T → α) : α :=
  causalSinkWeight q s b * (0 - sumFin T fun j => dP j * causalSinkRow q s b j)

/-- Backward of `sink_softmax` for one head to the scores: row q is `causalSinkBackRow`. -/
def causalSinkBack [Zero α] [Add α] [Sub α] [Mul α] [Div α] [Max α] [Scalar α] {T : Nat}
    (s : Fin T → Fin T → α) (b : α) (dP : Fin T → Fin T → α) : Fin T → Fin T → α :=
  fun q => causalSinkBackRow q (s q) b (dP q)

/-- Backward of `sink_softmax` for one head to its sink logit: the rows' `causalSinkBackSink` summed over the queries. -/
def causalSinkBackLogit [Zero α] [Add α] [Sub α] [Mul α] [Div α] [Max α] [Scalar α] {T : Nat}
    (s : Fin T → Fin T → α) (b : α) (dP : Fin T → Fin T → α) : α :=
  sumFin T fun q => causalSinkBackSink q (s q) b (dP q)

/-- Backward of `attend` to the weights: dp_qk = sum_c g_qc * v_kc, a sum over the value dims. -/
def attendBackP [Zero α] [Add α] [Mul α] {Tq Tk d : Nat} (g : Fin Tq → Fin d → α) (v : Fin Tk → Fin d → α) :
    Fin Tq → Fin Tk → α :=
  fun q k => sumFin d fun c => g q c * v k c

/-- Backward of `attend` to the values: dv_kc = sum_q g_qc * p_qk, a sum over the queries. -/
def attendBackV [Zero α] [Add α] [Mul α] {Tq Tk d : Nat} (p : Fin Tq → Fin Tk → α) (g : Fin Tq → Fin d → α) :
    Fin Tk → Fin d → α :=
  fun k c => sumFin Tq fun q => g q c * p q k

end TensorEngine.Ops
