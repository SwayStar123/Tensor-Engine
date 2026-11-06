/- Executable softmax pooling and depth read, mirroring `primitives.pool.pool` and `primitives.depth_read.depth_read`
   (same conventions as `TensorEngine/Ops.lean`: generic over the scalar type, Lean core only). Each output entry is
   `attend` (Σ_s p_s v_s) of softmax weights over its slots. Bridged to ℝ in `OpsReal/ConvexRead.lean`; evaluated
   on Float by `PrimCheck/Attention.lean` and compared with torch by `tests/test_lean_differential_attention.py`.

   * `pool`, one lane (a batch element and the leading channels): out_ij = Σ_{s<r} softmax_s(z_{ir+s,j} + B_sj)
     v_{ir+s,j} over the blocks i < T / r (trailing positions dropped); no bias is B = 0.
   * `poolOverlap`: values and logits of last dim H + H, output (T / r, H): block i's slots are its own positions at
     channel H + j, then block i − 1's at channel j. torch orders them previous first (the order changes only the
     summation's rounding); block 0's previous slots are torch's -inf logits and 0 values, i.e. the causal mask
     `causalSoftmaxRow (r − 1)` (exp(-inf) = 0 exactly).
   * `depthRead`, one position: out_f = Σ_s softmax_s(Σ_f' rmsnorm(v_s)_f' w_f') v_sf over the sources v (the stack's
     entries, then the partial sum's), the keys `rmsnorm eps` as `depth_read.source_keys`. -/
import TensorEngine.Ops.Sinkhorn

namespace TensorEngine.Ops

variable {α : Type}

/-- Position `i r + s` of slot `s` of block `i < T / r`. -/
def blockPos {T r : Nat} (i : Fin (T / r)) (s : Fin r) : Fin T :=
  ⟨i.val * r + s.val, by
    have h1 : (i.val + 1) * r ≤ T / r * r := Nat.mul_le_mul_right r i.isLt
    have h2 := Nat.div_mul_le_self T r
    rw [Nat.succ_mul] at h1
    omega⟩

/-- `primitives.pool.pool` without overlap, one lane: out_ij = Σ_{s<r} softmax_s(z_{ir+s,j} + B_sj) v_{ir+s,j}. -/
def pool [Zero α] [Add α] [Sub α] [Mul α] [Div α] [Max α] [Scalar α] {T r D : Nat} (v z : Fin T → Fin D → α)
    (bias : Fin r → Fin D → α) : Fin (T / r) → Fin D → α :=
  fun i j => attend (softmaxRow fun s => z (blockPos i s) j + bias s j) fun s => v (blockPos i s) j

/-- Slot `s` of block `i` with overlap, as (position, its index in its block, channel): the block's own `s < r` at
    channel `H + j`, then the previous block's `s − r` at channel `j` (`none` for block 0). -/
def overlapSlot {T r H : Nat} (i : Fin (T / r)) (j : Fin H) (s : Fin (r + r)) :
    Option (Fin T × Fin r × Fin (H + H)) :=
  if h : s.val < r then some (blockPos i ⟨s.val, h⟩, ⟨s.val, h⟩, Fin.natAdd H j)
  else
    have hs : s.val - r < r := by have := s.isLt; omega
    if 0 < i.val then
      some (blockPos (T := T) ⟨i.val - 1, by have := i.isLt; omega⟩ ⟨s.val - r, hs⟩, ⟨s.val - r, hs⟩,
        Fin.castAdd H j)
    else none

/-- The last kept slot of block `i` with overlap: `r − 1` for block 0 (its own slots only), else `2r − 1`. -/
def overlapLast {T r : Nat} (i : Fin (T / r)) : Fin (r + r) :=
  ⟨if i.val = 0 then r - 1 else r + r - 1, by
    have : 0 < r := Nat.pos_of_ne_zero fun h => by have := i.isLt; simp [h] at this
    split <;> omega⟩

/-- Slot `s`'s biased logit with overlap (0 at a masked slot). -/
def overlapLogit [Zero α] [Add α] {T r H : Nat} (z : Fin T → Fin (H + H) → α)
    (bias : Fin r → Fin (H + H) → α)
    (i : Fin (T / r)) (j : Fin H) (s : Fin (r + r)) : α :=
  match overlapSlot i j s with
  | some (t, b, c) => z t c + bias b c
  | none => 0

/-- Slot `s`'s value with overlap (torch's 0 at a masked slot). -/
def overlapValue [Zero α] {T r H : Nat} (v : Fin T → Fin (H + H) → α) (i : Fin (T / r)) (j : Fin H)
    (s : Fin (r + r)) : α :=
  match overlapSlot i j s with
  | some (t, _, c) => v t c
  | none => 0

/-- `primitives.pool.pool` with overlap, one lane: out_ij = Σ_s softmax_s(z + B) v over `overlapSlot i j`'s slots (the
    bias at the slot's index in its block and channel), block 0's previous slots masked. -/
def poolOverlap [Zero α] [Add α] [Sub α] [Mul α] [Div α] [Max α] [Scalar α] {T r H : Nat}
    (v z : Fin T → Fin (H + H) → α) (bias : Fin r → Fin (H + H) → α) : Fin (T / r) → Fin H → α :=
  fun i j => attend (causalSoftmaxRow (overlapLast i) (overlapLogit z bias i j)) (overlapValue v i j)

/-- A depth read's sources (`depth_read.source_values`): the `S` stack entries, then the `P` partial sums. -/
def depthSources {S P F : Nat} (stack : Fin S → Fin F → α) (part : Fin P → Fin F → α) : Fin (S + P) →
    Fin F → α :=
  fun s => if h : s.val < S then stack ⟨s.val, h⟩ else part ⟨s.val - S, by have := s.isLt; omega⟩

/-- `primitives.depth_read.depth_read` at one position (`P ≤ 1` in torch): out_f = Σ_s softmax_s(dot(rmsnorm eps v_s,
    w)) v_sf over the sources v = `depthSources stack part`. -/
def depthRead [Zero α] [One α] [Add α] [Sub α] [Mul α] [Div α] [Max α] [Scalar α] {S P F : Nat} (eps : α)
    (stack : Fin S → Fin F → α) (part : Fin P → Fin F → α) (w : Fin F → α) : Fin F → α :=
  let v := depthSources stack part
  fun f => attend (softmaxRow fun s => dot F (rmsnorm eps (v s)) w) fun s => v s f

end TensorEngine.Ops
