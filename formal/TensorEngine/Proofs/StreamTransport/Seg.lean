/- Ordered products `seg A l k` of a sequence of ring elements, the segment algebra the normalised-stream transport
   theorems (`NORMALIZED_STREAM_TRANSPORT`, `docs/research/normalized_stream.md`) are stated with. -/

import Mathlib.Algebra.Group.Nat.Defs

namespace TensorEngine.StreamTransport

variable {R : Type*}

/-- `seg A l k = A (l+k-1) * ... * A l`: the ordered product of the `k` factors from index `l` (block `l` acts
first); `seg A l 0 = 1` is the empty product. -/
def seg [Monoid R] (A : ℕ → R) (l : ℕ) : ℕ → R
  | 0 => 1
  | k + 1 => A (l + k) * seg A l k

section Monoid

variable [Monoid R]

@[simp] lemma seg_zero (A : ℕ → R) (l : ℕ) : seg A l 0 = 1 := rfl

lemma seg_succ (A : ℕ → R) (l k : ℕ) : seg A l (k + 1) = A (l + k) * seg A l k := rfl

/-- Splitting a segment: the later `b` factors after the first `a`. -/
lemma seg_add (A : ℕ → R) (l a b : ℕ) : seg A l (a + b) = seg A (l + a) b * seg A l a := by
  induction b with
  | zero => simp
  | succ b ih => rw [← add_assoc, seg_succ, ih, seg_succ, ← mul_assoc, add_assoc l a b]

end Monoid

end TensorEngine.StreamTransport
