/- Contiguous (heads, channels) view with repeat_interleave on heads.
   n is the growing KV count, G the fixed number of queries per KV. -/
import TensorEngine.Proofs.Blocks.Embed

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.LocalHead

variable {n G d : ℕ}

def lane (i : Fin n) (r : Fin G) (c : Fin d) : Fin (n*(G*d)) :=
  finProdFinEquiv (i, finProdFinEquiv (r,c))

/-- The channel split of the dense tile is the model's view, including
    integer head grouping and unchanged last-axis channel. -/
theorem layout (i : Fin n) (r : Fin G) (c : Fin d) :
    let j := (lane i r c).val
    j = (i.val * G + r.val) * d + c.val ∧ j / d / G = i.val ∧ j % d = c.val := by
  intro j
  have hj : j = c.val + d * (r.val + G * i.val) := by
    change c.val + d * r.val + G * d * i.val = _
    ring
  rw [hj, Nat.add_mul_div_left _ _ (Fin.pos c), Nat.div_eq_of_lt c.isLt, zero_add,
    Nat.add_mul_div_left _ _ (Fin.pos r), Nat.div_eq_of_lt r.isLt, zero_add,
    Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt c.isLt]
  exact ⟨by ring, rfl, rfl⟩

/-- Drop only the fixed copy axis r. -/
def shared (j : Fin (n*(G*d))) : Fin (n*d) :=
  finProdFinEquiv ((finProdFinEquiv.symm j).1, (finProdFinEquiv.symm (finProdFinEquiv.symm j).2).2)

@[simp] lemma shared_lane (i : Fin n) (r : Fin G) (c : Fin d) :
    shared (lane i r c) = finProdFinEquiv (i,c) := by simp [shared, lane]

/-- Dense gather and adjoint scatter are exactly copy and sum *in one row*. -/
theorem repeat_pair (x : Fin (n*d) → ℝ) (u : Fin (n*(G*d)) → ℝ)
    (i : Fin n) (c : Fin d) :
    (∀ r : Fin G, Ops.reindex shared x (lane i r c) =
      Ops.expandCopies G (fun a => x (finProdFinEquiv (i,a))) c r) ∧
    Ops.scatter shared u (finProdFinEquiv (i,c)) =
      Ops.expandVjp (fun a r => u (lane i r a)) c := by
  refine ⟨fun r => by simp [Ops.reindex, Ops.expandCopies], ?_⟩
  rw [Ops.scatter, Ops.sumFin_eq_sum, Blocks.sum_flat, Ops.expandVjp_eq]
  simp_rw [Blocks.sum_flat G d]
  simp [shared, lane, ite_and]

/-- Exactly proportional rays of the traced builder; no assertion for
    other choices of floors or truncated groups. -/
theorem dense_sizes (hn : 0 < n) :
    (256*n)/64 = 4*n ∧ max 1 ((256*n)/64/4) = n ∧ 11*(256*n)/4 = 704*n := by omega

end TensorEngine.Programs.AdamNet.LocalHead
