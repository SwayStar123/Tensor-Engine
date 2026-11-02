/- Nonlinearity in a block's parameter pair, independently of whether its SGD remainder vanishes. -/
import TensorEngine.Proofs.BlockDepthTwo.Gradient
import TensorEngine.Proofs.BlockDepthTwo.Network

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs

variable {n : ℕ}

lemma mv_smul_weight (t : ℝ) (A : Mat n) (x : Vec n) :
    mv (fun i j => t * A i j) x = fun i => t * mv A x i := by
  ext i
  simp [mv, mul_assoc, Finset.mul_sum]

lemma mv_smul_input (t : ℝ) (A : Mat n) (x : Vec n) :
    mv A (fun i => t * x i) = fun i => t * mv A x i := by
  ext i
  simp only [mv, Finset.mul_sum]
  exact sum_congr rfl fun j _ => by ring

lemma branch_pair_path (t : ℝ) (A B VA VB : Mat n) (x : Vec n) :
    branch (fun i j => A i j + t * VA i j) (fun i j => B i j + t * VB i j) x =
      fun i => branch A B x i + t * (mv B (mv VA x) i + mv VB (mv A x) i)
        + t ^ 2 * mv VB (mv VA x) i := by
  unfold branch
  simp only [mv_add_weight, mv_add_input, mv_smul_weight, mv_smul_input]
  ext i
  ring

/-- A parameter-pair path in the full output has exactly this quadratic coefficient. -/
lemma netOut_pair_secondDifference (c : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    {l : ℕ} (hl : l < L) (VA VB : Mat n) :
    netOut c L (vary A l VA 1) (vary B l VB 1) u v +
      netOut c L (vary A l VA (-1)) (vary B l VB (-1)) u v - 2 * netOut c L A B u v =
      2 * c * ip (downstream c L A B v l) (mv VB (mv VA (netX c A B u l))) := by
  have hbase := netOut_varyAB c L A B u v hl VA VB 0
  simp only [vary_zero, zero_mul, add_zero] at hbase
  rw [netOut_varyAB c L A B u v hl VA VB 1,
    netOut_varyAB c L A B u v hl VA VB (-1), hbase]
  simp only [ip_block_expand, branch_pair_path, ip_add_right]
  erw [ip_smul_right 1, ip_smul_right (1 ^ 2), ip_smul_right (-1), ip_smul_right ((-1) ^ 2)]
  simp only [ip_add_right]
  ring

/-- Nonzero incoming and outgoing signals witness finite-width nonlinearity in the parameter pair.
    These directions need not be the SGD directions; CompleteP excludes maps affine in the subset itself. -/
theorem netOut_pair_nonaffine (c : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    {l : ℕ} (hl : l < L) (hc : c ≠ 0)
    (hx : 0 < Stab.ms (netX c A B u l)) (hd : 0 < Stab.ms (downstream c L A B v l)) :
    let x := netX c A B u l
    let d := downstream c L A B v l
    ¬ ∃ p q : ℝ, ∀ t : ℝ,
      netOut c L (vary A l (rank 1 x x) t) (vary B l (rank 1 d x) t) u v = p + t * q := by
  dsimp only
  have h := netOut_pair_secondDifference c L A B u v hl
    (rank 1 (netX c A B u l) (netX c A B u l))
    (rank 1 (downstream c L A B v l) (netX c A B u l))
  simp only [mv_rank] at h
  erw [ip_smul_right, ip_smul_right] at h
  simp only [ip_self, one_mul] at h
  have hnonzero : 2 * c * (Stab.ms (netX c A B u l) * Stab.ms (netX c A B u l) *
      Stab.ms (downstream c L A B v l)) ≠ 0 := by
    exact mul_ne_zero (mul_ne_zero (by norm_num) hc)
      (mul_ne_zero (mul_ne_zero (ne_of_gt hx) (ne_of_gt hx)) (ne_of_gt hd))
  rintro ⟨p, q, hp⟩
  have hz := hp 0
  simp only [vary_zero, zero_mul, add_zero] at hz
  rw [hp 1, hp (-1), hz] at h
  apply hnonzero
  nlinarith only [h]

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.netOut_pair_nonaffine
