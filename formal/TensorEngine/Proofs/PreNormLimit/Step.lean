/- One SGD step of the executed PRE-NORM residual network (`Net.lean`): the exact identities for the updated weights.

   The analog of `Proofs/ResidualLimit/OneStep.lean` (section Step): the executed gradients are the same as for the
   plain residual network, except that the block's gradient involves the branch input z_l = act (nz x_l)
   (the norm output) in place of act x_l. With z_l := act (nz ε γ (netX .. l)):
     u after the step = u − η_u δ_0,       (block l after the step) y = (block l) y − η_W c δ_(l+1) ⟨z_l, y⟩_n (up to 1/√n),
     v after the step = v − η_v ℓ'(f) x_L. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.PreNormLimit.Net

open Finset

noncomputable section

namespace TensorEngine.Programs.PreNorm

section Step

variable (act dact dl : ℝ → ℝ) (ε γ c ηu ηW ηv : ℝ) (L : ℕ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)

/-- Width is nonzero when there is an index. -/
lemma n_ne_zero' (i : Fin n) : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'

/-- (1/√n)(1/√n) = 1/n. -/
lemma inv_sqrt_sq (n : ℕ) : 1 / Real.sqrt n * (1 / Real.sqrt n) = 1 / (n : ℝ) := by
  rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (Nat.cast_nonneg _)]

/-- The stream recursion: x_(l+1) = x_l + c (W_l act(nz x_l))/√n. -/
lemma netX_succ_apply (l : ℕ) (i : Fin n) :
    netX act ε γ c W u (l + 1) i
      = netX act ε γ c W u l i
        + c * (Ops.linear (1 / Real.sqrt n) (W l) (fun j => act (nz ε γ (netX act ε γ c W u l) j)) i) := by
  simp [netX, blockMap, Ops.residualAdd]

/-- The embedding vector after one step: u − η_u δ_0. -/
lemma step_u (i : Fin n) :
    (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 i
      = u i - ηu * netDk act dact dl ε γ c L W u v L i := by
  have hn := n_ne_zero' i
  simp only [netStep, gradU]
  field_simp

/-- A block after one step acts on y as before, minus its own update η_W c δ_(l+1) ⟨act (nz x_l), y⟩_n. -/
lemma step_blk (l : ℕ) (i : Fin n) (y : Fin n → ℝ) :
    (∑ j, (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1 l i j * y j) * (1 / Real.sqrt n)
      = (∑ j, W l i j * y j) * (1 / Real.sqrt n)
        - ηW * c * netDk act dact dl ε γ c L W u v (L - (l + 1)) i
          * ((∑ j, act (nz ε γ (netX act ε γ c W u l) j) * y j) / n) := by
  have hn := n_ne_zero' i
  have h1 : (n : ℝ) * (1 / (n : ℝ)) = 1 := by field_simp
  have h2 := inv_sqrt_sq n
  have e : ∑ j, (W l i j - ηW * n * (1 / (n : ℝ) * c * netDk act dact dl ε γ c L W u v (L - (l + 1)) i
        * act (nz ε γ (netX act ε γ c W u l) j) * (1 / Real.sqrt n))) * y j
      = ∑ j, W l i j * y j - ηW * n * (1 / (n : ℝ)) * c * netDk act dact dl ε γ c L W u v (L - (l + 1)) i
        * (1 / Real.sqrt n) * ∑ j, act (nz ε γ (netX act ε γ c W u l) j) * y j := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp only [netStep, gradW]
  rw [e]
  set S := ∑ j, act (nz ε γ (netX act ε γ c W u l) j) * y j
  set δ := netDk act dact dl ε γ c L W u v (L - (l + 1)) i
  linear_combination (-(ηW * c * δ * S * n * (1 / (n : ℝ)))) * h2 + (-(ηW * c * δ * S * (1 / (n : ℝ)))) * h1

/-- The same, transposed: y acts from the left. -/
lemma step_blkT (l : ℕ) (j : Fin n) (y : Fin n → ℝ) (hn : (n : ℝ) ≠ 0) :
    (∑ i, y i * (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1 l i j) * (1 / Real.sqrt n)
      = (∑ i, y i * W l i j) * (1 / Real.sqrt n)
        - ηW * c * act (nz ε γ (netX act ε γ c W u l) j)
          * ((∑ i, netDk act dact dl ε γ c L W u v (L - (l + 1)) i * y i) / n) := by
  have h1 : (n : ℝ) * (1 / (n : ℝ)) = 1 := by field_simp
  have h2 := inv_sqrt_sq n
  have e : ∑ i, y i * (W l i j - ηW * n * (1 / (n : ℝ) * c * netDk act dact dl ε γ c L W u v (L - (l + 1)) i
        * act (nz ε γ (netX act ε γ c W u l) j) * (1 / Real.sqrt n)))
      = ∑ i, y i * W l i j - ηW * n * (1 / (n : ℝ)) * c * act (nz ε γ (netX act ε γ c W u l) j)
        * (1 / Real.sqrt n) * ∑ i, netDk act dact dl ε γ c L W u v (L - (l + 1)) i * y i := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  simp only [netStep, gradW]
  rw [e]
  set S := ∑ i, netDk act dact dl ε γ c L W u v (L - (l + 1)) i * y i
  set a := act (nz ε γ (netX act ε γ c W u l) j)
  linear_combination (-(ηW * c * a * S * n * (1 / (n : ℝ)))) * h2 + (-(ηW * c * a * S * (1 / (n : ℝ)))) * h1

/-- The readout weights after one step: v − η_v ℓ'(f) x_L. -/
lemma step_v (i : Fin n) :
    (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.2 i
      = v i - ηv * (dl (netOut act ε γ c L W u v) * netX act ε γ c W u L i) := by
  have hn := n_ne_zero' i
  simp only [netStep, gradV]
  field_simp

end Step

end TensorEngine.Programs.PreNorm
