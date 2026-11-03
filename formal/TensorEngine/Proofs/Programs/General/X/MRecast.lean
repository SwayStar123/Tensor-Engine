/- Recasting the matrix type of a NETSOR⊤+ program: only the values of `mat` enter (through the class map), so a
   program whose matrices live in `Fin (K + 1)` can be read in `Fin (K' + 1)` for `K = K'` propositionally equal.
   Used to identify programs whose layouts agree up to a rewriting of the number of instructions. -/
import TensorEngine.Proofs.Programs.General.X.MDefs

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M M' K K' : ℕ} (mat : ℕ → Fin M) (mat' : ℕ → Fin M') (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- Matrix maps with the same values into `Fin M` and `Fin M'` (M = M') agree. -/
lemma heq_mat_of_val (hM : M = M') (hm : ∀ k, (mat k).val = (mat' k).val) : HEq mat mat' := by
  subst hM
  exact heq_of_eq (funext fun k => Fin.ext (hm k))

/-- `NonDegenerateG` only reads the values of the matrices. -/
lemma nonDegenerateG_recast (hM : M = M') (hK : K = K') (hm : ∀ k, (mat k).val = (mat' k).val) :
    NonDegenerateG mat' tr σ φ ψ K' → NonDegenerateG mat tr σ φ ψ K := by
  subst hK
  have := heq_mat_of_val mat mat' hM hm
  subst hM
  rw [eq_of_heq this]
  exact id

/-- The limit Cholesky factor only reads the values of the matrices. -/
lemma cholK_recast (hM : M = M') (hK : K = K') (hm : ∀ k, (mat k).val = (mat' k).val) (k i j : ℕ) :
    cholK mat tr σ φ ψ K k i j = cholK mat' tr σ φ ψ K' k i j := by
  subst hK
  have := heq_mat_of_val mat mat' hM hm
  subst hM
  rw [eq_of_heq this]

end TensorEngine.Programs.GenX
