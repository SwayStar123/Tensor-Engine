-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.Program
import TensorEngine.Proofs.Programs.General.X.MDefs

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- Embed GenX's one-moment-per-prefix schedule, absorbing each gate's weight scale. -/
def Program.ofGenX {M K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → Row k → Row k → ℝ) : Program M K (K + 1) where
  mat := mat
  tr := tr
  stage := id
  ordered := monotone_id
  terminal := fun _ h => Nat.le_of_lt_succ h
  φ := fun k (u, θ) => σ k * φ k (read θ k) u
  scalar := fun l => .inl fun (u, θ) => ψ l θ u

lemma count_genX {K k : ℕ} (hk : k ≤ K) : count (K + 1) id k = k + 1 := by
  sorry

lemma ofGenX_emp {M K n k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → Row k → Row k → ℝ) (hk : k ≤ K) (G : Fin n → Row k) (l : ℕ) :
    (Program.ofGenX (K := K) mat tr σ φ ψ).emp G l = GenX.momF ψ G l := by
  sorry

lemma ofGenX_input {M K n k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → Row k → Row k → ℝ) (hk : k < K) (G : Fin n → Row k) :
    (Program.ofGenX (K := K) mat tr σ φ ψ).input k G = GenX.xM σ φ ψ k G := by
  sorry

/-- The interleaved model executes the same finite GenX program on the very same draw. -/
lemma ofGenX_rows {M K n k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → Row k → Row k → ℝ) (hk : k ≤ K) (W : Draw M n) :
    (Program.ofGenX (K := K) mat tr σ φ ψ).rows k n W =
      GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k W := by
  sorry

end TensorEngine.Programs.RankFree
