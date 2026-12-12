/- General NETSOR⊤ is NETSOR⊤+ with row-wise inputs and zero moments. -/
import TensorEngine.Proofs.Programs.General.X.MDefs
import TensorEngine.Proofs.Programs.General.X.RowWise

open TensorEngine.Programs.GenX.NonSmooth (psi0)

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The moment-free NETSOR⊤+ nonlinearities of a general NETSOR⊤ program. -/
def phiMF : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k _ u => φ k u

/-- Parameters for a row of the moment-free program. -/
abbrev ParG (k : ℕ) := GenX.ParG k

/-- Read slot 0 (Cholesky), 1 (projection), 2 (Ż), 3 (inverse pivot) or 4 (unused moment). -/
abbrev pg {k : ℕ} (θ : ParG k) (q : Fin 5) (s t : ℕ) := GenX.pg θ q s t

/-- G-vars and Gram-Schmidt directions of one row. -/
abbrev stG (k : ℕ) (θ : ParG k) (e : Fin k → ℝ) := GenX.stG mat tr σ (phiMF φ) k θ e

/-- G-var coordinates of the row driven by e. -/
abbrev zG (k : ℕ) (θ : ParG k) (e : Fin k → ℝ) := GenX.zG mat tr σ (phiMF φ) k θ e

/-- Limit parameters through stage k, with reuse tested up to horizon K. -/
abbrev thetaStarG (K k : ℕ) := GenX.thetaStarG mat tr σ (phiMF φ) psi0 K k

/-- Every instruction whose matrix is reused before K has a nonzero limit pivot. -/
abbrev NonDegenerateG (K : ℕ) := GenX.NonDegenerateG mat tr σ (phiMF φ) psi0 K

theorem gvarsT_eq_genX (n k : ℕ) :
    gvarsT mat tr σ φ n k = GenX.gvarsT mat tr (GenX.xM σ (phiMF φ) psi0) n k :=
  gvarsT_eq_rowX mat tr σ φ n k

lemma inp_eq_inpM {m : ℕ} (θ : GenX.ParG m) (k a : ℕ) (u : Fin k → ℝ) :
    inp σ φ k a u = GenX.inpM σ (phiMF φ) θ k a u := rfl

theorem zG_eq_genX (K : ℕ) :
    zG mat tr σ φ K (thetaStarG mat tr σ φ K K) =
      GenX.zG mat tr σ (phiMF φ) K (GenX.thetaStarG mat tr σ (phiMF φ) psi0 K K) := rfl

end TensorEngine.Programs
