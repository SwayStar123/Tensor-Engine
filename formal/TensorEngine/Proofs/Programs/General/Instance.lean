/- General NETSOR⊤ is NETSOR⊤+ with row-wise inputs and zero moments. -/
import TensorEngine.Proofs.Programs.General.X.Defs
import TensorEngine.Proofs.Programs.General.X.MDefs
import TensorEngine.Proofs.Programs.General.X.RowWise

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The moment-free NETSOR⊤+ nonlinearities of a general NETSOR⊤ program. -/
def phiMF : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k _ u => φ k u

/-- No moments. -/
def psi0 : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun _ _ _ => 0

abbrev ParG (k : ℕ) := GenX.ParG k

abbrev pg {k : ℕ} (θ : ParG k) (q : Fin 5) (s t : ℕ) := GenX.pg θ q s t

abbrev stG (k : ℕ) (θ : ParG k) (e : Fin k → ℝ) := GenX.stG mat tr σ (phiMF φ) k θ e

abbrev zG (k : ℕ) (θ : ParG k) (e : Fin k → ℝ) := GenX.zG mat tr σ (phiMF φ) k θ e

abbrev gramG (k : ℕ) (θ : ParG k) (a b : ℕ) := GenX.gramG mat tr σ (phiMF φ) k θ a b

abbrev newRowStar (K k : ℕ) (θ : ParG k) := GenX.newRowStar mat tr σ (phiMF φ) psi0 K k θ

abbrev thetaStarG (K k : ℕ) := GenX.thetaStarG mat tr σ (phiMF φ) psi0 K k

abbrev NonDegenerateG (K : ℕ) := GenX.NonDegenerateG mat tr σ (phiMF φ) psi0 K

abbrev resGen {n : ℕ} (k : ℕ) (E : Fin n → Fin k → ℝ) := GenX.resGen mat tr (rowX σ φ) k E

theorem gvarsT_eq_genX (n k : ℕ) :
    gvarsT mat tr σ φ n k = GenX.gvarsT mat tr (GenX.xM σ (phiMF φ) psi0) n k :=
  gvarsT_eq_rowX mat tr σ φ n k

lemma inp_eq_inpM {m : ℕ} (θ : GenX.ParG m) (k a : ℕ) (u : Fin k → ℝ) :
    inp σ φ k a u = GenX.inpM σ (phiMF φ) θ k a u := rfl

theorem zG_eq_genX (K : ℕ) :
    zG mat tr σ φ K (thetaStarG mat tr σ φ K K) =
      GenX.zG mat tr σ (phiMF φ) K (GenX.thetaStarG mat tr σ (phiMF φ) psi0 K K) := rfl

end TensorEngine.Programs
