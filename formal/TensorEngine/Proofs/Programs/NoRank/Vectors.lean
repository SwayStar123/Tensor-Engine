/- NETSOR⊤+ without rank stability: the program vectors converge jointly with the G-vars (TP3's form).

   Under bounded moments the stacked row (g_i, x̃_i), x̃_i the K inputs, obeys the master theorem at every degree:
   for a pseudo-Lipschitz test f of any degree, (1/n) Σ_i f(g_i, x̃_i) → E f(Z, x̃*(Z)) with x̃*_k = σ_k φ_k(m*_(<k); Z^(<k)).
   Proof: h(m; u) = f(u, inputs(m; u)) is jointly pseudo-Lipschitz, so `cvp_avg_jointPL` moves the moments to their
   limits, and h(m*; ·) is pseudo-Lipschitz, so `master_of_momBdd` gives the limit. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NoRank.Master
import TensorEngine.Proofs.Programs.NoRank.Pivot

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open GenX (Plx plx_coord JointPL)
open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The inputs x̃_k = σ_k φ_k(m_(<k); u_(<k)), k < K, of a row u at moments m. -/
def inRow {K : ℕ} (m u : Fin K → ℝ) : Fin K → ℝ := fun k =>
  σ k * φ k (fun b : Fin k => m (Fin.castLE k.isLt.le b)) (fun c : Fin k => u (Fin.castLE k.isLt.le c))

variable {K : ℕ} {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ}

/-- A pseudo-Lipschitz test of a row and its inputs is jointly pseudo-Lipschitz in (moments, row). -/
lemma plx_testInRow (hφ : JointPL φ) (hf : PseudoLipschitz f L p) :
    Plx (stacked fun m u : Fin K → ℝ => f (Fin.append u (inRow σ φ m u))) := by
  have := LocPL.comp_pl hf (Θ := ℝ) (θ₀ := 0) (F := fun j _ v => (Fin.append (fun b : Fin K => v (Fin.natAdd K b))
    (inRow σ φ (fun b => v (Fin.castAdd K b)) (fun b => v (Fin.natAdd K b))) : Fin (K + K) → ℝ) j) fun j => by
    refine Fin.addCases (fun b => ?_) (fun k => ?_) j
    · simp only [Fin.append_left]
      exact plx_coord _
    · simp only [Fin.append_right]
      exact plx_inp_stacked σ φ hφ k.isLt.le
  exact this

/-- The same at fixed moments, as a pseudo-Lipschitz function of the row. -/
lemma plx_testInRow_moments (hφ : JointPL φ) (hf : PseudoLipschitz f L p) (m0 : Fin K → ℝ) :
    Plx fun u : Fin K → ℝ => f (Fin.append u (inRow σ φ m0 u)) := by
  have := LocPL.comp_pl hf (Θ := ℝ) (θ₀ := 0) (F := fun j _ u => (Fin.append u (inRow σ φ m0 u) : Fin (K + K) → ℝ) j)
    fun j => by
    refine Fin.addCases (fun b => ?_) (fun k => ?_) j
    · simp only [Fin.append_left]
      exact plx_coord _
    · simp only [Fin.append_right]
      exact plx_inp σ φ hφ k.isLt.le m0
  exact this

variable {σ φ ψ}

/-- **NETSOR⊤+ master theorem for the program vectors at every degree, given bounded moments.** The stacked row of the
    G-vars and the K inputs obeys the master theorem with limit row map (Z, x̃*(Z)). -/
theorem master_vectors_of_momBdd (hφ : JointPL φ) (hψ : JointPL ψ) (K : ℕ)
    (hB : MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)) :
    ∀ p : ℕ, StableDeg.ConvDeg p
      (fun n Ws i => (Fin.append (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i)
        (fun k : Fin K => GenX.xin (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) k i) : Fin (K + K) → ℝ))
      (fun ξ => Fin.append (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K) ξ)
        (inRow σ φ (fun b : Fin K => GenX.momStar mat tr σ φ ψ K b)
          (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K) ξ))) := by
  intro p f L hf ε hε
  obtain ⟨hconv, hmom⟩ := master_of_momBdd mat tr σ φ ψ hφ hψ K hB
  obtain ⟨L1, p1, h1⟩ := (plx_testInRow σ φ hφ hf).pl
  obtain ⟨L2, p2, h2⟩ := (plx_testInRow_moments σ φ hφ hf fun b : Fin K => GenX.momStar mat tr σ φ ψ K b).pl
  have hA := cvp_avg_jointPL (G := fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)
    (G' := fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) h1
    (m := fun n Ws (b : Fin K) => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) b)
    (m0 := fun b : Fin K => GenX.momStar mat tr σ φ ψ K b)
    (fun s ε hε => by simp [Stab.ms, not_le_of_gt hε])
    (fun b => hmom b b.isLt.le) (weakTailUI_of_momBdd hB (2 * p1 + 1)) (weakTailUI_of_momBdd hB (2 * p1 + 1))
  refine (CvP.congr_lim (zero_add _) (CvP.congr (fun n Ws => ?_) (hA.add (hconv p2 _ L2 h2)))) ε hε
  rw [sub_add_cancel]
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  simp only [GenX.xin_xM σ φ ψ _ (Fin.isLt _).le]
  rfl

end TensorEngine.Programs.NoRank
