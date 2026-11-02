/- NETSOR⊤+ without rank stability: the master theorem from `ZdotMom` (`master_of_zdotMom`). `ZdotMom` at horizon K
   gives it at every earlier stage (answer columns and inputs are stage-invariant), so bounded moments follow by
   induction over the stages (`momBdd_of_zdotMom` reads the input mean squares of the earlier stages). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NoRank.Master
import TensorEngine.Proofs.Programs.NoRank.PLMoments
import TensorEngine.Proofs.Programs.NoRank.Zdot

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- A Ż term of the stage-K program is that of the stage-J program, k < J ≤ K. -/
lemma zdot_stage {X : GenX.InMap} {J K : ℕ} (hJ : J ≤ K) {n k t : ℕ} (hk : k < J) (ht : t < k)
    (Ws : Idx M n → ℝ) : zdot mat tr X n K Ws k t = zdot mat tr X n J Ws k t := by
  have hx : ∀ b ≤ k, GenX.xin X (GenX.gvarsT mat tr X n K Ws) b = GenX.xin X (GenX.gvarsT mat tr X n J Ws) b :=
    fun b hb => GenX.xin_gvarsT_stage mat tr X (hb.trans hk.le) hJ Ws
  unfold zdot
  rw [GenX.colOf_ansR_stage mat tr X Ws (ht.trans hk) hJ, hx k le_rfl,
    (gs_congr (cls mat tr) (x := GenX.xin X (GenX.gvarsT mat tr X n K Ws))
      (x' := GenX.xin X (GenX.gvarsT mat tr X n J Ws)) t fun b hb => hx b (hb.trans ht.le)).1]

/-- `ZdotMom` passes to every earlier stage. -/
lemma zdotMom_stage {X : GenX.InMap} {J K : ℕ} (hJ : J ≤ K) (hZ : ZdotMom mat tr X K) : ZdotMom mat tr X J :=
  fun k hk t ht hc r => Tight.mono (Eventually.of_forall fun n Ws =>
    le_of_eq (by rw [zdot_stage mat tr hJ hk ht])) (hZ k (hk.trans_le hJ) t ht hc r)

variable {σ φ ψ}

/-- **Bounded moments from `ZdotMom`** at every stage up to K, for jointly pseudo-Lipschitz φ, ψ. -/
theorem momBdd_stage_of_zdotMom (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) {K : ℕ}
    (hZ : ZdotMom mat tr (GenX.xM σ φ ψ) K) :
    ∀ J ≤ K, MomBdd fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n J Ws := by
  intro J
  induction J using Nat.strong_induction_on with
  | _ J ih =>
  intro hJ
  exact momBdd_of_zdotMom mat tr (GenX.meas_xM σ hφ hψ) J
    (fun k hk => tight_ms_xin hφ hψ (ih k hk (hk.le.trans hJ))) (zdotMom_stage mat tr hJ hZ)

/-- **NETSOR⊤+ master theorem at every degree and every moment from `ZdotMom`.** -/
theorem master_of_zdotMom (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ)
    (hZ : ZdotMom mat tr (GenX.xM σ φ ψ) K) :
    (∀ p : ℕ, StableDeg.ConvDeg p (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)
        (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K))) ∧
    ∀ b ≤ K, CvP (fun n => matsLaw M n)
      (fun n Ws => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) b) (GenX.momStar mat tr σ φ ψ K b) :=
  master_of_momBdd mat tr σ φ ψ hφ hψ K (momBdd_stage_of_zdotMom mat tr hφ hψ hZ K le_rfl)

end TensorEngine.Programs.NoRank
