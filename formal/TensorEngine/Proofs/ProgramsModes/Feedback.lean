import TensorEngine.Proofs.ProgramsModes.ClassRows
import TensorEngine.Proofs.Programs.NoRank.SquareMom
import TensorEngine.Proofs.ProgramsAS.Complete

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ)

/-- Square NETSOR⊤⁺ with a broadcast copy of its moments on each executed G-var row. -/
def feedbackRowModel : RowModel (fun n => Idx M n → ℝ) (Fin K → ℝ) id (K + K) where
  law := matsLaw M
  row n W i :=
    let G := GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K W
    Fin.append (ProgramsAS.momV ψ G) (G i)
  noise := stdPi K
  limitRow ξ := Fin.append (fun b : Fin K => GenX.momStar mat tr σ φ ψ K b)
    (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K) ξ)
  law_prob _ := inferInstance
  noise_prob := inferInstance

variable {φ ψ} (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ)
include hφ hψ

/-- Transport the permutation action from the one-class rectangular evaluator (P67 Theorem 1, R1). -/
theorem feedbackRows_symmetric : (feedbackRowModel mat tr σ φ ψ K).SymmetricRows := by
  sorry

/-- The one-class P71 mean powers have the square program's Z and moment limits. -/
theorem feedbackAverage_powerMeans : (feedbackRowModel mat tr σ φ ψ K).PowerMeans := by
  sorry

/-- P68 (4)–(5) for the joint terminal read, using the bounded moments of P67 Theorem 1. -/
theorem feedbackAverage_complete : (feedbackRowModel mat tr σ φ ψ K).CompleteAverages := by
  have hb := NoRank.netsor_moment_mom_bdd_jointPL mat tr σ φ ψ hφ hψ K
  have hc := (ProgramsAS.master_complete_of_momBdd mat tr σ φ ψ hφ hψ K hb).2.1
  intro f L p hf
  apply hc (fun m u => f (Fin.append m u)) L p
  simpa only [Fin.append_castAdd_natAdd] using hf

/-- PL NETSOR⊤⁺ modes with moment feedback (P67 Theorem 1, P68 (4)–(5), TP3 [X:103-116], [X:148-161]). -/
theorem netsor_plus_modes : (feedbackRowModel mat tr σ φ ψ K).Modes :=
  (feedbackRowModel mat tr σ φ ψ K).modes_of_estimates tendsto_id
    (feedbackRows_symmetric mat tr σ K hφ hψ) (feedbackAverage_powerMeans mat tr σ K hφ hψ)
    (feedbackAverage_complete mat tr σ K hφ hψ)

#print axioms netsor_plus_modes

end TensorEngine.ProgramsModes
