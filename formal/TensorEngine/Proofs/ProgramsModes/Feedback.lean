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

open VardimReal in
/-- Relabelling the one-class seed identifies the joint row, including its broadcast moments. -/
theorem feedbackRows_eq_classRows (n : ℕ) (W : WIdx (sqSpec mat tr σ φ ψ) (wd n) → ℝ) (i : Fin n) :
    classRows (sqSpec mat tr σ φ ψ) K () (wd n) W i =
      (feedbackRowModel mat tr σ φ ψ K).row n (toIdx (sqSpec mat tr σ φ ψ) n W) i := by
  let S := sqSpec mat tr σ φ ψ
  let G := GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K (toIdx S n W)
  -- Use the square execution bridge that includes moment feedback.
  have he (t : Fin K) (j : Fin n) : execute S (wd n) W K t j = G j t :=
    VardimReal.execute_eq mat tr σ φ ψ n W K t j
  -- Read each moment from the terminal array using prefix consistency.
  have hm (b : Fin K) : outMoment S (wd n) W b = ProgramsAS.momV ψ G b := calc
    outMoment S (wd n) W b = moments S (wd n) (execute S (wd n) W K) b :=
      (moments_execute S (wd n) W (k := K) b.isLt.le).symm
    _ = ProgramsAS.momV ψ G b :=
      moments_eq mat tr σ φ ψ n (execute S (wd n) W K) G he b
  -- Every column belongs to the sole class, so the history is the full row.
  have hh : history S () (execute S (wd n) W K) i = G i :=
    (history_sq mat tr σ φ ψ () (execute S (wd n) W K) i).trans (funext fun t => he t i)
  change Fin.append (fun b : Fin K => outMoment S (wd n) W b) (history S () (execute S (wd n) W K) i) =
    Fin.append (ProgramsAS.momV ψ G) (G i)
  rw [funext hm, hh]

variable {φ ψ} (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ)
include hφ hψ

/-- Transport the permutation action from the one-class rectangular evaluator (P67 Theorem 1, R1). -/
theorem feedbackRows_symmetric : (feedbackRowModel mat tr σ φ ψ K).SymmetricRows := by
  sorry

open VardimReal in
/-- The square seed equivalence transfers PL integrability at each width. -/
theorem feedbackRows_integrable : (feedbackRowModel mat tr σ φ ψ K).IntegrableRows := by
  intro f L p hf n i
  let S := sqSpec mat tr σ φ ψ
  obtain ⟨_, _, hP⟩ := NoRank.feedbackPL_sq mat tr σ φ ψ hφ hψ K
  have hi := classRows_integrable (ρ := fun _ => 1) (n := wd) () hP f L p hf n i
  apply ((toIdx_measurePreserving S n).integrable_comp_emb (toIdx_measurableEmbedding S n)
    (g := fun Ws => f ((feedbackRowModel mat tr σ φ ψ K).row n Ws i))).mp
  change Integrable (fun W => f (classRows S K () (wd n) W i)) (law S (wd n)) at hi
  simpa only [S, feedbackRows_eq_classRows, Function.comp_def] using hi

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
    (feedbackRows_symmetric mat tr σ K hφ hψ) (feedbackRows_integrable mat tr σ K hφ hψ)
    (feedbackAverage_powerMeans mat tr σ K hφ hψ)
    (feedbackAverage_complete mat tr σ K hφ hψ)

#print axioms netsor_plus_modes

end TensorEngine.ProgramsModes
