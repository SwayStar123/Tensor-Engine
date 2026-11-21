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

open VardimReal in
/-- The one-class P71 mean powers have the square program's Z and moment limits. -/
theorem feedbackAverage_powerMeans : (feedbackRowModel mat tr σ φ ψ K).PowerMeans := by
  intro f L p hf r hr
  let S := sqSpec mat tr σ φ ψ
  let C := classRowModel S K () (fun _ => 1) wd
  let D := feedbackRowModel mat tr σ φ ψ K
  change MeanPower D.law (D.average f) (D.expectation f) r
  obtain ⟨_, _, hP⟩ := NoRank.feedbackPL_sq mat tr σ φ ψ hφ hψ K
  -- The sole class has width n, so its aspect ratio is one at every positive width.
  have hn (a : Unit) : Tendsto (fun n : ℕ => (wd n a : ℝ) / n) atTop (𝓝 (1 : ℝ)) :=
    tendsto_const_nhds.congr' ((eventually_ne_atTop (0 : ℕ)).mono fun n h =>
      (div_self (Nat.cast_ne_zero.mpr h : (n : ℝ) ≠ 0)).symm)
  have hc : CvP C.law (C.average f) (C.expectation f) :=
    classAverage_cvp (ρ := fun _ => 1) (n := wd) () hP (fun _ => one_pos) hn f L p hf
  have hp : MeanPower C.law (C.average f) (C.expectation f) r :=
    classAverage_powerMeans (ρ := fun _ => 1) (n := wd) () hP (fun _ => one_pos) hn f L p hf r hr
  -- Relabelling the seed identifies every tested row and hence its empirical average.
  have hav (n : ℕ) (W : WIdx S (wd n) → ℝ) :
      C.average f n W = D.average f n (toIdx S n W) :=
    congrArg (fun rows : Fin n → Fin (K + K) → ℝ => (∑ i, f (rows i)) / (n : ℝ))
      (funext (feedbackRows_eq_classRows mat tr σ φ ψ K n W))
  -- The deviation events have the same probability under the two seed laws.
  have hc' : CvP (matsLaw M) (D.average f) (C.expectation f) := by
    intro ε hε
    refine (hc ε hε).congr fun n => ?_
    simp only [hav]
    exact (toIdx_measurePreserving S n).measure_preimage_emb (toIdx_measurableEmbedding S n)
      {W | ε ≤ |D.average f n W - C.expectation f|}
  -- The square joint-test theorem identifies the limit of this same average.
  have hs : CvP (matsLaw M) (D.average f) (D.expectation f) := by
    refine ProgramsAS.jointAvg_cvp mat tr σ φ ψ hφ hψ K
      (NoRank.netsor_moment_mom_bdd_jointPL mat tr σ φ ψ hφ hψ K)
      (h := fun m u => f (Fin.append m u)) (L := L) (p := p) ?_
    simpa only [NoRank.stacked, Fin.append_castAdd_natAdd] using hf
  have hlim : C.expectation f = D.expectation f := CvP.unique hc' hs
  rw [hlim] at hp
  -- Transfer eventual integrability and the integral of the same centered power.
  refine ⟨hp.1.mono fun n hi => ?_, hp.2.congr fun n => ?_⟩
  · simp only [hav] at hi
    exact ((toIdx_measurePreserving S n).integrable_comp_emb (toIdx_measurableEmbedding S n)
      (g := fun W => |D.average f n W - D.expectation f| ^ r)).mp hi
  · simp only [hav]
    exact (toIdx_measurePreserving S n).integral_comp (toIdx_measurableEmbedding S n)
      (fun W => |D.average f n W - D.expectation f| ^ r)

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
