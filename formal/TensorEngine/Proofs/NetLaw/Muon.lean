/- The iid network law for T executed Muon steps (`GenX.Muon`, μP SGD on U and v): the output and trained-quantity
   limits of `muon_mlp_t_steps_limit` and `muon_mlp_trained_averages` hold when U (n × 2), W (n × n), v (n) have iid
   N(0, 1) entries and the Muon buffer starts at 0 (`netLawD 2`), not only when they are read from the program's
   arrays (`muState`).

   * `muRun`: the executed training from any initial weights; `muState` is `muRun` from the program's arrays;
   * U's second column is unused (x0 = (1, 0)): replacing it changes nothing else (`muRun_replace_second`);
   * the program's first two G-vars are the Gaussian columns of its blocks 1 and 2 (`muRw_eq_gaussianColumn`);
   * the run is measurable in the weights (`measurable_muRun`; Newton–Schulz is a polynomial map after the
     Frobenius normalisation); then `netLaw_tendsto_cols`. -/
import TensorEngine.Proofs.NetLaw.Transport
import TensorEngine.Proofs.Programs.Muon.FrozenLimit
import TensorEngine.Proofs.Programs.Muon.Pivots

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

variable (μ : ℝ) (ks : ℕ) (act dact dl : ℝ → ℝ) (η lam ε0 : ℝ) {n : ℕ}

/-- The executed training (μP SGD on U and v, Muon on W, buffer M from 0) from the network weights θ = (U, W, v). -/
def muRun : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) → ℕ →
    (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) × (Fin n → Fin n → ℝ)
  | θ, 0 => (θ.1, θ.2.1, θ.2.2, fun _ _ => 0)
  | θ, t + 1 =>
      let S := muRun θ t
      let G := netGradW act dact dl S.2.1 S.1 S.2.2.1 ![1, 0]
      (netStepU act dact dl η S.2.1 S.1 S.2.2.1 ![1, 0], (muonStep μ ks lam ε0 S.2.1 G S.2.2.2).1,
       netStepV act dl η S.2.1 S.1 S.2.2.1 ![1, 0], (muonStep μ ks lam ε0 S.2.1 G S.2.2.2).2)

lemma muState_eq_muRun (T : ℕ) (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) :
    muState T μ ks act dact dl η lam Ws ε0 t = muRun μ ks act dact dl η lam ε0
      ((fun i => ![muRw T μ ks (nzExec ε0) act dact dl η lam Ws i 0, 0]), blk Ws 0,
        fun i => muRw T μ ks (nzExec ε0) act dact dl η lam Ws i 1) t := by
  induction t with
  | zero => rfl
  | succ t ih => simp only [muState, muRun, ih]

/-- Replacing U's unused second column changes only that column, at every step. -/
lemma muRun_replace_second (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (z : Fin n → ℝ)
    (t : ℕ) :
    (muRun μ ks act dact dl η lam ε0 (replaceSecond θ.1 z, θ.2) t).2 = (muRun μ ks act dact dl η lam ε0 θ t).2 ∧
      (muRun μ ks act dact dl η lam ε0 (replaceSecond θ.1 z, θ.2) t).1 =
        replaceSecond (muRun μ ks act dact dl η lam ε0 θ t).1 z := by
  induction t with
  | zero => exact ⟨rfl, rfl⟩
  | succ t ih =>
    obtain ⟨hrest, hU⟩ := ih
    simp only [muRun]
    rw [hrest, hU]
    have hG : netGradW act dact dl (muRun μ ks act dact dl η lam ε0 θ t).2.1
        (replaceSecond (muRun μ ks act dact dl η lam ε0 θ t).1 z) (muRun μ ks act dact dl η lam ε0 θ t).2.2.1 ![1, 0] =
        netGradW act dact dl (muRun μ ks act dact dl η lam ε0 θ t).2.1 (muRun μ ks act dact dl η lam ε0 θ t).1
          (muRun μ ks act dact dl η lam ε0 θ t).2.2.1 ![1, 0] := by
      funext i j
      simp [netGradW, netDelta2, netH1_replace_second, netOut_replace_second, netH2]
    refine ⟨?_, ?_⟩
    · simp only [hG]
      refine Prod.ext rfl (Prod.ext ?_ rfl)
      funext i
      simp [netStepV, netGradV, netH1_replace_second, netOut_replace_second, netH2]
    · funext i j
      fin_cases j <;> simp [replaceSecond, netStepU, netGradU, netDx1, netDelta2,
        netH1_replace_second, netOut_replace_second, netH2]

lemma measurable_orthogonalise (eps : ℝ) :
    Measurable fun g : Fin n → Fin n → ℝ => Ops.orthogonalise ks eps g := by
  have hstep : Continuous (Ops.nsStepMatrix (p := n) (q := n) Ops.nsA Ops.nsB Ops.nsC) := by
    unfold Ops.nsStepMatrix
    fun_prop
  have hΦ : Continuous fun x : Fin n → Fin n → ℝ =>
      ((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[ks] (Matrix.of x) : Fin n → Fin n → ℝ) :=
    hstep.iterate ks
  have hsq : Measurable Real.sqrt := Real.continuous_sqrt.measurable
  have hs : Measurable fun g : Fin n → Fin n → ℝ => fun i j => (Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ * g i j := by
    fun_prop
  have e : (fun g : Fin n → Fin n → ℝ => Ops.orthogonalise ks eps g) = fun g =>
      ((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[ks]
        (Matrix.of fun i j => (Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ * g i j) : Fin n → Fin n → ℝ) := by
    funext g
    have h := Ops.orthogonalise_eq ks eps g
    simp only [lt_irrefl, if_false] at h
    have hm : (Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ • Matrix.of g =
        Matrix.of fun i j => (Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ * g i j := by
      ext i j
      simp
    rw [hm] at h
    exact h
  rw [e]
  exact hΦ.measurable.comp hs

lemma measurable_muRun (ha : Continuous act) (hd : Continuous dact) (hl : Continuous dl) (t : ℕ) :
    Measurable fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
      muRun μ ks act dact dl η lam ε0 θ t := by
  have ho := measurable_orthogonalise (n := n) ks (ε0 / Real.sqrt n)
  have ha' := ha.measurable
  have hd' := hd.measurable
  have hl' := hl.measurable
  induction t with
  | zero => simp only [muRun]; fun_prop
  | succ t ih =>
    have hU := ih.fst
    have hW := ih.snd.fst
    have hv := ih.snd.snd.fst
    have hM := ih.snd.snd.snd
    have hG : Measurable fun (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) => netGradW act dact dl (muRun μ ks act dact dl η lam ε0 θ t).2.1
        (muRun μ ks act dact dl η lam ε0 θ t).1 (muRun μ ks act dact dl η lam ε0 θ t).2.2.1 ![1, 0] := by
      unfold netGradW netDelta2 netOut netH2 netH1
      simp only [Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
      fun_prop
    have hO := ho.comp (show Measurable fun (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) => fun i' j' =>
        netGradW act dact dl (muRun μ ks act dact dl η lam ε0 θ t).2.1 (muRun μ ks act dact dl η lam ε0 θ t).1
          (muRun μ ks act dact dl η lam ε0 θ t).2.2.1 ![1, 0] i' j' + μ * (μ * (muRun μ ks act dact dl η lam ε0 θ t).2.2.2 i' j'
          + netGradW act dact dl (muRun μ ks act dact dl η lam ε0 θ t).2.1 (muRun μ ks act dact dl η lam ε0 θ t).1
            (muRun μ ks act dact dl η lam ε0 θ t).2.2.1 ![1, 0] i' j') by fun_prop)
    refine Measurable.prodMk ?_ (Measurable.prodMk ?_ (Measurable.prodMk ?_ ?_))
    · show Measurable fun (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) =>
        netStepU act dact dl η (muRun μ ks act dact dl η lam ε0 θ t).2.1 (muRun μ ks act dact dl η lam ε0 θ t).1
          (muRun μ ks act dact dl η lam ε0 θ t).2.2.1 ![1, 0]
      unfold netStepU netGradU netDx1 netDelta2 netOut netH2 netH1
      simp only [Ops.linear, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum]
      fun_prop
    · simp only [muonStep]
      have hO' : Measurable fun (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) => Ops.orthogonalise ks (ε0 / Real.sqrt n) (fun i' j' =>
          netGradW act dact dl (muRun μ ks act dact dl η lam ε0 θ t).2.1 (muRun μ ks act dact dl η lam ε0 θ t).1
            (muRun μ ks act dact dl η lam ε0 θ t).2.2.1 ![1, 0] i' j' + μ * (μ * (muRun μ ks act dact dl η lam ε0 θ t).2.2.2 i' j'
            + netGradW act dact dl (muRun μ ks act dact dl η lam ε0 θ t).2.1 (muRun μ ks act dact dl η lam ε0 θ t).1
              (muRun μ ks act dact dl η lam ε0 θ t).2.2.1 ![1, 0] i' j')) := hO
      fun_prop
    · show Measurable fun (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) =>
        netStepV act dl η (muRun μ ks act dact dl η lam ε0 θ t).2.1 (muRun μ ks act dact dl η lam ε0 θ t).1
          (muRun μ ks act dact dl η lam ε0 θ t).2.2.1 ![1, 0]
      unfold netStepV netGradV netOut netH2 netH1
      simp only [Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
      fun_prop
    · simp only [muonStep]
      fun_prop

/-- The program's G-vars 0 and 1 (U's first column and v at init) are the Gaussian columns of blocks 1 and 2. -/
lemma muRw_eq_gaussianColumn (T : ℕ) (Ws : Idx (tK T + 1) n → ℝ) :
    (fun i => muRw T μ ks (nzExec ε0) act dact dl η lam Ws i 0) =
        gaussianColumn Ws ⟨1, by unfold tK bsz; omega⟩ ∧
      (fun i => muRw T μ ks (nzExec ε0) act dact dl η lam Ws i 1) =
        gaussianColumn Ws ⟨2, by unfold tK bsz; omega⟩ := by
  constructor <;> funext i
  · simp only [muRw, eg, dif_pos (show 0 < tK T by have := tK_ge T; omega)]
    rw [muG_col T μ ks (nzExec ε0) act dact dl η lam Ws (show 0 < tK T by have := tK_ge T; omega) i]
    simp [tTr, tMat_zero, muPhi_lt_two, gaussianColumn]
  · simp only [muRw, eg, dif_pos (show 1 < tK T by have := tK_ge T; omega)]
    rw [muG_col T μ ks (nzExec ε0) act dact dl η lam Ws (show 1 < tK T by have := tK_ge T; omega) i]
    simp [tTr, tMat_one, muPhi_lt_two, gaussianColumn]

/-- The trained quantities of the run from any weights (those of `trainQ`). -/
def trainQD (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (k : Fin 3) (t : ℕ) (i : Fin n) : ℝ :=
  ![netH1 (muRun μ ks act dact dl η lam ε0 θ t).1 ![1, 0] i,
    netH2 act (muRun μ ks act dact dl η lam ε0 θ t).2.1 (muRun μ ks act dact dl η lam ε0 θ t).1 ![1, 0] i,
    (muRun μ ks act dact dl η lam ε0 θ t).2.2.1 i] k

lemma trainQD_replace_second (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (z : Fin n → ℝ)
    (k : Fin 3) (t : ℕ) (i : Fin n) :
    trainQD μ ks act dact dl η lam ε0 (replaceSecond θ.1 z, θ.2) k t i = trainQD μ ks act dact dl η lam ε0 θ k t i := by
  obtain ⟨hrest, hU⟩ := muRun_replace_second μ ks act dact dl η lam ε0 θ z t
  fin_cases k <;> simp [trainQD, hU, congrArg (fun p => p.1) hrest, congrArg (fun p => p.2.1) hrest, netH2,
    netH1_replace_second]

variable {μ ks act dact dl η lam ε0}

variable {B : ℝ} (ha : Lip act) (hd : Lip dact) (hdB : ∀ x, |dact x| ≤ B) (hl : Lip dl) (hε : 0 ≤ ε0) {T : ℕ}
  (hτ : 0 < ε0 ∨ ∀ w < T, 0 < tauM T μ (muMomStar T μ ks (nzExec ε0) act dact dl η lam) w)
include ha hd hdB hl hε hτ

/-- **iid network law: the executed output after t ≤ T Muon steps converges in probability** to the limit moment
    f*_t when U, W, v have iid N(0, 1) entries (`netLawD 2`), under the hypotheses of `muon_frozen_limit`. -/
theorem muon_out_limit_netLaw {t : ℕ} (ht : t ≤ T) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD 2 n {θ | ε ≤ |netOut act
        (muRun μ ks act dact dl η lam ε0 θ t).2.1 (muRun μ ks act dact dl η lam ε0 θ t).1
        (muRun μ ks act dact dl η lam ε0 θ t).2.2.1 ![1, 0]
      - muMomStar T μ ks (nzExec ε0) act dact dl η lam (outIdx T t)|}) atTop (𝓝 0) := by
  have h3 := three_lt_tK T
  have hlim := (muon_frozen_limit ha hd hdB hl hε hτ).2.2 t ht
  refine netLaw_tendsto_cols h3 (matsLaw_readsNet _)
    (fun n θ => netOut act (muRun μ ks act dact dl η lam ε0 θ t).2.1 (muRun μ ks act dact dl η lam ε0 θ t).1
      (muRun μ ks act dact dl η lam ε0 θ t).2.2.1 ![1, 0]) (fun n => ?_) (fun n θ z => ?_)
    (fun n Ws i k => muRw T μ ks (nzExec ε0) act dact dl η lam Ws i k)
    (fun n Ws => (muRw_eq_gaussianColumn μ ks act dact dl η lam ε0 T Ws).1)
    (fun n Ws => (muRw_eq_gaussianColumn μ ks act dact dl η lam ε0 T Ws).2) ?_
  · have hm := measurable_muRun μ ks act dact dl η lam ε0 (n := n) ha.continuous hd.continuous hl.continuous t
    have ha' := ha.continuous.measurable
    unfold netOut netH2 netH1
    simp only [Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
    fun_prop
  · obtain ⟨hrest, hU⟩ := muRun_replace_second μ ks act dact dl η lam ε0 θ z t
    simp only [hU, congrArg (fun p => p.1) hrest, congrArg (fun p => p.2.1) hrest, netOut_replace_second]
  · refine fun ε hε => (hlim ε hε).congr fun n => ?_
    simp only [muState_eq_muRun]
    rfl

/-- **iid network law: the trained-quantity averages of T Muon steps converge in probability** (`trained_avg_limit`
    from iid N(0, 1) weights and buffer 0). -/
theorem muon_avg_netLaw {t : ℕ} (ht : t ≤ T) (k : Fin 3) {φ : ℝ → ℝ} (hφ : Lip φ) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD 2 n {θ | ε ≤
      |(∑ i, φ (trainQD μ ks act dact dl η lam ε0 θ k t i)) / n
        - ∫ ξ, φ (trainM T μ ks (nzExec ε0) act dact dl η lam k t (eg (zG (tMat T) (tTr T) (fun _ => 1)
            (muPhi T μ ks (nzExec ε0) act dact dl η lam) (tK T)
            (thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzExec ε0) act dact dl η lam)
              (muPsi T μ ks (nzExec ε0) act dact dl η lam) (tK T) (tK T)) ξ))
            (muMomStar T μ ks (nzExec ε0) act dact dl η lam)) ∂(Programs.stdPi (tK T))|}) atTop (𝓝 0) := by
  have h3 := three_lt_tK T
  have hlim := trained_avg_limit ha hd hdB hl hε hτ ht k hφ
  refine netLaw_tendsto_cols h3 (matsLaw_readsNet _) (fun n θ => (∑ i, φ (trainQD μ ks act dact dl η lam ε0 θ k t i)) / n) (fun n => ?_)
    (fun n θ z => by simp only [trainQD_replace_second])
    (fun n Ws i k => muRw T μ ks (nzExec ε0) act dact dl η lam Ws i k)
    (fun n Ws => (muRw_eq_gaussianColumn μ ks act dact dl η lam ε0 T Ws).1)
    (fun n Ws => (muRw_eq_gaussianColumn μ ks act dact dl η lam ε0 T Ws).2) ?_
  · have hm := measurable_muRun μ ks act dact dl η lam ε0 (n := n) ha.continuous hd.continuous hl.continuous t
    have ha' := ha.continuous.measurable
    have hp := hφ.continuous.measurable
    refine (Finset.measurable_sum _ fun i _ => hp.comp ?_).div_const _
    fin_cases k <;> simp only [trainQD, netH2, netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum] <;> fun_prop
  · refine fun ε hε => (hlim ε hε).congr fun n => ?_
    simp only [trainQ, trainQD, muState_eq_muRun]
    rfl

end TensorEngine.Programs.GenX.Muon
