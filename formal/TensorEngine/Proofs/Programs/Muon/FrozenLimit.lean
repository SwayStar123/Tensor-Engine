/- The limit of T executed Muon steps (batch size 1) with no pivot condition, and the limit of the trained quantities.
   The executed program's inputs are mean-square stable and its moments have stable averages at its limit moments
   (`Muon/Stab.lean`) when act' is bounded and the executed normalisation τ ↦ 1/(√τ + ε0) is continuous at every
   limit Frobenius moment τ*_w the program reads: ε0 > 0, or τ*_w > 0 for every w < T (`nz_cont`). So the frozen
   master theorem applies (`GenX.netsorGenM_master_frozen_lt`: degree-1 tests and every moment), and so does its
   version for nonlinearities of the moments and the row (`GenX.master_frozen_avg_lt`): the averages of Lipschitz
   functions of the trained first layer, second layer and readout weights converge (`trained_avg_limit`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.Programs.Muon.Limit
import TensorEngine.Proofs.Programs.Muon.Stab

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

open Limits (PseudoLipschitz)

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {act dact dl : ℝ → ℝ} {η lam ε0 : ℝ}

/-- The limit moments of the executed program. -/
local notation "MS" => muMomStar T μ ks (nzExec ε0) act dact dl η lam

/-- The limit moments of the executed program at stage k. -/
local notation "MK" k:max => fun c : Fin k => momStar (tMat T) (tTr T) (fun _ => 1)
  (muPhi T μ ks (nzExec ε0) act dact dl η lam) (muPsi T μ ks (nzExec ε0) act dact dl η lam) (tK T) c

/-- The executed normalisation is continuous at the limit Frobenius moments of the first W ≤ T steps, read at a stage
    k that holds their moments. -/
lemma nz_cont (hε : 0 ≤ ε0) (hτ : 0 < ε0 ∨ ∀ w < T, 0 < tauM T μ MS w) {k W : ℕ} (hW : W ≤ T)
    (hk : ∀ w < W, bS T (w + 1) ≤ k) : ∀ w < W, ContinuousAt (nzExec ε0) (tauM T μ (eg (MK k)) w) := by
  intro w hw
  refine continuousAt_nzExec hε (hτ.imp id fun h => ?_)
  have hwT : w < T := lt_of_lt_of_le hw hW
  rw [tauM_congr _ MS hwT.le fun b hb => ?_]
  · exact h w hwT
  · have hbk : b < k := lt_of_lt_of_le hb (hk w hw)
    simp only [eg, dif_pos hbk]
    rfl

lemma nz_cont_stage (hε : 0 ≤ ε0) (hτ : 0 < ε0 ∨ ∀ w < T, 0 < tauM T μ MS w) {k : ℕ} (hk : k < tK T) :
    ∀ w < stepOf T k, ContinuousAt (nzExec ε0) (tauM T μ (eg (MK k)) w) :=
  nz_cont hε hτ (stepOf_le_of_lt_tK hk) fun w hw => by
    have h2k : 2 ≤ k := by
      by_contra h
      unfold stepOf at hw
      rw [show k - 2 = 0 by omega, Nat.zero_div] at hw
      omega
    exact (bS_le_bS (T := T) hw).trans (bS_stepOf_le h2k)

variable (T μ ks act dact dl η lam) in
/-- The trained quantities after t steps as row functions: 0 = h1, 1 = h2, 2 = the readout weights. -/
def trainM (nz : ℝ → ℝ) (k : Fin 3) (t : ℕ) (u m : ℕ → ℝ) : ℝ :=
  ![h1M T μ ks nz act dact η lam u m t, h2M T μ ks nz act dact dl η lam u m t, vM T μ ks nz act dact dl η lam u m t] k

variable (T μ ks act dact dl η lam ε0) in
/-- The executed network's trained quantities after t steps at neuron i. -/
def trainQ {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ) (k : Fin 3) (t : ℕ) (i : Fin n) : ℝ :=
  ![netH1 (muState T μ ks act dact dl η lam Ws ε0 t).1 ![1, 0] i,
    netH2 act (muState T μ ks act dact dl η lam Ws ε0 t).2.1 (muState T μ ks act dact dl η lam Ws ε0 t).1 ![1, 0] i,
    (muState T μ ks act dact dl η lam Ws ε0 t).2.2.1 i] k

lemma trainM_congr (nz : ℝ → ℝ) (k : Fin 3) {t : ℕ} (ht : t ≤ T) {u u' m m' : ℕ → ℝ}
    (hu : ∀ i < tK T, u i = u' i) (hm : ∀ c < tK T, m c = m' c) :
    trainM T μ ks act dact dl η lam nz k t u m = trainM T μ ks act dact dl η lam nz k t u' m' := by
  have hp : T < bsz T := by
    unfold bsz
    omega
  have hf : fIdx T t < tK T := idx_lt_tK T hp ht
  have hb : bS T t ≤ fIdx T t := bS_le_fIdx t
  fin_cases k
  · exact h1M_congr2 u u' m m' t ht (fun i hi => hu i (by omega)) fun c hc => hm c (by omega)
  · exact (h2M_congr2 u u' m m' t ht (fun i hi => hu i (by omega)) fun c hc => hm c (by omega)).1
  · exact (h2M_congr2 u u' m m' t ht (fun i hi => hu i (by omega)) fun c hc => hm c (by omega)).2

variable {B : ℝ} (ha : Lip act) (hd : Lip dact) (hdB : ∀ x, |dact x| ≤ B) (hl : Lip dl) (hε : 0 ≤ ε0)
  (hτ : 0 < ε0 ∨ ∀ w < T, 0 < tauM T μ (muMomStar T μ ks (nzExec ε0) act dact dl η lam) w)
include ha hd hdB hl hε hτ

lemma msStab_stage {k : ℕ} (hk : k < tK T) :
    MsStab (muPhi T μ ks (nzExec ε0) act dact dl η lam k) (MK k) ∧
      AvgStab (muPsi T μ ks (nzExec ε0) act dact dl η lam k) (MK k) := by
  have hc := nz_cont_stage (T := T) (μ := μ) (ks := ks) (act := act) (dact := dact) (dl := dl) (η := η)
    (lam := lam) hε hτ hk
  exact ⟨msStab_muPhi ha hd hdB hl.continuous hc, avgStab_muPsi ha hd hdB hl.continuous hc⟩

/-- **T executed Muon steps in the limit, no pivot condition**: every moment, every degree-1 pseudo-Lipschitz average
    of the G-vars and the executed output converge in probability. -/
theorem muon_frozen_limit :
    (∀ b < tK T, ∀ ε > 0, Tendsto (fun n => Programs.matsLaw (tK T + 1) n {Ws | ε ≤
        |muMo T μ ks (nzExec ε0) act dact dl η lam Ws b - MS b|}) atTop (𝓝 0)) ∧
    (∀ (f : (Fin (tK T) → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε > 0,
      Tendsto (fun n => Programs.matsLaw (tK T + 1) n {Ws | ε ≤
        |(∑ i, f (muG T μ ks (nzExec ε0) act dact dl η lam Ws i)) / n
        - ∫ ξ, f (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzExec ε0) act dact dl η lam) (tK T)
            (thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzExec ε0) act dact dl η lam)
              (muPsi T μ ks (nzExec ε0) act dact dl η lam) (tK T) (tK T)) ξ) ∂(Programs.stdPi (tK T))|})
        atTop (𝓝 0)) ∧
    (∀ t ≤ T, ∀ ε > 0, Tendsto (fun n => Programs.matsLaw (tK T + 1) n {Ws | ε ≤
        |netOut act (muState T μ ks act dact dl η lam Ws ε0 t).2.1 (muState T μ ks act dact dl η lam Ws ε0 t).1
          (muState T μ ks act dact dl η lam Ws ε0 t).2.2.1 ![1, 0] - MS (outIdx T t)|}) atTop (𝓝 0)) := by
  have h := netsorGenM_master_frozen_lt (tMat T) (tTr T) (fun _ => 1)
    (fun k hk => (msStab_stage ha hd hdB hl hε hτ hk).1) (fun b hb => (msStab_stage ha hd hdB hl hε hτ hb).2)
  refine ⟨fun b hb ε hε' => h.2 b hb ε hε', fun f L hf ε hε' => h.1 f L hf ε hε', fun t ht ε hε' => ?_⟩
  have hp : T + 1 < bsz T := by
    unfold bsz
    omega
  have hk : outIdx T t < tK T := idx_lt_tK T hp ht
  refine (h.2 _ hk ε hε').congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [(muState_out (T := T) (μ := μ) (ks := ks) (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam)
    (ε0 := ε0) (Ws := Ws) ht).1]
  rfl

/-- **The trained quantities of T executed Muon steps in the limit**: for every Lipschitz φ and t ≤ T, the average of
    φ(h1), φ(h2) or φ(v) after t steps converges in probability to E φ(trainM) at the limit row and moments. -/
theorem trained_avg_limit {t : ℕ} (ht : t ≤ T) (k : Fin 3) {φ : ℝ → ℝ} (hφ : Lip φ) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => Programs.matsLaw (tK T + 1) n {Ws | ε ≤
      |(∑ i, φ (trainQ T μ ks act dact dl η lam ε0 Ws k t i)) / n
        - ∫ ξ, φ (trainM T μ ks act dact dl η lam (nzExec ε0) k t (eg (zG (tMat T) (tTr T) (fun _ => 1)
            (muPhi T μ ks (nzExec ε0) act dact dl η lam) (tK T)
            (thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzExec ε0) act dact dl η lam)
              (muPsi T μ ks (nzExec ε0) act dact dl η lam) (tK T) (tK T)) ξ)) MS) ∂(stdPi (tK T))|})
      atTop (𝓝 0) := by
  have hnz := nz_cont (k := tK T) hε hτ (le_refl T) fun w hw =>
    (bS_le_bS (T := T) (show w + 1 ≤ T + 1 by omega)).trans (le_of_eq rfl)
  have hQ : MsStab (fun m u : Fin (tK T) → ℝ => trainM T μ ks act dact dl η lam (nzExec ε0) k t (eg u) (eg m))
      (MK (tK T)) := by
    fin_cases k
    · exact msStab_h1M ha hd hdB hnz t ht
    · exact msStab_h2M ha hd hdB hnz hl.continuous t ht
    · exact msStab_vM ha hd hdB hnz hl.continuous t ht
  have h := master_frozen_avg_lt (tMat T) (tTr T) (fun _ => 1) (K := tK T)
    (fun k hk => (msStab_stage ha hd hdB hl hε hτ hk).1) (fun b hb => (msStab_stage ha hd hdB hl hε hτ hb).2)
    (F := fun m u => φ (trainM T μ ks act dact dl η lam (nzExec ε0) k t (eg u) (eg m)))
    (avgStab_congr (avgStab_mul (msStab_comp hφ hQ) (msStab_const 1)) fun _ _ => mul_one _)
  intro ε hε'
  have hlim : ∀ ξ, trainM T μ ks act dact dl η lam (nzExec ε0) k t (eg (zG (tMat T) (tTr T) (fun _ => 1)
      (muPhi T μ ks (nzExec ε0) act dact dl η lam) (tK T)
      (thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzExec ε0) act dact dl η lam)
        (muPsi T μ ks (nzExec ε0) act dact dl η lam) (tK T) (tK T)) ξ)) (eg (MK (tK T)))
      = trainM T μ ks act dact dl η lam (nzExec ε0) k t (eg (zG (tMat T) (tTr T) (fun _ => 1)
          (muPhi T μ ks (nzExec ε0) act dact dl η lam) (tK T)
          (thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzExec ε0) act dact dl η lam)
            (muPsi T μ ks (nzExec ε0) act dact dl η lam) (tK T) (tK T)) ξ)) MS := fun ξ =>
    trainM_congr _ k ht (fun _ _ => rfl) fun c hc => dif_pos hc
  simp only [hlim] at h
  have hsum : ∀ n (Ws : Idx (tK T + 1) n → ℝ), (∑ i, φ (trainM T μ ks act dact dl η lam (nzExec ε0) k t
      (muRw T μ ks (nzExec ε0) act dact dl η lam Ws i)
      (eg fun c : Fin (tK T) => muMo T μ ks (nzExec ε0) act dact dl η lam Ws c)))
      = ∑ i, φ (trainQ T μ ks act dact dl η lam ε0 Ws k t i) := fun n Ws => by
    obtain ⟨-, h1, h2, hv⟩ := muState_out (T := T) (μ := μ) (ks := ks) (act := act) (dact := dact) (dl := dl)
      (η := η) (lam := lam) (ε0 := ε0) (Ws := Ws) ht
    refine Finset.sum_congr rfl fun i _ => congrArg φ ?_
    have hrow : trainQ T μ ks act dact dl η lam ε0 Ws k t i
        = trainM T μ ks act dact dl η lam (nzExec ε0) k t (muRw T μ ks (nzExec ε0) act dact dl η lam Ws i)
            (muMo T μ ks (nzExec ε0) act dact dl η lam Ws) := by
      fin_cases k
      · exact h1 i
      · exact h2 i
      · exact hv i
    rw [hrow]
    exact trainM_congr _ k ht (fun _ _ => rfl) fun c hc => by simp only [eg, dif_pos hc]
  refine (h ε hε').congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [← hsum n Ws]

end TensorEngine.Programs.GenX.Muon
