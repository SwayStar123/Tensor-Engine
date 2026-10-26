/- The empirical distribution of the TRAINED quantities of batch Muon converges: for Lipschitz φ, the average over the
   n rows of φ(first layer), φ(second layer) on a training input or φ(readout weight) after t ≤ T executed steps
   converges in probability to the Gaussian expectation of φ of the limit row function (`trainB`, the program's
   h1B / h2B / vB at the limit row and the limit moments). Proof: the quantities are `trainB` of the executed
   program's row and moments (`muState_out`); on an event of probability → 1 that is `trainB` of the clipped program
   (`exec_clip_event`, the normalisation enters only through the cores, `h1B_nz`), whose averages converge by the law
   of large numbers with empirical moments (`InProb.lln_mom`, `trainB` jointly pseudo-Lipschitz by `plx_h1B` etc.). -/
import TensorEngine.Proofs.MuonBatch.ExecFinal
import TensorEngine.Proofs.MuonBatch.FinalLimit
import TensorEngine.Proofs.MuonBatch.Limit
import TensorEngine.Proofs.MuonBatch.PL
import TensorEngine.Proofs.Programs.InProb.MomLLN

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open Limits (PseudoLipschitz)
open TensorEngine.Programs.GenX.Muon (nzExec nzClip lip_nzClip cvp_of_eq_on)

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam ε0 : ℝ}

variable (C μ ks act dact dl η lam) in
/-- The trained quantities after t steps as row functions: 0 = h1, 1 = h2 on input b, 2 = the readout weights. -/
def trainB (nz : ℝ → ℝ) (k : Fin 3) (t b : ℕ) (u m : ℕ → ℝ) : ℝ :=
  ![h1B C μ ks nz act dact η lam u m (t * C.B + b), h2B C μ ks nz act dact dl η lam u m (t * C.B + b),
    vB C μ ks nz act dact dl η lam u m (t * C.B)] k

variable (C μ ks act dact dl η lam ε0) in
/-- The executed network's trained quantities after t steps at neuron i. -/
def trainQ {n : ℕ} (Ws : Idx (C.lay.tK + 1) n → ℝ) (k : Fin 3) (t b : ℕ) (i : Fin n) : ℝ :=
  ![BatchLimit.netH1 (muState C μ ks act dact dl η lam Ws ε0 t).1 (C.x b) i,
    BatchLimit.netH2 act (muState C μ ks act dact dl η lam Ws ε0 t).2.1 (muState C μ ks act dact dl η lam Ws ε0 t).1
      (C.x b) i, (muState C μ ks act dact dl η lam Ws ε0 t).2.2.1 i] k

lemma trainB_nz (nz nz' : ℝ → ℝ) (k : Fin 3) (t b : ℕ) (hb : b < C.B) (u m : ℕ → ℝ)
    (hc : ∀ w < t, coreB C μ ks nz m w = coreB C μ ks nz' m w) :
    trainB C μ ks act dact dl η lam nz k t b u m = trainB C μ ks act dact dl η lam nz' k t b u m := by
  have hp : (t * C.B + b) / C.B = t := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb, zero_add]
  have hq : t * C.B / C.B = t := Nat.mul_div_cancel _ (by omega)
  fin_cases k
  · exact h1B_nz nz nz' u m _ (by rw [hp]; exact hc)
  · exact (h2B_nz nz nz' u m _ (by rw [hp]; exact hc)).1
  · exact (h2B_nz nz nz' u m _ (by rw [hq]; exact hc)).2

lemma trainB_congr (nz : ℝ → ℝ) (k : Fin 3) {t b : ℕ} (ht : t ≤ C.T) (hb : b < C.B) {u u' m m' : ℕ → ℝ}
    (hu : ∀ i < C.lay.tK, u i = u' i) (hm : ∀ c < C.lay.tK, m c = m' c) :
    trainB C μ ks act dact dl η lam nz k t b u m = trainB C μ ks act dact dl η lam nz k t b u' m' := by
  have hp := lt_nb (C := C) ht hb
  have hq : t * C.B < C.lay.nb := lt_of_le_of_lt (Nat.le_add_right _ _) (lt_nb (C := C) ht (show 0 < C.B by omega))
  have hf : ∀ {p}, p < C.lay.nb → C.lay.fIdx p < C.lay.tK := fun h => C.lay.fIdx_lt_tK h
  have hS : C.lay.bS (t * C.B + b) ≤ C.lay.tK := C.lay.bS_le_tK hp.le
  fin_cases k
  · exact h1B_congr2 u u' m m' _ hp (fun i hi => hu i (by omega)) fun c hc => hm c (by omega)
  · exact (h2B_congr2 u u' m m' _ hp (fun i hi => hu i (by have := hf hp; omega))
      fun c hc => hm c (by have := hf hp; omega)).1
  · exact (h2B_congr2 u u' m m' _ hq (fun i hi => hu i (by have := hf hq; omega))
      fun c hc => hm c (by have := hf hq; omega)).2

lemma plx_trainB (ha : Lip act) (hd : Lip dact) (hl : ∀ b, Lip (dl b)) {nz : ℝ → ℝ} (hnz : Lip nz) (k : Fin 3)
    (t b : ℕ) {a : ℕ} : Plx fun v : Fin (a + a) → ℝ => trainB C μ ks act dact dl η lam nz k t b
      (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun c : Fin a => v (Fin.castAdd a c)) := by
  fin_cases k
  · exact plx_h1B ha hd hnz _
  · exact plx_h2B ha hd hl hnz _
  · exact plx_vB ha hd hl hnz _

/-- The limit moments of the executed program. -/
local notation "MS" => muMomStar C μ ks (nzExec ε0) act dact dl η lam

variable (ha : Lip act) (hd : Lip dact) (hl : ∀ b, Lip (dl b)) (hε : 0 ≤ ε0) (hB : 0 < C.B)
  (hin : FwdCond C act dact) (hη : η ≠ 0)
  (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2) (hdl : ∀ b < C.B, ∀ f, dl b f ≠ 0)
  (hbd : ∃ B, ∀ x, |act x| ≤ B)
include ha hd hl hε hB hin hη hdact hdact2 hdl hbd

/-- **The trained quantities of T executed batch Muon steps in the limit** (hypotheses of `muon_exec_limit_full`):
    for every Lipschitz φ, t ≤ T and training input b, the average of φ(h1), φ(h2) on x_b, or φ(v) after t steps
    converges in probability to E φ(trainB) at the limit row and the limit moments. -/
theorem trained_avg_limit (hμ : μ ≠ -1) {t : ℕ} (ht : t ≤ C.T) {b : ℕ} (hb : b < C.B) (k : Fin 3) {φ : ℝ → ℝ}
    (hφ : Lip φ) : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
      |(∑ i, φ (trainQ C μ ks act dact dl η lam ε0 Ws k t b i)) / n
        - ∫ ξ, φ (trainB C μ ks act dact dl η lam (nzExec ε0) k t b (eg (zG C.lay.tMat C.lay.tTr (fun _ => 1)
            (muPhi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK
            (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam)
              (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK C.lay.tK) ξ)) MS) ∂(stdPi C.lay.tK)|})
      atTop (𝓝 0) := by
  obtain ⟨κ, hκ, hND, hc, hmom, hτc, hlt⟩ := exists_clip (ks := ks) (lam := lam) ha hd hl hε hB hin hη hdact hdact2
    hdl hbd hμ
  obtain ⟨E, hE, hev⟩ := exec_clip_event hB ha hd hl hκ hε hND hτc
  have hnz := lip_nzClip (ε0 := ε0) hκ hε
  have hφP := jointPL_muPhi (C := C) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hnz
  have hψP := jointPL_muPsi (C := C) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hnz
  obtain ⟨L, p, hpl⟩ := ((plx_trainB (C := C) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hnz k t b
    (a := C.lay.tK)).comp hφ).pl
  have hlln := InProb.lln_mom C.lay.tMat C.lay.tTr (fun _ => 1) hφP hψP C.lay.tK
    (rankStable_of_nonDegenerate C.lay.tMat C.lay.tTr (fun _ => 1) hND) _ hpl
  simp only [Fin.append_left, Fin.append_right] at hlln
  -- the limit is the executed program's
  have hlim : ∀ ξ, trainB C μ ks act dact dl η lam (nzClip κ ε0) k t b
      (eg (zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzClip κ ε0) act dact dl η lam) C.lay.tK
        (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzClip κ ε0) act dact dl η lam)
          (muPsi C μ ks (nzClip κ ε0) act dact dl η lam) C.lay.tK C.lay.tK) ξ))
      (eg fun c : Fin C.lay.tK => pg (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1)
        (muPhi C μ ks (nzClip κ ε0) act dact dl η lam) (muPsi C μ ks (nzClip κ ε0) act dact dl η lam) C.lay.tK
          C.lay.tK) 4 c c)
      = trainB C μ ks act dact dl η lam (nzExec ε0) k t b (eg (zG C.lay.tMat C.lay.tTr (fun _ => 1)
          (muPhi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK
          (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam)
            (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK C.lay.tK) ξ)) MS := fun ξ => by
    rw [zG_clip_eq hB κ le_rfl hc, trainB_congr _ k ht hb (fun i _ => rfl) (m' := MS) fun c hc' => ?_]
    · exact trainB_nz _ _ k t b hb _ _ fun w hw => core_clip_eq _ w (hlt w (by omega)).le
    · simp only [eg, hc', ↓reduceDIte]
      rw [momStar_eq C.lay.tMat C.lay.tTr (fun _ => 1) _ _ hc', ← hmom c hc']
      rfl
  simp_rw [hlim] at hlln
  refine cvp_of_eq_on (ν := fun n => Programs.matsLaw (C.lay.tK + 1) n) hlln hE fun n Ws hWs => ?_
  obtain ⟨⟨hG, hM⟩, hτ⟩ := hev n Ws hWs
  refine congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ => congrArg φ ?_)
  obtain ⟨-, h1, h2, hv⟩ := muState_out (C := C) (μ := μ) (ks := ks) (act := act) (dact := dact) (dl := dl)
    (η := η) (lam := lam) (ε0 := ε0) (Ws := Ws) hB ht hb
  have hrow : trainQ C μ ks act dact dl η lam ε0 Ws k t b i
      = trainB C μ ks act dact dl η lam (nzExec ε0) k t b (muRw C μ ks (nzExec ε0) act dact dl η lam Ws i)
          (muMo C μ ks (nzExec ε0) act dact dl η lam Ws) := by
    fin_cases k
    · exact h1 i
    · exact h2 i
    · exact hv i
  rw [hrow, trainB_congr _ k ht hb (u' := muRw C μ ks (nzClip κ ε0) act dact dl η lam Ws i)
      (m' := muMo C μ ks (nzClip κ ε0) act dact dl η lam Ws) (fun c _ => by simp only [muRw, hG]) hM,
    trainB_nz _ _ k t b hb _ _ fun w hw => (core_clip_eq _ w (hτ w (by omega))).symm]
  exact trainB_congr _ k ht hb (fun _ _ => rfl) fun c hc' => by simp only [eg, hc', ↓reduceDIte]

end TensorEngine.Programs.GenX.MuonBatch
