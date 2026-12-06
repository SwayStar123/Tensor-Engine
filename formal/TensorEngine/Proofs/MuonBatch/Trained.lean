/- The empirical distribution of the TRAINED quantities of batch Muon converges: for Lipschitz φ, the average over the
   n rows of φ(first layer), φ(second layer) on a training input or φ(readout weight) after t ≤ T executed steps
   converges in probability to the Gaussian expectation of φ of the limit row function (`trainB`, the program's
   h1B / h2B / vB at the limit row and the limit moments). Proof: the quantities are `trainB` of the executed
   program's row and moments (`muState_out`), mean-square stable at the limit moments (`MuonBatch/Stab.lean`), so
   their averages converge by the frozen theorem for nonlinearities of the moments and the row
   (`GenX.master_frozen_avg_lt`). -/
import TensorEngine.Proofs.MuonBatch.FrozenLimit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open Limits (PseudoLipschitz)
open TensorEngine.Programs.GenX.Muon (nzExec)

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

/-- The limit moments of the executed program. -/
local notation "MS" => muMomStar C μ ks (nzExec ε0) act dact dl η lam

variable {Bd : ℝ} (ha : Lip act) (hd : Lip dact) (hdB : ∀ x, |dact x| ≤ Bd) (hl : ∀ b, Lip (dl b)) (hε : 0 ≤ ε0)
  (hτ : 0 < ε0 ∨ ∀ w < C.T, 0 < tauB C μ (muMomStar C μ ks (nzExec ε0) act dact dl η lam) w) (hB : 0 < C.B)
include ha hd hdB hl hε hτ hB

/-- **The trained quantities of T executed batch Muon steps in the limit** (hypotheses of `muon_frozen_limit`): for
    every Lipschitz φ, t ≤ T and training input b, the average of φ(h1), φ(h2) on x_b, or φ(v) after t steps
    converges in probability to E φ(trainB) at the limit row and the limit moments. -/
theorem trained_avg_limit {t : ℕ} (ht : t ≤ C.T) {b : ℕ} (hb : b < C.B) (k : Fin 3) {φ : ℝ → ℝ} (hφ : Lip φ) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
      |(∑ i, φ (trainQ C μ ks act dact dl η lam ε0 Ws k t b i)) / n
        - ∫ ξ, φ (trainB C μ ks act dact dl η lam (nzExec ε0) k t b (eg (zG C.lay.tMat C.lay.tTr (fun _ => 1)
            (muPhi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK
            (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam)
              (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK C.lay.tK) ξ)) MS) ∂(stdPi C.lay.tK)|})
      atTop (𝓝 0) := by
  have hlc : ∀ b, Continuous (dl b) := fun b => (hl b).continuous
  have hp : (t * C.B + b) / C.B = t := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt hb, zero_add]
  have hq : t * C.B / C.B = t := Nat.mul_div_cancel _ hB
  have hnz := nz_cont (k := C.lay.tK) hε hτ (le_refl C.T) fun w hw =>
    C.lay.bS_le_tK ((N_le_S' (t := C.T) le_rfl hw).trans (S_le_nb C))
  have hQ : MsStab (fun m u : Fin C.lay.tK → ℝ => trainB C μ ks act dact dl η lam (nzExec ε0) k t b (eg u) (eg m))
      (fun c : Fin C.lay.tK => momStar C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam)
        (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK c) := by
    fin_cases k
    · exact SpanBatch.msStab_h1 ha hd hdB (core_cont hnz) _ ((le_of_eq hp).trans ht)
    · exact SpanBatch.msStab_h2 ha hd hdB (core_cont hnz) hlc _ ((le_of_eq hp).trans ht)
    · exact SpanBatch.msStab_readout ha hd hdB (core_cont hnz) hlc _ ((le_of_eq hq).trans ht)
  have h := master_frozen_avg_lt C.lay.tMat C.lay.tTr (fun _ => 1) (K := C.lay.tK)
    (fun k hk => SpanBatch.msStab_phi (C := C) (c := fun _ => 1) (K := muCore C μ ks (nzExec ε0)) (η := η) (lam := lam) ha hd hdB hlc
      (core_cont (nz_cont_stage hε hτ hB hk)))
    (fun b hb => SpanBatch.avgStab_psi (C := C) (c := fun _ => 1) (K := muCore C μ ks (nzExec ε0)) (η := η) (lam := lam) ha hd hdB hlc
      (core_cont (nz_cont_stage hε hτ hB hb)))
    (F := fun m u => φ (trainB C μ ks act dact dl η lam (nzExec ε0) k t b (eg u) (eg m)))
    (avgStab_congr (avgStab_mul (msStab_comp hφ hQ) (msStab_const 1)) fun _ _ => mul_one _)
  intro ε hε'
  have hlim : ∀ ξ, trainB C μ ks act dact dl η lam (nzExec ε0) k t b (eg (zG C.lay.tMat C.lay.tTr (fun _ => 1)
      (muPhi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK
      (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam)
        (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK C.lay.tK) ξ))
      (eg fun c : Fin C.lay.tK => momStar C.lay.tMat C.lay.tTr (fun _ => 1)
        (muPhi C μ ks (nzExec ε0) act dact dl η lam) (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK c)
      = trainB C μ ks act dact dl η lam (nzExec ε0) k t b (eg (zG C.lay.tMat C.lay.tTr (fun _ => 1)
          (muPhi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK
          (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam)
            (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK C.lay.tK) ξ)) MS := fun ξ =>
    trainB_congr _ k ht hb (fun _ _ => rfl) fun c hc => dif_pos hc
  simp only [hlim] at h
  have hsum : ∀ n (Ws : Idx (C.lay.tK + 1) n → ℝ), (∑ i, φ (trainB C μ ks act dact dl η lam (nzExec ε0) k t b
      (muRw C μ ks (nzExec ε0) act dact dl η lam Ws i)
      (eg fun c : Fin C.lay.tK => muMo C μ ks (nzExec ε0) act dact dl η lam Ws c)))
      = ∑ i, φ (trainQ C μ ks act dact dl η lam ε0 Ws k t b i) := fun n Ws => by
    obtain ⟨-, h1, h2, hv⟩ := muState_out (C := C) (μ := μ) (ks := ks) (act := act) (dact := dact) (dl := dl)
      (η := η) (lam := lam) (ε0 := ε0) (Ws := Ws) ht hb
    refine Finset.sum_congr rfl fun i _ => congrArg φ ?_
    have hrow : trainQ C μ ks act dact dl η lam ε0 Ws k t b i
        = trainB C μ ks act dact dl η lam (nzExec ε0) k t b (muRw C μ ks (nzExec ε0) act dact dl η lam Ws i)
            (muMo C μ ks (nzExec ε0) act dact dl η lam Ws) := by
      fin_cases k
      · exact h1 i
      · exact h2 i
      · exact hv i
    rw [hrow]
    exact trainB_congr _ k ht hb (fun _ _ => rfl) fun c hc => by simp only [eg, dif_pos hc]
  refine (h ε hε').congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [← hsum n Ws]

end TensorEngine.Programs.GenX.MuonBatch
