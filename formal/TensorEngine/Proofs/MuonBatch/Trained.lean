/- The trained row averages of the Muon instance. -/
import TensorEngine.Proofs.MuonBatch.FrozenLimit
import TensorEngine.Proofs.SpanBatch.Trained

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open SpanBatch

open Limits (PseudoLipschitz)
open TensorEngine.Programs.GenX.Muon (nzExec)

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam ε0 : ℝ}

variable (C μ ks act dact dl η lam) in
/-- The trained quantities after t steps as row functions: 0 = h1, 1 = h2 on input b, 2 = the readout weights. -/
def trainB (nz : ℝ → ℝ) (k : Fin 3) (t b : ℕ) (u m : ℕ → ℝ) : ℝ :=
  SpanBatch.trainedRow C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam k t b u m

variable (C μ ks act dact dl η lam ε0) in
/-- The executed network's trained quantities after t steps at neuron i. -/
def trainQ {n : ℕ} (Ws : Idx (C.lay.tK + 1) n → ℝ) (k : Fin 3) (t b : ℕ) (i : Fin n) : ℝ :=
  ![BatchLimit.netH1 (muState C μ ks act dact dl η lam Ws ε0 t).1 (C.x b) i,
    BatchLimit.netH2 act (muState C μ ks act dact dl η lam Ws ε0 t).2.1 (muState C μ ks act dact dl η lam Ws ε0 t).1
      (C.x b) i, (muState C μ ks act dact dl η lam Ws ε0 t).2.2.1 i] k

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
  have hnz := nz_cont (k := C.lay.tK) hε hτ (le_refl C.T) fun w hw =>
    C.lay.bS_le_tK ((N_le_S' (t := C.T) le_rfl hw).trans (S_le_nb C))
  apply SpanBatch.trained_avg (C := C) (dec := fun _ => 1) (K := muCore C μ ks (nzExec ε0))
    (η := η) (lam := lam) ha hd hdB hlc (core_causal C μ ks (nzExec ε0))
    (fun k hk => core_cont (nz_cont_stage hε hτ hB hk)) (core_cont hnz) ht hb k hφ
  intro n Ws i
  obtain ⟨-, h1, h2, hv⟩ := muState_out (C := C) (μ := μ) (ks := ks) (act := act) (dact := dact)
    (dl := dl) (η := η) (lam := lam) (ε0 := ε0) (Ws := Ws) ht hb
  fin_cases k
  · exact h1 i
  · exact h2 i
  · exact hv i

end TensorEngine.Programs.GenX.MuonBatch
