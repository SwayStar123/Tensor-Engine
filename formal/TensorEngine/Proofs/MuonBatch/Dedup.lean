/- Signed and repeated batches for the executed batch Muon program. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.MuonBatch.Run
import TensorEngine.Proofs.MuonBatch.RowsProg
import TensorEngine.Proofs.Programs.Restrict
import TensorEngine.Proofs.Programs.BatchDedup

set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open SpanBatch

open TensorEngine.BatchLimit (Weights SignedBatch signedInputs meanGrads)

/-- The expanded batch: B samples, sample b has the input s_b x_(σ b) of C. -/
def expCfg (C : Cfg) (B : ℕ) (σ : ℕ → ℕ) (s : ℕ → ℝ) : Cfg := ⟨C.T, B, C.d, signedInputs σ s C.x⟩

/-- The m-fold repetition of every sample: B = m B' samples, sample b has the input x'_(b / m). -/
abbrev repCfg (m : ℕ) (C : Cfg) : Cfg := expCfg C (m * C.B) (· / m) (fun _ => 1)

lemma e_le_tK' (C : Cfg) : C.lay.e ≤ C.lay.tK := by unfold Lay.tK; omega

/-- The program of the distinct batch is a prefix of the expanded batch's. -/
lemma tK_mono (C : Cfg) {B : ℕ} (σ : ℕ → ℕ) (s : ℕ → ℝ) (hle : C.B ≤ B) :
    C.lay.tK + 1 ≤ (expCfg C B σ s).lay.tK + 1 := by
  exact Nat.add_le_add_right (Nat.add_le_add_left (BatchLimit.train_blocks_mono C.T hle) (C.d + 1)) 1

section Initial

variable (C : Cfg) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) {n : ℕ}

/-- The first d + 1 columns of the program are the row sums of the matrices 1, ..., d + 1: U and v at init. -/
lemma muRw_init (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) (η lam : ℝ) (Ws : Idx (C.lay.tK + 1) n → ℝ) {k : ℕ} (hk : k ≤ C.d)
    (i : Fin n) :
    muRw C μ ks nz act dact dl η lam Ws i k
      = (∑ j, Ws (⟨k + 1, by have := e_le_tK' C; have he : C.lay.e = C.d + 1 := rfl; omega⟩, i, j))
        * (1 / Real.sqrt n) := by
  have hKe : C.lay.e ≤ C.lay.tK := e_le_tK' C
  have he : C.lay.e = C.d + 1 := rfl
  have hk' : k < C.lay.tK := by omega
  have hmu : muRw C μ ks nz act dact dl η lam Ws i k = muG C μ ks nz act dact dl η lam Ws i ⟨k, hk'⟩ := by
    simp only [eg, dif_pos hk']
  rw [hmu, muG_col C μ ks nz act dact dl η lam Ws hk' i]
  have hW : ¬ C.lay.isW k := by unfold Lay.isW; omega
  have htr : C.lay.tTr k = false := by unfold Lay.tTr; simp; omega
  have hmat : C.lay.tMat k = ⟨k + 1, by omega⟩ := by
    unfold Lay.tMat; rw [if_neg hW]; exact Fin.ext (by simp; omega)
  have hphi : ∀ m u : Fin k → ℝ, muPhi C μ ks nz act dact dl η lam k m u = 1 := fun m u => by
    unfold muPhi; rw [if_neg (by omega), if_neg (by omega)]
  simp only [htr, Bool.false_eq_true, if_false, Ops.linear_apply, hphi, hmat, mul_one, blk]

end Initial


private abbrev State (n d : ℕ) :=
  (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) × (Fin n → Fin n → ℝ)

private def stepMean {n d : ℕ} (μ : ℝ) (ks : ℕ) (η lam ε0 : ℝ) (S : State n d) (G : Weights n d) : State n d :=
  let p := Muon.muonStep μ ks lam ε0 S.2.1 G.2.1 S.2.2.2
  (fun i j => S.1 i j - η * n * G.1 i j, p.1, fun i => S.2.2.1 i - η * n * G.2.2 i, p.2)

private lemma muState_succ_mean (C : Cfg) (μ : ℝ) (ks : ℕ) (act dact : ℝ → ℝ)
    (dl : ℕ → ℝ → ℝ) (η lam ε0 : ℝ) {n : ℕ} (Ws : Idx (C.lay.tK + 1) n → ℝ) (t : ℕ) :
    let S := muState C μ ks act dact dl η lam Ws ε0 t
    muState C μ ks act dact dl η lam Ws ε0 (t + 1) =
      stepMean μ ks η lam ε0 S (meanGrads act dact C.B C.x dl S.2.1 S.1 S.2.2.1) := by
  rw [muState]
  rfl

section Exp

variable {C : Cfg} {B : ℕ} {σ : ℕ → ℕ} {s : ℕ → ℝ} {dl dl' : ℕ → ℝ → ℝ} {act dact : ℝ → ℝ}
  (hB : 0 < C.B) (hle : C.B ≤ B) (h : Agg C.B B σ s dl dl') (hs : ∀ b < B, ∀ z, act (s b * z) = s b * act z)
  (hds : ∀ b < B, s b ≠ 0 → ∀ z, dact (s b * z) = dact z)
include hB hle h hs hds

variable {n : ℕ}

variable (μ : ℝ) (ks : ℕ) (η lam ε0 : ℝ)

/-- **The executed Muon state of the expanded batch is that of the distinct batch with aggregated loss derivatives**
    (same width; the initial arrays are those of the smaller program, restricted from the larger). -/
lemma muState_exp (Ws : Idx ((expCfg C B σ s).lay.tK + 1) n → ℝ) (t : ℕ) :
    muState (expCfg C B σ s) μ ks act dact dl η lam Ws ε0 t
      = muState C μ ks act dact dl' η lam (resWs (tK_mono C σ s hle) Ws) ε0 t := by
  let Cₑ := expCfg C B σ s
  let hK := tK_mono C σ s hle
  have hbatch : SignedBatch act dact B C.B σ s dl dl' Cₑ.x C.x := ⟨h, hs, hds, fun _ _ => rfl⟩
  have hcol := initRows_restrict (d := C.d) hK Ws
    (fun i k hk => ⟨_, muRw_init Cₑ act dact dl μ ks (Muon.nzExec ε0) η lam Ws hk i⟩)
    (fun i k hk => ⟨_, muRw_init C act dact dl' μ ks (Muon.nzExec ε0) η lam (resWs hK Ws) hk i⟩)
  have h0 : muState Cₑ μ ks act dact dl η lam Ws ε0 0 =
      muState C μ ks act dact dl' η lam (resWs hK Ws) ε0 0 := by
    simp only [muState]
    exact Prod.ext (funext fun i => funext fun (j : Fin C.d) => hcol i j j.2.le)
      (Prod.ext rfl (Prod.ext (funext fun i => hcol i C.d le_rfl) rfl))
  exact hbatch.run_eq (lt_of_lt_of_le hB hle) hB (fun S : State n C.d => (S.1, S.2.1, S.2.2.1))
    (fun _ => stepMean μ ks η lam ε0)
    (r := muState Cₑ μ ks act dact dl η lam Ws ε0)
    (r' := muState C μ ks act dact dl' η lam (resWs hK Ws) ε0) h0
    (muState_succ_mean Cₑ μ ks act dact dl η lam ε0 Ws)
    (muState_succ_mean C μ ks act dact dl' η lam ε0 (resWs hK Ws)) t

end Exp

section Transfer

open Filter Topology

variable {C : Cfg} {B : ℕ} {σ : ℕ → ℕ} {s : ℕ → ℝ} {dl dl' : ℕ → ℝ → ℝ} {act dact : ℝ → ℝ} (hB : 0 < C.B)
  (hle : C.B ≤ B) (h : Agg C.B B σ s dl dl') (hs : ∀ b < B, ∀ z, act (s b * z) = s b * act z)
  (hds : ∀ b < B, s b ≠ 0 → ∀ z, dact (s b * z) = dact z) (μ : ℝ) (ks : ℕ) (η lam ε0 : ℝ) (t b : ℕ) (L : ℝ)
include hB hle h hs hds

/-- **Convergence in probability of the executed output transfers from the distinct batch to the expanded one**: if the
    distinct batch's output on x_(σ b) converges to L, the expanded batch's output on its sample b converges to s_b L (it is s_b times the distinct batch's at every width). -/
theorem output_exp_limit (hb : b < B)
    (hL : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n
      {Ws | ε ≤ |BatchLimit.netOut act (muState C μ ks act dact dl' η lam Ws ε0 t).2.1
          (muState C μ ks act dact dl' η lam Ws ε0 t).1 (muState C μ ks act dact dl' η lam Ws ε0 t).2.2.1
          (C.x (σ b)) - L|}) atTop (𝓝 0)) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => Programs.matsLaw ((expCfg C B σ s).lay.tK + 1) n
      {Ws | ε ≤ |BatchLimit.netOut act (muState (expCfg C B σ s) μ ks act dact dl η lam Ws ε0 t).2.1
          (muState (expCfg C B σ s) μ ks act dact dl η lam Ws ε0 t).1
          (muState (expCfg C B σ s) μ ks act dact dl η lam Ws ε0 t).2.2.1 ((expCfg C B σ s).x b) - s b * L|})
      atTop (𝓝 0) := by
  refine toConst_restrict_smul (tK_mono C σ s hle) (Y' := fun n Ws =>
    let S := muState C μ ks act dact dl' η lam Ws ε0 t
    BatchLimit.netOut act S.2.1 S.1 S.2.2.1 (C.x (σ b))) ?_ hL ε hε
  intro n Ws
  rw [muState_exp hB hle h hs hds]
  exact BatchLimit.netOut_smul _ _ _ _ (hs b hb)

end Transfer

end TensorEngine.Programs.GenX.MuonBatch
