/- Expanded batches for batch Muon: a batch whose inputs are signed copies of the inputs of a batch of distinct inputs
   trains exactly like the distinct batch with aggregated per-sample loss derivatives. Sample b of the expanded batch
   (`expCfg C B σ s`, B samples) has the input s_b x_(σ b) of the distinct batch C, s_b a sign with act(s_b z) =
   s_b act(z) and, if s_b ≠ 0, act'(s_b z) = act'(z) (s_b = 1: a copy; −1: an antipodal copy, act odd, act' even; 0: a
   zero input, act(0) = 0). Each per-sample gradient is s_b ℓ'_b(s_b f) times the class's gradient for the loss
   derivative 1 (`BatchLimit.netGrad*_smul`), so with ℓ̃'_u(f) = (B_C/B) Σ_(σ b = u) s_b ℓ'_b(s_b f) the gradients, hence
   the executed state (SGD on U and v, Muon on W, which see the gradients only) coincide at every width; the program's
   initial arrays agree; the output on sample b is s_b times the class's. Equal multiplicities m (`repCfg`) give
   ℓ̃' = ℓ'. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.MuonBatch.Net
import TensorEngine.Proofs.MuonBatch.RowsProg
import TensorEngine.Proofs.Programs.Restrict

set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

/-- The expanded batch: B samples, sample b has the input s_b x_(σ b) of C. -/
def expCfg (C : Cfg) (B : ℕ) (σ : ℕ → ℕ) (s : ℕ → ℝ) : Cfg := ⟨C.T, B, C.d, fun b j => s b * C.x (σ b) j⟩

/-- The m-fold repetition of every sample: B = m B' samples, sample b has the input x'_(b / m). -/
abbrev repCfg (m : ℕ) (C : Cfg) : Cfg := expCfg C (m * C.B) (· / m) (fun _ => 1)

lemma e_le_tK' (C : Cfg) : C.lay.e ≤ C.lay.tK := by unfold Lay.tK; omega

/-- The program of the distinct batch is a prefix of the expanded batch's. -/
lemma tK_mono (C : Cfg) {B : ℕ} (σ : ℕ → ℕ) (s : ℕ → ℝ) (hle : C.B ≤ B) :
    C.lay.tK + 1 ≤ (expCfg C B σ s).lay.tK + 1 := by
  have h1 : C.T * C.B ≤ C.T * B := Nat.mul_le_mul_left _ hle
  show C.lay.tK + 1 ≤ (C.d + 1 + (2 * (C.T * B) + 3) * (C.T * B + B)) + 1
  unfold Lay.tK Lay.bsz
  show C.d + 1 + (2 * (C.T * C.B) + 3) * (C.T * C.B + C.B) + 1 ≤ _
  have : (2 * (C.T * C.B) + 3) * (C.T * C.B + C.B) ≤ (2 * (C.T * B) + 3) * (C.T * B + B) :=
    Nat.mul_le_mul (by omega) (by omega)
  omega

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


section Exp

variable {C : Cfg} {B : ℕ} {σ : ℕ → ℕ} {s : ℕ → ℝ} {dl dl' : ℕ → ℝ → ℝ} {act dact : ℝ → ℝ}
  (hB : 0 < C.B) (hle : C.B ≤ B) (h : Agg C.B B σ s dl dl') (hs : ∀ b < B, ∀ z, act (s b * z) = s b * act z)
  (hds : ∀ b < B, s b ≠ 0 → ∀ z, dact (s b * z) = dact z)
include hB hle h hs hds

variable {n : ℕ}

lemma bGradW_exp (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) :
    bGradW (expCfg C B σ s) act dact dl W U v = bGradW C act dact dl' W U v := by
  funext i j
  show 1 / (B : ℝ) * ∑ b : Fin B, BatchLimit.netGradW act dact (dl b) W U v (fun k => s b * C.x (σ b) k) i j
    = 1 / (C.B : ℝ) * ∑ u : Fin C.B, BatchLimit.netGradW act dact (dl' u) W U v (C.x u) i j
  exact BatchLimit.meanGradW_agg act dact hB (lt_of_lt_of_le hB hle) h hs hds C.x W U v i j

lemma bGradU_exp (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) :
    bGradU (expCfg C B σ s) act dact dl W U v = bGradU C act dact dl' W U v := by
  refine funext fun i => funext fun (k : Fin C.d) => ?_
  show 1 / (B : ℝ) * ∑ b : Fin B, BatchLimit.netGradU act dact (dl b) W U v (fun j => s b * C.x (σ b) j) i k
    = 1 / (C.B : ℝ) * ∑ u : Fin C.B, BatchLimit.netGradU act dact (dl' u) W U v (C.x u) i k
  exact BatchLimit.meanGradU_agg act dact hB (lt_of_lt_of_le hB hle) h hs hds C.x W U v i k

lemma bGradV_exp (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) :
    bGradV (expCfg C B σ s) act dl W U v = bGradV C act dl' W U v := by
  funext i
  show 1 / (B : ℝ) * ∑ b : Fin B, BatchLimit.netGradV act (dl b) W U v (fun k => s b * C.x (σ b) k) i
    = 1 / (C.B : ℝ) * ∑ u : Fin C.B, BatchLimit.netGradV act (dl' u) W U v (C.x u) i
  exact BatchLimit.meanGradV_agg act hB (lt_of_lt_of_le hB hle) h hs C.x W U v i

variable (μ : ℝ) (ks : ℕ) (η lam ε0 : ℝ)

/-- **The executed Muon state of the expanded batch is that of the distinct batch with aggregated loss derivatives**
    (same width; the initial arrays are those of the smaller program, restricted from the larger). -/
lemma muState_exp (Ws : Idx ((expCfg C B σ s).lay.tK + 1) n → ℝ) (t : ℕ) :
    muState (expCfg C B σ s) μ ks act dact dl η lam Ws ε0 t
      = muState C μ ks act dact dl' η lam (resWs (tK_mono C σ s hle) Ws) ε0 t := by
  induction t with
  | zero =>
    have hcol : ∀ (i : Fin n) (k : ℕ), k ≤ C.d →
        muRw (expCfg C B σ s) μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i k
          = muRw C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl' η lam (resWs (tK_mono C σ s hle) Ws) i k := by
      intro i k hk
      rw [muRw_init (expCfg C B σ s) act dact dl μ ks _ η lam Ws hk i, muRw_init C act dact dl' μ ks _ η lam _ hk i]
      rfl
    have hW : blk Ws 0 = blk (resWs (tK_mono C σ s hle) Ws) 0 := by funext i j; rfl
    simp only [muState]
    rw [hW]
    exact Prod.ext (funext fun i => funext fun k => hcol i k k.2.le)
      (Prod.ext rfl (Prod.ext (funext fun i => hcol i C.d le_rfl) rfl))
  | succ t ih =>
    simp only [muState]
    have hU : bStepU (n := n) (expCfg C B σ s) act dact dl η = bStepU C act dact dl' η := by
      funext W U v i k
      have e := congrFun (congrFun (bGradU_exp hB hle h hs hds W U v) i) k
      simp only [bStepU]
      rw [e]
    have hV : bStepV (n := n) (expCfg C B σ s) act dl η = bStepV C act dl' η := by
      funext W U v i
      have e := congrFun (bGradV_exp hB hle h hs hds W U v) i
      simp only [bStepV]
      rw [e]
    rw [ih, bGradW_exp hB hle h hs hds, hU, hV]
    rfl

end Exp

section Transfer

open Filter Topology

variable {C : Cfg} {B : ℕ} {σ : ℕ → ℕ} {s : ℕ → ℝ} {dl dl' : ℕ → ℝ → ℝ} {act dact : ℝ → ℝ} (hB : 0 < C.B)
  (hle : C.B ≤ B) (h : Agg C.B B σ s dl dl') (hs : ∀ b < B, ∀ z, act (s b * z) = s b * act z)
  (hds : ∀ b < B, s b ≠ 0 → ∀ z, dact (s b * z) = dact z) (μ : ℝ) (ks : ℕ) (η lam ε0 : ℝ) (t b : ℕ) (L : ℝ)
include hB hle h hs hds

/-- **Convergence in probability of the executed output transfers from the distinct batch to the expanded one**: if the
    distinct batch's output on x_(σ b) converges to L, the expanded batch's output on its sample b (|s_b| ≤ 1)
    converges to s_b L (it is s_b times the distinct batch's at every width). -/
theorem output_exp_limit (hb : b < B) (hs1 : |s b| ≤ 1)
    (hL : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n
      {Ws | ε ≤ |BatchLimit.netOut act (muState C μ ks act dact dl' η lam Ws ε0 t).2.1
          (muState C μ ks act dact dl' η lam Ws ε0 t).1 (muState C μ ks act dact dl' η lam Ws ε0 t).2.2.1
          (C.x (σ b)) - L|}) atTop (𝓝 0)) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => Programs.matsLaw ((expCfg C B σ s).lay.tK + 1) n
      {Ws | ε ≤ |BatchLimit.netOut act (muState (expCfg C B σ s) μ ks act dact dl η lam Ws ε0 t).2.1
          (muState (expCfg C B σ s) μ ks act dact dl η lam Ws ε0 t).1
          (muState (expCfg C B σ s) μ ks act dact dl η lam Ws ε0 t).2.2.1 ((expCfg C B σ s).x b) - s b * L|})
      atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hL ε hε) (fun n => zero_le) (fun n => ?_)
  refine le_trans (measure_mono ?_) (Programs.matsLaw_restrict_le (tK_mono C σ s hle) _)
  intro Ws hWs
  simp only [Set.mem_setOf_eq, Set.mem_preimage] at hWs ⊢
  change ε ≤ |BatchLimit.netOut act (muState C μ ks act dact dl' η lam (resWs (tK_mono C σ s hle) Ws) ε0 t).2.1
    (muState C μ ks act dact dl' η lam (resWs (tK_mono C σ s hle) Ws) ε0 t).1
    (muState C μ ks act dact dl' η lam (resWs (tK_mono C σ s hle) Ws) ε0 t).2.2.1 (C.x (σ b)) - L|
  rw [muState_exp hB hle h hs hds μ ks η lam ε0 Ws t] at hWs
  change ε ≤ |BatchLimit.netOut act _ _ _ (fun j => s b * C.x (σ b) j) - s b * L| at hWs
  rw [BatchLimit.netOut_smul _ _ _ _ (hs b hb), ← mul_sub, abs_mul] at hWs
  exact hWs.trans (mul_le_of_le_one_left (abs_nonneg _) hs1)

end Transfer

end TensorEngine.Programs.GenX.MuonBatch
