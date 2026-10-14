/- Repeated inputs for batch Muon: a batch in which every sample is repeated m times trains exactly like the batch of the
   distinct samples. The batch-mean gradient (1/B) Σ_b g(x_b) of the repeated batch (B = m B', x_b = x'_(b/m)) is
   (1/(m B')) m Σ_u g(x'_u) = the distinct batch's, so the executed state (SGD on U and v, Muon on W, which see the
   gradients only) coincides at every width; and the program's initial arrays agree. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.MuonBatch.Net
import TensorEngine.Proofs.MuonBatch.RowsProg
import TensorEngine.Proofs.Programs.Restrict

set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

/-- The m-fold repetition of every sample: B = m B' samples, sample b has the input x'_(b / m). -/
def repCfg (m : ℕ) (C : Cfg) : Cfg := ⟨C.T, m * C.B, C.d, fun b => C.x (b / m)⟩

lemma sum_range_div {m : ℕ} (hm : 0 < m) (B : ℕ) (g : ℕ → ℝ) :
    ∑ b ∈ range (m * B), g (b / m) = m * ∑ u ∈ range B, g u := by
  induction B with
  | zero => simp
  | succ B ih =>
    rw [Nat.mul_succ, Finset.sum_range_add, ih, Finset.sum_range_succ]
    have : ∀ x ∈ range m, g ((m * B + x) / m) = g B := by
      intro x hx
      rw [Nat.mul_add_div hm, Nat.div_eq_of_lt (Finset.mem_range.1 hx), add_zero]
    rw [Finset.sum_congr rfl this, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    ring

lemma e_le_tK' (C : Cfg) : C.lay.e ≤ C.lay.tK := by unfold Lay.tK; omega

/-- The program of the distinct batch is a prefix of the repeated batch's. -/
lemma tK_mono {m : ℕ} (hm : 0 < m) (C : Cfg) : C.lay.tK + 1 ≤ (repCfg m C).lay.tK + 1 := by
  have h1 : C.T * C.B ≤ C.T * (m * C.B) := Nat.mul_le_mul_left _ (Nat.le_mul_of_pos_left _ hm)
  have h2 : C.B ≤ m * C.B := Nat.le_mul_of_pos_left _ hm
  show C.lay.tK + 1 ≤ (C.d + 1 + (2 * (C.T * (m * C.B)) + 3) * (C.T * (m * C.B) + m * C.B)) + 1
  unfold Lay.tK Lay.bsz
  show C.d + 1 + (2 * (C.T * C.B) + 3) * (C.T * C.B + C.B) + 1 ≤ _
  have : (2 * (C.T * C.B) + 3) * (C.T * C.B + C.B) ≤ (2 * (C.T * (m * C.B)) + 3) * (C.T * (m * C.B) + m * C.B) :=
    Nat.mul_le_mul (by omega) (by omega)
  omega

section Initial

variable (C : Cfg) (act dact dl : ℝ → ℝ) {n : ℕ}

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

section Rep

variable {m : ℕ} (hm : 0 < m) (C : Cfg) (act dact dl : ℝ → ℝ) {n : ℕ}
include hm

/-- The batch-mean of any per-sample quantity is unchanged by repeating every sample m times. -/
lemma mean_rep (g : ℕ → ℝ) :
    1 / ((repCfg m C).B : ℝ) * ∑ b : Fin (repCfg m C).B, g (b / m) = 1 / (C.B : ℝ) * ∑ u : Fin C.B, g u := by
  show 1 / ((m * C.B : ℕ) : ℝ) * ∑ b : Fin (m * C.B), g (b / m) = _
  rw [Fin.sum_univ_eq_sum_range (fun b => g (b / m)) (m * C.B), sum_range_div hm, Fin.sum_univ_eq_sum_range g C.B]
  rcases Nat.eq_zero_or_pos C.B with h | h
  · simp [h]
  · have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
    have hB : (C.B : ℝ) ≠ 0 := by exact_mod_cast h.ne'
    push_cast
    field_simp

lemma bGradW_rep (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) :
    bGradW (repCfg m C) act dact dl W U v = bGradW C act dact dl W U v := by
  funext i j
  exact mean_rep hm C (fun u => nGradW act dact dl W U v (C.x u) i j)

lemma bGradU_rep (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) :
    bGradU (repCfg m C) act dact dl W U v = bGradU C act dact dl W U v := by
  funext i k
  exact mean_rep hm C (fun u => nGradU act dact dl W U v (C.x u) i k)

lemma bGradV_rep (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) :
    bGradV (repCfg m C) act dl W U v = bGradV C act dl W U v := by
  funext i
  exact mean_rep hm C (fun u => nGradV act dl W U v (C.x u) i)

lemma bStepU_rep (η : ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) :
    bStepU (repCfg m C) act dact dl η W U v = bStepU C act dact dl η W U v := by
  funext i k
  have := bGradU_rep hm C act dact dl W U v
  simp only [bStepU]
  rw [this]

lemma bStepV_rep (η : ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) :
    bStepV (repCfg m C) act dl η W U v = bStepV C act dl η W U v := by
  funext i
  have := bGradV_rep hm C act dl W U v
  simp only [bStepV]
  rw [this]

variable (μ : ℝ) (ks : ℕ) (η lam ε0 : ℝ)

/-- **The executed Muon state of the repeated batch is that of the distinct batch** (same width; the initial arrays
    are those of the smaller program, restricted from the larger). -/
lemma muState_rep (Ws : Idx ((repCfg m C).lay.tK + 1) n → ℝ) (t : ℕ) :
    muState (repCfg m C) μ ks act dact dl η lam Ws ε0 t
      = muState C μ ks act dact dl η lam (resWs (tK_mono hm C) Ws) ε0 t := by
  induction t with
  | zero =>
    have hU : ∀ (i : Fin n) (k : Fin C.d),
        muRw (repCfg m C) μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i (k : ℕ)
          = muRw C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam (resWs (tK_mono hm C) Ws) i (k : ℕ) := by
      intro i k
      rw [muRw_init (repCfg m C) act dact dl μ ks _ η lam Ws (show (k : ℕ) ≤ C.d from k.2.le) i,
        muRw_init C act dact dl μ ks _ η lam _ (show (k : ℕ) ≤ C.d from k.2.le) i]
      rfl
    have hv : ∀ i : Fin n, muRw (repCfg m C) μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i C.d
        = muRw C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam (resWs (tK_mono hm C) Ws) i C.d := by
      intro i
      rw [muRw_init (repCfg m C) act dact dl μ ks _ η lam Ws (show C.d ≤ C.d from le_rfl) i,
        muRw_init C act dact dl μ ks _ η lam _ (show C.d ≤ C.d from le_rfl) i]
      rfl
    have hW : blk Ws 0 = blk (resWs (tK_mono hm C) Ws) 0 := by funext i j; rfl
    simp only [muState]
    rw [hW]
    exact Prod.ext (funext fun i => funext fun k => hU i k) (Prod.ext rfl (Prod.ext (funext fun i => hv i) rfl))
  | succ t ih =>
    simp only [muState]
    rw [ih, bGradW_rep hm, bStepU_rep hm, bStepV_rep hm]
    rfl

end Rep


section Transfer

open Filter Topology

variable {m : ℕ} (hm : 0 < m) (C : Cfg) (μ : ℝ) (ks : ℕ) (act dact dl : ℝ → ℝ) (η lam ε0 : ℝ) (t b : ℕ) (ε L : ℝ) {n : ℕ}
include hm

/-- The event of the repeated batch (executed output on sample b far from L) has at most the probability of the event of
    the distinct batch (output on the input of the class b / m). -/
lemma event_rep_le :
    Programs.matsLaw ((repCfg m C).lay.tK + 1) n
      {Ws | ε ≤ |nOut act (muState (repCfg m C) μ ks act dact dl η lam Ws ε0 t).2.1
          (muState (repCfg m C) μ ks act dact dl η lam Ws ε0 t).1 (muState (repCfg m C) μ ks act dact dl η lam Ws ε0 t).2.2.1
          ((repCfg m C).x b) - L|}
      ≤ Programs.matsLaw (C.lay.tK + 1) n
      {Ws | ε ≤ |nOut act (muState C μ ks act dact dl η lam Ws ε0 t).2.1
          (muState C μ ks act dact dl η lam Ws ε0 t).1 (muState C μ ks act dact dl η lam Ws ε0 t).2.2.1
          (C.x (b / m)) - L|} := by
  refine le_trans (measure_mono ?_) (Programs.matsLaw_restrict_le (tK_mono hm C) _)
  intro Ws hWs
  simp only [Set.mem_setOf_eq, Set.mem_preimage] at hWs ⊢
  change ε ≤ |nOut act (muState C μ ks act dact dl η lam (resWs (tK_mono hm C) Ws) ε0 t).2.1
    (muState C μ ks act dact dl η lam (resWs (tK_mono hm C) Ws) ε0 t).1
    (muState C μ ks act dact dl η lam (resWs (tK_mono hm C) Ws) ε0 t).2.2.1 (C.x (b / m)) - L|
  rw [← muState_rep hm C act dact dl μ ks η lam ε0 Ws t]
  exact hWs

/-- **Convergence in probability of the executed output transfers from the distinct batch to the repeated one.** -/
theorem output_rep_limit
    (hL : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n
      {Ws | ε ≤ |nOut act (muState C μ ks act dact dl η lam Ws ε0 t).2.1
          (muState C μ ks act dact dl η lam Ws ε0 t).1 (muState C μ ks act dact dl η lam Ws ε0 t).2.2.1
          (C.x (b / m)) - L|}) atTop (𝓝 0)) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => Programs.matsLaw ((repCfg m C).lay.tK + 1) n
      {Ws | ε ≤ |nOut act (muState (repCfg m C) μ ks act dact dl η lam Ws ε0 t).2.1
          (muState (repCfg m C) μ ks act dact dl η lam Ws ε0 t).1 (muState (repCfg m C) μ ks act dact dl η lam Ws ε0 t).2.2.1
          ((repCfg m C).x b) - L|}) atTop (𝓝 0) :=
  tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hL ε hε) (fun n => zero_le)
    (fun n => event_rep_le hm C μ ks act dact dl η lam ε0 t b ε L)

end Transfer

end TensorEngine.Programs.GenX.MuonBatch
