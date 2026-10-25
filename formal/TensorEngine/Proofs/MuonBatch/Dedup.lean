/- Repeated inputs for batch Muon: a batch whose samples are drawn, with any multiplicities, from a batch of distinct
   inputs trains exactly like the distinct batch with aggregated per-sample loss derivatives. Sample b of the expanded
   batch (`expCfg C B σ`, B samples) has the input x_(σ b) of the distinct batch C; the batch-mean gradient is a sum of
   per-sample terms linear in ℓ'_b(f_b), so with ℓ̃'_u = (B_C/B) Σ_(σ b = u) ℓ'_b the gradients, hence the executed
   state (SGD on U and v, Muon on W, which see the gradients only) coincide at every width; and the program's initial
   arrays agree. Equal multiplicities m (`repCfg`) give ℓ̃' = ℓ'; unequal ones give the weights B_C m_u / B. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.MuonBatch.Net
import TensorEngine.Proofs.MuonBatch.RowsProg
import TensorEngine.Proofs.Programs.Restrict

set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

/-- The expanded batch: B samples, sample b has the input x_(σ b) of C. -/
def expCfg (C : Cfg) (B : ℕ) (σ : ℕ → ℕ) : Cfg := ⟨C.T, B, C.d, fun b => C.x (σ b)⟩

/-- The m-fold repetition of every sample: B = m B' samples, sample b has the input x'_(b / m). -/
abbrev repCfg (m : ℕ) (C : Cfg) : Cfg := expCfg C (m * C.B) (· / m)

/-- The samples with σ b = u for σ b = b / m: the m consecutive indices u m, ..., u m + m − 1. -/
lemma card_fiber_div {m B' u : ℕ} (hm : 0 < m) (hu : u < B') :
    ((range (m * B')).filter (fun b => b / m = u)).card = m := by
  have : (range (m * B')).filter (fun b => b / m = u) = Finset.Ico (u * m) (u * m + m) := by
    ext b
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]
    have key : b / m = u ↔ u * m ≤ b ∧ b < u * m + m := by
      rw [le_antisymm_iff, Nat.le_div_iff_mul_le hm, ← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hm]
      rw [Nat.succ_mul]
      exact And.comm
    constructor
    · rintro ⟨_, h⟩
      exact key.1 h
    · rintro ⟨h1, h2⟩
      refine ⟨?_, key.2 ⟨h1, h2⟩⟩
      have : u * m + m ≤ B' * m := by
        have := Nat.mul_le_mul_right m (Nat.succ_le_of_lt hu)
        rwa [Nat.succ_mul] at this
      rw [mul_comm m B']
      omega
  rw [this, Nat.card_Ico, Nat.add_sub_cancel_left]

lemma e_le_tK' (C : Cfg) : C.lay.e ≤ C.lay.tK := by unfold Lay.tK; omega

/-- The program of the distinct batch is a prefix of the expanded batch's. -/
lemma tK_mono (C : Cfg) {B : ℕ} (σ : ℕ → ℕ) (hle : C.B ≤ B) : C.lay.tK + 1 ≤ (expCfg C B σ).lay.tK + 1 := by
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

section Linear

variable (act dact dl : ℝ → ℝ) {n d : ℕ} (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
  (x : Fin d → ℝ)

/-- The per-sample gradients are linear in the loss derivative at the output. -/
lemma nGradW_dl (i j : Fin n) :
    nGradW act dact dl W U v x i j = dl (nOut act W U v x) * nGradW act dact (fun _ => 1) W U v x i j := by
  unfold nGradW nDelta2
  ring

lemma nGradU_dl (i : Fin n) (k : Fin d) :
    nGradU act dact dl W U v x i k = dl (nOut act W U v x) * nGradU act dact (fun _ => 1) W U v x i k := by
  unfold nGradU nDx1 nDelta2
  rw [Ops.linearT_apply, Ops.linearT_apply, show ∑ l, dl (nOut act W U v x) * v l * dact (nH2 act W U x l) * W l i
      = dl (nOut act W U v x) * ∑ l, 1 * v l * dact (nH2 act W U x l) * W l i by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun l _ => by ring]
  ring

lemma nGradV_dl (i : Fin n) :
    nGradV act dl W U v x i = dl (nOut act W U v x) * nGradV act (fun _ => 1) W U v x i := by
  unfold nGradV
  ring

end Linear

section Exp

variable (C : Cfg) {B : ℕ} (σ : ℕ → ℕ) (dl dl' : ℕ → ℝ → ℝ)

/-- `dl'` aggregates `dl` over the fibers of σ: the expanded batch of B samples deduplicates to C. -/
def Agg : Prop :=
  (∀ b < B, σ b < C.B) ∧ ∀ u < C.B, ∀ f, dl' u f = (C.B : ℝ) / B * ∑ b ∈ (range B).filter (fun b => σ b = u), dl b f

variable {C σ dl dl'} (hB : 0 < C.B) (hle : C.B ≤ B) (h : Agg C σ dl dl' (B := B))
include hB hle h

/-- The batch-mean of terms dl_b(θ(σ b)) ψ(σ b): grouping by classes. -/
lemma mean_exp (θ ψ : ℕ → ℝ) :
    1 / (B : ℝ) * ∑ b : Fin B, dl b (θ (σ b)) * ψ (σ b) = 1 / (C.B : ℝ) * ∑ u : Fin C.B, dl' u (θ u) * ψ u := by
  have hB' : (0 : ℝ) < C.B := by exact_mod_cast hB
  have hBB : (0 : ℝ) < B := by exact_mod_cast lt_of_lt_of_le hB hle
  rw [Fin.sum_univ_eq_sum_range (fun b => dl b (θ (σ b)) * ψ (σ b)) B,
    Fin.sum_univ_eq_sum_range (fun u => dl' u (θ u) * ψ u) C.B,
    ← Finset.sum_fiberwise_of_maps_to (g := σ) (t := range C.B) (fun b hb => mem_range.2 (h.1 b (mem_range.1 hb)))]
  have e : ∀ u ∈ range C.B, ∑ b ∈ (range B).filter (fun b => σ b = u), dl b (θ (σ b)) * ψ (σ b)
      = (B : ℝ) / C.B * (dl' u (θ u) * ψ u) := by
    intro u hu
    rw [h.2 u (mem_range.1 hu) (θ u), Finset.sum_congr rfl (fun b hb => by rw [(Finset.mem_filter.1 hb).2]),
      ← Finset.sum_mul]
    field_simp
  rw [Finset.sum_congr rfl e, ← Finset.mul_sum]
  field_simp

variable (act dact : ℝ → ℝ) {n : ℕ}

lemma bGradW_exp (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) :
    bGradW (expCfg C B σ) act dact dl W U v = bGradW C act dact dl' W U v := by
  funext i j
  show 1 / (B : ℝ) * ∑ b : Fin B, nGradW act dact (dl b) W U v (C.x (σ b)) i j
    = 1 / (C.B : ℝ) * ∑ u : Fin C.B, nGradW act dact (dl' u) W U v (C.x u) i j
  rw [Finset.sum_congr rfl (fun (b : Fin B) _ => nGradW_dl act dact (dl b) W U v (C.x (σ b)) i j),
    Finset.sum_congr rfl (fun (u : Fin C.B) _ => nGradW_dl act dact (dl' u) W U v (C.x u) i j)]
  exact mean_exp hB hle h (fun u => nOut act W U v (C.x u)) (fun u => nGradW act dact (fun _ => 1) W U v (C.x u) i j)

lemma bGradU_exp (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) :
    bGradU (expCfg C B σ) act dact dl W U v = bGradU C act dact dl' W U v := by
  refine funext fun i => funext fun (k : Fin C.d) => ?_
  show 1 / (B : ℝ) * ∑ b : Fin B, nGradU act dact (dl b) W U v (C.x (σ b)) i k
    = 1 / (C.B : ℝ) * ∑ u : Fin C.B, nGradU act dact (dl' u) W U v (C.x u) i k
  rw [Finset.sum_congr rfl (fun (b : Fin B) _ => nGradU_dl act dact (dl b) W U v (C.x (σ b)) i k),
    Finset.sum_congr rfl (fun (u : Fin C.B) _ => nGradU_dl act dact (dl' u) W U v (C.x u) i k)]
  exact mean_exp hB hle h (fun u => nOut act W U v (C.x u)) (fun u => nGradU act dact (fun _ => 1) W U v (C.x u) i k)

lemma bGradV_exp (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) :
    bGradV (expCfg C B σ) act dl W U v = bGradV C act dl' W U v := by
  funext i
  show 1 / (B : ℝ) * ∑ b : Fin B, nGradV act (dl b) W U v (C.x (σ b)) i
    = 1 / (C.B : ℝ) * ∑ u : Fin C.B, nGradV act (dl' u) W U v (C.x u) i
  rw [Finset.sum_congr rfl (fun (b : Fin B) _ => nGradV_dl act (dl b) W U v (C.x (σ b)) i),
    Finset.sum_congr rfl (fun (u : Fin C.B) _ => nGradV_dl act (dl' u) W U v (C.x u) i)]
  exact mean_exp hB hle h (fun u => nOut act W U v (C.x u)) (fun u => nGradV act (fun _ => 1) W U v (C.x u) i)

variable (μ : ℝ) (ks : ℕ) (η lam ε0 : ℝ)

/-- **The executed Muon state of the expanded batch is that of the distinct batch with aggregated loss derivatives**
    (same width; the initial arrays are those of the smaller program, restricted from the larger). -/
lemma muState_exp (Ws : Idx ((expCfg C B σ).lay.tK + 1) n → ℝ) (t : ℕ) :
    muState (expCfg C B σ) μ ks act dact dl η lam Ws ε0 t
      = muState C μ ks act dact dl' η lam (resWs (tK_mono C σ hle) Ws) ε0 t := by
  induction t with
  | zero =>
    have hcol : ∀ (i : Fin n) (k : ℕ), k ≤ C.d →
        muRw (expCfg C B σ) μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i k
          = muRw C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl' η lam (resWs (tK_mono C σ hle) Ws) i k := by
      intro i k hk
      rw [muRw_init (expCfg C B σ) act dact dl μ ks _ η lam Ws hk i, muRw_init C act dact dl' μ ks _ η lam _ hk i]
      rfl
    have hW : blk Ws 0 = blk (resWs (tK_mono C σ hle) Ws) 0 := by funext i j; rfl
    simp only [muState]
    rw [hW]
    exact Prod.ext (funext fun i => funext fun k => hcol i k k.2.le)
      (Prod.ext rfl (Prod.ext (funext fun i => hcol i C.d le_rfl) rfl))
  | succ t ih =>
    simp only [muState]
    have hU : bStepU (n := n) (expCfg C B σ) act dact dl η = bStepU C act dact dl' η := by
      funext W U v i k
      have e := congrFun (congrFun (bGradU_exp hB hle h act dact W U v) i) k
      simp only [bStepU]
      rw [e]
    have hV : bStepV (n := n) (expCfg C B σ) act dl η = bStepV C act dl' η := by
      funext W U v i
      have e := congrFun (bGradV_exp hB hle h act W U v) i
      simp only [bStepV]
      rw [e]
    rw [ih, bGradW_exp hB hle h, hU, hV]
    rfl

end Exp

section Transfer

open Filter Topology

variable {C : Cfg} {B : ℕ} {σ : ℕ → ℕ} {dl dl' : ℕ → ℝ → ℝ} (hB : 0 < C.B) (hle : C.B ≤ B)
  (h : Agg C σ dl dl' (B := B)) (μ : ℝ) (ks : ℕ) (act dact : ℝ → ℝ) (η lam ε0 : ℝ) (t b : ℕ) (L : ℝ)
include hB hle h

/-- **Convergence in probability of the executed output transfers from the distinct batch to the expanded one**: if the
    distinct batch's output on x_(σ b) converges to L, so does the expanded batch's output on its sample b. -/
theorem output_exp_limit
    (hL : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n
      {Ws | ε ≤ |nOut act (muState C μ ks act dact dl' η lam Ws ε0 t).2.1
          (muState C μ ks act dact dl' η lam Ws ε0 t).1 (muState C μ ks act dact dl' η lam Ws ε0 t).2.2.1
          (C.x (σ b)) - L|}) atTop (𝓝 0)) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => Programs.matsLaw ((expCfg C B σ).lay.tK + 1) n
      {Ws | ε ≤ |nOut act (muState (expCfg C B σ) μ ks act dact dl η lam Ws ε0 t).2.1
          (muState (expCfg C B σ) μ ks act dact dl η lam Ws ε0 t).1
          (muState (expCfg C B σ) μ ks act dact dl η lam Ws ε0 t).2.2.1 ((expCfg C B σ).x b) - L|}) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hL ε hε) (fun n => zero_le) (fun n => ?_)
  refine le_trans (measure_mono ?_) (Programs.matsLaw_restrict_le (tK_mono C σ hle) _)
  intro Ws hWs
  simp only [Set.mem_setOf_eq, Set.mem_preimage] at hWs ⊢
  change ε ≤ |nOut act (muState C μ ks act dact dl' η lam (resWs (tK_mono C σ hle) Ws) ε0 t).2.1
    (muState C μ ks act dact dl' η lam (resWs (tK_mono C σ hle) Ws) ε0 t).1
    (muState C μ ks act dact dl' η lam (resWs (tK_mono C σ hle) Ws) ε0 t).2.2.1 (C.x (σ b)) - L|
  rw [← muState_exp hB hle h act dact μ ks η lam ε0 Ws t]
  exact hWs

end Transfer

/-- The m-fold repetition with the per-sample loss derivatives of the classes aggregates to the distinct batch. -/
lemma agg_rep {m : ℕ} (hm : 0 < m) (C : Cfg) (dl : ℕ → ℝ → ℝ) :
    Agg C (· / m) (fun b => dl (b / m)) dl (B := m * C.B) := by
  refine ⟨fun b hb => (Nat.div_lt_iff_lt_mul hm).2 (by rw [mul_comm]; exact hb), fun u hu f => ?_⟩
  rw [Finset.sum_congr rfl (fun b hb => show dl (b / m) f = dl u f by rw [show b / m = u from (Finset.mem_filter.1 hb).2]),
    Finset.sum_const, nsmul_eq_mul, card_fiber_div hm hu]
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  rcases Nat.eq_zero_or_pos C.B with h0 | hB
  · omega
  have hB' : (C.B : ℝ) ≠ 0 := by exact_mod_cast hB.ne'
  push_cast
  field_simp

/-- Every class has a sample: the distinct batch is no larger than the expanded one. -/
lemma le_of_fibers {B B' : ℕ} {σ mult : ℕ → ℕ}
    (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u).card = mult u) (hmult : ∀ u < B', 0 < mult u) :
    B' ≤ B := by
  have h := card_le_card_of_surjOn σ (s := range B) (t := range B') fun u hu => by
    have hu' := mem_range.1 hu
    obtain ⟨b, hb⟩ := card_pos.1 ((hfiber u hu').symm ▸ hmult u hu')
    exact ⟨b, (mem_filter.1 hb).1, (mem_filter.1 hb).2⟩
  simpa using h

/-- Class loss derivatives g weighted by the normalised multiplicities B_C m_u / B aggregate the expanded batch's. -/
lemma agg_fibers (C : Cfg) {B : ℕ} {σ mult : ℕ → ℕ} (g : ℕ → ℝ → ℝ) (hmap : ∀ b < B, σ b < C.B)
    (hfiber : ∀ u < C.B, ((range B).filter fun b => σ b = u).card = mult u) :
    Agg C σ (fun b => g (σ b)) (fun u f => (C.B : ℝ) * mult u / B * g u f) (B := B) := by
  refine ⟨hmap, fun u hu f => ?_⟩
  rw [Finset.sum_congr rfl (fun b hb => show g (σ b) f = g u f by rw [(Finset.mem_filter.1 hb).2]),
    Finset.sum_const, nsmul_eq_mul, hfiber u hu]
  ring

end TensorEngine.Programs.GenX.MuonBatch
