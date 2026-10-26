/- Expanded batches: a batch whose inputs are signed copies s_b x'_(σ b) of the inputs of a batch of distinct inputs
   (s_b = 1: a repeated input; −1: an antipodal one, act odd and act' even; 0: a zero input, act(0) = 0) trains EXACTLY
   like the distinct batch with the loss derivatives of each class aggregated, ℓ̃'_u(f) = (B'/B) Σ_(σ b = u) s_b ℓ'_b(s_b f)
   (`Programs.Agg`): each per-sample gradient is s_b ℓ'_b(s_b f) times the class's gradient for the loss derivative 1
   (`BatchLimit.netGrad*_smul`), so the batch-mean gradients agree (`BatchLimit.meanGrad*_agg`). The Adam run (a function
   of the gradients) is therefore the same at every width; the output on sample b is s_b times its class's, and every
   statement about the executed network of the distinct batch is one about the expanded batch. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamBatch.Limit
import TensorEngine.Proofs.Programs.Restrict

set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.AdamBatch

variable {d : ℕ}

/-- `c'` is the deduplication of `c` along σ with signs s: same activation, learning rate and Adam constants; sample b
    of c has the input s_b x'_(σ b); act(s_b z) = s_b act(z) and, if s_b ≠ 0, act'(s_b z) = act'(z); the loss derivatives
    aggregate (`Programs.Agg`). -/
structure Dedup (c c' : Cfg d) (σ : ℕ → ℕ) (s : ℕ → ℝ) : Prop where
  act : c'.act = c.act
  dact : c'.dact = c.dact
  η : c'.η = c.η
  β₁ : c'.β₁ = c.β₁
  β₂ : c'.β₂ = c.β₂
  ε : c'.ε = c.ε
  agg : Agg c'.B c.B σ s c.dl c'.dl
  act_s : ∀ b < c.B, ∀ z, c.act (s b * z) = s b * c.act z
  dact_s : ∀ b < c.B, s b ≠ 0 → ∀ z, c.dact (s b * z) = c.dact z
  xs : ∀ b < c.B, c.xs b = fun j => s b * c'.xs (σ b) j

variable {c c' : Cfg d} {σ : ℕ → ℕ} {s : ℕ → ℝ}

section Gradients

variable {n : ℕ}

lemma gradV_mean (act : ℝ → ℝ) (B : ℕ) (xs : ℕ → Fin d → ℝ) (dl : ℕ → ℝ → ℝ) (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (i : Fin n) :
    gradV act B xs dl W U v i = 1 / (B : ℝ) * ∑ b : Fin B, BatchLimit.netGradV act (dl b) W U v (xs b) i := by
  unfold gradV BatchLimit.netGradV
  rw [Fin.sum_univ_eq_sum_range (fun b => dl b (BatchLimit.netOut act W U v (xs b)) * (1 / (n : ℝ))
    * act (BatchLimit.netH2 act W U (xs b) i)) B]
  ring

lemma gradW_mean (act dact : ℝ → ℝ) (B : ℕ) (xs : ℕ → Fin d → ℝ) (dl : ℕ → ℝ → ℝ) (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (i j : Fin n) :
    gradW act dact B xs dl W U v i j
      = 1 / (B : ℝ) * ∑ b : Fin B, BatchLimit.netGradW act dact (dl b) W U v (xs b) i j := by
  unfold gradW BatchLimit.netGradW
  rw [Fin.sum_univ_eq_sum_range (fun b => 1 / (n : ℝ) * BatchLimit.netDelta2 act dact (dl b) W U v (xs b) i
    * act (BatchLimit.netH1 U (xs b) j) * (1 / Real.sqrt n)) B]
  ring

lemma gradU_mean (act dact : ℝ → ℝ) (B : ℕ) (xs : ℕ → Fin d → ℝ) (dl : ℕ → ℝ → ℝ) (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (i : Fin n) (j : Fin d) :
    gradU act dact B xs dl W U v i j
      = 1 / (B : ℝ) * ∑ b : Fin B, BatchLimit.netGradU act dact (dl b) W U v (xs b) i j := by
  unfold gradU BatchLimit.netGradU
  rw [Fin.sum_univ_eq_sum_range (fun b => 1 / (n : ℝ) * BatchLimit.netDx1 act dact (dl b) W U v (xs b) i
    * dact (BatchLimit.netH1 U (xs b) i) * xs b j) B]
  ring

variable (h : Dedup c c' σ s)
include h

/-- The expanded batch's inputs, as the signed copies of the classes' (inside the sums over Fin c.B). -/
lemma Dedup.xs_fin (b : Fin c.B) : c.xs b = fun j => s b * c'.xs (σ b) j := h.xs b b.2

lemma Dedup.gradV_eq (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) :
    gradV c'.act c'.B c'.xs c'.dl W U v = gradV c.act c.B c.xs c.dl W U v := by
  funext i
  have e : ∑ b : Fin c.B, BatchLimit.netGradV c.act (c.dl b) W U v (c.xs b) i
      = ∑ b : Fin c.B, BatchLimit.netGradV c.act (c.dl b) W U v (fun k => s b * c'.xs (σ b) k) i :=
    Finset.sum_congr rfl fun b _ => by rw [h.xs_fin b]
  rw [gradV_mean, gradV_mean, h.act, e]
  exact (BatchLimit.meanGradV_agg c.act c'.Bpos c.Bpos h.agg h.act_s c'.xs W U v i).symm

lemma Dedup.gradW_eq (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) :
    gradW c'.act c'.dact c'.B c'.xs c'.dl W U v = gradW c.act c.dact c.B c.xs c.dl W U v := by
  funext i j
  have e : ∑ b : Fin c.B, BatchLimit.netGradW c.act c.dact (c.dl b) W U v (c.xs b) i j
      = ∑ b : Fin c.B, BatchLimit.netGradW c.act c.dact (c.dl b) W U v (fun k => s b * c'.xs (σ b) k) i j :=
    Finset.sum_congr rfl fun b _ => by rw [h.xs_fin b]
  rw [gradW_mean, gradW_mean, h.act, h.dact, e]
  exact (BatchLimit.meanGradW_agg c.act c.dact c'.Bpos c.Bpos h.agg h.act_s h.dact_s c'.xs W U v i j).symm

lemma Dedup.gradU_eq (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) :
    gradU c'.act c'.dact c'.B c'.xs c'.dl W U v = gradU c.act c.dact c.B c.xs c.dl W U v := by
  funext i j
  have e : ∑ b : Fin c.B, BatchLimit.netGradU c.act c.dact (c.dl b) W U v (c.xs b) i j
      = ∑ b : Fin c.B, BatchLimit.netGradU c.act c.dact (c.dl b) W U v (fun k => s b * c'.xs (σ b) k) i j :=
    Finset.sum_congr rfl fun b _ => by rw [h.xs_fin b]
  rw [gradU_mean, gradU_mean, h.act, h.dact, e]
  exact (BatchLimit.meanGradU_agg c.act c.dact c'.Bpos c.Bpos h.agg h.act_s h.dact_s c'.xs W U v i j).symm

end Gradients

/-! ### The trained quantities of a signed copy -/

/-- The quantity read for sample b of a signed class: the δh2 of a zero sample is the readout weight (index 3). -/
def qIdx (s : ℝ) (k : Fin 5) : Fin 5 := if s = 0 ∧ k = 4 then 3 else k

/-- The factor of that quantity: s for h1, act(h1), h2; 1 for v; s r for δh2 (r the loss-derivative ratio), and z for
    the δh2 of a zero sample (its δh2 is ℓ'_b(0) act'(0) v). -/
def qCoef (s r z : ℝ) (k : Fin 5) : ℝ := ![s, s, s, 1, if s = 0 then z else s * r] k

lemma qIdx_one (k : Fin 5) : qIdx 1 k = k := by simp [qIdx]

lemma qCoef_one (z : ℝ) (k : Fin 5) : qCoef 1 1 z k = 1 := by fin_cases k <;> simp [qCoef]

section Run

variable {n : ℕ} (h : Dedup c c' σ s)
include h

/-- One executed Adam step of the deduplicated batch is the step of the expanded batch (same weights and moments). -/
lemma Dedup.step_eq (S : Net n d) (t : ℕ) : step c' S t = step c S t := by
  unfold step
  simp only [h.gradU_eq, h.gradW_eq, h.gradV_eq, h.η, h.β₁, h.β₂, h.ε]

/-- t executed Adam steps from the same initial network agree at every step. -/
lemma Dedup.run_eq (S0 : Net n d) (t : ℕ) : run c' S0 t = run c S0 t := by
  induction t with
  | zero => rfl
  | succ t ih => show step c' (run c' S0 t) t = step c (run c S0 t) t; rw [ih, h.step_eq]

/-- The network's output on the input of sample b of c is s_b times the output of c' on its class's input. -/
lemma Dedup.out_eq (S : Net n d) {b : ℕ} (hb : b < c.B) :
    BatchLimit.netOut c.act S.W S.U S.v (c.xs b) = s b * BatchLimit.netOut c'.act S.W S.U S.v (c'.xs (σ b)) := by
  rw [h.act, h.xs b hb, BatchLimit.netOut_smul _ _ _ _ (h.act_s b hb)]

/-- **Every selectable trained quantity of sample b is a fixed multiple of one of its class's**, when the sample's loss
    derivative at s_b f is s_b r times the class's at f (s_b ≠ 0). -/
lemma Dedup.netQState_eq (S : Net n d) {b : ℕ} (hb : b < c.B) (r : ℝ)
    (hdl : s b ≠ 0 → ∀ f, c.dl b (s b * f) = s b * r * c'.dl (σ b) f) (k : Fin 5) (i : Fin n) :
    netQState c S k b i = qCoef (s b) r (c.dl b 0 * c.dact 0) k * netQState c' S (qIdx (s b) k) (σ b) i := by
  have hx := h.xs b hb
  have hs := h.act_s b hb
  have e1 : BatchLimit.netH1 S.U (c.xs b) i = s b * BatchLimit.netH1 S.U (c'.xs (σ b)) i := by
    rw [hx, BatchLimit.netH1_smul]
  have e2 : BatchLimit.netH2 c.act S.W S.U (c.xs b) i = s b * BatchLimit.netH2 c'.act S.W S.U (c'.xs (σ b)) i := by
    rw [hx, BatchLimit.netH2_smul _ _ _ hs, h.act]
  have ed : BatchLimit.netDelta2 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) i
      = c.dl b (s b * BatchLimit.netOut c'.act S.W S.U S.v (c'.xs (σ b))) * S.v i
        * c.dact (s b * BatchLimit.netH2 c'.act S.W S.U (c'.xs (σ b)) i) := by
    unfold BatchLimit.netDelta2
    rw [h.out_eq S hb, e2]
  fin_cases k
  · simp [netQState, qIdx, qCoef, e1]
  · simp [netQState, qIdx, qCoef, e1, hs, h.act]
  · simp [netQState, qIdx, qCoef, e2]
  · simp [netQState, qIdx, qCoef]
  · by_cases h0 : s b = 0
    · simp only [netQState, qIdx, qCoef, ed, h0, zero_mul]
      simp
      ring
    · simp only [netQState, qIdx, qCoef, ed, h0, hdl h0, h.dact_s b hb h0, h.act, h.dact]
      simp
      unfold BatchLimit.netDelta2
      ring

end Run

/-! ### The initial network does not depend on the batch -/

section Init

variable (c : Cfg d) (T : ℕ) {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ)

/-- The first d + 1 columns of the program are the row sums of the matrices 1, ..., d + 1: U and v at init. -/
lemma aA_init {k : ℕ} (hk : k ≤ d) (i : Fin n) :
    aA c T Ws i k = (∑ j, Ws (⟨k + 1, by unfold K; omega⟩, i, j)) * (1 / Real.sqrt n) := by
  have hK : k < K c.B d T := by unfold K; omega
  rw [aA_col c T Ws hK i]
  have hW : ¬ IsW d k := by unfold IsW; omega
  have htr : aTr d k = false := by unfold aTr; simp; omega
  have hmat : aMat c.B d T k = ⟨k + 1, by unfold K; omega⟩ := by
    unfold aMat; rw [if_neg hW]; exact Fin.ext (by simp; unfold K; omega)
  have hphi : ∀ u z : ℕ → ℝ, phiRow c k u z = 1 := fun u z => by
    unfold phiRow; rw [if_neg (by omega), if_neg (by omega)]
  simp only [htr, Bool.false_eq_true, if_false, Ops.linear_apply, hphi, hmat, mul_one, blk]

end Init

lemma K_mono {B B' : ℕ} (d T : ℕ) (h : B' ≤ B) : K B' d T + 1 ≤ K B d T + 1 := by
  unfold K
  have : (T + 1) * B' ≤ (T + 1) * B := Nat.mul_le_mul_left _ h
  omega

section InitEq

variable {c c' : Cfg d} {σ : ℕ → ℕ} (T : ℕ) {n : ℕ} (hle : c'.B ≤ c.B) (Ws : Idx (K c.B d T + 1) n → ℝ)

/-- The initial network read from the (restricted) program arrays is the same for c and its deduplication. -/
lemma init_resWs :
    init c' T (resWs (K_mono d T hle) Ws) = init c T Ws := by
  have hU : ∀ (i : Fin n) (k : ℕ), k ≤ d →
      aA c' T (resWs (K_mono d T hle) Ws) i k = aA c T Ws i k := by
    intro i k hk
    rw [aA_init c' T _ hk i, aA_init c T Ws hk i]
    rfl
  have e1 : (fun (i : Fin n) (j : Fin d) => aA c' T (resWs (K_mono d T hle) Ws) i (j : ℕ))
      = fun (i : Fin n) (j : Fin d) => aA c T Ws i (j : ℕ) := by funext i j; exact hU i j j.2.le
  have e2 : blk (resWs (K_mono d T hle) Ws) 0 = blk Ws 0 := by funext i j; rfl
  have e3 : (fun (i : Fin n) => aA c' T (resWs (K_mono d T hle) Ws) i d) = fun i => aA c T Ws i d := by
    funext i; exact hU i d le_rfl
  unfold init
  simp only [e1, e2, e3]

end InitEq

/-! ### The limit transfers -/

section Transfer

open Filter Topology InProb

variable {c c' : Cfg d} {σ : ℕ → ℕ} {s : ℕ → ℝ} (h : Dedup c c' σ s) (hle : c'.B ≤ c.B) (T t : ℕ)
include h hle

/-- The deviation-event bound for any observable of the trained network transfers from the deduplicated batch. -/
lemma Dedup.observable_event_le (F : ∀ n, Net n d → ℝ) {n : ℕ} (ε L : ℝ) :
    matsLaw (K c.B d T + 1) n {Ws | ε ≤ |F n (run c (init c T Ws) t) - L|}
      ≤ matsLaw (K c'.B d T + 1) n {Ws | ε ≤ |F n (run c' (init c' T Ws) t) - L|} := by
  refine le_trans (measure_mono ?_) (matsLaw_restrict_le (K_mono d T hle) _)
  intro Ws hWs
  simp only [Set.mem_setOf_eq, Set.mem_preimage] at hWs ⊢
  change ε ≤ |F n (run c' (init c' T (resWs (K_mono d T hle) Ws)) t) - L|
  rw [init_resWs T hle Ws, h.run_eq]
  exact hWs

/-- The output deviation-event bound: sample b's output is s_b times its class's (|s_b| ≤ 1). -/
lemma Dedup.event_le {n b : ℕ} (hb : b < c.B) (hs1 : |s b| ≤ 1) (ε L : ℝ) :
    matsLaw (K c.B d T + 1) n {Ws | ε ≤ |BatchLimit.netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
        (run c (init c T Ws) t).v (c.xs b) - s b * L|}
      ≤ matsLaw (K c'.B d T + 1) n {Ws | ε ≤ |BatchLimit.netOut c'.act (run c' (init c' T Ws) t).W (run c' (init c' T Ws) t).U
        (run c' (init c' T Ws) t).v (c'.xs (σ b)) - L|} := by
  refine le_trans (measure_mono fun Ws hWs => ?_) (h.observable_event_le hle T t
    (fun n S => BatchLimit.netOut c'.act S.W S.U S.v (c'.xs (σ b))) ε L)
  simp only [Set.mem_setOf_eq] at hWs ⊢
  rw [h.out_eq _ hb, ← mul_sub, abs_mul] at hWs
  exact hWs.trans (mul_le_of_le_one_left (abs_nonneg _) hs1)

/-- **Convergence in probability of every trained-network observable transfers from a deduplicated batch.**
    Taking `F` to be an empirical pseudo-Lipschitz average of `BatchLimit.netH1`, `BatchLimit.netH2`, or `v` gives the corresponding
    non-output limits for a repeated batch. -/
theorem Dedup.observable_toConst (F : ∀ n, Net n d → ℝ) {L : ℝ}
    (hL : ToConst (M := K c'.B d T + 1) (fun n Ws => F n (run c' (init c' T Ws) t)) L) :
    ToConst (M := K c.B d T + 1) (fun n Ws => F n (run c (init c T Ws) t)) L := by
  intro ε hε
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hL ε hε) (fun n => zero_le)
    (fun n => h.observable_event_le hle T t F ε L)

/-- Convergence of an observable of the whole finite training trajectory transfers through restriction. -/
theorem Dedup.trajectory_toConst (F : ∀ n, (ℕ → Net n d) → ℝ) {L : ℝ}
    (hL : ToConst (M := K c'.B d T + 1) (fun n Ws => F n (fun t => run c' (init c' T Ws) t)) L) :
    ToConst (M := K c.B d T + 1) (fun n Ws => F n (fun t => run c (init c T Ws) t)) L := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hL ε hε) (fun n => zero_le) (fun n => ?_)
  refine le_trans (measure_mono ?_) (matsLaw_restrict_le (K_mono d T hle) _)
  intro Ws hWs
  simp only [Set.mem_setOf_eq, Set.mem_preimage] at hWs ⊢
  change ε ≤ |F n (fun t => run c' (init c' T (resWs (K_mono d T hle) Ws)) t) - L|
  simp_rw [init_resWs T hle Ws, h.run_eq]
  exact hWs

/-- **Convergence in probability transfers from the deduplicated batch to the expanded one**: if the executed output
    of c' on the input of the class of sample b converges in probability to L, the executed output of c on x_b converges
    to s_b L (|s_b| ≤ 1). -/
theorem Dedup.toConst {b : ℕ} (hb : b < c.B) (hs1 : |s b| ≤ 1) {L : ℝ}
    (hL : ToConst (M := K c'.B d T + 1) (fun n Ws => BatchLimit.netOut c'.act (run c' (init c' T Ws) t).W
        (run c' (init c' T Ws) t).U (run c' (init c' T Ws) t).v (c'.xs (σ b))) L) :
    ToConst (M := K c.B d T + 1) (fun n Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
        (run c (init c T Ws) t).v (c.xs b)) (s b * L) := by
  intro ε hε
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hL ε hε) (fun n => zero_le)
    (fun n => h.event_le hle T t hb hs1 ε L)

end Transfer

end TensorEngine.Programs.AdamBatch
