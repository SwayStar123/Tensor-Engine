/- Repeated inputs: a batch in which several samples share an input trains EXACTLY like the batch of its distinct inputs
   with the loss derivatives of each class aggregated. The batch-mean gradient is a sum over samples of terms that
   depend on the sample only through its input and its loss derivative, and linearly in the latter (δh2 = ℓ'(f) v act'(h2)),
   so the samples of a class add up to one sample of the aggregated loss derivative: for classes σ : sample ↦ distinct
   input, ℓ̃'_u = (B'/B) Σ_(b ∈ class u) ℓ'_b. The Adam run (a function of the gradients) is therefore the same at every
   width, and every statement about the executed network of the distinct batch is one about the repeated batch. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamBatch.Limit
import TensorEngine.Proofs.Programs.Restrict

set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.AdamBatch

variable {d : ℕ}

/-- `c'` is the deduplication of `c` along `σ`: same activation, learning rate and Adam constants; the samples b < B of c
    are inputs x'_(σ b) of c' (so c' has at most as many samples); the loss derivative of a class of c' is
    (B'/B) times the sum over its samples. -/
structure Dedup (c c' : Cfg d) (σ : ℕ → ℕ) : Prop where
  act : c'.act = c.act
  dact : c'.dact = c.dact
  η : c'.η = c.η
  β₁ : c'.β₁ = c.β₁
  β₂ : c'.β₂ = c.β₂
  ε : c'.ε = c.ε
  maps : ∀ b < c.B, σ b < c'.B
  xs : ∀ b < c.B, c.xs b = c'.xs (σ b)
  dl : ∀ u < c'.B, ∀ f, c'.dl u f = (c'.B : ℝ) / c.B * ∑ b ∈ (range c.B).filter (fun b => σ b = u), c.dl b f

variable {c c' : Cfg d} {σ : ℕ → ℕ}

/-- The batch-mean of terms dl_b(θ(σ b)) ψ(σ b): grouping by classes. -/
lemma Dedup.mean_eq (h : Dedup c c' σ) (θ ψ : ℕ → ℝ) :
    (∑ b ∈ range c.B, c.dl b (θ (σ b)) * ψ (σ b)) / c.B = (∑ u ∈ range c'.B, c'.dl u (θ u) * ψ u) / c'.B := by
  have hB : (0 : ℝ) < c.B := by exact_mod_cast c.Bpos
  have hB' : (0 : ℝ) < c'.B := by exact_mod_cast c'.Bpos
  rw [← Finset.sum_fiberwise_of_maps_to (g := σ) (t := range c'.B) (fun b hb => mem_range.2 (h.maps b (mem_range.1 hb)))]
  have : ∀ u ∈ range c'.B, ∑ b ∈ (range c.B).filter (fun b => σ b = u), c.dl b (θ (σ b)) * ψ (σ b)
      = (c.B : ℝ) / c'.B * (c'.dl u (θ u) * ψ u) := by
    intro u hu
    rw [h.dl u (mem_range.1 hu) (θ u)]
    rw [Finset.sum_congr rfl (fun b hb => by rw [(Finset.mem_filter.1 hb).2])]
    rw [← Finset.sum_mul]
    field_simp
  rw [Finset.sum_congr rfl this, ← Finset.mul_sum]
  field_simp


section Linear

variable {n : ℕ}

lemma netDelta2_apply (act dact dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (x : Fin d → ℝ) (i : Fin n) :
    BatchLimit.netDelta2 act dact dlb W U v x i = dlb (BatchLimit.netOut act W U v x) * (v i * dact (BatchLimit.netH2 act W U x i)) := by
  simp only [BatchLimit.netDelta2]; ring

/-- δx1 is linear in the loss derivative at the output. -/
lemma netDx1_eq (act dact dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (x : Fin d → ℝ) (i : Fin n) :
    BatchLimit.netDx1 act dact dlb W U v x i = dlb (BatchLimit.netOut act W U v x)
      * ((∑ l, v l * dact (BatchLimit.netH2 act W U x l) * W l i) * (1 / Real.sqrt n)) := by
  rw [BatchLimit.netDx1_apply]
  simp only [netDelta2_apply]
  rw [← mul_assoc, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun l _ => by ring

end Linear

section Gradients

variable {n : ℕ} (h : Dedup c c' σ)
include h

lemma Dedup.gradV_eq (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) :
    gradV c'.act c'.B c'.xs c'.dl W U v = gradV c.act c.B c.xs c.dl W U v := by
  funext i
  unfold gradV BatchLimit.netGradV
  rw [h.act]
  have e : ∀ b ∈ range c.B, c.dl b (BatchLimit.netOut c.act W U v (c.xs b)) * (1 / (n : ℝ)) * c.act (BatchLimit.netH2 c.act W U (c.xs b) i)
      = c.dl b (BatchLimit.netOut c.act W U v (c'.xs (σ b))) * ((1 / (n : ℝ)) * c.act (BatchLimit.netH2 c.act W U (c'.xs (σ b)) i)) := by
    intro b hb
    rw [h.xs b (mem_range.1 hb)]; ring
  rw [Finset.sum_congr rfl e,
    h.mean_eq (fun u => BatchLimit.netOut c.act W U v (c'.xs u)) (fun u => (1 / (n : ℝ)) * c.act (BatchLimit.netH2 c.act W U (c'.xs u) i))]
  congr 1
  exact Finset.sum_congr rfl fun u _ => by ring

lemma Dedup.gradW_eq (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) :
    gradW c'.act c'.dact c'.B c'.xs c'.dl W U v = gradW c.act c.dact c.B c.xs c.dl W U v := by
  funext i j
  unfold gradW BatchLimit.netGradW
  rw [h.act, h.dact]
  have e : ∀ b ∈ range c.B, 1 / (n : ℝ) * BatchLimit.netDelta2 c.act c.dact (c.dl b) W U v (c.xs b) i * c.act (BatchLimit.netH1 U (c.xs b) j)
        * (1 / Real.sqrt n)
      = c.dl b (BatchLimit.netOut c.act W U v (c'.xs (σ b))) * (1 / (n : ℝ) * (v i * c.dact (BatchLimit.netH2 c.act W U (c'.xs (σ b)) i))
          * c.act (BatchLimit.netH1 U (c'.xs (σ b)) j) * (1 / Real.sqrt n)) := by
    intro b hb
    rw [h.xs b (mem_range.1 hb), netDelta2_apply]; ring
  rw [Finset.sum_congr rfl e,
    h.mean_eq (fun u => BatchLimit.netOut c.act W U v (c'.xs u))
      (fun u => 1 / (n : ℝ) * (v i * c.dact (BatchLimit.netH2 c.act W U (c'.xs u) i)) * c.act (BatchLimit.netH1 U (c'.xs u) j) * (1 / Real.sqrt n))]
  congr 1
  exact Finset.sum_congr rfl fun u _ => by rw [netDelta2_apply]; ring

lemma Dedup.gradU_eq (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) :
    gradU c'.act c'.dact c'.B c'.xs c'.dl W U v = gradU c.act c.dact c.B c.xs c.dl W U v := by
  funext i j
  unfold gradU BatchLimit.netGradU
  rw [h.act, h.dact]
  have e : ∀ b ∈ range c.B, 1 / (n : ℝ) * BatchLimit.netDx1 c.act c.dact (c.dl b) W U v (c.xs b) i * c.dact (BatchLimit.netH1 U (c.xs b) i)
        * c.xs b j
      = c.dl b (BatchLimit.netOut c.act W U v (c'.xs (σ b))) * (1 / (n : ℝ)
          * ((∑ l, v l * c.dact (BatchLimit.netH2 c.act W U (c'.xs (σ b)) l) * W l i) * (1 / Real.sqrt n))
          * c.dact (BatchLimit.netH1 U (c'.xs (σ b)) i) * c'.xs (σ b) j) := by
    intro b hb
    rw [h.xs b (mem_range.1 hb), netDx1_eq]; ring
  rw [Finset.sum_congr rfl e,
    h.mean_eq (fun u => BatchLimit.netOut c.act W U v (c'.xs u))
      (fun u => 1 / (n : ℝ) * ((∑ l, v l * c.dact (BatchLimit.netH2 c.act W U (c'.xs u) l) * W l i) * (1 / Real.sqrt n))
        * c.dact (BatchLimit.netH1 U (c'.xs u) i) * c'.xs u j)]
  congr 1
  exact Finset.sum_congr rfl fun u _ => by rw [netDx1_eq]; ring

end Gradients

section Run

variable {n : ℕ} (h : Dedup c c' σ)
include h

/-- One executed Adam step of the deduplicated batch is the step of the repeated batch (same weights and moments). -/
lemma Dedup.step_eq (S : Net n d) (t : ℕ) : step c' S t = step c S t := by
  unfold step
  simp only [h.gradU_eq, h.gradW_eq, h.gradV_eq, h.η, h.β₁, h.β₂, h.ε]

/-- t executed Adam steps from the same initial network agree at every step. -/
lemma Dedup.run_eq (S0 : Net n d) (t : ℕ) : run c' S0 t = run c S0 t := by
  induction t with
  | zero => rfl
  | succ t ih => show step c' (run c' S0 t) t = step c (run c S0 t) t; rw [ih, h.step_eq]

/-- The network's output on the input of sample b of c is the output of c' on its class's input. -/
lemma Dedup.out_eq (S : Net n d) {b : ℕ} (hb : b < c.B) :
    BatchLimit.netOut c'.act S.W S.U S.v (c'.xs (σ b)) = BatchLimit.netOut c.act S.W S.U S.v (c.xs b) := by
  rw [h.act, h.xs b hb]

/-- Every selectable trained quantity agrees on a sample and its deduplicated class when the network state agrees. -/
lemma Dedup.netQState_eq (S : Net n d) {b : ℕ} (hb : b < c.B) (hdl : c'.dl (σ b) = c.dl b)
    (k : Fin 5) (i : Fin n) :
    netQState c' S k (σ b) i = netQState c S k b i := by
  have hx := h.xs b hb
  fin_cases k <;> simp [netQState, h.act, h.dact, hx, hdl]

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

variable {c c' : Cfg d} {σ : ℕ → ℕ} (h : Dedup c c' σ) (hle : c'.B ≤ c.B) (T t : ℕ)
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

/-- The output deviation-event bound is the observable bound specialized using equal inputs. -/
lemma Dedup.event_le {n b : ℕ} (hb : b < c.B) (ε L : ℝ) :
    matsLaw (K c.B d T + 1) n {Ws | ε ≤ |BatchLimit.netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
        (run c (init c T Ws) t).v (c.xs b) - L|}
      ≤ matsLaw (K c'.B d T + 1) n {Ws | ε ≤ |BatchLimit.netOut c'.act (run c' (init c' T Ws) t).W (run c' (init c' T Ws) t).U
        (run c' (init c' T Ws) t).v (c'.xs (σ b)) - L|} := by
  simpa only [h.out_eq _ hb] using
    h.observable_event_le hle T t (fun n S => BatchLimit.netOut c.act S.W S.U S.v (c.xs b)) ε L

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

/-- **Convergence in probability transfers from the deduplicated batch to the repeated one**: if the executed output of
    c' on the input of the class of sample b converges in probability to L, so does the executed output of c on x_b. -/
theorem Dedup.toConst {b : ℕ} (hb : b < c.B) {L : ℝ}
    (hL : ToConst (M := K c'.B d T + 1) (fun n Ws => BatchLimit.netOut c'.act (run c' (init c' T Ws) t).W
        (run c' (init c' T Ws) t).U (run c' (init c' T Ws) t).v (c'.xs (σ b))) L) :
    ToConst (M := K c.B d T + 1) (fun n Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
        (run c (init c T Ws) t).v (c.xs b)) L := by
  apply h.observable_toConst hle T t (fun n S => BatchLimit.netOut c.act S.W S.U S.v (c.xs b))
  simpa only [h.out_eq _ hb] using hL

end Transfer

end TensorEngine.Programs.AdamBatch
