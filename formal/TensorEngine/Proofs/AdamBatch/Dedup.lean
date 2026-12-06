/- Signed-batch deduplication for executed Adam and its selectable quantities. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamBatch.Limit
import TensorEngine.Proofs.Programs.Restrict
import TensorEngine.Proofs.Programs.BatchDedup

set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open TensorEngine.BatchLimit (SignedBatch)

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
  batch : SignedBatch c.act c.dact c.B c'.B σ s c.dl c'.dl c.xs c'.xs

variable {c c' : Cfg d} {σ : ℕ → ℕ} {s : ℕ → ℝ}

/-! ### The trained quantities of a signed copy -/

/-- The quantity read for sample b of a signed class: the δh2 of a zero sample is the readout weight (index 3). -/
def qIdx (s : ℝ) (k : Fin 5) : Fin 5 := if s = 0 ∧ k = 4 then 3 else k

/-- The factor of that quantity: s for h1, act(h1), h2; 1 for v; s r for δh2 (r the loss-derivative ratio), and z for
    the δh2 of a zero sample (its δh2 is ℓ'_b(0) act'(0) v). -/
def qCoef (s r z : ℝ) (k : Fin 5) : ℝ := ![s, s, s, 1, if s = 0 then z else s * r] k

section Run

variable {n : ℕ} (h : Dedup c c' σ s)
include h

/-- Executed Adam agrees on the two batches from any initial weights and moments. -/
lemma Dedup.run_eq (S0 : Net n d) (t : ℕ) : run c' S0 t = run c S0 t := by
  symm
  refine h.batch.run_eq c.Bpos c'.Bpos (fun S : Net n d => (S.U, S.W, S.v))
    (stepMean c.η c.β₁ c.β₂ c.ε) (r := run c S0) (r' := run c' S0) rfl (fun _ => rfl) ?_ t
  intro t
  simp only [run, step, h.act, h.dact, h.η, h.β₁, h.β₂, h.ε]

/-- The output of a signed copy scales by its sign. -/
lemma Dedup.out_eq (S : Net n d) {b : ℕ} (hb : b < c.B) :
    BatchLimit.netOut c.act S.W S.U S.v (c.xs b) = s b * BatchLimit.netOut c'.act S.W S.U S.v (c'.xs (σ b)) := by
  rw [h.act]
  exact h.batch.out_eq S.W S.U S.v hb

/-- **Every selectable trained quantity of sample b is a fixed multiple of one of its class's**, when the sample's loss
    derivative at s_b f is s_b r times the class's at f (s_b ≠ 0). -/
lemma Dedup.netQState_eq (S : Net n d) {b : ℕ} (hb : b < c.B) (r : ℝ)
    (hdl : s b ≠ 0 → ∀ f, c.dl b (s b * f) = s b * r * c'.dl (σ b) f) (k : Fin 5) (i : Fin n) :
    netQState c S k b i = qCoef (s b) r (c.dl b 0 * c.dact 0) k * netQState c' S (qIdx (s b) k) (σ b) i := by
  have hx := h.batch.xs b hb
  have hs := h.batch.act_s b hb
  have e1 : BatchLimit.netH1 S.U (c.xs b) i = s b * BatchLimit.netH1 S.U (c'.xs (σ b)) i := by
    rw [hx]
    exact BatchLimit.netH1_smul _ _ _ _
  have e2 : BatchLimit.netH2 c.act S.W S.U (c.xs b) i = s b * BatchLimit.netH2 c'.act S.W S.U (c'.xs (σ b)) i := by
    rw [hx, h.act]
    exact BatchLimit.netH2_smul _ _ _ hs i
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
    · simp only [netQState, qIdx, qCoef, ed, h0, hdl h0, h.batch.dact_s b hb h0, h.act, h.dact]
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
  have hcol := initRows_restrict (d := d) (K_mono d T hle) Ws
    (fun i k hk => ⟨_, aA_init c T Ws hk i⟩)
    (fun i k hk => ⟨_, aA_init c' T (resWs (K_mono d T hle) Ws) hk i⟩)
  have hU : (fun (i : Fin n) (j : Fin d) => aA c T Ws i j) =
      fun (i : Fin n) (j : Fin d) => aA c' T (resWs (K_mono d T hle) Ws) i j :=
    funext fun i => funext fun j => hcol i j j.2.le
  have hv := funext fun i => hcol i d le_rfl
  simp only [init, ← hU, ← hv]
  rfl

end InitEq

/-! ### The limit transfers -/

section Transfer

open Filter Topology InProb

variable {c c' : Cfg d} {σ : ℕ → ℕ} {s : ℕ → ℝ} (h : Dedup c c' σ s) (hle : c'.B ≤ c.B) (T t : ℕ)
include h hle

/-- **Convergence in probability of every trained-network observable transfers from a deduplicated batch.**
    Taking `F` to be an empirical pseudo-Lipschitz average of `BatchLimit.netH1`, `BatchLimit.netH2`, or `v` gives the corresponding
    non-output limits for a repeated batch. -/
theorem Dedup.observable_toConst (F : ∀ n, Net n d → ℝ) {L : ℝ}
    (hL : ToConst (M := K c'.B d T + 1) (fun n Ws => F n (run c' (init c' T Ws) t)) L) :
    ToConst (M := K c.B d T + 1) (fun n Ws => F n (run c (init c T Ws) t)) L := by
  refine toConst_restrict (K_mono d T hle) ?_ hL
  intro n Ws
  rw [init_resWs T hle Ws, h.run_eq]

/-- Convergence of an observable of the whole finite training trajectory transfers through restriction. -/
theorem Dedup.trajectory_toConst (F : ∀ n, (ℕ → Net n d) → ℝ) {L : ℝ}
    (hL : ToConst (M := K c'.B d T + 1) (fun n Ws => F n (fun t => run c' (init c' T Ws) t)) L) :
    ToConst (M := K c.B d T + 1) (fun n Ws => F n (fun t => run c (init c T Ws) t)) L := by
  refine toConst_restrict (K_mono d T hle) ?_ hL
  intro n Ws
  simp_rw [init_resWs T hle Ws, h.run_eq]

/-- **Convergence in probability transfers from the deduplicated batch to the expanded one**: if the executed output
    of c' on the input of the class of sample b converges in probability to L, the executed output of c on x_b converges
    to s_b L. -/
theorem Dedup.toConst {b : ℕ} (hb : b < c.B) {L : ℝ}
    (hL : ToConst (M := K c'.B d T + 1) (fun n Ws => BatchLimit.netOut c'.act (run c' (init c' T Ws) t).W
        (run c' (init c' T Ws) t).U (run c' (init c' T Ws) t).v (c'.xs (σ b))) L) :
    ToConst (M := K c.B d T + 1) (fun n Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
        (run c (init c T Ws) t).v (c.xs b)) (s b * L) := by
  refine toConst_restrict_smul (K_mono d T hle) ?_ hL
  intro n Ws
  rw [init_resWs T hle Ws, h.run_eq, h.out_eq _ hb]

end Transfer

end TensorEngine.Programs.AdamBatch
