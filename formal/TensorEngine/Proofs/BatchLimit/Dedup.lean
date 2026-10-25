/- Repeated inputs with any multiplicities for batch SGD: an expanded batch (`expCfg c B σ`: B samples, sample b has the
   input x_(σ b) of the distinct batch c, no evaluation inputs) trains exactly like c with the aggregated per-sample loss
   derivatives (`Programs.Agg`), so the executed output of the expanded batch has the limit of c at the class σ b.
   For tanh with the logistic loss and multiplicities m_u, c is the distinct batch with loss weights B' m_u / B
   (`tanh_weighted_out_limit`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.BatchLimit.TanhLogistic
import TensorEngine.Proofs.Programs.Fibers
import TensorEngine.Proofs.Programs.Restrict

open Finset MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (Lip lip_tanh lip_dtanh)

namespace Cfg

/-- The expanded batch: B samples, sample b has the input x_(σ b) of c and loss derivative dl b; no evaluation inputs. -/
def expCfg (c : Cfg) {B : ℕ} (hB : 0 < B) (σ : ℕ → ℕ) (dl : ℕ → ℝ → ℝ) : Cfg :=
  ⟨c.d, B, 0, c.T, hB, fun b => c.X (σ b), c.act, c.dact, dl, c.η⟩

variable (c : Cfg)

/-- The program of the distinct batch (no evaluation inputs) is a prefix of the expanded batch's. -/
lemma K_mono {B : ℕ} (hB : 0 < B) (σ : ℕ → ℕ) (dl : ℕ → ℝ → ℝ) (hE : c.E = 0) (hle : c.B ≤ B) : c.K + 1 ≤ (c.expCfg hB σ dl).K + 1 := by
  have hP : c.P ≤ (c.expCfg hB σ dl).P := by
    show c.B + c.E ≤ B + 0
    omega
  have hN : c.N ≤ (c.expCfg hB σ dl).N := Nat.mul_le_mul_left c.T hP
  unfold K bsz nb o
  have : (2 * c.N + 3) * (c.N + c.P) ≤ (2 * (c.expCfg hB σ dl).N + 3) * ((c.expCfg hB σ dl).N + (c.expCfg hB σ dl).P) :=
    Nat.mul_le_mul (by omega) (by omega)
  show c.d + 1 + _ + 1 ≤ c.d + 1 + _ + 1
  omega

variable {n : ℕ}

/-- The first d + 1 columns of the program are the row sums of the matrices 1, ..., d + 1: U and v at init. -/
lemma tRw_init (Ws : Idx (c.K + 1) n → ℝ) {k : ℕ} (hk : k ≤ c.d) (i : Fin n) :
    c.tRw Ws i k = (∑ j, Ws (⟨k + 1, by unfold K o; omega⟩, i, j)) * (1 / Real.sqrt n) := by
  have hk' : k < c.K := by unfold K o; omega
  simp only [Programs.eg, dif_pos hk']
  rw [c.tG_col Ws hk' i]
  have hW : ¬ c.isW k := by unfold isW o; omega
  have htr : c.tTr k = false := by unfold tTr o; simp; omega
  have hmat : c.tMat k = ⟨k + 1, by unfold K o; omega⟩ := by
    unfold tMat; rw [if_neg hW]; exact Fin.ext (by simp; unfold K o; omega)
  have hphi : ∀ m u : Fin k → ℝ, c.tPhi k m u = 1 := fun m u => by
    unfold tPhi o; rw [if_neg (by omega), if_neg (by omega)]
  simp only [htr, Bool.false_eq_true, if_false, Ops.linear_apply, hphi, hmat, mul_one, blk]

end Cfg

section Linear

variable (act dact dl : ℝ → ℝ) {n d : ℕ} (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
  (x : Fin d → ℝ)

/-- The per-example gradients are linear in the loss derivative at the output. -/
lemma netGradW_dl (i j : Fin n) :
    netGradW act dact dl W U v x i j = dl (netOut act W U v x) * netGradW act dact (fun _ => 1) W U v x i j := by
  unfold netGradW netDelta2
  ring

lemma netGradU_dl (i : Fin n) (k : Fin d) :
    netGradU act dact dl W U v x i k = dl (netOut act W U v x) * netGradU act dact (fun _ => 1) W U v x i k := by
  unfold netGradU netDx1 netDelta2
  rw [Ops.linearT_apply, Ops.linearT_apply, show ∑ l, dl (netOut act W U v x) * v l * dact (netH2 act W U x l) * W l i
      = dl (netOut act W U v x) * ∑ l, 1 * v l * dact (netH2 act W U x l) * W l i by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun l _ => by ring]
  ring

lemma netGradV_dl (i : Fin n) :
    netGradV act dl W U v x i = dl (netOut act W U v x) * netGradV act (fun _ => 1) W U v x i := by
  unfold netGradV
  ring

end Linear

namespace Cfg

variable {c : Cfg} {B : ℕ} {hB : 0 < B} {σ : ℕ → ℕ} {dl : ℕ → ℝ → ℝ}
  (hE : c.E = 0) (hle : c.B ≤ B) (h : Agg c.B B σ dl c.dl)
include hE hle h

/-- **The executed SGD state of the expanded batch is that of the distinct batch** (same width; the initial arrays
    are those of the smaller program, restricted from the larger). -/
lemma tState_exp {n : ℕ} (Ws : Idx ((c.expCfg hB σ dl).K + 1) n → ℝ) (t : ℕ) :
    (c.expCfg hB σ dl).tState Ws t = c.tState (resWs (c.K_mono hB σ dl hE hle) Ws) t := by
  have hmean := mean_agg c.hB hle h
  induction t with
  | zero =>
    have hcol : ∀ (i : Fin n) (k : ℕ), k ≤ c.d →
        (c.expCfg hB σ dl).tRw Ws i k = c.tRw (resWs (c.K_mono hB σ dl hE hle) Ws) i k := by
      intro i k hk
      rw [(c.expCfg hB σ dl).tRw_init Ws hk i, c.tRw_init (resWs (c.K_mono hB σ dl hE hle) Ws) hk i]
      rfl
    have hW : blk Ws 0 = blk (resWs (c.K_mono hB σ dl hE hle) Ws) 0 := by funext i j; rfl
    simp only [tState]
    rw [hW]
    exact Prod.ext (funext fun i => funext fun k => hcol i k k.2.le)
      (Prod.ext rfl (funext fun i => hcol i c.d le_rfl))
  | succ t ih =>
    simp only [tState]
    rw [ih]
    set S := c.tState (resWs (c.K_mono hB σ dl hE hle) Ws) t
    refine Prod.ext ?_ (Prod.ext ?_ ?_)
    · funext i k
      show S.1 i k - c.η * n * ((1 / (B : ℝ)) * ∑ b : Fin B, netGradU c.act c.dact (dl b) S.2.1 S.1 S.2.2
          (c.inp (σ b)) i k) = S.1 i k - c.η * n * ((1 / (c.B : ℝ)) * ∑ u : Fin c.B,
          netGradU c.act c.dact (c.dl u) S.2.1 S.1 S.2.2 (c.inp u) i k)
      rw [Finset.sum_congr rfl (fun (b : Fin B) _ => netGradU_dl c.act c.dact (dl b) S.2.1 S.1 S.2.2 _ i k),
        Finset.sum_congr rfl (fun (u : Fin c.B) _ => netGradU_dl c.act c.dact (c.dl u) S.2.1 S.1 S.2.2 _ i k),
        hmean (fun u => netOut c.act S.2.1 S.1 S.2.2 (c.inp u))
          (fun u => netGradU c.act c.dact (fun _ => 1) S.2.1 S.1 S.2.2 (c.inp u) i k)]
    · funext i j
      show S.2.1 i j - c.η * n * ((1 / (B : ℝ)) * ∑ b : Fin B, netGradW c.act c.dact (dl b) S.2.1 S.1 S.2.2
          (c.inp (σ b)) i j) = S.2.1 i j - c.η * n * ((1 / (c.B : ℝ)) * ∑ u : Fin c.B,
          netGradW c.act c.dact (c.dl u) S.2.1 S.1 S.2.2 (c.inp u) i j)
      rw [Finset.sum_congr rfl (fun (b : Fin B) _ => netGradW_dl c.act c.dact (dl b) S.2.1 S.1 S.2.2 _ i j),
        Finset.sum_congr rfl (fun (u : Fin c.B) _ => netGradW_dl c.act c.dact (c.dl u) S.2.1 S.1 S.2.2 _ i j),
        hmean (fun u => netOut c.act S.2.1 S.1 S.2.2 (c.inp u))
          (fun u => netGradW c.act c.dact (fun _ => 1) S.2.1 S.1 S.2.2 (c.inp u) i j)]
    · funext i
      show S.2.2 i - c.η * n * ((1 / (B : ℝ)) * ∑ b : Fin B, netGradV c.act (dl b) S.2.1 S.1 S.2.2
          (c.inp (σ b)) i) = S.2.2 i - c.η * n * ((1 / (c.B : ℝ)) * ∑ u : Fin c.B,
          netGradV c.act (c.dl u) S.2.1 S.1 S.2.2 (c.inp u) i)
      rw [Finset.sum_congr rfl (fun (b : Fin B) _ => netGradV_dl c.act (dl b) S.2.1 S.1 S.2.2 _ i),
        Finset.sum_congr rfl (fun (u : Fin c.B) _ => netGradV_dl c.act (c.dl u) S.2.1 S.1 S.2.2 _ i),
        hmean (fun u => netOut c.act S.2.1 S.1 S.2.2 (c.inp u))
          (fun u => netGradV c.act (fun _ => 1) S.2.1 S.1 S.2.2 (c.inp u) i)]

/-- **The expanded batch's executed output has the distinct batch's limit at the class σ b.** -/
theorem exp_out_limit {L : ℝ} (ha : Lip c.act) (hd : Lip c.dact) (hdB : ∀ x, |c.dact x| ≤ L)
    (hl : ∀ b, Lip (c.dl b)) {t : ℕ} (ht : t ≤ c.T) {b : ℕ} (hb : b < B) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw ((c.expCfg hB σ dl).K + 1) n {Ws | ε ≤ |netOut c.act
        ((c.expCfg hB σ dl).tState Ws t).2.1 ((c.expCfg hB σ dl).tState Ws t).1 ((c.expCfg hB σ dl).tState Ws t).2.2
        ((c.expCfg hB σ dl).inp b) - c.momLim (c.outIdx (t * c.P + σ b))|}) atTop (𝓝 0) := by
  intro ε hε
  have hσ : σ b < c.P := by
    show σ b < c.B + c.E
    have := h.1 b hb
    omega
  have hL := c.exec_out_limit_free ha hd hdB hl ht hσ ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hL (fun n => zero_le) (fun n => ?_)
  refine le_trans (measure_mono ?_) (matsLaw_restrict_le (c.K_mono hB σ dl hE hle) _)
  intro Ws hWs
  simp only [Set.mem_setOf_eq, Set.mem_preimage] at hWs ⊢
  rw [tState_exp hE hle h Ws t] at hWs
  exact hWs

end Cfg

/-! ### tanh, logistic loss, unequal multiplicities -/

/-- The distinct tanh batch (no evaluation inputs) with per-class loss weights w_u. -/
def wTanhCfg (d B' T : ℕ) (hB' : 0 < B') (X : ℕ → ℕ → ℝ) (y w : ℕ → ℝ) (η : ℝ) : Cfg :=
  ⟨d, B', 0, T, hB', X, Real.tanh, fun x => 1 - Real.tanh x ^ 2, fun u f => w u * dlogY (y u) f, η⟩

variable {d B B' T : ℕ} (hB : 0 < B) (hB' : 0 < B') {σ mult : ℕ → ℕ} {X : ℕ → ℕ → ℝ} {y : ℕ → ℝ} {η : ℝ}
  (hmap : ∀ b < B, σ b < B') (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u).card = mult u)
  (hmult : ∀ u < B', 0 < mult u)
include hmap hfiber hmult

/-- **Unequal multiplicities, tanh, logistic loss: the expanded batch has the weighted distinct batch's SGD limit.**
    Sample b of the expanded batch has input x_(σ b) and label y_(σ b); class u has m_u ≥ 1 samples. Any inputs (any
    Gram matrix), labels and learning rate. -/
theorem tanh_weighted_out_limit {t : ℕ} (ht : t ≤ T) {b : ℕ} (hb : b < B) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw ((tanhCfg d B 0 T hB (fun b => X (σ b)) (fun b => y (σ b)) η).K + 1) n
      {Ws | ε ≤ |netOut Real.tanh
        ((tanhCfg d B 0 T hB (fun b => X (σ b)) (fun b => y (σ b)) η).tState Ws t).2.1
        ((tanhCfg d B 0 T hB (fun b => X (σ b)) (fun b => y (σ b)) η).tState Ws t).1
        ((tanhCfg d B 0 T hB (fun b => X (σ b)) (fun b => y (σ b)) η).tState Ws t).2.2
        ((tanhCfg d B 0 T hB (fun b => X (σ b)) (fun b => y (σ b)) η).inp b)
      - (wTanhCfg d B' T hB' X y (fun u => (B' : ℝ) * mult u / B) η).momLim
          ((wTanhCfg d B' T hB' X y (fun u => (B' : ℝ) * mult u / B) η).outIdx (t * B' + σ b))|}) atTop (𝓝 0) := by
  let c := wTanhCfg d B' T hB' X y (fun u => (B' : ℝ) * mult u / B) η
  have hagg : Agg c.B B σ (fun b => dlogY (y (σ b))) c.dl := agg_fibers (fun u => dlogY (y u)) hmap hfiber
  have hl : ∀ u, Lip (c.dl u) := fun u => by
    obtain ⟨L, hL0, hL⟩ := lip_dlogY (y u)
    refine ⟨|(B' : ℝ) * mult u / B| * L, by positivity, fun f f' => ?_⟩
    show |(B' : ℝ) * mult u / B * dlogY (y u) f - (B' : ℝ) * mult u / B * dlogY (y u) f'| ≤ _
    rw [← mul_sub, abs_mul, mul_assoc]
    exact mul_le_mul_of_nonneg_left (hL f f') (abs_nonneg _)
  have h := Cfg.exp_out_limit (c := c) (hB := hB) (σ := σ) rfl (le_of_fibers hfiber hmult) hagg lip_tanh lip_dtanh
    dtanh_bdd hl ht hb
  have hP : c.P = B' := by show B' + 0 = B'; rfl
  rw [hP] at h
  exact h

end TensorEngine.BatchLimit
