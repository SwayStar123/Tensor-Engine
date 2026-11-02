/- Repeated, antipodal and zero inputs for batch SGD: an expanded batch (`expCfg c B σ s`: B samples, sample b has the
   input s_b x_(σ b) of the distinct batch c, no evaluation inputs) with act(s_b z) = s_b act(z) and, if s_b ≠ 0,
   act'(s_b z) = act'(z) trains exactly like c with the aggregated per-sample loss derivatives (`Programs.Agg`), so the
   executed output of the expanded batch has s_b times the limit of c at the class σ b. For tanh with the logistic loss,
   signed labels s_b y_b = κ_(σ b) and m_u nonzero signs in class u, c is the distinct batch with labels κ_u and loss
   weights B' m_u / B (`tanh_weighted_out_limit`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.BatchLimit.TanhLogistic
import TensorEngine.Proofs.Programs.Restrict
import TensorEngine.Proofs.Programs.Signs

open Finset MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (Lip lip_tanh lip_dtanh)

namespace Cfg

/-- The expanded batch: B samples, sample b has the input s_b x_(σ b) of c and loss derivative dl b; no evaluation
    inputs. -/
def expCfg (c : Cfg) {B : ℕ} (hB : 0 < B) (σ : ℕ → ℕ) (s : ℕ → ℝ) (dl : ℕ → ℝ → ℝ) : Cfg :=
  ⟨c.d, B, 0, c.T, hB, fun b j => s b * c.X (σ b) j, c.act, c.dact, dl, c.η⟩

variable (c : Cfg)

/-- The program of the distinct batch (no evaluation inputs) is a prefix of the expanded batch's. -/
lemma K_mono {B : ℕ} (hB : 0 < B) (σ : ℕ → ℕ) (s : ℕ → ℝ) (dl : ℕ → ℝ → ℝ) (hE : c.E = 0) (hle : c.B ≤ B) : c.K + 1 ≤ (c.expCfg hB σ s dl).K + 1 := by
  have hP : c.P ≤ (c.expCfg hB σ s dl).P := by
    show c.B + c.E ≤ B + 0
    omega
  have hN : c.N ≤ (c.expCfg hB σ s dl).N := Nat.mul_le_mul_left c.T hP
  unfold K bsz nb o
  have : (2 * c.N + 3) * (c.N + c.P) ≤ (2 * (c.expCfg hB σ s dl).N + 3) * ((c.expCfg hB σ s dl).N + (c.expCfg hB σ s dl).P) :=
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


namespace Cfg

variable {c : Cfg} {B : ℕ} {hB : 0 < B} {σ : ℕ → ℕ} {s : ℕ → ℝ} {dl : ℕ → ℝ → ℝ}
  (hE : c.E = 0) (hle : c.B ≤ B) (h : Agg c.B B σ s dl c.dl) (hs : ∀ b < B, ∀ z, c.act (s b * z) = s b * c.act z)
  (hds : ∀ b < B, s b ≠ 0 → ∀ z, c.dact (s b * z) = c.dact z)
include hE hle h hs hds

/-- **The executed SGD state of the expanded batch is that of the distinct batch** (same width; the initial arrays
    are those of the smaller program, restricted from the larger). -/
lemma tState_exp {n : ℕ} (Ws : Idx ((c.expCfg hB σ s dl).K + 1) n → ℝ) (t : ℕ) :
    (c.expCfg hB σ s dl).tState Ws t = c.tState (resWs (c.K_mono hB σ s dl hE hle) Ws) t := by
  induction t with
  | zero =>
    have hcol : ∀ (i : Fin n) (k : ℕ), k ≤ c.d →
        (c.expCfg hB σ s dl).tRw Ws i k = c.tRw (resWs (c.K_mono hB σ s dl hE hle) Ws) i k := by
      intro i k hk
      rw [(c.expCfg hB σ s dl).tRw_init Ws hk i, c.tRw_init (resWs (c.K_mono hB σ s dl hE hle) Ws) hk i]
      rfl
    have hW : blk Ws 0 = blk (resWs (c.K_mono hB σ s dl hE hle) Ws) 0 := by funext i j; rfl
    simp only [tState]
    rw [hW]
    exact Prod.ext (funext fun i => funext fun k => hcol i k k.2.le)
      (Prod.ext rfl (funext fun i => hcol i c.d le_rfl))
  | succ t ih =>
    simp only [tState]
    rw [ih]
    set S := c.tState (resWs (c.K_mono hB σ s dl hE hle) Ws) t
    refine Prod.ext ?_ (Prod.ext ?_ ?_)
    · funext i k
      show S.1 i k - c.η * n * ((1 / (B : ℝ)) * ∑ b : Fin B, netGradU c.act c.dact (dl b) S.2.1 S.1 S.2.2
          (fun j => s b * c.inp (σ b) j) i k) = S.1 i k - c.η * n * ((1 / (c.B : ℝ)) * ∑ u : Fin c.B,
          netGradU c.act c.dact (c.dl u) S.2.1 S.1 S.2.2 (c.inp u) i k)
      have e := meanGradU_agg c.act c.dact c.hB (lt_of_lt_of_le c.hB hle) h hs hds c.inp S.2.1 S.1 S.2.2 i k
      rw [e]
    · funext i j
      show S.2.1 i j - c.η * n * ((1 / (B : ℝ)) * ∑ b : Fin B, netGradW c.act c.dact (dl b) S.2.1 S.1 S.2.2
          (fun j => s b * c.inp (σ b) j) i j) = S.2.1 i j - c.η * n * ((1 / (c.B : ℝ)) * ∑ u : Fin c.B,
          netGradW c.act c.dact (c.dl u) S.2.1 S.1 S.2.2 (c.inp u) i j)
      have e := meanGradW_agg c.act c.dact c.hB (lt_of_lt_of_le c.hB hle) h hs hds c.inp S.2.1 S.1 S.2.2 i j
      rw [e]
    · funext i
      show S.2.2 i - c.η * n * ((1 / (B : ℝ)) * ∑ b : Fin B, netGradV c.act (dl b) S.2.1 S.1 S.2.2
          (fun j => s b * c.inp (σ b) j) i) = S.2.2 i - c.η * n * ((1 / (c.B : ℝ)) * ∑ u : Fin c.B,
          netGradV c.act (c.dl u) S.2.1 S.1 S.2.2 (c.inp u) i)
      have e := meanGradV_agg c.act c.hB (lt_of_lt_of_le c.hB hle) h hs c.inp S.2.1 S.1
        S.2.2 i
      rw [e]

/-- **The expanded batch's executed output has s_b times the distinct batch's limit at the class σ b.** -/
theorem exp_out_limit {L : ℝ} (ha : Lip c.act) (hd : Lip c.dact) (hdB : ∀ x, |c.dact x| ≤ L)
    (hl : ∀ b, Lip (c.dl b)) {t : ℕ} (ht : t ≤ c.T) {b : ℕ} (hb : b < B) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw ((c.expCfg hB σ s dl).K + 1) n {Ws | ε ≤ |netOut c.act
        ((c.expCfg hB σ s dl).tState Ws t).2.1 ((c.expCfg hB σ s dl).tState Ws t).1 ((c.expCfg hB σ s dl).tState Ws t).2.2
        ((c.expCfg hB σ s dl).inp b) - s b * c.momLim (c.outIdx (t * c.P + σ b))|}) atTop (𝓝 0) := by
  intro ε hε
  have hσ : σ b < c.P := by
    show σ b < c.B + c.E
    have := h.1 b hb
    omega
  obtain ⟨ε', hε', hεε⟩ := exists_eps_of_smul hε (s b)
  have hL := c.exec_out_limit_free ha hd hdB hl ht hσ ε' hε'
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hL (fun n => zero_le) (fun n => ?_)
  refine le_trans (measure_mono ?_) (matsLaw_restrict_le (c.K_mono hB σ s dl hE hle) _)
  intro Ws hWs
  simp only [Set.mem_setOf_eq, Set.mem_preimage] at hWs ⊢
  rw [tState_exp hE hle h hs hds Ws t] at hWs
  change ε ≤ |netOut c.act _ _ _ (fun j => s b * c.inp (σ b) j) - s b * _| at hWs
  rw [netOut_smul _ _ _ _ (hs b hb), ← mul_sub, abs_mul] at hWs
  exact hεε _ hWs

end Cfg

/-! ### tanh, logistic loss, unequal multiplicities -/

/-- The distinct tanh batch (no evaluation inputs) with per-class loss weights w_u. -/
def wTanhCfg (d B' T : ℕ) (hB' : 0 < B') (X : ℕ → ℕ → ℝ) (y w : ℕ → ℝ) (η : ℝ) : Cfg :=
  ⟨d, B', 0, T, hB', X, Real.tanh, fun x => 1 - Real.tanh x ^ 2, fun u f => w u * dlogY (y u) f, η⟩

/-- The signed logistic derivative: s ℓ'_y(s f) = ℓ'_(s y)(f). -/
lemma dlogY_smul (s y f : ℝ) : s * dlogY y (s * f) = dlogY (s * y) f := by
  unfold dlogY
  rw [show y * (s * f) = s * y * f by ring]
  ring

variable {d B B' T : ℕ} (hB : 0 < B) (hB' : 0 < B') {σ mult : ℕ → ℕ} {s ys κ : ℕ → ℝ} {X : ℕ → ℕ → ℝ} {η : ℝ}
  (hmap : ∀ b < B, σ b < B') (hsgn : ∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0)
  (hκ : ∀ b < B, s b ≠ 0 → s b * ys b = κ (σ b))
  (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u) (hmult : ∀ u < B', 0 < mult u)
include hmap hsgn hκ hfiber hmult

/-- **Signed expanded batches, tanh, logistic loss: the expanded batch has s_b times the weighted distinct batch's SGD
    limit.** Sample b has input s_b x_(σ b) (s_b ∈ {1, −1, 0}) and label y_b with s_b y_b = κ_(σ b) when s_b ≠ 0; class u
    has m_u ≥ 1 samples of nonzero sign. Any inputs (any Gram matrix), labels and learning rate. -/
theorem tanh_weighted_out_limit {t : ℕ} (ht : t ≤ T) {b : ℕ} (hb : b < B) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw ((tanhCfg d B 0 T hB (fun b j => s b * X (σ b) j) ys η).K + 1) n
      {Ws | ε ≤ |netOut Real.tanh
        ((tanhCfg d B 0 T hB (fun b j => s b * X (σ b) j) ys η).tState Ws t).2.1
        ((tanhCfg d B 0 T hB (fun b j => s b * X (σ b) j) ys η).tState Ws t).1
        ((tanhCfg d B 0 T hB (fun b j => s b * X (σ b) j) ys η).tState Ws t).2.2
        ((tanhCfg d B 0 T hB (fun b j => s b * X (σ b) j) ys η).inp b)
      - s b * (wTanhCfg d B' T hB' X κ (fun u => (B' : ℝ) * mult u / B) η).momLim
          ((wTanhCfg d B' T hB' X κ (fun u => (B' : ℝ) * mult u / B) η).outIdx (t * B' + σ b))|}) atTop (𝓝 0) := by
  let c := wTanhCfg d B' T hB' X κ (fun u => (B' : ℝ) * mult u / B) η
  have hagg : Agg c.B B σ s (fun b => dlogY (ys b)) c.dl :=
    agg_fibers s _ (fun u => dlogY (κ u)) hmap (fun b hb h0 f => by rw [dlogY_smul, hκ b hb h0]) hfiber
  have hl : ∀ u, Lip (c.dl u) := fun u => by
    obtain ⟨L, hL0, hL⟩ := lip_dlogY (κ u)
    refine ⟨|(B' : ℝ) * mult u / B| * L, by positivity, fun f f' => ?_⟩
    show |(B' : ℝ) * mult u / B * dlogY (κ u) f - (B' : ℝ) * mult u / B * dlogY (κ u) f'| ≤ _
    rw [← mul_sub, abs_mul, mul_assoc]
    exact mul_le_mul_of_nonneg_left (hL f f') (abs_nonneg _)
  have h := Cfg.exp_out_limit (c := c) (hB := hB) (σ := σ) rfl (le_of_fibers hfiber hmult) hagg
    (fun b hb z => GenX.tanh_sign (hsgn b hb) z) (fun b hb h0 z => GenX.dtanh_sign (hsgn b hb) h0 z) lip_tanh
    lip_dtanh Programs.GenX.abs_dtanh_le_one hl ht hb
  have hP : c.P = B' := by show B' + 0 = B'; rfl
  rw [hP] at h
  exact h

end TensorEngine.BatchLimit
