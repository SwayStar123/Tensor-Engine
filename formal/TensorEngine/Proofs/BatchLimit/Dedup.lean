/- Signed batches for the executed batch SGD program. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.BatchLimit.TanhLogistic
import TensorEngine.Proofs.Programs.Restrict
import TensorEngine.Proofs.Programs.BatchDedup

open Finset MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (Lip lip_tanh lip_dtanh)

namespace Cfg

/-- The expanded batch: B samples, sample b has the input s_b x_(σ b) of c and loss derivative dl b; no evaluation
    inputs. -/
def expCfg (c : Cfg) {B : ℕ} (hB : 0 < B) (σ : ℕ → ℕ) (s : ℕ → ℝ) (dl : ℕ → ℝ → ℝ) : Cfg :=
  ⟨c.d, B, 0, c.T, hB, signedInputs σ s c.X, c.act, c.dact, dl, c.η⟩

variable (c : Cfg)

/-- The program of the distinct batch (no evaluation inputs) is a prefix of the expanded batch's. -/
lemma K_mono {B : ℕ} (hB : 0 < B) (σ : ℕ → ℕ) (s : ℕ → ℝ) (dl : ℕ → ℝ → ℝ) (hE : c.E = 0) (hle : c.B ≤ B) : c.K + 1 ≤ (c.expCfg hB σ s dl).K + 1 := by
  have hP : c.P ≤ (c.expCfg hB σ s dl).P := by
    show c.B + c.E ≤ B + 0
    omega
  exact Nat.add_le_add_right (Nat.add_le_add_left (train_blocks_mono c.T hP) (c.d + 1)) 1

variable {n : ℕ}


end Cfg


namespace Cfg

variable {c : Cfg} {B : ℕ} {hB : 0 < B} {σ : ℕ → ℕ} {s : ℕ → ℝ} {dl : ℕ → ℝ → ℝ}
  (hE : c.E = 0) (hle : c.B ≤ B) (h : Agg c.B B σ s dl c.dl) (hs : ∀ b < B, ∀ z, c.act (s b * z) = s b * c.act z)
  (hds : ∀ b < B, s b ≠ 0 → ∀ z, c.dact (s b * z) = c.dact z)

private def stepMean {n d : ℕ} (η : ℝ) (S G : Weights n d) : Weights n d :=
  (fun i j => S.1 i j - η * n * G.1 i j,
   fun i j => S.2.1 i j - η * n * G.2.1 i j,
   fun i => S.2.2 i - η * n * G.2.2 i)

private lemma tState_succ_mean {n : ℕ} (c : Cfg) (Ws : Idx (c.K + 1) n → ℝ) (t : ℕ) :
    let S := c.tState Ws t
    c.tState Ws (t + 1) = stepMean c.η S (meanGrads c.act c.dact c.B c.inp c.dl S.2.1 S.1 S.2.2) := rfl

include hE hle h hs hds

/-- **The executed SGD state of the expanded batch is that of the distinct batch** (same width; the initial arrays
    are those of the smaller program, restricted from the larger). -/
lemma tState_exp {n : ℕ} (Ws : Idx ((c.expCfg hB σ s dl).K + 1) n → ℝ) (t : ℕ) :
    (c.expCfg hB σ s dl).tState Ws t = c.tState (resWs (c.K_mono hB σ s dl hE hle) Ws) t := by
  let cₑ := c.expCfg hB σ s dl
  let hK := c.K_mono hB σ s dl hE hle
  have hbatch : SignedBatch c.act c.dact B c.B σ s dl c.dl cₑ.inp c.inp := ⟨h, hs, hds, fun _ _ => rfl⟩
  have hcol := initRows_restrict (d := c.d) hK Ws
    (fun i k hk => ⟨_, cₑ.tRw_init Ws hk i⟩) (fun i k hk => ⟨_, c.tRw_init (resWs hK Ws) hk i⟩)
  have h0 : cₑ.tState Ws 0 = c.tState (resWs hK Ws) 0 := by
    simp only [tState]
    exact Prod.ext (funext fun i => funext fun (j : Fin c.d) => hcol i j j.2.le) (Prod.ext rfl (funext fun i => hcol i c.d le_rfl))
  exact hbatch.run_eq hB c.hB id (fun _ => stepMean c.η)
    h0 (tState_succ_mean cₑ Ws) (tState_succ_mean c (resWs hK Ws)) t

/-- The expanded output has the signed limit of the weighted distinct batch. -/
theorem exp_out_limit {L : ℝ} (ha : Lip c.act) (hd : Lip c.dact) (hdB : ∀ x, |c.dact x| ≤ L)
    (hl : ∀ b, Lip (c.dl b)) {t : ℕ} (ht : t ≤ c.T) {b : ℕ} (hb : b < B) :
    InProb.ToConst ((c.expCfg hB σ s dl).spanOutput t b) (s b * c.spanOutputStar t (σ b)) := by
  let e := c.expCfg hB σ s dl
  have hP : c.P ≤ e.P := by
    change c.B + c.E ≤ B + 0
    omega
  have hK : c.spanCfg.lay.tK + 1 ≤ e.spanCfg.lay.tK + 1 :=
    Nat.add_le_add_right (Nat.add_le_add_left (train_blocks_mono c.T hP) (c.d + 1)) 1
  have hσ : σ b < c.P := (h.1 b hb).trans_le (Nat.le_add_right _ _)
  refine toConst_restrict_smul hK (Y' := c.spanOutput t (σ b)) ?_ (c.span_output_limit ha hd hdB hl ht hσ)
  intro n Ws
  unfold spanOutput spanWeights
  dsimp only
  rw [tState_exp hE hle h hs hds]
  have hres : resWs (c.K_mono hB σ s dl hE hle) (resWs e.spanCfg_le Ws) =
      resWs c.spanCfg_le (resWs hK Ws) := rfl
  rw [hres]
  exact netOut_smul _ _ _ _ (hs b hb)

end Cfg

/-! ### tanh, logistic loss, unequal multiplicities -/

/-- The distinct tanh batch (no evaluation inputs) with per-class loss weights w_u. -/
def wTanhCfg (d B' T : ℕ) (hB' : 0 < B') (X : ℕ → ℕ → ℝ) (y w : ℕ → ℝ) (η : ℝ) : Cfg :=
  ⟨d, B', 0, T, hB', X, Real.tanh, fun x => 1 - Real.tanh x ^ 2, fun u f => w u * dlogY (y u) f, η⟩

variable {d B B' T : ℕ} (hB : 0 < B) (hB' : 0 < B') {σ mult : ℕ → ℕ} {s ys κ : ℕ → ℝ} {X : ℕ → ℕ → ℝ} {η : ℝ}
  (hmap : ∀ b < B, σ b < B') (hsgn : ∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0)
  (hκ : ∀ b < B, s b ≠ 0 → s b * ys b = κ (σ b))
  (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u) (hmult : ∀ u < B', 0 < mult u)
include hmap hsgn hκ hfiber hmult

/-- **Signed expanded batches, tanh, logistic loss: the expanded batch has s_b times the weighted distinct batch's SGD
    limit.** Sample b has input s_b x_(σ b) (s_b ∈ {1, −1, 0}) and label y_b with s_b y_b = κ_(σ b) when s_b ≠ 0; class u
    has m_u ≥ 1 samples of nonzero sign. Any inputs (any Gram matrix), labels and learning rate. -/
theorem tanh_weighted_out_limit {t : ℕ} (ht : t ≤ T) {b : ℕ} (hb : b < B) :
    InProb.ToConst ((tanhCfg d B 0 T hB (fun b j => s b * X (σ b) j) ys η).spanOutput t b)
      (s b * (wTanhCfg d B' T hB' X κ (fun u => (B' : ℝ) * mult u / B) η).spanOutputStar t (σ b)) := by
  let c := wTanhCfg d B' T hB' X κ (fun u => (B' : ℝ) * mult u / B) η
  have hbatch := SignedBatch.tanh_weighted (fun b (j : Fin d) => X b j) hmap hsgn hκ hfiber
  have hl : ∀ u, Lip (c.dl u) := fun u =>
    GenX.lip_weighted_ylogistic _ (κ u)
  have h := Cfg.exp_out_limit (c := c) (hB := hB) rfl (le_of_fibers hfiber hmult)
    hbatch.agg hbatch.act_s hbatch.dact_s lip_tanh lip_dtanh Programs.GenX.abs_dtanh_le_one hl ht hb
  exact h

end TensorEngine.BatchLimit
