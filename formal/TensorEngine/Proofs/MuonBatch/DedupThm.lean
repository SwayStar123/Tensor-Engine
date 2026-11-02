/- Repeated inputs, batch Muon: a batch whose samples are drawn with any positive multiplicities from a batch of distinct
   inputs has the executed-output limit of the distinct batch with aggregated loss derivatives (`muon_frozen_limit`
   of the distinct batch and the exact deduplication `output_exp_limit`): equal multiplicities
   (`muon_rep_output_limit`) and unequal ones, antipodal and zero inputs with tanh and the logistic loss
   (`muon_tanh_weighted_output_limit`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.MuonBatch.Dedup
import TensorEngine.Proofs.BatchLimit.TanhLogistic
import TensorEngine.Proofs.MuonBatch.FinalLimit
import TensorEngine.Proofs.MuonBatch.FrozenLimit
import TensorEngine.Proofs.Programs.Signs

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open TensorEngine.Programs.GenX.Muon (nzExec)

section Limit

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {act dact : ℝ → ℝ} {dl' : ℕ → ℝ → ℝ} {η lam ε0 : ℝ} {Bd : ℝ}
  (ha : Lip act) (hd : Lip dact) (hdB : ∀ x, |dact x| ≤ Bd) (hl : ∀ b, Lip (dl' b)) (hε : 0 ≤ ε0)
  (hτ : 0 < ε0 ∨ ∀ w < C.T, 0 < tauB C μ (muMomStar C μ ks (nzExec ε0) act dact dl' η lam) w) (hB : 0 < C.B)
include ha hd hdB hl hε hτ hB

/-- **An expanded batch has the batch Muon limit of its distinct batch with aggregated loss derivatives.** Sample b
    has the input s_b x_(σ b) (act(s_b z) = s_b act(z), act'(s_b z) = act'(z) if s_b ≠ 0); its executed output
    after t ≤ T steps converges in probability to s_b times the limit moment of the distinct batch at the class σ b. -/
theorem muon_exp_output_limit {B : ℕ} {σ : ℕ → ℕ} {s : ℕ → ℝ} {dl : ℕ → ℝ → ℝ} (hle : C.B ≤ B)
    (hagg : Agg C.B B σ s dl dl') (hs : ∀ b < B, ∀ z, act (s b * z) = s b * act z)
    (hds : ∀ b < B, s b ≠ 0 → ∀ z, dact (s b * z) = dact z) {t b : ℕ} (ht : t ≤ C.T) (hb : b < B)
    (ε : ℝ) (hε' : 0 < ε) :
    Tendsto (fun n => Programs.matsLaw ((expCfg C B σ s).lay.tK + 1) n
      {Ws | ε ≤ |BatchLimit.netOut act (muState (expCfg C B σ s) μ ks act dact dl η lam Ws ε0 t).2.1
          (muState (expCfg C B σ s) μ ks act dact dl η lam Ws ε0 t).1
          (muState (expCfg C B σ s) μ ks act dact dl η lam Ws ε0 t).2.2.1 ((expCfg C B σ s).x b)
        - s b * muMomStar C μ ks (nzExec ε0) act dact dl' η lam (C.lay.outIdx (t * C.B + σ b))|}) atTop (𝓝 0) := by
  have h := (muon_frozen_limit ha hd hdB hl hε hτ hB).2.2 t ht (σ b) (hagg.1 b hb)
  exact output_exp_limit hB hle hagg hs hds μ ks η lam ε0 t b _ hb (fun ε hε => h ε hε) ε hε'

/-- **Repeating every sample m times leaves the batch Muon limit unchanged.** The executed output of the repeated batch
    (m B samples, input Gram matrix singular for m ≥ 2, sample b with the loss derivative of its class b / m) on the
    input of sample b after t ≤ T steps converges in probability to the limit moment of the distinct batch at b / m. -/
theorem muon_rep_output_limit {m : ℕ} (hm : 0 < m) {t b : ℕ} (ht : t ≤ C.T) (hb : b < m * C.B) (ε : ℝ)
    (hε' : 0 < ε) :
    Tendsto (fun n => Programs.matsLaw ((repCfg m C).lay.tK + 1) n
      {Ws | ε ≤ |BatchLimit.netOut act (muState (repCfg m C) μ ks act dact (fun b => dl' (b / m)) η lam Ws ε0 t).2.1
          (muState (repCfg m C) μ ks act dact (fun b => dl' (b / m)) η lam Ws ε0 t).1
          (muState (repCfg m C) μ ks act dact (fun b => dl' (b / m)) η lam Ws ε0 t).2.2.1 ((repCfg m C).x b)
        - muMomStar C μ ks (nzExec ε0) act dact dl' η lam (C.lay.outIdx (t * C.B + b / m))|}) atTop (𝓝 0) := by
  have h := muon_exp_output_limit ha hd hdB hl hε hτ hB (Nat.le_mul_of_pos_left _ hm)
    (agg_rep hm dl') (fun _ _ z => by simp) (fun _ _ _ z => by simp) ht hb ε hε'
  simpa only [one_mul] using h

end Limit

section Tanh

variable {C : Cfg} {B : ℕ} {σ mult : ℕ → ℕ} {s : ℕ → ℝ} {ys κ : ℕ → ℝ} {μ : ℝ} {ks : ℕ} {η lam ε0 : ℝ}
  (hmap : ∀ b < B, σ b < C.B) (hsgn : ∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0)
  (hκ : ∀ b < B, s b ≠ 0 → s b * ys b = κ (σ b))
  (hfiber : ∀ u < C.B, ((range B).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u)
  (hmult : ∀ u < C.B, 0 < mult u) (hB : 0 < C.B) (hε : 0 ≤ ε0)
  (hτ : 0 < ε0 ∨ (∀ w < C.T, 0 < tauB C μ (muMomStar C μ ks (nzExec ε0) Real.tanh (fun y => 1 - Real.tanh y ^ 2)
    (fun u f => (C.B : ℝ) * mult u / B * ylogistic (κ u) f) η lam) w) ∨
    (AdamBatch.SignDistinct C.B C.x ∧ (∀ u < C.B, κ u ≠ 0) ∧ η ≠ 0 ∧ μ ≠ -1))
include hmap hsgn hκ hfiber hmult hB hε hτ

/-- **Signed expanded batches, tanh, logistic loss: the batch Muon limit of the weighted distinct batch.** Sample b
    has input s_b x_(σ b) (s_b ∈ {1, −1, 0}: a copy, an antipodal copy or a zero input) and label y_b, the signed labels
    s_b y_b of a class agree (= κ_u), class u has m_u ≥ 1 samples with s_b ≠ 0 (any distinct inputs, any rank). The
    executed output on sample b after t ≤ T steps converges in
    probability to s_b times the limit moment, at the class σ b, of the distinct batch with labels κ_u and loss
    derivatives weighted by B_C m_u / B (a zero sample's output is 0 at every width). For ε0 = 0 the limit Frobenius
    moments of the weighted distinct batch must be positive: assumed, or proved for distinct inputs nonzero and pairwise
    distinct up to sign with κ_u ≠ 0, η ≠ 0, μ ≠ −1 (`tau_exec_pos`, the forward pivots by `ridgeSep_tanh`). -/
theorem muon_tanh_weighted_output_limit {t b : ℕ} (ht : t ≤ C.T) (hb : b < B) (ε : ℝ) (hε' : 0 < ε) :
    Tendsto (fun n => Programs.matsLaw ((expCfg C B σ s).lay.tK + 1) n
      {Ws | ε ≤ |BatchLimit.netOut Real.tanh (muState (expCfg C B σ s) μ ks Real.tanh (fun y => 1 - Real.tanh y ^ 2)
            (fun b => ylogistic (ys b)) η lam Ws ε0 t).2.1
          (muState (expCfg C B σ s) μ ks Real.tanh (fun y => 1 - Real.tanh y ^ 2)
            (fun b => ylogistic (ys b)) η lam Ws ε0 t).1
          (muState (expCfg C B σ s) μ ks Real.tanh (fun y => 1 - Real.tanh y ^ 2)
            (fun b => ylogistic (ys b)) η lam Ws ε0 t).2.2.1 ((expCfg C B σ s).x b)
        - s b * muMomStar C μ ks (nzExec ε0) Real.tanh (fun y => 1 - Real.tanh y ^ 2)
            (fun u f => (C.B : ℝ) * mult u / B * ylogistic (κ u) f) η lam (C.lay.outIdx (t * C.B + σ b))|})
      atTop (𝓝 0) := by
  have hle := le_of_fibers hfiber hmult
  have hl : ∀ u, Lip (fun f => (C.B : ℝ) * mult u / B * ylogistic (κ u) f) := fun u => by
    obtain ⟨L, hL0, hL⟩ := lip_ylogistic (κ u)
    refine ⟨|(C.B : ℝ) * mult u / B| * L, by positivity, fun f f' => ?_⟩
    rw [← mul_sub, abs_mul, mul_assoc]
    exact mul_le_mul_of_nonneg_left (hL f f') (abs_nonneg _)
  have hagg := agg_fibers s (fun b => ylogistic (ys b)) (fun u => ylogistic (κ u)) hmap
    (fun b hb h0 f => by rw [ylogistic_smul, hκ b hb h0]) hfiber
  have hτ' : 0 < ε0 ∨ ∀ w < C.T, 0 < tauB C μ (muMomStar C μ ks (nzExec ε0) Real.tanh
      (fun y => 1 - Real.tanh y ^ 2) (fun u f => (C.B : ℝ) * mult u / B * ylogistic (κ u) f) η lam) w := by
    rcases hτ with h | h | ⟨hx, hκ0, hη, hμ⟩
    · exact Or.inl h
    · exact Or.inr h
    obtain ⟨-, hd, hd2, -, hbd⟩ := tanh_logistic_T_hyps
    have hdl : ∀ u < C.B, ∀ f, (C.B : ℝ) * mult u / B * ylogistic (κ u) f ≠ 0 := fun u hu f => by
      have : (0 : ℝ) < mult u := by exact_mod_cast hmult u hu
      have : (0 : ℝ) < C.B := by exact_mod_cast hB
      have : (0 : ℝ) < B := by exact_mod_cast lt_of_lt_of_le hB hle
      exact mul_ne_zero (by positivity) (ylogistic_ne_zero (hκ0 u hu) f)
    exact Or.inr (tau_exec_pos (ks := ks) (lam := lam) lip_tanh lip_dtanh hl hε hB
      (Or.inr ⟨AdamBatch.ridgeSep_tanh C.x hx, hasDerivAt_tanh⟩) hη hd hd2 hdl hbd hμ)
  exact muon_exp_output_limit lip_tanh lip_dtanh Programs.GenX.abs_dtanh_le_one hl hε hτ' hB hle hagg
    (fun b hb z => tanh_sign (hsgn b hb) z)
    (fun b hb h0 z => dtanh_sign (hsgn b hb) h0 z) ht hb ε hε'

end Tanh

/-- A batch with two samples of the same input has a singular Gram matrix. -/
theorem gram_singular_of_eq (D : Cfg) {a b : ℕ} (hab : a ≠ b) (ha : a < D.B) (hb : b < D.B) (hx : D.x a = D.x b) :
    (Matrix.of fun i j : Fin D.B => D.ker i j).det = 0 := by
  refine Matrix.det_zero_of_row_eq (i := ⟨a, ha⟩) (j := ⟨b, hb⟩) (fun h => hab (by simpa using congrArg Fin.val h)) ?_
  funext j
  simp only [Matrix.of_apply, Cfg.ker, hx]

/-- A repeated batch (m ≥ 2) has a singular input Gram matrix: samples 0 and 1 are the same input. -/
theorem rep_gram_singular {m : ℕ} (hm : 2 ≤ m) (C : Cfg) (hB : 0 < C.B) :
    (Matrix.of fun a b : Fin (repCfg m C).B => (repCfg m C).ker a b).det = 0 := by
  have h2 : 2 ≤ (repCfg m C).B := le_trans hm (Nat.le_mul_of_pos_right m hB)
  refine gram_singular_of_eq (repCfg m C) (a := 0) (b := 1) (by omega) (by omega) (by omega) ?_
  show (fun k => 1 * C.x (0 / m) k) = fun k => 1 * C.x (1 / m) k
  rw [Nat.zero_div, Nat.div_eq_of_lt (by omega)]

end TensorEngine.Programs.GenX.MuonBatch
