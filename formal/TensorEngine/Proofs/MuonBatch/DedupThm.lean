/- Repeated inputs, batch Muon: a batch whose samples are drawn with any positive multiplicities from a batch of distinct
   inputs meeting `FwdCond` has the executed-output limit of the distinct batch with aggregated loss derivatives,
   although two of its inputs are equal: equal multiplicities (`muon_rep_output_limit`) and unequal ones with tanh and
   the logistic loss, the distinct inputs nonzero and pairwise distinct up to sign, of any rank
   (`muon_tanh_weighted_output_limit`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.MuonBatch.Dedup
import TensorEngine.Proofs.MuonBatch.FinalLimit
import TensorEngine.Proofs.Programs.General.X.YLogistic

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open TensorEngine.Programs.GenX.Muon (nzExec)

section Limit

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {act dact : ℝ → ℝ} {dl' : ℕ → ℝ → ℝ} {η lam ε0 : ℝ}
  (ha : Lip act) (hd : Lip dact) (hl : ∀ b, Lip (dl' b)) (hε : 0 ≤ ε0) (hB : 0 < C.B)
  (hin : FwdCond C act dact) (hη : η ≠ 0)
  (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2) (hdl : ∀ b < C.B, ∀ f, dl' b f ≠ 0)
  (hbd : ∃ B, ∀ x, |act x| ≤ B) (hμ : μ ≠ -1)
include ha hd hl hε hB hin hη hdact hdact2 hdl hbd hμ

/-- **An expanded batch has the batch Muon limit of its distinct batch with aggregated loss derivatives.** The executed
    output of the expanded batch on its sample b after t ≤ T steps converges in probability to the limit moment of the
    distinct batch at the class σ b. -/
theorem muon_exp_output_limit {B : ℕ} {σ : ℕ → ℕ} {dl : ℕ → ℝ → ℝ} (hle : C.B ≤ B) (hagg : Agg C.B B σ dl dl')
    {t b : ℕ} (ht : t ≤ C.T) (hb : b < B) (ε : ℝ) (hε' : 0 < ε) :
    Tendsto (fun n => Programs.matsLaw ((expCfg C B σ).lay.tK + 1) n
      {Ws | ε ≤ |BatchLimit.netOut act (muState (expCfg C B σ) μ ks act dact dl η lam Ws ε0 t).2.1
          (muState (expCfg C B σ) μ ks act dact dl η lam Ws ε0 t).1
          (muState (expCfg C B σ) μ ks act dact dl η lam Ws ε0 t).2.2.1 ((expCfg C B σ).x b)
        - muMomStar C μ ks (nzExec ε0) act dact dl' η lam (C.lay.outIdx (t * C.B + σ b))|}) atTop (𝓝 0) := by
  have h := (muon_exec_limit_full (ks := ks) (lam := lam) (ε0 := ε0) ha hd hl hε hB hin hη hdact hdact2 hdl hbd
    hμ).2.2.2 t ht (σ b) (hagg.1 b hb)
  exact output_exp_limit hB hle hagg μ ks act dact η lam ε0 t b _ (fun ε hε => h ε hε) ε hε'

/-- **Repeating every sample m times leaves the batch Muon limit unchanged.** The executed output of the repeated batch
    (m B samples, input Gram matrix singular for m ≥ 2, sample b with the loss derivative of its class b / m) on the
    input of sample b after t ≤ T steps converges in probability to the limit moment of the distinct batch at b / m. -/
theorem muon_rep_output_limit {m : ℕ} (hm : 0 < m) {t b : ℕ} (ht : t ≤ C.T) (hb : b < m * C.B) (ε : ℝ)
    (hε' : 0 < ε) :
    Tendsto (fun n => Programs.matsLaw ((repCfg m C).lay.tK + 1) n
      {Ws | ε ≤ |BatchLimit.netOut act (muState (repCfg m C) μ ks act dact (fun b => dl' (b / m)) η lam Ws ε0 t).2.1
          (muState (repCfg m C) μ ks act dact (fun b => dl' (b / m)) η lam Ws ε0 t).1
          (muState (repCfg m C) μ ks act dact (fun b => dl' (b / m)) η lam Ws ε0 t).2.2.1 ((repCfg m C).x b)
        - muMomStar C μ ks (nzExec ε0) act dact dl' η lam (C.lay.outIdx (t * C.B + b / m))|}) atTop (𝓝 0) :=
  muon_exp_output_limit ha hd hl hε hB hin hη hdact hdact2 hdl hbd hμ (Nat.le_mul_of_pos_left _ hm)
    (agg_rep hm dl') ht hb ε hε'

end Limit

section Tanh

variable {C : Cfg} {B : ℕ} {σ mult : ℕ → ℕ} {ys : ℕ → ℝ} {μ : ℝ} {ks : ℕ} {η lam ε0 : ℝ}
  (hmap : ∀ b < B, σ b < C.B) (hfiber : ∀ u < C.B, ((range B).filter fun b => σ b = u).card = mult u)
  (hmult : ∀ u < C.B, 0 < mult u) (hys : ∀ u < C.B, ys u ≠ 0) (hB : 0 < C.B)
  (hx : AdamBatch.SignDistinct C.B C.x) (hη : η ≠ 0) (hε : 0 ≤ ε0) (hμ : μ ≠ -1)
include hmap hfiber hmult hys hB hx hη hε hμ

/-- **Unequal multiplicities, tanh, logistic loss: the expanded batch has the weighted distinct batch's Muon limit.**
    The distinct inputs are nonzero and pairwise distinct up to sign (any rank). Sample b of the expanded batch has
    input x_(σ b) and label y_(σ b); class u has m_u ≥ 1 samples. The executed output
    on sample b after t ≤ T steps converges in probability to the limit moment, at the class σ b, of the distinct batch
    whose loss derivative of class u is weighted by B_C m_u / B. -/
theorem muon_tanh_weighted_output_limit {t b : ℕ} (ht : t ≤ C.T) (hb : b < B) (ε : ℝ) (hε' : 0 < ε) :
    Tendsto (fun n => Programs.matsLaw ((expCfg C B σ).lay.tK + 1) n
      {Ws | ε ≤ |BatchLimit.netOut Real.tanh (muState (expCfg C B σ) μ ks Real.tanh (fun y => 1 - Real.tanh y ^ 2)
            (fun b => ylogistic (ys (σ b))) η lam Ws ε0 t).2.1
          (muState (expCfg C B σ) μ ks Real.tanh (fun y => 1 - Real.tanh y ^ 2)
            (fun b => ylogistic (ys (σ b))) η lam Ws ε0 t).1
          (muState (expCfg C B σ) μ ks Real.tanh (fun y => 1 - Real.tanh y ^ 2)
            (fun b => ylogistic (ys (σ b))) η lam Ws ε0 t).2.2.1 ((expCfg C B σ).x b)
        - muMomStar C μ ks (nzExec ε0) Real.tanh (fun y => 1 - Real.tanh y ^ 2)
            (fun u f => (C.B : ℝ) * mult u / B * ylogistic (ys u) f) η lam (C.lay.outIdx (t * C.B + σ b))|})
      atTop (𝓝 0) := by
  obtain ⟨-, hd, hd2, -, hbd⟩ := tanh_logistic_T_hyps
  have hBB : (0 : ℝ) < B := by exact_mod_cast lt_of_lt_of_le hB (le_of_fibers hfiber hmult)
  have hl : ∀ u, Lip (fun f => (C.B : ℝ) * mult u / B * ylogistic (ys u) f) := fun u => by
    obtain ⟨L, hL0, hL⟩ := lip_ylogistic (ys u)
    refine ⟨|(C.B : ℝ) * mult u / B| * L, by positivity, fun f f' => ?_⟩
    rw [← mul_sub, abs_mul, mul_assoc]
    exact mul_le_mul_of_nonneg_left (hL f f') (abs_nonneg _)
  have hdl : ∀ u < C.B, ∀ f, (C.B : ℝ) * mult u / B * ylogistic (ys u) f ≠ 0 := fun u hu f => by
    have : (0 : ℝ) < mult u := by exact_mod_cast hmult u hu
    have : (0 : ℝ) < C.B := by exact_mod_cast hB
    exact mul_ne_zero (by positivity) (ylogistic_ne_zero (hys u hu) f)
  exact muon_exp_output_limit lip_tanh lip_dtanh hl hε hB (Or.inr ⟨AdamBatch.ridgeSep_tanh C.x hx, hasDerivAt_tanh⟩) hη
    hd hd2 hdl hbd hμ
    (le_of_fibers hfiber hmult) (agg_fibers (fun u => ylogistic (ys u)) hmap hfiber) ht hb ε hε'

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
  show (fun k => C.x (0 / m) k) = fun k => C.x (1 / m) k
  rw [Nat.zero_div, Nat.div_eq_of_lt (by omega)]

end TensorEngine.Programs.GenX.MuonBatch
