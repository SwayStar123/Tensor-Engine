/- Stability of programs under mean-square input perturbations with bad events in a rate ideal I: the operator norm of
   every matrix is ≤ 8 off an event in I (`opNorm_I`, from the exponential tail `opNorm_bad_le`) and the one-instruction
   step (`gvar_step_I`, domination off such an event is `CvI.of_dom`) that `Rate.frozen_feedback_prefix` accumulates. -/
import Mathlib.Analysis.SpecificLimits.Normed
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Rate.CvI
import TensorEngine.Proofs.Programs.Rate.Fast
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.Programs.Stability.Perturb

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

open Programs (Idx matsLaw blk)
open Programs.GenX (InMap gvarsT xin)
open Programs.Stab (OpNormLe MsToZero ms ms_nonneg ms_op_sub_le gvars_col opNorm_bad_le eighty_one_exp_lt_one)

variable {I : (ℕ → ℝ≥0∞) → Prop}

/-- Every matrix of the family, scaled by 1/√n, has operator norm ≤ 8 off events whose probabilities lie in I. -/
lemma opNorm_I {s : ℕ} (hI : RateIdeal I s) {M : ℕ} (w : Fin M) :
    I fun n => matsLaw M n {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 8} := by
  exact hI.of_geometric (by positivity) eighty_one_exp_lt_one (opNorm_bad_le M w)

lemma opNorm_fast {M : ℕ} (w : Fin M) :
    FastRate fun n => matsLaw M n {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 8} :=
  FastRate.of_pos (fun _ => prob_le_one) fun _ hs => opNorm_I (rateIdeal_invPow hs) w

section Program

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X X' : InMap)

/-- One instruction: inputs close in mean square (rate I) give the G-var close in mean square (rate I), since
    ms(g − g') ≤ 64 ms(x − x') off the operator-norm event. -/
lemma gvar_step_I (hI : RateClosed I) {K k : ℕ} (hk : k < K)
    (hop : I fun n => matsLaw M n {Ws | ¬ OpNormLe (fun i j => blk Ws (mat k) i j / Real.sqrt n) 8})
    (hx : CvI I (fun n => matsLaw M n)
      (fun n Ws => ms (xin X (gvarsT mat tr X n k Ws) k - xin X' (gvarsT mat tr X' n k Ws) k)) 0) :
    CvI I (fun n => matsLaw M n)
      (fun n Ws => ms fun i => gvarsT mat tr X n K Ws i ⟨k, hk⟩ - gvarsT mat tr X' n K Ws i ⟨k, hk⟩) 0 := by
  have hc := (hx.comp hI (fun x => 8 ^ 2 * x) (continuous_const.mul continuous_id).continuousAt).congr_lim (mul_zero _)
  refine CvI.of_dom hI hop hc fun n Ws hW => ?_
  simp only [abs_of_nonneg (ms_nonneg _), gvars_col mat tr X Ws hk, gvars_col mat tr X' Ws hk]
  exact ms_op_sub_le (tr k) _ _ _ (not_not.mp hW)

end Program

end TensorEngine.Rate
