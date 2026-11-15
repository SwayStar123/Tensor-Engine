/- The part of `Proofs/TrainedAttention/GaussFwd.lean` with the results that evaluate the rule model, from proven
   claims. -/
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedAttention.GaussBaseModelClaims
import TensorEngine.Proofs.TrainedAttention.GaussFwdClaims

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp Claims TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

/-! ### the base point's forward claims -/

/-- **`BaseOnly`**: the base point's forward claims and the integrability, for the Gaussian witness. -/
theorem baseOnly : BaseOnly A r p V H D T net Ev (Cfg.Hn : ℝ) 1 8 1 := by
  obtain ⟨M0, M1, hM⟩ := score_bounds_ex
  have hH0 := hH_pos
  refine ⟨fun N hN => fS_ok N hN, fun N hN => (fZ_ok N hN).trans ?_, fun N hN => fU_ok N hN, ?_, ?_, ?_, ?_,
    by positivity, by norm_num, by positivity, by norm_num⟩
  · rw [mul_div_assoc]
    exact mul_le_mul_of_nonneg_left (common_le_zBound zero_le_one (prefix_nonneg scales).1.1
      (prefix_nonneg scales).2.1.1 (prefix_nonneg scales).2.2.1 N hN) (by norm_num)
  · exact integrable_ev _ (fun N => meas_ms _ (meas_Z N)) (fun N ω => meanSquare_nonneg _ _) (fun N hN =>
      ⟨1024 * (Cfg.Hn : ℝ) * (q5 A r p V H D).1 N / (T N : ℝ), fun ω hω => Z_ms_le N hN ω hω⟩)
  · intro N c
    refine integrable_ev (fun N ω => meanSquare (H N * D N) ((net N ω).dO c)) (fun N => meas_ms _ (meas_dO N c))
      (fun N ω => meanSquare_nonneg _ _) (fun N hN => ?_) N
    obtain ⟨CZ, C0, C1, C2, C3, hW⟩ := attn_wo_bounds M0 M1 hM N hN
    refine ⟨max C0 (max C1 (max C2 C3)), fun ω hω => ?_⟩
    obtain ⟨-, h0, h1, h2, h3⟩ := hW ω hω
    fin_cases c
    · exact h0.trans (le_max_left _ _)
    · exact h1.trans ((le_max_left _ _).trans (le_max_right _ _))
    · exact h2.trans (((le_max_left _ _).trans (le_max_right _ _)).trans (le_max_right _ _))
    · exact h3.trans (((le_max_right _ _).trans (le_max_right _ _)).trans (le_max_right _ _))
  · intro N c
    refine integrable_ev (fun N ω => meanSquare (H N * D N) ((net N ω).dres c)) (fun N => meas_ms _ (meas_dres N c))
      (fun N ω => meanSquare_nonneg _ _) (fun N hN => ?_) N
    obtain ⟨Cr, Cy, hR⟩ := res_y_bounds M0 M1 hM N hN
    exact ⟨Cr, fun ω hω => (hR ω hω).1 c⟩
  · intro N c
    refine integrable_ev (fun N ω => meanSquare (H N * D N) ((net N ω).dy c)) (fun N => meas_ms _ (meas_dy N c))
      (fun N ω => meanSquare_nonneg _ _) (fun N hN => ?_) N
    obtain ⟨Cr, Cy, hR⟩ := res_y_bounds M0 M1 hM N hN
    exact ⟨Cy, fun ω hω => (hR ω hω).2 c⟩

end TensorEngine.Rules.TrainedAttn.Gw
