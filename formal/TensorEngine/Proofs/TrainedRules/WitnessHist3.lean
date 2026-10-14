/- Non-vacuity witness with a NONZERO training history, part 3 (Adam): every hypothesis of
   `mlp2_relu_adam_trained_natural` holds for the Gaussian witness network trained by t ≥ 1 Adam steps on the frozen
   backprop gradient of ℓ(f) = Σ_i z3_i (WitnessHist1), with the engine's learning-rate scales
   η = c (W_in), c / N (W_h1, W_out) and ANY Adam hyperparameters satisfying the executed update's side conditions
   (0 ≤ β₁, β₁² < β₂ < 1, ε ≥ 0), any c. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.WitnessHist2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp Claims TensorEngine.Rules

/-- (c N^q)² is at most a constant times N^(2 val e) when val e = q (the learning rate has the scale of e). -/
theorem upper_lr (c q : ℝ) (e : Exp) (hq : val A r e = q) : Upper A r (fun N => |c * N ^ q| ^ 2) e := by
  obtain ⟨C, hC⟩ := sdq_upper q e hq
  refine ⟨c ^ 2 * C, fun N hN => ?_⟩
  have h := hC N hN
  calc |c * N ^ q| ^ 2 = c ^ 2 * (N ^ q) ^ 2 := by rw [sq_abs, mul_pow]
    _ ≤ c ^ 2 * (C * N ^ (2 * val A r e)) := mul_le_mul_of_nonneg_left h (sq_nonneg c)
    _ = c ^ 2 * C * N ^ (2 * val A r e) := by ring

theorem upper_lr_const (c : ℝ) : Upper A r (fun _ => |c| ^ 2) Exp.one :=
  ⟨c ^ 2, fun N hN => by simp [val_one]⟩

/-- The witness network after t Adam steps with the engine's learning-rate scales (W_in: c, W_h1 and W_out: c/N). -/
noncomputable def histAdamE (b1 b2 ε : ℝ) (t : ℕ) (c : ℝ) : Mlp2Net Om d0 n1 n2 n3 :=
  histAdam b1 b2 ε t (fun _ => c) (fun N => c * N ^ (-1 : ℝ)) (fun N => c * N ^ (-1 : ℝ))

theorem histAdamE_isGauss (b1 b2 ε : ℝ) (t : ℕ) (c : ℝ) : Mlp2IsGauss (histAdamE b1 b2 ε t c) Z1 Z2 Z3 :=
  ⟨fun _ _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ _ => rfl⟩

section Hyp

variable {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t) (c : ℝ)

include hb1 hb hb2 hε ht

/-- Each of the three layers' steps is Adam's, with the engine's scales. -/
theorem histAdamE_adam : Mlp2Adam (histAdamE b1 b2 ε t c) A r := by
  refine ⟨?_, ?_, ?_⟩
  · exact History.adamStep_adamLayer lay1 hb1 hb hb2 hε (fun N ω i j _ => grad1 N ω i j)
      (fun N i j s => measurable_grad1 N i j) t ht (fun _ N => c) (fun N => |c|) (fun _ _ _ N => le_rfl)
      (upper_lr_const c) (upper_lr_const c)
  · exact History.adamStep_adamLayer lay2 hb1 hb hb2 hε (fun N ω i j _ => grad2 N ω i j)
      (fun N i j s => measurable_grad2 N i j) t ht (fun _ N => c * N ^ (-1 : ℝ))
      (fun N => |c * N ^ (-1 : ℝ)|) (fun _ _ _ N => le_rfl)
      (upper_lr c (-1) _ (by rw [val_width]; norm_num)) (upper_lr c (-1) _ (by rw [val_width]; norm_num))
  · exact History.adamStep_adamLayer lay3 hb1 hb hb2 hε (fun N ω i j _ => grad3 N ω i j)
      (fun N i j s => measurable_grad3 N i j) t ht (fun _ N => c * N ^ (-1 : ℝ))
      (fun N => |c * N ^ (-1 : ℝ)|) (fun _ _ _ N => le_rfl)
      (upper_lr c (-1) _ (by rw [val_width]; norm_num)) (upper_lr c (-1) _ (by rw [val_width]; norm_num))

/-- The history hypotheses (bounded measurable steps and grown parts) hold for the three layers. -/
theorem histAdamE_hist :
    History.HistLayer (histAdamE b1 b2 ε t c).L1 (Mlp2Event Z1 Z2 Z3) ∧
    History.HistLayer (histAdamE b1 b2 ε t c).L2 (Mlp2Event Z1 Z2 Z3) ∧
    History.HistLayer (histAdamE b1 b2 ε t c).L3 (Mlp2Event Z1 Z2 Z3) :=
  ⟨History.adamStep_hist lay1 hb1 hb hb2 hε (fun N ω i j _ => grad1 N ω i j)
      (fun N i j s => measurable_grad1 N i j) t ht (fun _ N => c) (fun N => |c|) (fun _ _ _ N => le_rfl) w0m1 w0b1,
    History.adamStep_hist lay2 hb1 hb hb2 hε (fun N ω i j _ => grad2 N ω i j)
      (fun N i j s => measurable_grad2 N i j) t ht (fun _ N => c * N ^ (-1 : ℝ))
      (fun N => |c * N ^ (-1 : ℝ)|) (fun _ _ _ N => le_rfl) w0m2 w0b2,
    History.adamStep_hist lay3 hb1 hb hb2 hε (fun N ω i j _ => grad3 N ω i j)
      (fun N i j s => measurable_grad3 N i j) t ht (fun _ N => c * N ^ (-1 : ℝ))
      (fun N => |c * N ^ (-1 : ℝ)|) (fun _ _ _ N => le_rfl) w0m3 w0b3⟩

/-- The base-point hypotheses of the truncated trained witness. -/
theorem histAdamE_tbase :
    Mlp2TBase (mlp2Trunc (Mlp2Event Z1 Z2 Z3) (histAdamE b1 b2 ε t c)) A r := by
  obtain ⟨h1, h2, h3⟩ := histAdamE_hist hb1 hb hb2 hε ht c
  exact tbase_of_hist _ _ _ _ _ _ h1 h2 h3

/-- **`mlp2_relu_adam_trained_natural` has instances with a nonzero training history**: its conclusion for the Gaussian
    witness network after t ≥ 1 Adam steps on the backprop gradient (a nonconstant function of the init). -/
theorem witness_hist_adam :
    (∀ i (hi : i < Mlp2.vals.length),
      ChangeR A r ((mlp2Trunc (Mlp2Event Z1 Z2 Z3) (histAdamE b1 b2 ε t c)).q i) Mlp2.vals[i]) ∧
    (∀ N (ω : Om N), ω ∈ Mlp2Event Z1 Z2 Z3 N →
      Mlp2Agree (histAdamE b1 b2 ε t c) (mlp2Trunc (Mlp2Event Z1 Z2 Z3) (histAdamE b1 b2 ε t c)) N ω) ∧
    (∀ N, volume (Mlp2Event Z1 Z2 Z3 N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n1 N))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n1 N + n2 N)) + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n2 N + n3 N))) :=
  mlp2_relu_adam_trained_natural r_nonneg (histAdamE b1 b2 ε t c) Z1 Z2 Z3 measurable_Z1 measurable_Z2 measurable_Z3
    indep_Z1 hasLaw_Z1 indep_Z2 hasLaw_Z2 indep_Z3 hasLaw_Z3 (histAdamE_isGauss b1 b2 ε t c)
    (histAdamE_adam hb1 hb hb2 hε ht c) (histAdamE_tbase hb1 hb hb2 hε ht c)

end Hyp

end TensorEngine.Rules.Trained.Witness
