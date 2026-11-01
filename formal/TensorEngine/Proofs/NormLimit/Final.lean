/- The executed normalised network's forward and backward quantities converge (`normNet_executed_limits`): the output, the
   norm's output scale, the gradient arriving at the norm and the gradient leaving it, with the limit values related by the
   engine's norm rules (`rms_norm_output`, `rms_norm_backward`) in the limit. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Norm
import TensorEngine.Proofs.NormLimit.Scale

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Layer

variable (act dact dl : ℝ → ℝ) (ε η γ : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ)

local notation "S" => sN ε
local notation "Rw" => RwN act dact dl S η γ T Ws
local notation "Mo" => MoN act dact dl S η γ T Ws
local notation "St" => stateN act dact dl S ε η γ T Ws

/-- Executed norm backward, finite width: ms(dA) = υ/(μ + ε) − τ² (μ + 2ε)/(μ + ε)³ in terms of the program's moments
    υ = ms(γ δx1), τ = ⟨γ δx1, a⟩_n, μ = ms(a) (the engine's `rms_norm_backward` identity). -/
lemma ms_dA_formula (hε : 0 < ε) {t : ℕ} (htT : t ≤ T) :
    Ops.meanSquare n (netDAN act dact dl ε (fun _ => γ) (St t).2.1 (St t).1 (St t).2.2 ![1, 0])
      = Mo (upI T t) / (Mo (muI T t) + ε)
        - Mo (tauI T t) ^ 2 * (Mo (muI T t) + 2 * ε) / (Mo (muI T t) + ε) ^ 3 := by
  have hS := scaleOK_sN act dact dl ε η γ T Ws
  have hI := invN_all hS t htT
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [Ops.meanSquare_eq, MoN_up act dact dl S η γ T Ws htT, MoN_tau act dact dl S η γ T Ws htT]
  have hmu0 : 0 ≤ Mo (muI T t) := MoN_mu_nonneg act dact dl ε η γ T Ws htT
  have hR : 0 < Ops.meanSquare n (netAN act (St t).1 ![1, 0]) + ε := by
    rw [invN_ms hI htT]; linarith
  have h := (rms_norm_backward_identity_holds n ε (fun j => netDx1N act dact dl ε (fun _ => γ)
    (St t).2.1 (St t).1 (St t).2.2 ![1, 0] j * γ) (netAN act (St t).1 ![1, 0]) hn hε.le hR).1
  have hdA : netDAN act dact dl ε (fun _ => γ) (St t).2.1 (St t).1 (St t).2.2 ![1, 0]
      = Ops.rmsnormVjp ε (fun j => netDx1N act dact dl ε (fun _ => γ) (St t).2.1 (St t).1 (St t).2.2 ![1, 0] j * γ)
          (netAN act (St t).1 ![1, 0]) := rfl
  rw [hdA, h, invN_ms hI htT]
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  have hup : Ops.meanSquare n (fun j => netDx1N act dact dl ε (fun _ => γ) (St t).2.1 (St t).1 (St t).2.2 ![1, 0] j * γ)
      = Mo (upI T t) := by
    rw [MoN_up act dact dl S η γ T Ws htT, Ops.meanSquare_eq]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [invN_dx1 hI hS htT, sq]
    ring
  have htau : ∑ j, netDx1N act dact dl ε (fun _ => γ)
      (St t).2.1 (St t).1 (St t).2.2 ![1, 0] j * γ * netAN act (St t).1 ![1, 0] j = n * Mo (tauI T t) := by
    rw [MoN_tau act dact dl S η γ T Ws htT]
    field_simp
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [invN_dx1 hI hS htT, invN_a hI]
    ring
  rw [hup, htau]
  have hR' : Mo (muI T t) + ε ≠ 0 := by linarith
  field_simp
  ring

end Layer

end TensorEngine.Programs.NormNet
