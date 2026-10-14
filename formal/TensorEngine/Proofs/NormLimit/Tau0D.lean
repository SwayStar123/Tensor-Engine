/- The norm's backward bound is attained at initialisation: ms(dA_0) → υ*_0/(μ*_0 + ε) (`normNet_init_backward_attained`, ε > 0, every
   T) and, for ε = 0, ms(dA_0) → υ*/μ* (`normNet_init_eps0_attained`): τ*_0 = 0 (`momStarN_tau_zero`) kills the radial term of
   the limit of `rms_norm_backward`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormLimit.Tau0C
import TensorEngine.Proofs.NormLimit.Eps0b

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

lemma dAStar_tau_zero (ε υ μ : ℝ) : dAStar ε υ 0 μ = υ / (μ + ε) := by
  simp [dAStar]

variable {act dact dl : ℝ → ℝ} {B : ℝ}

/-- **ε > 0, initialisation: the engine's backward bound is attained in the limit**: τ*_0 = 0 and
    ms(dA_0) → υ*_0/(μ*_0 + ε). -/
theorem normNet_init_backward_attained (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl)
    {ε : ℝ} (hε : 0 < ε) (η γ : ℝ) (T : ℕ) :
    momStarN act dact dl (sN ε) η γ T (tauI T 0) = 0 ∧
    CvP (fun n => matsLaw (kN T + 1) n) (fun n Ws => Ops.meanSquare n
        (netDAN act dact dl ε γ (stateN act dact dl (sN ε) ε η γ T Ws 0).2.1
          (stateN act dact dl (sN ε) ε η γ T Ws 0).1 (stateN act dact dl (sN ε) ε η γ T Ws 0).2.2 ![1, 0]))
      (momStarN act dact dl (sN ε) η γ T (upI T 0)
        / (momStarN act dact dl (sN ε) η γ T (muI T 0) + ε)) := by
  have h0 := momStarN_tau_zero act dact dl (sN ε) η γ T ha
  obtain ⟨-, -, -, -, -, -, h6, -⟩ := normNet_executed_limits ha hd hB hl hε η γ T (t := 0) (Nat.zero_le T)
  refine ⟨h0, ?_⟩
  rw [h0, dAStar_tau_zero] at h6
  exact h6

/-- **ε = 0, initialisation (T = 0 program)**: ms(dA_0) → υ*/μ*. -/
theorem normNet_init_eps0_attained (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl)
    (hne : ∃ x, act x ≠ 0) (η γ : ℝ) (s : ℝ → ℝ) :
    ∃ μs υs : ℝ, μs = ∫ z, act z * act z ∂(gaussianReal 0 1) ∧ 0 < μs ∧
    CvP (fun n => matsLaw (kN 0 + 1) n) (fun n Ws => Ops.meanSquare n (fun j => γ *
        netDx1N act dact dl 0 γ (stateN act dact dl s 0 η γ 0 Ws 0).2.1 (stateN act dact dl s 0 η γ 0 Ws 0).1
          (stateN act dact dl s 0 η γ 0 Ws 0).2.2 ![1, 0] j)) υs ∧
    CvP (fun n => matsLaw (kN 0 + 1) n) (fun n Ws => Ops.meanSquare n
        (netDAN act dact dl 0 γ (stateN act dact dl s 0 η γ 0 Ws 0).2.1 (stateN act dact dl s 0 η γ 0 Ws 0).1
          (stateN act dact dl s 0 η γ 0 Ws 0).2.2 ![1, 0])) (υs / μs) := by
  have hμpos := muStar_pos ha hne
  set μs := ∫ z, act z * act z ∂(gaussianReal 0 1) with hμs
  have hδ : 0 < μs / 2 := by linarith
  obtain ⟨-, -, c3, -, c5⟩ := init_eps0_aux ha hd hB hl hδ (by linarith) η γ
  have ind : ∀ {n : ℕ} (Ws : Idx (kN 0 + 1) n → ℝ), stateN act dact dl (sD (μs / 2)) 0 η γ 0 Ws 0
      = stateN act dact dl s 0 η γ 0 Ws 0 := fun {n} Ws => stateN_zero_indep act dact dl η γ 0 Ws _ _ 0
  have h0 := momStarN_tau_zero act dact dl (sD (μs / 2)) η γ 0 ha
  refine ⟨μs, momStarN act dact dl (sD (μs / 2)) η γ 0 (upI 0 0), rfl, hμpos, ?_, ?_⟩
  · exact CvP.congr (fun n Ws => by rw [ind Ws]) c3
  · rw [h0] at c5
    have c5' := CvP.congr_lim (d := momStarN act dact dl (sD (μs / 2)) η γ 0 (upI 0 0) / μs)
      (by rw [dAStar_tau_zero, add_zero]) c5
    exact CvP.congr (fun n Ws => by rw [ind Ws]) c5'

end TensorEngine.Programs.NormNet
