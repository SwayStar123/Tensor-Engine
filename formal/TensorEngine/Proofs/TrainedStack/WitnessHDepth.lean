/- Non-vacuity witness for the alpha = 1/2 Muon and learned-gain theorems under HORTH and HDEPTH
   (`prenorm_trained_half_muon_natural`, `prenorm_trained_half_gain_natural`, `prenorm_trained_half_muon_gain_natural`):
   the alpha = 1/2 network `netH` of `TrainedDeep.Witness1` with the ZERO history (Adam's and Muon's with learning rate 0)
   and zero gain histories (Adam with learning rate 0). Absorbing zero gains leaves the network unchanged, so HORTH and HDEPTH
   are those of `netH_half0`. Like `netH_half0` for Adam, this shows the hypotheses jointly satisfiable on a growing ray, not
   that a nonzero history satisfies HDEPTH. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedStack.WitnessGain

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep.Witness

open TensorEngine.Rules Exp Trained.Witness

/-- The zero history is Muon's (orthogonalise of the zero matrix is zero; the learning rate is 0). -/
theorem netH_muon (uS : ℝ) : PNMuon netH A r uS := by
  have z : ∀ (f : ℝ → ℝ) (v : ℝ), (∀ N, f N = 0) → UB f v := fun f v hf => ⟨0, le_rfl, fun N hN => by simp [hf N]⟩
  have ms0 : ∀ {m' nn : ℝ → ℕ} (L : LinLayer Om m' nn), (∀ N ω i j, L.ΔW N ω i j = 0) → (∀ N ω i j, L.G N ω i j = 0) →
      MuonStep L 0 0 1 (fun _ _ => 0) := fun L hΔ hG =>
    ⟨fun _ _ _ _ _ => 0, fun N ω i j => by simp [hΔ N ω i j], fun N ω i j => by simp [hG N ω i j]⟩
  refine ⟨0, 0, 1, fun _ _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ => 0, fun _ => 0, fun _ => 0,
    fun _ => 0, le_rfl, le_rfl, fun s _ _ N => by simp, ms0 _ (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl),
    fun l => ms0 _ (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl),
    fun l => ms0 _ (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl), ms0 _ (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl),
    z _ _ (fun N => by simp), z _ _ (fun N => by simp), z _ _ (fun N => by simp), z _ _ (fun N => by simp)⟩

/-- Zero gain histories absorb to the network itself. -/
theorem absorb_gainHist_zero (M : PNNet Om d0 n m d3) (b1 b2 ε : ℝ) (t : ℕ) (a a' : ℝ) :
    M.absorb (fun _ => gainHist b1 b2 ε t 0 a) (gainHist b1 b2 ε t 0 a') = M := by
  have h : ∀ {m' : ℝ → ℕ} (L : LinLayer Om m' n) (a : ℝ), absorbLayer L (gainHist b1 b2 ε t 0 a) = L := by
    intro m' L a
    cases L
    simp [absorbLayer, gainHist, constGain, ggrown, gstep]
  simp only [PNNet.absorb, h]

theorem netH_core0 : PNCore0 netH Lb A r (PreNorm.depth (-1/2)) := core0_of_base0 netH_base0

theorem pngain_zero : PNGainAdam (fun _ => gainHist 0 (1 / 2) 0 1 0 (-(1 / 2))) (gainHist 0 (1 / 2) 0 1 0 0)
    (2 * val A r (PreNorm.depth (-1/2))) :=
  pngain_gainHist le_rfl (by norm_num) (by norm_num) le_rfl le_rfl 0 (-(1 / 2)) (by rw [val_depth]; push_cast; ring)

theorem netH_halfG0 : PNHalfG0 netH Lb (PNEvent Lb Ze Za Zb Zo) (fun _ => gainHist 0 (1 / 2) 0 1 0 (-(1 / 2)))
    (gainHist 0 (1 / 2) 0 1 0 0) :=
  ⟨netH_half0.meas, fun _ => gainHist_measurable _ _ _ _ _ _, gainHist_measurable _ _ _ _ _ _, netH_half0.horth,
    by rw [absorb_gainHist_zero]; exact netH_half0.hdepth⟩

/-- **`prenorm_trained_half_muon_natural` has instances.** -/
theorem witness_half_muon_hdepth :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (netH.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_half_muon_natural r_nonneg netH_core0 (netH_muon _) (wnet_isGauss _ _) measurable_Ze
    (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl)
    indep_Zo hasLaw_Zo netH_half0

/-- **`prenorm_trained_half_gain_natural` has instances.** -/
theorem witness_half_gain_hdepth :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r ((netH.absorb (fun _ => gainHist 0 (1 / 2) 0 1 0 (-(1 / 2))) (gainHist 0 (1 / 2) 0 1 0 0)).q
        (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_half_gain_natural r_nonneg netH_base0 pngain_zero (wnet_isGauss _ _) measurable_Ze
    (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl)
    indep_Zo hasLaw_Zo netH_halfG0

/-- **`prenorm_trained_half_muon_gain_natural` has instances.** -/
theorem witness_half_muon_gain_hdepth :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r ((netH.absorb (fun _ => gainHist 0 (1 / 2) 0 1 0 (-(1 / 2))) (gainHist 0 (1 / 2) 0 1 0 0)).q
        (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_half_muon_gain_natural r_nonneg netH_core0 (netH_muon _) pngain_zero (wnet_isGauss _ _)
    measurable_Ze (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl)
    indep_Zo hasLaw_Zo netH_halfG0

end TensorEngine.Rules.TrainedDeep.Witness
