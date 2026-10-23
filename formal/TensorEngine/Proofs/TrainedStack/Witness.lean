/- Non-vacuity witness for the Muon theorems of the trained pre-norm stack: the growing width-and-depth ray of
   `TrainedDeep.Witness1` (n = m = L = ceil(N) + 1, Gaussian init at the engine's scales, input 1, norm eps 1) with the zero
   history, which is Muon's: the step is -η orthogonalise(0) = 0 for the learning rate η = 0 (`orthogonalise_zero`). All
   hypotheses of `prenorm_trained_one_muon_natural` and `prenorm_trained_half_muon_sym_natural` hold on it, for both
   depth exponents, so their conclusions are instantiated (the hypotheses are jointly satisfiable on a growing ray with
   Gaussian init; a nonzero Muon history is not constructed here). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedDeep.Witness6
import TensorEngine.Proofs.TrainedStack.CoreC

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep.Witness

open TensorEngine.Rules Exp Trained.Witness

/-- `PNBase0` forgets to `PNCore0` (drops the Adam field). -/
theorem core0_of_base0 {M : PNNet Om d0 n m d3} {Lb : ℝ → ℕ} {A : Finset String} {r : String → ℝ} {mu kexp : Exp}
    (H : PNBase0 M Lb A r mu kexp) : PNCore0 M Lb A r kexp :=
  ⟨H.pos, H.hd0, H.hn, H.hm, H.hd3, H.hL, H.blkA, H.blkB, H.kE, H.kA, H.kB, H.kO, H.sE, H.sA, H.sB, H.sO, H.kres,
    H.heps, H.hX, H.hWo2, H.horthO, H.hsdO, H.hindO, H.hfm⟩

/-- The zero history is Muon's (orthogonalise of the zero matrix is zero; the learning rate is 0). -/
theorem muon_zero (κ : ℝ → ℝ) (uS : ℝ) : PNMuon (wnet κ Hist.zero) A r uS := by
  have z : ∀ (f : ℝ → ℝ) (v : ℝ), (∀ N, f N = 0) → UB f v := fun f v hf => ⟨0, le_rfl, fun N hN => by simp [hf N]⟩
  have ms0 : ∀ {m' nn : ℝ → ℕ} (L : LinLayer Om m' nn), (∀ N ω i j, L.ΔW N ω i j = 0) → (∀ N ω i j, L.G N ω i j = 0) →
      MuonStep L 0 0 1 (fun _ _ => 0) := fun L hΔ hG =>
    ⟨fun _ _ _ _ _ => 0, fun N ω i j => by simp [hΔ N ω i j], fun N ω i j => by simp [hG N ω i j]⟩
  refine ⟨0, 0, 1, fun _ _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ => 0, fun _ => 0, fun _ => 0,
    fun _ => 0, le_rfl, le_rfl, fun s _ _ N => by simp, ms0 _ (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl),
    fun l => ms0 _ (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl),
    fun l => ms0 _ (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl), ms0 _ (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl),
    z _ _ (fun N => by simp), z _ _ (fun N => by simp), z _ _ (fun N => by simp), z _ _ (fun N => by simp)⟩

theorem net1_core0 : PNCore0 net1 Lb A r (PreNorm.depth (-1)) := core0_of_base0 net1_base0
theorem netH_core0 : PNCore0 netH Lb A r (PreNorm.depth (-1/2)) := core0_of_base0 netH_base0

/-- **`prenorm_trained_one_muon_natural` has instances**, on a ray where width and depth grow. -/
theorem witness_one_muon :
    (∀ i (hi : i < PreNorm.vals.length), ChangeR A r (net1.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.vals[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_one_muon_natural r_nonneg net1_core0 (muon_zero _ 0) (wnet_isGauss _ _) indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl)
    (fun N l hl => hasLaw_Zb hl) indep_Zo hasLaw_Zo

/-- **`prenorm_trained_half_muon_sym_natural` has instances.** -/
theorem witness_half_muon :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (netH.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_half_muon_sym_natural r_nonneg netH_core0 (muon_zero _ _) (wnet_isGauss _ _) measurable_Ze
    (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl)
    indep_Zo hasLaw_Zo (wnet_measM _ _).toAE (fun N l hl => wnet_bsym _ _ N l hl)

end TensorEngine.Rules.TrainedDeep.Witness
