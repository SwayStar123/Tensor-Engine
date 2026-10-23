/- Non-vacuity witness, final part: the witness network is trained by Adam in the sense of `Mlp2Adam` (every step is
   -0 * adamDir of the zero gradient), and `mlp2_relu_adam_trained_natural` applies to it: Gaussian init matrices at the
   engine's scales, widths Θ(N) along the ray N^1 of the axis "width", every hypothesis discharged. The training
   history is trivial (all steps zero); the hypotheses involve no other degeneracy (non-zero Gaussian init, sizes
   growing with N, biases at their initial value 0 so the forward independence holds). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.NaturalThm
import TensorEngine.Proofs.TrainedRules.WitnessNet6

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp Claims TensorEngine.Rules

theorem adamLayer_zero {m nn : ℝ → ℕ} (L : LinLayer Om m nn) (hG : ∀ N ω i j, L.G N ω i j = 0)
    (hΔ : ∀ N ω i j, L.ΔW N ω i j = 0) (μ gr : Exp) : AdamLayer L A r μ gr := by
  refine ⟨0, 1 / 2, 0, fun _ _ _ _ _ => 0, 1, fun _ _ => 0, fun _ => 0, le_rfl, by norm_num, by norm_num, le_rfl,
    le_rfl, fun s _ _ N => by simp, fun N ω i j => by simp [hΔ], fun N ω i j => by simp [hG],
    fun N i j => ?_, fun N i j => ?_, ⟨0, fun N _ => by simp⟩, ⟨0, fun N _ => by simp⟩⟩
  · simp only [hΔ]; exact aestronglyMeasurable_const
  · simp only [hG]; exact aestronglyMeasurable_const

theorem witness_adam : Mlp2Adam net A r :=
  ⟨adamLayer_zero lay1 (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) _ _,
    adamLayer_zero lay2 (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) _ _,
    adamLayer_zero lay3 (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) _ _⟩

theorem r_nonneg : ∀ a, 0 ≤ r a := fun a => by simp [r]

/-- **`mlp2_relu_adam_trained_natural` has instances**: its conclusion for the witness network. -/
theorem witness_natural :
    (∀ i (hi : i < Mlp2.vals.length), ChangeR A r ((mlp2Trunc (Mlp2Event Z1 Z2 Z3) net).q i) Mlp2.vals[i]) ∧
    (∀ N (ω : Om N), ω ∈ Mlp2Event Z1 Z2 Z3 N → Mlp2Agree net (mlp2Trunc (Mlp2Event Z1 Z2 Z3) net) N ω) ∧
    (∀ N, volume (Mlp2Event Z1 Z2 Z3 N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n1 N))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n1 N + n2 N)) + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n2 N + n3 N))) :=
  mlp2_relu_adam_trained_natural r_nonneg net Z1 Z2 Z3 measurable_Z1 measurable_Z2 measurable_Z3 indep_Z1 hasLaw_Z1
    indep_Z2 hasLaw_Z2 indep_Z3 hasLaw_Z3 net_isGauss witness_adam witness_tbase

theorem muonLayer_zero {m nn : ℝ → ℕ} (L : LinLayer Om m nn) (hG : ∀ N ω i j, L.G N ω i j = 0)
    (hΔ : ∀ N ω i j, L.ΔW N ω i j = 0) (μ gr : Exp) : MuonLayer L A r μ gr := by
  refine ⟨0, fun _ => 0, fun _ _ _ _ _ => 0, 1, fun _ _ => 0, fun _ => 0, fun N => le_rfl, le_rfl,
    fun s _ _ N => by simp, fun N ω i j => by simp [hΔ], fun N ω i j => by simp [hG],
    fun N i j => ?_, fun N i j => ?_, ⟨0, fun N _ => by simp⟩, ⟨0, fun N _ => by simp⟩⟩
  · simp only [hΔ]; exact aestronglyMeasurable_const
  · simp only [hG]; exact aestronglyMeasurable_const

theorem witness_muon : Mlp2Muon net A r :=
  ⟨muonLayer_zero lay1 (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) _ _,
    muonLayer_zero lay2 (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) _ _,
    muonLayer_zero lay3 (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) _ _⟩

/-- The same for Muon. -/
theorem witness_natural_muon :
    (∀ i (hi : i < Mlp2.vals.length), ChangeR A r ((mlp2Trunc (Mlp2Event Z1 Z2 Z3) net).q i) Mlp2.vals[i]) ∧
    (∀ N (ω : Om N), ω ∈ Mlp2Event Z1 Z2 Z3 N → Mlp2Agree net (mlp2Trunc (Mlp2Event Z1 Z2 Z3) net) N ω) ∧
    (∀ N, volume (Mlp2Event Z1 Z2 Z3 N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n1 N))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n1 N + n2 N)) + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n2 N + n3 N))) :=
  mlp2_relu_muon_trained_natural r_nonneg net Z1 Z2 Z3 measurable_Z1 measurable_Z2 measurable_Z3 indep_Z1 hasLaw_Z1
    indep_Z2 hasLaw_Z2 indep_Z3 hasLaw_Z3 net_isGauss witness_muon witness_tbase

end TensorEngine.Rules.Trained.Witness
