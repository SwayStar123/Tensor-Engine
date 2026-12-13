import TensorEngine.Proofs.ZeroPivot.NoGoProgram
import TensorEngine.Proofs.ZeroPivot.NoGoColumns

open Finset Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded measurable_eg)
open TensorEngine.Rate (FastRate)

universe u

/-- The program whose scalars read column 0, the column the gate is evaluated on. -/
abbrev nogoPlus : Program 3 2 := nogo 0 nogoGate

/-- The program whose scalars read the independent column 1. -/
abbrev nogoMinus : Program 3 2 := nogo 1 nogoGate

/-- The test of the third executed column being nonzero. -/
def nogoTest (x : Row 3 × Row 2) : ℝ := if x.1 2 = 0 then 0 else 1

lemma measurable_nogoGate : Measurable fun p : ℝ × ℝ × ℝ => nogoGate p.1 p.2.1 p.2.2 := by
  have hset : MeasurableSet {p : ℝ × ℝ × ℝ | p.1 ∈ decoded p.2.2} :=
    measurableSet_decoded.preimage (measurable_fst.prodMk (measurable_snd.comp measurable_snd))
  exact Measurable.ite hset measurable_const (measurable_fst.comp measurable_snd)

lemma nogoGate_zero (u t₁ : ℝ) : nogoGate u 0 t₁ = 0 := by
  unfold nogoGate
  split_ifs <;> rfl

lemma abs_nogoGate_le (u t₀ t₁ : ℝ) : |nogoGate u t₀ t₁| ≤ |t₀| := by
  unfold nogoGate
  split_ifs
  · exact abs_nonneg _
  · exact le_rfl

lemma nogo_gate_standing {c : ℕ} (hc : c < 2) : Standing (nogo c nogoGate) 3 :=
  nogo_standing hc measurable_nogoGate nogoGate_zero

lemma nogo_gate_integrands {c : ℕ} (hc : c < 2) :
    (nogo c nogoGate).integrands 3 fun k F => H1 ((nogo c nogoGate).pop k).law ((nogo c nogoGate).pop k).θ F := by
  have hs := nogo_gate_standing hc
  have hν := (probability_moments_pop hs 2 (by omega)).1
  refine nogo_integrands (h1_of_bound_coord _ _ (0 : Fin 2) (nogo_theta_zero hc) ?_ fun x => ?_)
  · change Measurable fun x : Row 2 × Row 2 => (nogo c nogoGate).input 2 x.1 x.2
    simp only [nogo_input le_rfl]
    have h₀ : Measurable fun x : Row 2 × Row 2 => x.2 0 := (measurable_pi_apply _).comp measurable_snd
    have h₁ : Measurable fun x : Row 2 × Row 2 => x.2 1 := (measurable_pi_apply _).comp measurable_snd
    exact measurable_nogoGate.comp (((measurable_eg 2 0).comp measurable_fst).prodMk (h₀.prodMk h₁))
  · change |(nogo c nogoGate).input 2 x.1 x.2| ≤ |x.2 0|
    rw [nogo_input le_rfl]
    exact abs_nogoGate_le _ _ _

/-! ### The frozen comparison program -/

lemma nogoPlus_pop : (nogoPlus.withInput nogoZero.φ).pop 3 = nogoPlus.pop 3 := by
  refine pop_withInput (fun k hk u => ?_) 3 le_rfl
  by_cases h2 : 2 ≤ k
  · obtain rfl : k = 2 := by omega
    change nogoZero.input 2 u _ = nogoPlus.input 2 u _
    rw [nogo_input le_rfl, nogo_input le_rfl, nogo_theta_zero (by omega : 0 < 2), nogoGate_zero]
  · change nogoZero.input k u _ = nogoPlus.input k u _
    rw [nogo_input_early (by omega), nogo_input_early (by omega)]

lemma plus_gate_zero (n : ℕ) : ∀ᵐ W ∂matsLaw 3 n, ∀ i, nogoGate (gaussianColumn 0 W i)
    (avg (gaussianColumn 0 W)) (sampleCode (gaussianColumn 0 W)) = 0 := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact ae_of_all _ fun W i => i.elim0
  · filter_upwards [gaussianColumn_injective_ae (M := 3) (n := n) 0] with W hW i
    unfold nogoGate
    rw [if_pos]
    rw [decoded_sampleCode hn hW]
    exact ⟨i, rfl⟩

lemma nogoPlus_run (n : ℕ) : ∀ᵐ W ∂matsLaw 3 n, (nogoPlus.withInput nogoZero.φ).run n 3 W = nogoPlus.run n 3 W := by
  filter_upwards [plus_gate_zero n] with W hW
  refine run_withInput W fun j hj => funext fun i => ?_
  by_cases h2 : 2 ≤ j
  · obtain rfl : j = 2 := by omega
    have hL : (nogoPlus.withInput nogoZero.φ).X 2 (nogoPlus.run n 2 W) i = 0 :=
      nogo_input (c := 0) (g := fun _ _ _ => 0) le_rfl _ _
    rw [hL, nogo_X_two (c := 0) (g := nogoGate) (w := 0) rfl (by omega) W i, hW i]
  · change nogoZero.X j _ i = nogoPlus.X j _ i
    rw [nogo_X_early (by omega), nogo_X_early (by omega)]

end TensorEngine.BorelFeedback
