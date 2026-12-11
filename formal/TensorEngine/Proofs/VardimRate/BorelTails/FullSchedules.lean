import TensorEngine.Proofs.VardimRate.BorelTails.Schedule

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Union of the integer degree classes equals the full polynomial class by rounding upward. -/
def FullPolynomial (f : Bool) (P : Observable C) : Prop :=
  ∃ D q b : ℕ, 1 ≤ q ∧ DepthClass f D q b P

/-- Union of the TP1 fixed-power classes. -/
def FullControlled (P : Observable C) : Prop :=
  ∃ h : ℝ, 0 < h ∧ h < 2 ∧ ForwardControl h P

/-- For unrestricted degrees a one-MatMul polynomial spike invalidates any missing positive scale condition. -/
lemma full_power_necessity (f : Bool) {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ}
    (hn : RatioSchedule n w r) (hp : ∀ P : Observable C, FullPolynomial f P → CompleteOn P n r) :
    ∀ β > (0 : ℝ), CostSum (fun x => x ^ β) w := by
  sorry

/-- Full polynomial class criterion in either orientation regime; classes are a union over integer upper labels. -/
theorem vardim_borel_full_polynomial_schedule_iff (f : Bool)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r) :
    ScheduleIffs (FullPolynomial f) n r (∀ β > (0 : ℝ), CostSum (fun x => x ^ β) w) := by
  refine class_coupling_iffs (FullPolynomial f) n r (∀ β > (0 : ℝ), CostSum (fun x => x ^ β) w) ?_ ?_
  · intro P hp m
    obtain ⟨_, _, _, _, h⟩ := hp
    exact observable_average_measurable P h.2.2.1.1 h.2.2.1.2.2.1 _
  · refine ⟨full_power_necessity f hn, ?_⟩
    intro hs P hp
    obtain ⟨D, q, b, hq, h⟩ := hp
    exact depth_complete_suff f D q b hq hn (hs _ (oriented_exponent_valid f D q b hq).1) P h

/-- The full controlled class needs every log power greater than one, but not power summability in width. -/
theorem vardim_borel_full_controlled_schedule_iff
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r) :
    ScheduleIffs FullControlled n r (∀ γ > (1 : ℝ), CostSum (logScale γ) w) := by
  refine class_coupling_iffs FullControlled n r (∀ γ > (1 : ℝ), CostSum (logScale γ) w) ?_ ?_
  · intro P hp m
    obtain ⟨_, _, _, h⟩ := hp
    exact observable_average_measurable P h.1.1 h.1.2.2.1 _
  · constructor
    · intro hc γ hγ
      have hγ₀ : 0 < γ := zero_lt_one.trans hγ
      have hh : 0 < 2 / γ := by positivity
      have hh₂ : 2 / γ < 2 := (div_lt_iff₀ hγ₀).2 (by linarith)
      have he : 2 / (2 / γ) = γ := by field_simp
      have hl := (vardim_borel_controlled_schedule_iff (2 / γ) hh hh₂ hn).2.1
        (fun P hp => (vardim_borel_actual_tail_iff P n r
          (fun m => observable_average_measurable P hp.1.1 hp.1.2.2.1 _)).2.2
            (hc P ⟨_, hh, hh₂, hp⟩))
      simpa only [he] using hl
    · intro hs P hp
      obtain ⟨h, hh, hh₂, hp⟩ := hp
      exact controlled_complete_suff h hh hh₂ hn (hs _ ((lt_div_iff₀ hh).2 (by simpa using hh₂))) P hp

/-- Nonconstant ratio schedule for the iff statements, permitting a genuine repeating profile. -/
lemma repeating_ratio_instance :
    RatioSchedule (fun (m : ℕ) (_ : Unit) => m / 2 + 1) (fun m => ((m / 2 + 1 : ℕ) : ℝ)) (fun _ => 1) := by
  sorry

#print axioms vardim_borel_full_polynomial_schedule_iff
#print axioms vardim_borel_full_controlled_schedule_iff

end TensorEngine.VardimReal.BorelTails
