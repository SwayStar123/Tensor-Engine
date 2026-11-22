import TensorEngine.Proofs.TP4Class.Analytic.Witnesses

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory
open scoped Topology

variable {k d : ℕ}

def FiniteSecondLimit (s : Statistic k d) : Prop :=
  (∀ᶠ n in atTop, Integrable (fun z => s n z ^ 2) (drawLaw k d n)) ∧
    ∃ a : ℝ, Tendsto (fun n => ∫ z, s n z ^ 2 ∂drawLaw k d n) atTop (𝓝 a)

def PolySlope (u : Routine d) : Prop :=
  ∀ t, ∃ (C : ℝ) (m : ℕ), ∀ z, |deriv (u.loss t) z| ≤ C * (1 + |z|) ^ m

/-- A positive hidden rate gives vanishing displacement in probability even on the GP boundary [MP:384–409, 612–618]. -/
theorem positive_r_no_learning (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : 0 < N.param.r) :
    (∀ (kind : Feature) (u : Routine d) t l ξ (ε : ℝ), 0 < ε →
      Tendsto (fun n => drawLaw k d n {z | ε ≤ Soundness.rms (change N kind u t l ξ z)})
        atTop (𝓝 0)) ∧ ∀ l, ¬ Moves N .post .displacement l := by
  sorry

/-- SP logit squares have convergent expectations for polynomially bounded slopes [TP4:895–898]. -/
theorem standard_poly_moments (k d : ℕ) [NeZero d] (c : ℝ) (hc : 1 ≤ c) (φ : ℝ → ℝ)
    (hφ : Smooth φ) (u : Routine d) (hu : PolySlope u) (t : ℕ) (ξ : Input d) :
    FiniteSecondLimit (logits (model (standard (k + 1) c) d φ) u t ξ) := by
  sorry

/-- A bounded-slope single-step loss already detects every supercritical SP rate [TP4:895–898]. -/
theorem standard_fast_witness (k d : ℕ) [NeZero d] (c : ℝ) (hc : c < 1) :
    ∀ᶠ φ in paperActivations, ∃ (u : Routine d) (ξ : Input d), 0 < u.η ∧ ξ ≠ 0 ∧
      (∀ t z, |deriv (u.loss t) z| ≤ 1) ∧ ¬ FiniteSecondLimit (logits (model (standard (k + 1) c) d φ) u 1 ξ) := by
  sorry

/-- TP4 Thm 4.1, the necessary rate for all C¹ routines and its kernel and feature conclusions [TP4:895–898]. -/
theorem standard_parametrization (k d : ℕ) [NeZero d] (c : ℝ) :
    ∀ᶠ φ in paperActivations, let N := model (standard (k + 1) c) d φ
      ((∀ u t ξ, FiniteSecondLimit (logits N u t ξ)) → 1 ≤ c) ∧
      ((∀ u, PolySlope u → ∀ t ξ, FiniteSecondLimit (logits N u t ξ)) ↔ 1 ≤ c) ∧
      (1 ≤ c → KernelRegime N ∧ ∀ l, ¬ Moves N .post .displacement l) := by
  by_cases hc : 1 ≤ c
  · filter_upwards [smooth_paper] with φ hφ
    have hp := (standard_stable_iff (L := k + 1) c).2 hc
    have hr := (standard_positive_rate hp).2
    exact ⟨fun _ => hc, ⟨fun _ => hc, fun _ => standard_poly_moments k d c hc φ hφ⟩,
      fun _ => ⟨⟨_, positive_r_kernel _ hφ hp hr⟩, (positive_r_no_learning _ hφ hp hr).2⟩⟩
  · filter_upwards [standard_fast_witness k d c (lt_of_not_ge hc)] with φ h
    obtain ⟨u, ξ, _, _, hb, bad⟩ := h
    have hu : PolySlope u := fun t => ⟨1, 0, fun z => by simpa using hb t z⟩
    exact ⟨fun H => (bad (H u 1 ξ)).elim,
      ⟨fun H => (bad (H u hu 1 ξ)).elim, fun h' => (hc h').elim⟩, fun h' => (hc h').elim⟩

/-- The uniform edge reaches the independent-width stability boundary at its NTP endpoint. -/
theorem uniform_stability_iff (k d : ℕ) [NeZero d] {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) (1 / 2)) :
    ∀ᶠ φ in paperActivations, Stable (model (uniform (k + 1) t) d φ) ↔ t < 1 / 2 := by
  obtain ⟨hu, hr⟩ := uniform_spec (L := k + 1) ht
  have hs := (uniform_readout_costs hu).2.1
  filter_upwards [stability_iff (uniform (k + 1) t) d] with φ h
  rw [h, hs, hr]
  exact ⟨fun h' => by linarith [h'.2], fun h' => ⟨hu.1, by linarith⟩⟩

/-- NTP retains its Gaussian kernel dynamics on the excluded face [MP:384–409, 725–736]. -/
theorem ntp_boundary_kernel (k d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model (ntp (k + 1)) d φ
      ¬ Stable N ∧ KernelRegime N := by
  have ht : (1 / 2 : ℝ) ∈ Set.Icc (0 : ℝ) (1 / 2) := ⟨by norm_num, le_rfl⟩
  obtain ⟨hu, hr⟩ := uniform_spec (L := k + 1) ht
  filter_upwards [uniform_stability_iff k d ht, smooth_paper] with φ hb hφ
  rw [← uniform_half (L := k + 1)]
  exact ⟨fun hs => (lt_irrefl _) (hb.mp hs), _, positive_r_kernel _ hφ hu.1 (by show 0 < (uniform (k + 1) (1 / 2)).r; linarith [hr])⟩

end TensorEngine.TP4Class.Analytic
