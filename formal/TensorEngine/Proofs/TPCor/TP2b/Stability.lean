import TensorEngine.Proofs.TPCor.TP2b.PairedMoment

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.TP2b

open Programs

variable {d s e v M K b : ℕ} (N : Network d s e v M K) (x : Fin b → Input s d)
local notation "I" => Parameters d e v M

/-- Uniform continuity of the output Jacobian on each fixed-radius parameter ball as width grows. -/
def StableGradients (u : ∀ n, I n → ℝ) : Prop :=
  ∀ (R ε : ℝ), 0 < ε → ∀ᶠ n in atTop, ∀ w : I n → ℝ, sqDist w (u n) ≤ R →
    ∀ a, sqDist (direction N w (x a)) (direction N (u n) (x a)) < ε

theorem gradient_ball_limit (hN : N.Regular) {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
    (u : ∀ n, Ω → I n → ℝ) (hu : ∀ n, MeasurePreserving (u n) ν (stdG (I n))) :
    ∀ᵐ ω ∂ν, StableGradients N x (fun n => u n ω) := by
  classical
  choose E hE using fun a : Fin b => mixed_ntk_encoding N hN (x a) (x a)
  have hs := ae_all_iff.2 fun a : Fin b => paired_moment_stable (E a) ν u hu
  filter_upwards [hs] with ω hω
  intro R ε hε
  by_cases hR : 0 ≤ R
  · have ev := Filter.eventually_all.2 fun a : Fin b => hω a R (ε / 4) (by positivity)
    filter_upwards [ev] with n hn
    intro w hw a
    have hself : sqDist (u n ω) (u n ω) ≤ R := by simpa [sqDist] using hR
    have h₁ := abs_lt.mp (hn a w w hw hw)
    have h₂ := abs_lt.mp (hn a w (u n ω) hw hself)
    simp only [hE] at h₁ h₂
    have he : sqDist (direction N w (x a)) (direction N (u n ω) (x a)) =
        mixedNTK N w w (x a) (x a) - 2 * mixedNTK N w (u n ω) (x a) (x a) +
          mixedNTK N (u n ω) (u n ω) (x a) (x a) := by
      unfold sqDist mixedNTK
      simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun _ _ => by ring
    rw [he]
    linarith [h₁.2, h₂.1]
  · exact Filter.Eventually.of_forall fun n w hw => False.elim
      (hR (le_trans (Finset.sum_nonneg fun _ _ => sq_nonneg _) hw))

/-- Unit-step SGD follows the frozen kernel on each realization with a convergent initialization. -/
theorem sgd_path_limit (hN : N.Regular) (u : ∀ n, I n → ℝ)
    (G₀ : Fin b → ℝ) (Θ : Matrix (Fin b) (Fin b) ℝ)
    (h₀ : ∀ a, Tendsto (fun n => output N (u n) (x a)) atTop (𝓝 (G₀ a)))
    (hΘ : ∀ a a', Tendsto (fun n => initNTK N (u n) (x a) (x a')) atTop (𝓝 (Θ a a')))
    (hs : StableGradients N x u) (sample : ℕ → Fin b) (slope : ℕ → ℝ → ℝ) (hc : ∀ t, Continuous (slope t)) :
    ∀ t a, Tendsto (fun n => output N (iterate N (u n) (x ∘ sample) slope t) (x a))
      atTop (𝓝 (kernelIterate Θ sample slope G₀ t a)) := by
  sorry

end TensorEngine.TPCor.TP2b
