import TensorEngine.Proofs.BorelFeedback.Transfer
import TensorEngine.Proofs.Programs.Measurable.Controlled

open Finset MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable

variable {d l : ℕ} {ν : Measure (Row d)} {θ : Row l}

/-- H1 with jointly Borel subquadratic exponential envelopes. -/
def HCtrl {k l : ℕ} (μ : Measure (Row k)) (θ : Row l) (g : Row k × Row l → ℝ) : Prop :=
  Measurable g ∧ ∃ r₀ > (0 : ℝ), ∃ H : Row k → ℝ, Controlled H ∧
    (∀ u t, ‖t - θ‖ ≤ r₀ → |g (u,t)| ≤ H u) ∧
    ∃ D : ℝ → Row k → ℝ, (∀ r, 0 < r → r ≤ r₀ → Measurable (D r) ∧
      Integrable (D r) μ ∧ ∀ u, 0 ≤ D r u ∧ D r u ≤ H u) ∧
    Tendsto (fun r => ∫ u, D r u ∂μ) (𝓝[Set.Ioi 0] 0) (𝓝 0) ∧
    ∃ N : Set (Row k), MeasurableSet N ∧ μ N = 0 ∧ ∀ r, 0 < r → r ≤ r₀ →
      ∀ u ∉ N, ∀ t, ‖t-θ‖ ≤ r → |g (u,t) - g (u,θ)| ≤ D r u

/-- An admissible test and its near-parameter oscillation in a specified row-test class. -/
structure WindowEnvelope (T : (Row d → ℝ) → Prop) (ν : Measure (Row d)) (θ : Row l)
    (F : Row d × Row l → ℝ) where
  frozen : T (fun u => F (u, θ))
  measurableFrozen : Measurable (fun u => F (u, θ))
  radius : ℝ
  positive : 0 < radius
  D : ℝ → Row d → ℝ
  admitted : ∀ r, 0 < r → r ≤ radius → Measurable (D r) ∧ T (D r)
  vanishes : Tendsto (fun r => ∫ u, D r u ∂ν) (𝓝[Set.Ioi 0] 0) (𝓝 0)
  nullSet : Set (Row d)
  nullMeas : MeasurableSet nullSet
  null : ν nullSet = 0
  osc : ∀ r, 0 < r → r ≤ radius → ∀ u ∉ nullSet, ∀ t, ‖t - θ‖ ≤ r →
    |F (u,t) - F (u,θ)| ≤ D r u

/-- Controlled H1 gives a window envelope whose frozen slice and oscillation stay controlled. -/
def controlled_window_envelope {F : Row d × Row l → ℝ} (h : HCtrl ν θ F) :
    WindowEnvelope Controlled ν θ F := by
  classical
  exact Classical.choice (show Nonempty (WindowEnvelope Controlled ν θ F) from by
    obtain ⟨hm,r,hr,H,hH,hF,D,hD,ht,N,hNm,hn,hO⟩ := h
    refine ⟨⟨Controlled.of_abs_le hH (fun u =>
        (hF u θ (by simpa using hr.le)).trans (le_abs_self _)),
      hm.comp (measurable_id.prodMk measurable_const), r, hr, D, ?_, ht, N,hNm,hn,hO⟩⟩
    intro δ hδ hδr
    obtain ⟨hmeas,_,hh⟩ := hD δ hδ hδr
    exact ⟨hmeas, Controlled.of_abs_le hH fun u => by
      rw [abs_of_nonneg (hh u).1]
      exact (hh u).2.trans (le_abs_self _)⟩)

end TensorEngine.BorelFeedback.VarDim
