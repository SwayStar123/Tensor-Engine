import TensorEngine.Proofs.ProgramsModes.ClassRows
import TensorEngine.Proofs.VardimRate.BalancedTracking

/-! P444 T2(i): TP3's modes on ratio schedules `n_c(m) / w_m → ρ_c > 0` with `w_m → ∞`, beyond proportional
    widths, from (G1) `vardim_feedback_balanced_rate` and (UM) `uniform_moments_feedback`. -/

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs VardimReal

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ} (P : FeedbackPLProgram S T L p)
  [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ} {w : ℕ → ℝ} (hρ : ∀ a, 0 < ρ a)
  (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / w m) atTop (𝓝 (ρ a)))

include P hρ hn

/-- (G1) at a diverging normaliser with (UM) on the eventual box gives every integer mean. -/
theorem classAverage_ratio_powerMeans (hw : Tendsto w atTop atTop) (c : C) :
    (classRowModel S T c ρ n).PowerMeans := by
  sorry

/-- TP3's mean, conditional-L¹ and distinct-row modes [X:11-32], [X:103-116], [X:148-161] on every ratio schedule
    with diverging normaliser, at the limit at ρ. -/
theorem vardim_ratio_modes.{u} (hw : Tendsto w atTop atTop) (c : C) :
    RowModel.MeanModes.{u} (classRowModel S T c ρ n) := by
  sorry

/-- With Σ w_m⁻ˢ < ∞ for some s, (G1) at order 2s makes the square roots of the tails summable: conditional means
    converge a.s. under every coupling and every sequence of sub-σ-algebras. -/
theorem vardim_ratio_modes_as.{u} (hw : Tendsto w atTop atTop) (c : C) {s : ℕ}
    (hs : Summable fun m => (w m)⁻¹ ^ s) : RowModel.Modes.{u} (classRowModel S T c ρ n) := by
  sorry

#print axioms classAverage_ratio_powerMeans
#print axioms vardim_ratio_modes
#print axioms vardim_ratio_modes_as

end TensorEngine.ProgramsModes
