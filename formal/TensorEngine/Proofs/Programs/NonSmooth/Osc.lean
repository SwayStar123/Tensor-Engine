/- Open-ball oscillation and `LocReg.comp_cont` (P447 Lemmas 1.1, 1.2): a Borel, polynomially bounded map that is
   continuous at the base row for a.e. row preserves local regularity. The envelope is the oscillation of g on an
   open ball whose radius is built from the envelopes of the arguments; the oscillation is jointly Borel in
   (centre, radius) because S(x, ρ) = sup g(B(x, ρ)) is lower semicontinuous. This replaces `LocReg.eval`'s
   induction on piecewise syntax. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NonSmooth.Reg

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

/-- Oscillation of g on the open ball B(x, ρ): sup g + sup (−g) there (0 when ρ ≤ 0). -/
def osc {r : ℕ} (g : (Fin r → ℝ) → ℝ) (x : Fin r → ℝ) (ρ : ℝ) : ℝ :=
  sSup (g '' Metric.ball x ρ) + sSup ((fun y => -g y) '' Metric.ball x ρ)

section Osc

variable {r : ℕ} {g : (Fin r → ℝ) → ℝ} {C : ℝ} {p : ℕ}

/-- The oscillation is jointly Borel in (centre, radius); g need not be measurable. -/
lemma measurable_osc (hC : 0 ≤ C) (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) :
    Measurable fun z : (Fin r → ℝ) × ℝ => osc g z.1 z.2 := by
  sorry

lemma abs_sub_le_osc (hC : 0 ≤ C) (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) {x y : Fin r → ℝ} {ρ : ℝ}
    (hy : dist y x < ρ) : |g y - g x| ≤ osc g x ρ := by
  sorry

lemma osc_nonneg (hC : 0 ≤ C) (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) (x : Fin r → ℝ) (ρ : ℝ) :
    0 ≤ osc g x ρ := by
  sorry

lemma osc_le (hC : 0 ≤ C) (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) (x : Fin r → ℝ) {ρ : ℝ} (hρ : 0 < ρ) :
    osc g x ρ ≤ 2 * C * (1 + ‖x‖ + ρ) ^ p := by
  sorry

/-- At a continuity point the oscillation vanishes as the radius does. -/
lemma tendsto_osc (hC : 0 ≤ C) (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) {x : Fin r → ℝ} (hx : ContinuousAt g x)
    {ρ : ℕ → ℝ} (hρ0 : ∀ j, 0 < ρ j) (hρ : Tendsto ρ atTop (𝓝 0)) :
    Tendsto (fun j => osc g x (ρ j)) atTop (𝓝 0) := by
  sorry

end Osc

variable {Θ : Type*} [SeminormedAddCommGroup Θ] {K : ℕ} {θ₀ : Θ}

/-- **Local regularity is preserved by a Borel polynomially bounded map that is continuous at the base row a.e.** -/
theorem LocReg.comp_cont {r : ℕ} {g : (Fin r → ℝ) → ℝ} (hgm : Measurable g) {Cg : ℝ} {pg : ℕ} (hCg : 0 ≤ Cg)
    (hgb : ∀ x, |g x| ≤ Cg * (1 + ‖x‖) ^ pg) {F : Fin r → Θ → (Fin K → ℝ) → ℝ} (hF : ∀ i, LocReg (F i) θ₀)
    (hc : ∀ᵐ e ∂(stdPi K), ContinuousAt g fun i => F i θ₀ e) :
    LocReg (fun θ e => g fun i => F i θ e) θ₀ := by
  sorry

end TensorEngine.Programs.GenX.NonSmooth
