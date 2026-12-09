/- Members of class 𝒜 (P447 Corollaries 1.5, 1.6): a parameter-controlled map is jointly continuous wherever its
   frozen map is continuous, and a piecewise expression without kink atoms is continuous at a.e. evaluation point,
   so piecewise programs satisfying `KinksOK` are in class 𝒜 (`classA_of_pw`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NonSmooth.ClassADefs
import TensorEngine.Proofs.Programs.NonSmooth.PB

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

/-- **Parameter control gives joint continuity** (TP III `defn:parameterControlled`, P70 eq. 19): if
    |φ(m; u) − φ(m₀; u)| ≤ f(m) φ̄(u) for m near m₀ (TP III's f may be ∞ elsewhere), with f continuous at m₀,
    f(m₀) = 0 and φ̄ polynomially bounded, then φ is jointly continuous at (m₀; u₀) wherever the frozen map
    φ(m₀; ·) is continuous at u₀. -/
lemma continuousAt_stacked_of_paramCtrl {a : ℕ} {φ : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {m₀ u₀ : Fin a → ℝ}
    {f φbar : (Fin a → ℝ) → ℝ} (hf0 : f m₀ = 0) (hf : ContinuousAt f m₀) {C : ℝ} {p : ℕ}
    (hbar : ∀ u, |φbar u| ≤ C * (1 + ‖u‖) ^ p) (hctrl : ∀ᶠ m in 𝓝 m₀, ∀ u, |φ m u - φ m₀ u| ≤ f m * φbar u)
    (hu : ContinuousAt (φ m₀) u₀) : ContinuousAt (stacked φ) (Fin.append m₀ u₀) := by
  sorry

lemma stacked_pwFun (e : (a : ℕ) → PExpr (a + a)) (a : ℕ) : stacked (pwFun e a) = (e a).eval := by
  sorry

/-- A well-formed piecewise expression is continuous at u ω for μ-a.e. ω when its kinks have no atom. -/
lemma PExpr.ae_continuousAt_eval {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {u : Ω → Fin d → ℝ}
    (e : PExpr d) (he : e.WF) (hk : e.NoKinkAtom μ u) : ∀ᵐ ω ∂μ, ContinuousAt e.eval (u ω) := by
  sorry

/-- **Piecewise programs without kink atoms are in class 𝒜.** -/
theorem classA_of_pw {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {eφ eψ : (a : ℕ) → PExpr (a + a)}
    (hφ : PWF eφ) (hψ : PWF eψ) {K : ℕ} (hKO : KinksOK mat tr σ eφ eψ K) :
    ClassA mat tr σ (pwFun eφ) (pwFun eψ) K := by
  sorry

end TensorEngine.Programs.GenX.NonSmooth
