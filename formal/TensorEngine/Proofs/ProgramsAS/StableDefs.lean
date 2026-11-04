/- Lipschitz-stable nonlinearities `StableLipAt`: the deterministic class for which the rank-free almost-sure
   master theorem holds. -/
import Mathlib.Analysis.Normed.Group.Constructions
import Mathlib.Analysis.Normed.Group.Real

namespace TensorEngine.ProgramsAS

/-- The bound with explicit constants. h(m; u) (moments m ∈ ℝ^a, row u ∈ ℝ^k, sup norms): near m0,
    |h(m; u) − h(m0; u')| ≤ L (1 + ‖u‖ + ‖u'‖)^q (‖u − u'‖ + (1 + ‖u'‖)^p · min 1 (‖m − m0‖ + ‖u − u'‖)). -/
def StableLipBnd (q : ℕ) {a k : ℕ} (h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ) (m0 : Fin a → ℝ) (r L : ℝ) (p : ℕ) : Prop :=
  ∀ (m : Fin a → ℝ) (u u' : Fin k → ℝ), ‖m - m0‖ ≤ r →
    |h m u - h m0 u'| ≤ L * (1 + ‖u‖ + ‖u'‖) ^ q * (‖u - u'‖ + (1 + ‖u'‖) ^ p * min 1 (‖m - m0‖ + ‖u - u'‖))

/-- h is Lipschitz-stable of degree q at m0. The polynomial weight sits on the frozen-row side u' only. -/
def StableLipAt (q : ℕ) {a k : ℕ} (h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ) (m0 : Fin a → ℝ) : Prop :=
  ∃ (r L : ℝ) (p : ℕ), 0 < r ∧ StableLipBnd q h m0 r L p

end TensorEngine.ProgramsAS
