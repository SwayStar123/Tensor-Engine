/- p7c §§1, 5: pseudo-Lipschitz moment-free programs for the shipped evaluator, coordinate clipping, and the
   clipped program, which is Lipschitz with a constant polynomial in the clipping level. -/
import TensorEngine.Proofs.VardimReal.Coupling
import TensorEngine.Proofs.VardimReal.Propagate

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} (S : Spec C)

/-- p7c (1.1), moment-free: `|f(u) - f(v)| ≤ L (1 + ‖u‖∞ + ‖v‖∞)^p Σ_j |u_j - v_j|` for `f = σ_k φ_k`. -/
structure PLProgram (T : ℕ) (L : ℝ) (p : ℕ) : Prop where
  L_nonneg : 0 ≤ L
  momentFree : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u
  pl : ∀ k < T, ∀ u v : Fin k → ℝ,
    |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * (1 + ‖u‖ + ‖v‖) ^ p * ∑ j, |u j - v j|

/-- Clipping to `[-K, K]`. -/
def clip (K x : ℝ) : ℝ := max (-K) (min K x)

/-- The program with every nonlinearity argument clipped, `f^K = f ∘ clip_K` (p7c (5.2)). -/
def Spec.clipped (K : ℝ) : Spec C := { S with φ := fun k μ u => S.φ k μ fun j => clip K (u j) }

variable [DecidableEq C]

/-- The `k`-th executed vector, in its output class. -/
def outVec (N : C → ℕ) (W : WIdx S N → ℝ) (k : ℕ) : Vec (N (S.outputClass k)) :=
  nextE S N W (execute S N W k)

/-- Empirical `q`-th absolute moment `(1/n) Σ_i |h_i^k|^q` of the `k`-th executed vector. -/
def empMoment (N : C → ℕ) (W : WIdx S N → ℝ) (k q : ℕ) : ℝ :=
  (∑ i, |outVec S N W k i| ^ q) / N (S.outputClass k)

/-- p7c §5's `e_k`: normalised `ℓ²` gap between the original and the `K`-clipped execution, same seed. -/
def clipGap (N : C → ℕ) (K : ℝ) (W : WIdx S N → ℝ) (k : ℕ) : ℝ :=
  ‖outVec S N W k - (show Vec (N (S.outputClass k)) from outVec (S.clipped K) N W k)‖ /
    Real.sqrt (N (S.outputClass k))

end TensorEngine.VardimReal
