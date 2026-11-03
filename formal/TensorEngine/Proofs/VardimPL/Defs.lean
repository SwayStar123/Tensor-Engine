/- p7c §§1, 5: pseudo-Lipschitz moment-free programs for the shipped evaluator (ℓ¹-Lipschitz ones included),
   coordinate clipping, and the clipped program, which is Lipschitz with a constant polynomial in the clipping level. -/
import TensorEngine.Proofs.Limits.PseudoLipschitz
import TensorEngine.Proofs.VardimReal.Propagate

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} (S : Spec C)

/-- p7c (1.1), moment-free: every `σ_k φ_k` is pseudo-Lipschitz of degree `p` with constant `L`. -/
structure PLProgram (T : ℕ) (L : ℝ) (p : ℕ) : Prop where
  L_nonneg : 0 ≤ L
  momentFree : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u
  pl : ∀ k < T, Limits.PseudoLipschitz (fun u => S.σ k * S.φ k 0 u) L p

variable {S} in
/-- A program over a horizon T has the same assumptions over every shorter horizon. -/
theorem PLProgram.mono {T T' : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p) (h : T' ≤ T) : PLProgram S T' L p :=
  ⟨P.L_nonneg, fun k hk => P.momentFree k (hk.trans_le h), fun k hk => P.pl k (hk.trans_le h)⟩

variable {S} in
/-- A Lipschitz program is pseudo-Lipschitz of degree zero; the `ℓ¹` gap costs a factor `T` in the sup norm. -/
theorem LipschitzProgram.toPL {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) :
    PLProgram S T (L * T) 0 := by
  refine ⟨mul_nonneg P.L_nonneg T.cast_nonneg, P.momentFree, fun k hk u v => ?_⟩
  have hs : ∑ j, |u j - v j| ≤ T * ‖u - v‖ :=
    (Limits.sum_abs_comp_le id u v).trans (by gcongr)
  have := P.L_nonneg
  calc _ ≤ L * ∑ j, |u j - v j| := P.lipschitz k hk u v
    _ ≤ L * (T * ‖u - v‖) := by gcongr
    _ = _ := by ring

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
