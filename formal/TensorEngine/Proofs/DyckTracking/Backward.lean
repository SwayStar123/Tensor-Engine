/- P479 Lemma 2(3), with the conditional expectation specified by its pairing with every polynomially bounded prefix test. -/
import TensorEngine.Proofs.DyckTracking.Population

namespace TensorEngine.DyckTracking

open BorelFeedback.VarDim Programs VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {U : Usage C M}
  {N : ι → PosProfile C} {ρ : ι → ℝ}

variable (U N ρ) in
/-- Backward on the whole prefix down to coordinate `t`, with oscillation at `t` bounded by the path budget. -/
abbrev Backward (k t : ℕ) (ht : t < k) : Prop := PBackward ρ (popW U N) (popLaws U N) k (t+1) ht

/-- Iterating the transition estimate costs exactly the read-path weights. -/
theorem dyck_backward (h : Admissible U K) (hk : k ≤ K) (ht : t < k) (hρ : ∀ i, size U k (N i) ≤ ρ i) :
    Backward U N ρ k t ht :=
  pbackward (fun i => one_le_size.trans (hρ i)) ht (fun _ hj => (dyck_population h hk hρ).steps _ hj)
    fun _ hj _ _ _ => population_probability h.borel (hj.trans hk)

end TensorEngine.DyckTracking
