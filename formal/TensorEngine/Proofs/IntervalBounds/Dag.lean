/- T3 Theorem 1, deterministic form: on a DAG over Fin N whose rule nodes read earlier nodes, any post-fixed upper
   exponents bound every node, given sound sources and the lower bounds read at negative slopes. -/
import TensorEngine.Proofs.IntervalBounds.Node

open Filter Asymptotics

namespace TensorEngine.IntervalBounds

/-- Strong induction on v.val: a source is bounded by `hsrc`; a rule node's positive-slope parents are earlier
    (`hdag`), so bounded by induction, and `isBigO_box` gives O(n^box_v) ⊆ O(n^u_v) (`hpost`, n ≥ 1). -/
theorem isBigO_of_postFixed {N : ℕ} {κ : Type*} (src : Fin N → Prop) (J : Fin N → Finset κ)
    (hJ : ∀ v, ¬ src v → (J v).Nonempty) (C : Fin N → ℝ) (c : Fin N → κ → ℝ) (a : Fin N → κ → Fin N → ℝ)
    (u l : Fin N → ℝ) (r : Fin N → ℕ → ℝ)
    (hdag : ∀ v, ¬ src v → ∀ j ∈ J v, ∀ w, a v j w ≠ 0 → w < v)
    (hr : ∀ v, ∀ᶠ n in atTop, 0 ≤ r v n)
    (hsrc : ∀ v, src v → r v =O[atTop] fun n => (n : ℝ) ^ u v)
    (hrule : ∀ v, ¬ src v → ∀ᶠ n in atTop, r v n ≤ C v * ∑ j ∈ J v, (n : ℝ) ^ c v j * ∏ w, r w n ^ a v j w)
    (hpost : ∀ v (hv : ¬ src v), box (J v) (hJ v hv) (c v) (a v) u l ≤ u v)
    (hlow : ∀ v, ¬ src v → ∀ w, (∃ j ∈ J v, a v j w < 0) →
      ∃ c₀ > 0, ∀ᶠ n in atTop, c₀ * (n : ℝ) ^ l w ≤ r w n) :
    ∀ v, r v =O[atTop] fun n => (n : ℝ) ^ u v := by
  sorry

end TensorEngine.IntervalBounds
