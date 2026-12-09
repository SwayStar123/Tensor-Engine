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
    (hr : ∀ v, ∀ᶠ n : ℕ in atTop, 0 ≤ r v n)
    (hsrc : ∀ v, src v → r v =O[atTop] fun n => (n : ℝ) ^ u v)
    (hrule : ∀ v, ¬ src v → ∀ᶠ n : ℕ in atTop, r v n ≤ C v * ∑ j ∈ J v, (n : ℝ) ^ c v j * ∏ w, r w n ^ a v j w)
    (hpost : ∀ v (hv : ¬ src v), box (J v) (hJ v hv) (c v) (a v) u l ≤ u v)
    (hlow : ∀ v, ¬ src v → ∀ w, (∃ j ∈ J v, a v j w < 0) →
      ∃ c₀ > 0, ∀ᶠ n : ℕ in atTop, c₀ * (n : ℝ) ^ l w ≤ r w n) :
    ∀ v, r v =O[atTop] fun n => (n : ℝ) ^ u v := by
  have h : ∀ (k : ℕ) (v : Fin N), v.val = k → r v =O[atTop] fun n => (n : ℝ) ^ u v := by
    intro k
    induction k using Nat.strong_induction_on with
    | _ k ih =>
      intro v hvk
      by_cases hv : src v
      · exact hsrc v hv
      · have hpos : ∀ w : Fin N, (∃ j ∈ J v, 0 < a v j w) →
            r w =O[atTop] fun n => (n : ℝ) ^ u w := by
          intro w hw
          obtain ⟨j, hj, ha⟩ := hw
          have hwlt : w < v := hdag v hv j hj w (ne_of_gt ha)
          have hwk : w.val < k := by
            rw [← hvk]
            exact Fin.lt_def.1 hwlt
          exact ih w.val hwk w rfl
        have hbox : r v =O[atTop] fun n => (n : ℝ) ^ box (J v) (hJ v hv) (c v) (a v) u l :=
          isBigO_box (J v) (hJ v hv) (C v) (c v) (a v) u l r (r v) (hr v) hr (hrule v hv) hpos (hlow v hv)
        obtain ⟨K, hKpos, hK⟩ := isBigO_iff'.1 hbox
        refine IsBigO.of_bound K ?_
        filter_upwards [hK, eventually_ge_atTop (1 : ℕ)] with n hnK hn
        have hn1 : (1 : ℝ) ≤ (n : ℝ) := Nat.one_le_cast.2 hn
        have hbox_le : (n : ℝ) ^ box (J v) (hJ v hv) (c v) (a v) u l ≤ (n : ℝ) ^ u v :=
          Real.rpow_le_rpow_of_exponent_le hn1 (hpost v hv)
        have hbox_nonneg : 0 ≤ (n : ℝ) ^ box (J v) (hJ v hv) (c v) (a v) u l :=
          Real.rpow_nonneg (Nat.cast_nonneg n) (box (J v) (hJ v hv) (c v) (a v) u l)
        have hu_nonneg : 0 ≤ (n : ℝ) ^ u v := Real.rpow_nonneg (Nat.cast_nonneg n) (u v)
        rw [Real.norm_of_nonneg hbox_nonneg] at hnK
        rw [Real.norm_of_nonneg hu_nonneg]
        exact le_trans hnK (mul_le_mul_of_nonneg_left hbox_le (le_of_lt hKpos))
  exact fun v => h v.val v rfl

end TensorEngine.IntervalBounds
