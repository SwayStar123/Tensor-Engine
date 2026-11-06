/- The executable top-k route op over ℝ, with its selection and sums exposed as finsets. -/
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.List.Sort
import TensorEngine.Ops.Route
import TensorEngine.OpsReal

open Finset

namespace TensorEngine.Ops

/-- The set of experts selected by top-k routing. -/
noncomputable def routeSel {N : Nat} (scores : Fin N → ℝ) (k : Nat)
    (bias : Option (Fin N → ℝ) := none) : Finset (Fin N) :=
  (routeIndices scores k bias).toFinset

/-- Route indices never repeat because they come from the finite index enumeration. -/
theorem routeIndices_nodup {N : Nat} (scores : Fin N → ℝ) (k : Nat)
    (bias : Option (Fin N → ℝ) := none) : (routeIndices scores k bias).Nodup := by
  exact ((List.nodup_finRange N).mergeSort).take

/-- A duplicate-free index fold is the corresponding finset sum. -/
theorem route_foldl_sum {β : Type} [AddCommMonoid β] (xs : List (Fin N)) (f : Fin N → β)
    (hxs : xs.Nodup) :
    xs.foldl (fun a i => a + f i) 0 = ∑ i ∈ xs.toFinset, f i := by
  have fold : ∀ (ys : List (Fin N)) (a : β),
      ys.foldl (fun a i => a + f i) a = a + (ys.map f).sum := by
    intro ys a
    induction ys generalizing a with
    | nil => simp
    | cons x ys ih => simp [ih, add_assoc]
  rw [fold xs 0, zero_add, ← List.sum_toFinset f hxs]

/-- Route output is the scale times the finset sum of selected weighted values. -/
theorem route_apply {N D : Nat} (scores : Fin N → ℝ) (values : Fin N → Fin D → ℝ)
    (k : Nat) (normalize : Bool) (scale : ℝ) (bias : Option (Fin N → ℝ)) (c : Fin D) :
    route scores values k normalize scale bias c =
      scale * ∑ e ∈ routeSel scores k bias, routeWeight scores k normalize bias e * values e c := by
  rw [route, routeSel, route_foldl_sum]
  exact routeIndices_nodup scores k bias

/-- Top-k selects exactly `min k N` experts. -/
theorem routeSel_card {N : Nat} (scores : Fin N → ℝ) (k : Nat)
    (bias : Option (Fin N → ℝ)) : (routeSel scores k bias).card = min k N := by
  have hn := routeIndices_nodup scores k bias
  rw [routeSel, List.toFinset_card_of_nodup hn]
  simp [routeIndices]

/-- Every selected routing key is at least every unselected key. -/
theorem routeSel_key_ge {N : Nat} (scores : Fin N → ℝ) (k : Nat)
    (bias : Option (Fin N → ℝ)) :
    let key i := scores i + match bias with | some b => b i | none => 0
    ∀ i ∈ routeSel scores k bias, ∀ j ∉ routeSel scores k bias, key j ≤ key i := by
  dsimp only
  let key : Fin N → ℝ := fun i => scores i + match bias with | some b => b i | none => 0
  let sorted := (List.finRange N).mergeSort fun i j => decide (¬ key i < key j)
  have hs : sorted.Pairwise (fun i j => ¬ key i < key j) := by
    have h := List.pairwise_mergeSort (l := List.finRange N)
      (le := fun i j => decide (¬ key i < key j))
      (fun a b c hab hbc => by
        simp only [decide_eq_true_eq] at hab hbc ⊢
        exact not_lt_of_ge (le_trans (le_of_not_gt hbc) (le_of_not_gt hab)))
      (fun a b => by
        by_cases hab : key a < key b
        · simp [hab, le_of_lt hab]
        · simp [hab])
    simpa [sorted] using h
  have hsplit : sorted.take k ++ sorted.drop k = sorted := List.take_append_drop k sorted
  intro i hi j hj
  have heq : routeIndices scores k bias = sorted.take k := by
    cases bias <;> simp [routeIndices, sorted, key]
  have hi' : i ∈ routeIndices scores k bias := by simpa [routeSel] using hi
  have hjtake : j ∉ routeIndices scores k bias := by simpa [routeSel] using hj
  rw [heq] at hi' hjtake
  have hjall : j ∈ sorted := by simp [sorted]
  have hj' : j ∈ sorted.drop k := by
    rw [← hsplit] at hjall
    simp only [List.mem_append] at hjall
    exact hjall.resolve_left hjtake
  have hcross := (List.pairwise_append.mp (hsplit ▸ hs)).2.2 i hi' j hj'
  exact le_of_not_gt hcross

end TensorEngine.Ops
