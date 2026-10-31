/- Lindeberg replacement (task 41), step 3: polynomial moments of a weighted sum of independent entries of the class
   `InClass m` (mean 0, every absolute moment ≤ m k). `integral_wsum_pow_le`: E (Σ_j a_j w_j)^(2q) ≤ C (Σ_j a_j²)^q,
   by expanding the power over index tuples (a tuple with a value met once has mean 0 by independence; the others are
   bounded by the weighted counting bound `sum_prod_image_le`). `moment_wsum`: for X : Fin n → ℝ^B (sup norm),
   E (1 + ‖Σ_j w_j X_j‖)^q ≤ `momentConst B q m` (1 + Σ_j ‖X_j‖²)^q. -/
import TensorEngine.Proofs.Programs.Univ.Apriori.Count
import TensorEngine.Proofs.Programs.Univ.Defs
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Count

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.Univ

/-- The ℝ^B-valued weighted sum Σ_j w_j X_j. -/
def wsum {n B : ℕ} (X : Fin n → Fin B → ℝ) (w : Fin n → ℝ) : Fin B → ℝ := fun b => ∑ j, w j * X j b

/-- A common bound on the absolute moments of order ≤ t (as a power of itself) of a law of the class. -/
def momBound (m : ℕ → ℝ) (t : ℕ) : ℝ := 1 + ∑ j ∈ Finset.range (t + 1), |m j|

/-- The constant of `moment_wsum`. -/
def momentConst (B q : ℕ) (m : ℕ → ℝ) : ℝ :=
  2 ^ q * (1 + B * (2 * q).factorial * momBound m (2 * q) ^ (2 * q))

lemma one_le_momBound (m : ℕ → ℝ) (t : ℕ) : 1 ≤ momBound m t := by
  have : 0 ≤ ∑ j ∈ Finset.range (t + 1), |m j| := Finset.sum_nonneg fun _ _ => abs_nonneg _
  unfold momBound
  linarith

lemma momentConst_nonneg (B q : ℕ) (m : ℕ → ℝ) : 0 ≤ momentConst B q m := by
  have := one_le_momBound m (2 * q)
  unfold momentConst
  positivity

lemma integral_abs_pow_le_momBound {m : ℕ → ℝ} {ν : Measure ℝ} (h : InClass m ν) {j t : ℕ} (hj : j ≤ t) :
    ∫ x, |x| ^ j ∂ν ≤ momBound m t ^ j := by
  have := h.prob
  rcases Nat.eq_zero_or_pos j with rfl | hpos
  · simp
  have h1 := one_le_momBound m t
  calc ∫ x, |x| ^ j ∂ν ≤ m j := (h.mom j).2
    _ ≤ |m j| := le_abs_self _
    _ ≤ ∑ i ∈ Finset.range (t + 1), |m i| :=
        Finset.single_le_sum (f := fun i => |m i|) (fun _ _ => abs_nonneg _) (Finset.mem_range.2 (by omega))
    _ ≤ momBound m t := by unfold momBound; linarith
    _ ≤ momBound m t ^ j := le_self_pow₀ h1 hpos.ne'

/-! ### Product moments over an index tuple -/

section Tuple

variable {n t : ℕ}

/-- How often the tuple f takes the value β. -/
def mult (f : Fin t → Fin n) (β : Fin n) : ℕ := (Finset.univ.filter (f · = β)).card

lemma mult_le (f : Fin t → Fin n) (β : Fin n) : mult f β ≤ t := by
  simpa [mult] using Finset.card_le_univ (Finset.univ.filter (f · = β))

/-- Grouping the factors of a product over the tuple by value. -/
lemma prod_comp_mult (f : Fin t → Fin n) (F : Fin n → ℝ) : ∏ l, F (f l) = ∏ β, F β ^ mult f β := by
  rw [Finset.prod_comp F f]
  refine Finset.prod_subset (Finset.subset_univ _) fun β _ hβ => ?_
  have : mult f β = 0 := by
    simpa [mult, Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem] using hβ
  rw [this, pow_zero]

variable {ν : Fin n → Measure ℝ} {m : ℕ → ℝ}

lemma integrable_pow_of_class {κ : Measure ℝ} (h : InClass m κ) (k : ℕ) : Integrable (fun x : ℝ => x ^ k) κ := by
  have := (h.mom k).1
  refine (integrable_norm_iff (by fun_prop)).1 ?_
  simpa using this

lemma integrable_prod_tuple (hν : ∀ i, InClass m (ν i)) (f : Fin t → Fin n) :
    Integrable (fun w : Fin n → ℝ => ∏ l, w (f l)) (Measure.pi ν) := by
  have := fun i => (hν i).prob
  have e : (fun w : Fin n → ℝ => ∏ l, w (f l)) = fun w => ∏ β, (fun β (x : ℝ) => x ^ mult f β) β (w β) :=
    funext fun w => prod_comp_mult f w
  rw [e]
  exact Integrable.fintype_prod fun β => integrable_pow_of_class (hν β) _

lemma integral_prod_tuple (f : Fin t → Fin n) :
    ∫ w, ∏ l, w (f l) ∂Measure.pi ν = ∏ β, ∫ x, x ^ mult f β ∂ν β := by
  sorry

end Tuple

end TensorEngine.Programs.Univ
