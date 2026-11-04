/- Lindeberg swap for a smooth functional of the entries (task 41, G11): if `F n` is smooth and bounded and its
   per-entry cubic derivative `∂³_κ F` has L² norm `O(1/n)` (in the scaled-derivative normalisation of `Deriv.lean`)
   under every product law of the entry class, then `E F` under independent standardised entries (entry e ~ ν n e)
   and under Gaussian entries differ by `O(1/√n)`: the `M n²` entries are swapped one at a time (hybrid laws), each
   swap costing `O(n^{-5/2})`. -/
import TensorEngine.Proofs.Programs.Univ.Lindeberg.EntrySwap

open MeasureTheory ProbabilityTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M n : ℕ}

/-- A class of entry laws enlarges to one that also contains the standard Gaussian. -/
theorem exists_inClass_gaussian (m : ℕ → ℝ) :
    ∃ m' : ℕ → ℝ, (∀ ν, InClass m ν → InClass m' ν) ∧ InClass m' (gaussianReal 0 1) := by
  have hg := subG_gaussian.integrable_abs_pow (μ := gaussianReal 0 1)
  have hg0 : ∀ k, 0 ≤ ∫ x, |x| ^ k ∂gaussianReal 0 1 := fun k => integral_nonneg fun x => by positivity
  refine ⟨fun k => |m k| + ∫ x, |x| ^ k ∂gaussianReal 0 1, fun ν hν => ?_, ?_⟩
  · refine ⟨hν.prob, hν.mean, hν.var_le, fun k => ⟨(hν.mom k).1, ?_⟩⟩
    linarith [(hν.mom k).2, le_abs_self (m k), hg0 k]
  · exact ⟨inferInstance, std_gaussian.mean, std_gaussian.var.le, fun k => ⟨hg k, by linarith [abs_nonneg (m k)]⟩⟩

/-- The hybrid law that draws the entries numbered below `j` from ν and the others from γ. -/
def hybrid (ν : Idx M n → Measure ℝ) (γ : Measure ℝ) (j : ℕ) : Idx M n → Measure ℝ :=
  fun x => if (Fintype.equivFin (Idx M n) x : ℕ) < j then ν x else γ

/-- The entry numbered `j`. -/
def nthEntry (j : Fin (Fintype.card (Idx M n))) : Idx M n := (Fintype.equivFin (Idx M n)).symm j

theorem hybrid_zero (ν : Idx M n → Measure ℝ) (γ : Measure ℝ) : hybrid ν γ 0 = fun _ => γ := by
  funext x
  simp [hybrid]

theorem hybrid_card (ν : Idx M n → Measure ℝ) (γ : Measure ℝ) : hybrid ν γ (Fintype.card (Idx M n)) = ν := by
  funext x
  simp only [hybrid, (Fintype.equivFin (Idx M n) x).2, ite_true]

theorem update_hybrid_left (ν : Idx M n → Measure ℝ) (γ : Measure ℝ) {j : ℕ} (hj : j < Fintype.card (Idx M n)) :
    Function.update (hybrid ν γ j) (nthEntry ⟨j, hj⟩) (ν (nthEntry ⟨j, hj⟩)) = hybrid ν γ (j + 1) := by
  funext x
  by_cases h : x = nthEntry ⟨j, hj⟩
  · subst h
    simp [hybrid, nthEntry]
  · have : (Fintype.equivFin (Idx M n) x : ℕ) ≠ j := fun hx =>
      h ((Fintype.equivFin (Idx M n)).injective (Fin.ext (by simpa [nthEntry] using hx)))
    simp only [Function.update_of_ne h, hybrid]
    congr 1
    simp only [eq_iff_iff]
    omega

theorem update_hybrid_right (ν : Idx M n → Measure ℝ) (γ : Measure ℝ) {j : ℕ} (hj : j < Fintype.card (Idx M n)) :
    Function.update (hybrid ν γ j) (nthEntry ⟨j, hj⟩) γ = hybrid ν γ j := by
  funext x
  by_cases h : x = nthEntry ⟨j, hj⟩
  · subst h
    simp [hybrid, nthEntry]
  · simp [Function.update_of_ne h]

theorem inClass_hybrid {m : ℕ → ℝ} {ν : Idx M n → Measure ℝ} {γ : Measure ℝ} (hν : ∀ e, InClass m (ν e))
    (hγ : InClass m γ) (j : ℕ) : ∀ e : Idx M n, InClass m (hybrid ν γ j e) := fun e => by
  unfold hybrid
  split_ifs
  exacts [hν e, hγ]

/-- **Lindeberg swap from a cubic bound**, for a product target law (entry e ~ ν n e, standardised). -/
theorem lindeberg_of_cubic {ν : (n : ℕ) → Idx M n → Measure ℝ} (F : (n : ℕ) → (Idx M n → ℝ) → ℝ)
    (hF : ∀ n, ContDiff ℝ ∞ (F n)) (hFb : ∀ n, ∃ B, ∀ W, |F n W| ≤ B) (m : ℕ → ℝ)
    (hν : ∀ n e, InClass m (ν n e) ∧ ∫ x, x ^ 2 ∂ν n e = 1) (hγ : InClass m (gaussianReal 0 1)) (C : ℝ)
    (hcubic : ∀ n, 1 ≤ n → ∀ ν : Idx M n → Measure ℝ, (∀ e, InClass m (ν e)) → ∀ κ : Idx M n,
      Integrable (fun W => |spd [κ, κ, κ] (F n) W| ^ 2) (prodLaw ν) ∧
        ∫ W, |spd [κ, κ, κ] (F n) W| ^ 2 ∂prodLaw ν ≤ C / n ^ 2) :
    ∃ C', ∀ n, 1 ≤ n →
      |∫ W, F n W ∂prodLaw (ν n) - ∫ W, F n W ∂matsLaw M n| ≤ C' / Real.sqrt n := by
  refine ⟨M * (m 6 + C) / 2, fun n hn => ?_⟩
  obtain ⟨B, hB⟩ := hFb n
  have hn0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
  set N := Fintype.card (Idx M n) with hN
  set a : ℕ → ℝ := fun j => ∫ W, F n W ∂prodLaw (hybrid (ν n) (gaussianReal 0 1) j) with ha
  have hstep : ∀ j ∈ Finset.range N, |a (j + 1) - a j| ≤ (m 6 + C) / (2 * (n ^ 2 * Real.sqrt n)) := by
    intro j hj
    have hj' : j < N := Finset.mem_range.1 hj
    set κ : Idx M n := nthEntry ⟨j, hj'⟩ with hκ
    have := swap_step (hcubic n hn) hn (hF n) hB (hν n κ).1 hγ (hν n κ).2 std_gaussian.var
      (inClass_hybrid (fun e => (hν n e).1) hγ j) κ
    rw [update_hybrid_left _ _ hj', update_hybrid_right _ _ hj'] at this
    simpa using this
  have htel : a N - a 0 = ∑ j ∈ Finset.range N, (a (j + 1) - a j) := (Finset.sum_range_sub a N).symm
  have hprod : ∫ W, F n W ∂prodLaw (ν n) = a N := by
    simp only [ha, N, hybrid_card]
  have hmats : ∫ W, F n W ∂matsLaw M n = a 0 := by
    simp only [ha, hybrid_zero]
    rfl
  rw [hprod, hmats, htel]
  calc |∑ j ∈ Finset.range N, (a (j + 1) - a j)|
      ≤ ∑ j ∈ Finset.range N, |a (j + 1) - a j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j ∈ Finset.range N, (m 6 + C) / (2 * (n ^ 2 * Real.sqrt n)) := Finset.sum_le_sum hstep
    _ = M * (m 6 + C) / 2 / Real.sqrt n := by
      rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul, hN]
      simp only [Fintype.card_prod, Fintype.card_fin]
      push_cast
      field_simp

end TensorEngine.Programs.Univ
