import TensorEngine.Proofs.BorelFeedback.Master
import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.ActLower.Gaussian
import TensorEngine.Proofs.Programs.Resampling.FreshColumn

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

/-- An appended Gaussian innovation adds its variance to the second moment of any combination. -/
lemma sq_innovation_le_integral {m : ℕ} (ν : Measure (Row m)) [IsProbabilityMeasure ν] (A : Row m → ℝ)
    (c : ℝ) (hint : Integrable (fun p : Row m × ℝ => (A p.1 + c * p.2) ^ 2) (ν.prod (gaussianReal 0 1))) :
    c ^ 2 ≤ ∫ p, (A p.1 + c * p.2) ^ 2 ∂ν.prod (gaussianReal 0 1) := by
  have hz1 : Integrable (fun z : ℝ => z) (gaussianReal 0 1) := (memLp_id_gaussianReal 1).integrable le_rfl
  have hz2 : Integrable (fun z : ℝ => z ^ 2) (gaussianReal 0 1) := TensorEngine.ActLower.integrable_sq_gauss 1
  have hinner (u : Row m) : ∫ z, (A u + c * z) ^ 2 ∂gaussianReal 0 1 = A u ^ 2 + c ^ 2 := by
    have hexp : ∀ z : ℝ, (A u + c * z) ^ 2 = A u ^ 2 + (2 * A u * c) * z + c ^ 2 * z ^ 2 := fun z => by ring
    simp_rw [hexp]
    have h1 : Integrable (fun z : ℝ => A u ^ 2 + (2 * A u * c) * z) (gaussianReal 0 1) :=
      (integrable_const _).add (hz1.const_mul _)
    have h2 : Integrable (fun z : ℝ => c ^ 2 * z ^ 2) (gaussianReal 0 1) := hz2.const_mul _
    calc ∫ z, A u ^ 2 + (2 * A u * c) * z + c ^ 2 * z ^ 2 ∂gaussianReal 0 1
        = (∫ z, A u ^ 2 + (2 * A u * c) * z ∂gaussianReal 0 1) + ∫ z, c ^ 2 * z ^ 2 ∂gaussianReal 0 1 :=
          integral_add h1 h2
      _ = A u ^ 2 + c ^ 2 := by
          rw [integral_add (integrable_const _) (hz1.const_mul _), integral_const, integral_const_mul,
            integral_const_mul, integral_id_gaussianReal, TensorEngine.integral_sq_std]
          simp
  rw [integral_prod _ hint]
  simp_rw [hinner]
  have hg := hint.integral_prod_left
  simp_rw [hinner] at hg
  calc c ^ 2 = ∫ _ : Row m, c ^ 2 ∂ν := by simp
    _ ≤ _ := integral_mono (integrable_const _) hg fun u => by nlinarith [sq_nonneg (A u)]

/-- The combination of earlier coordinates with a given weight vector. -/
def combo (S : Finset ℕ) (v : ℕ → ℝ) {k : ℕ} (u : Row k) : ℝ := ∑ a ∈ S, v a * eg u a

lemma combo_snoc {S : Finset ℕ} {v : ℕ → ℝ} {m : ℕ} (hm : m ∈ S) (hmax : ∀ a ∈ S, v a ≠ 0 → a ≤ m)
    (u : Row m) (x : ℝ) :
    combo S v (Fin.snoc (α := fun _ => ℝ) u x : Row (m + 1)) =
      (∑ a ∈ S, if a < m then v a * eg u a else 0) + v m * x := by
  unfold combo
  have hterm : ∀ a ∈ S, v a * eg (Fin.snoc (α := fun _ => ℝ) u x : Row (m + 1)) a =
      (if a < m then v a * eg u a else 0) + (if a = m then v m * x else 0) := by
    intro a ha
    rcases lt_trichotomy a m with h | rfl | h
    · rw [if_pos h, if_neg h.ne, add_zero, eg_of_lt u ⟨a, h⟩]
      exact congrArg (v a * ·) (GenX.NonSmooth.eg_snoc_lt u x ⟨a, h⟩)
    · simp [GenX.NonSmooth.eg_snoc_last]
    · have : v a = 0 := by
        by_contra hv
        exact absurd (hmax a ha hv) (not_le.2 h)
      simp [this, h.ne', not_lt.2 h.le]
  rw [Finset.sum_congr rfl hterm, Finset.sum_add_distrib, Finset.sum_ite_eq' S m, if_pos hm]

lemma combo_restr {S : Finset ℕ} {v : ℕ → ℝ} {m K : ℕ} (hmK : m + 1 ≤ K)
    (hmax : ∀ a ∈ S, v a ≠ 0 → a ≤ m) (u : Row K) :
    combo S v u = combo S v (GenX.restrRow hmK u) := by
  unfold combo
  refine Finset.sum_congr rfl fun a ha => ?_
  by_cases hv : v a = 0
  · simp [hv]
  · rw [Programs.Measurable.eg_restrRow hmK (Nat.lt_succ_of_le (hmax a ha hv))]

end TensorEngine.BorelFeedback
