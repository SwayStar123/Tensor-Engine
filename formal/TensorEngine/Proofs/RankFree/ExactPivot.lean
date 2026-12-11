import TensorEngine.Proofs.RankFree.AdmissionDefs
import TensorEngine.Proofs.RankFree.PrefixLaw
import TensorEngine.Proofs.RankFree.GrowthBounds
import TensorEngine.Proofs.Programs.Measurable.GSRegress

open Finset MeasureTheory
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {M K L : ℕ} (P : Program M K L)

/-- The mixed-program premise ensures consistency of the scalar centers across prefixes. -/
lemma pivot_stable_of_exact {k t : ℕ} (hk : k < K) (ht : t < k)
    {S : Set ℕ} (hm : P.Mixed S)
    (hθ : P.scalarCv Rate.FastRate k) (h : P.exactInput t) : P.pivotStable t := by
  obtain ⟨ρ, hρ, a, _, ha⟩ := h
  let c : Row (count L P.stage t) := fun l => P.star t l
  let θ (n : ℕ) (W : Draw M n) : Row (count L P.stage t) := fun l => P.emp (P.rows t n W) l
  have hθ' := P.scalarCv_prefix_of_mixed hm ht.le hk.le hθ
  refine (scalar_cube_fast P hθ' hρ).mono (fun n _ => measure_mono ?_)
  intro W hW
  change ρ < ‖θ n W - c‖
  by_contra! hle
  let T := Measurable.retained P.mat P.tr 1 (P.frozen K) (P.law t) (cls P.mat P.tr t)
  let x := GenX.xin P.input (P.rows t n W)
  let a' (j : ℕ) : ℝ := if j ∈ T then a j (θ n W) else 0
  have hT (j : ℕ) (hj : j ∈ T) : j < t ∧ cls P.mat P.tr j = cls P.mat P.tr t :=
    (Measurable.mem_retained_iff.1 hj).imp_right And.left
  have hcf : ∀ j < t, a' j ≠ 0 → cls P.mat P.tr j = cls P.mat P.tr t := by
    intro j _ hj
    by_cases hmem : j ∈ T
    · exact (hT j hmem).2
    · exact (hj (if_neg hmem)).elim
  have hxt : x t = ∑ j ∈ T, a j (θ n W) • x j := by
    funext i
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    have hh := ha (P.rows t n W i) (θ n W) hle
    change P.φ t (P.rows t n W i, θ n W) =
      (∑ j ∈ T, a j (θ n W) * P.φ j
        (read (P.rows t n W i) j, read (θ n W) (count L P.stage j))) at hh
    have hx (j : ℕ) (hj : j ≤ t) : x j i =
        P.φ j (read (P.rows t n W i) j, read (θ n W) (count L P.stage j)) := by
      rw [read_eq_restrRow hj]
      simp only [x, GenX.xin, dite_eq_left hj, Program.input, ite_eq_left (hj.trans_lt (ht.trans hk))]
      apply congrArg (fun z => P.φ j (_, z))
      funext l
      rw [read_eq_restrRow (P.count_mono hj)]
      exact (P.emp_prefix hj (P.rows t n W) l.isLt).symm
    have hself : read (P.rows t n W i) t = P.rows t n W i := read_eq_restrRow le_rfl _
    have hθself : read (θ n W) (count L P.stage t) = θ n W := read_eq_restrRow le_rfl _
    rw [hx t le_rfl, hself, hθself, hh]
    exact Finset.sum_congr rfl fun j hj => congrArg (a j (θ n W) * ·) (hx j (hT j hj).1.le).symm
  have hres : x t - ∑ j ∈ range t, a' j • x j = 0 := by
    rw [show (∑ j ∈ range t, a' j • x j) = ∑ j ∈ T, a j (θ n W) • x j by
      unfold a'
      simp only [ite_smul, zero_smul, sum_ite_mem,
        inter_eq_right.2 (fun j hj => Finset.mem_range.2 (hT j hj).1)]]
    rw [← hxt, sub_self]
  have horth : ∀ j < t, cls P.mat P.tr j = cls P.mat P.tr t →
      ip (x t - ∑ a ∈ range t, a' a • x a) (x j) = 0 := by
    intro j _ _
    rw [hres, ip_zero_left]
  apply hW
  change gsNrm (cls P.mat P.tr) x t = 0
  rw [gsNrm, ← Measurable.resid_eq_gsRes (cls P.mat P.tr) x hcf horth, hres, ip_zero_left, Real.sqrt_zero]

end TensorEngine.Programs.RankFree
