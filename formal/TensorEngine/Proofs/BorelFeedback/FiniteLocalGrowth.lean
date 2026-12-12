import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Data.Finset.Insert

open Finset

noncomputable section

namespace TensorEngine.BorelFeedback

/-- A finite family of local polynomial bounds admits common radius, degree and constant. -/
lemma uniform_local_poly {I Ω : Type*} (J : Finset I) (f : I → Ω → ℝ)
    (d W : Ω → ℝ) (hW : ∀ x, 1 ≤ W x)
    (h : ∀ j ∈ J, ∃ r > 0, ∃ C : ℝ, 0 ≤ C ∧ ∃ p : ℕ,
      ∀ x, d x ≤ r → |f j x| ≤ C * (W x) ^ p) :
    ∃ r > 0, ∃ C : ℝ, 0 ≤ C ∧ ∃ p : ℕ,
      ∀ j ∈ J, ∀ x, d x ≤ r → |f j x| ≤ C * (W x) ^ p := by
  classical
  induction J using Finset.induction_on with
  | empty =>
    exact ⟨1,one_pos,0,le_rfl,0,fun j hj => (Finset.notMem_empty j hj).elim⟩
  | insert a S ha ih =>
    obtain ⟨ra,hra,Ca,hCa,pa,ha'⟩ := h a (mem_insert_self _ _)
    obtain ⟨rs,hrs,Cs,hCs,ps,hs⟩ := ih (fun j hj => h j (mem_insert_of_mem hj))
    refine ⟨min ra rs,lt_min hra hrs,max Ca Cs,hCa.trans (le_max_left _ _),max pa ps,?_⟩
    intro j hj x hx
    rcases mem_insert.1 hj with rfl|hj
    · exact (ha' x (hx.trans (min_le_left _ _))).trans
        (mul_le_mul (le_max_left _ _) (pow_le_pow_right₀ (hW x) (le_max_left _ _))
          (pow_nonneg (zero_le_one.trans (hW x)) _) (hCa.trans (le_max_left _ _)))
    · exact (hs j hj x (hx.trans (min_le_right _ _))).trans
        (mul_le_mul (le_max_right _ _) (pow_le_pow_right₀ (hW x) (le_max_right _ _))
          (pow_nonneg (zero_le_one.trans (hW x)) _) (hCs.trans (le_max_right _ _)))

end TensorEngine.BorelFeedback
