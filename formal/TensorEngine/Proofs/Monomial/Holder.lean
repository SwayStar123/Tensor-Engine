import Mathlib.MeasureTheory.Function.LpSeminorm.CompareExp
import TensorEngine.Proofs.Monomial.Defs

open MeasureTheory
open scoped ENNReal

namespace TensorEngine.Monomial

variable {Ω : Type*} [MeasureSpace Ω]

private theorem triple {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    ENNReal.HolderTriple (order a) (order b) (order (a + b)) := by
  have inv (w : ℝ) : (order w)⁻¹ = ENNReal.ofReal w / 2 :=
    ENNReal.inv_div (.inl ENNReal.ofReal_ne_top) (.inr (by norm_num))
  constructor
  rw [inv, inv, inv, ENNReal.ofReal_add ha hb, ENNReal.div_add_div_same]

/-- Accumulate reciprocal exponents. The distinguished factor is 1 for the upper
bound and the mixed product for the reverse estimate. -/
theorem holder {ι : Type*} (s : Finset ι) (G : Ω → ℝ) (F : ι → Ω → ℝ)
    (v : ℝ) (w : ι → ℝ) (hv : 0 ≤ v) (hw : ∀ i, 0 ≤ w i)
    (hG : MemLp G (order v) volume) (hF : ∀ i, MemLp (F i) (order (w i)) volume) :
    let p := order (v + ∑ i ∈ s, w i)
    let f := fun ω => G ω * ∏ i ∈ s, F i ω
    MemLp f p volume ∧ lpNorm f p volume ≤ lpNorm G (order v) volume *
      ∏ i ∈ s, lpNorm (F i) (order (w i)) volume := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using hG
  | @insert i s hi ih =>
    let p := order (v + ∑ j ∈ s, w j)
    let f : Ω → ℝ := fun ω => G ω * ∏ j ∈ s, F j ω
    have hm : MemLp f p volume := ih.1
    have ht := triple (hw i) (add_nonneg hv (Finset.sum_nonneg (s := s) fun j _ => hw j))
    simp only [Finset.sum_insert hi, Finset.prod_insert hi, mul_left_comm (G _),
      mul_left_comm (lpNorm G _ _), add_left_comm v]
    refine ⟨(hF i).fun_mul hm, le_trans ?_ (mul_le_mul_of_nonneg_left ih.2 lpNorm_nonneg)⟩
    have h := eLpNorm_smul_le_mul_eLpNorm (p := order (w i)) (q := p)
      (r := order (w i + (v + ∑ j ∈ s, w j))) (hF i).aestronglyMeasurable hm.aestronglyMeasurable
    simpa only [ENNReal.toReal_mul, toReal_eLpNorm] using!
      ENNReal.toReal_mono (ENNReal.mul_ne_top (hF i).eLpNorm_ne_top hm.eLpNorm_ne_top) h

end TensorEngine.Monomial
