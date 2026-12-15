/- The return feature of a link and the diagonal of the empirical projection. -/
import TensorEngine.Proofs.DyckTracking.Link

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : WithTop ℝ} {U : Usage C M 0} {rd : PosProfile C → ℝ}
local notation "inC" => U.skeleton.inputClass k
local notation "outC" => U.skeleton.outputClass k

def span (i : Region U K R) (k t : ℕ) :=
  U.refocusSum i.val k t + floorScale i (U.skeleton.outputClass k)

omit [DecidableEq C] in
lemma span_pos (i : Region U K R) (k t) : 0 < span i k t :=
  add_pos_of_nonneg_of_pos (refocus_nonneg _ _ _ _) (floor_pos _ _)

lemma emp_square (x : Sample U K R k) (a : C) (f : Row k → ℝ) :
    0 ≤ emp x a (fun u => f u ^ 2) := winAvg_nonneg _ (fun _ => sq_nonneg _)

omit [Fintype C] [Nonempty C] in
lemma Link.feature_osc (ht : Link U k t) (h : Admissible U K rd) (hk : k < K) :
    ∃ V d, 1 ≤ d ∧ Osc V d (touched U t) (feature U k t) := by
  rcases ht with ⟨rfl,_⟩ | ht
  · have he : feature U t t = 0 := by
      funext u
      simp [feature]
    rw [he]
    exact ⟨0,1,le_rfl,measurable_const,le_rfl,fun j => by
      unfold touched
      split <;> simp,fun _ => by simp,fun _ _ _ _ _ => by simp⟩
  obtain ⟨V,d,hd,ho⟩ := h.gate_osc₀ (ht.1.trans hk)
  refine ⟨V,d,hd,?_⟩
  unfold feature
  simpa only [dite_eq_left ht.1] using osc_restrict ht.1.le ho

lemma opp_gram (ht : U.Opp t k) (h : Admissible U K rd) (hk : k < K) (i : Region U K R) :
    pop i (fun u => feature U k t u ^ 2) = pivot U i.val t := by
  let a := moving U i.val
  have he := scaled_population_gram_stage (p := a) h.borel ht.1.le hk.le (ht.1.trans hk) le_rfl le_rfl
  have he' : popGram a.σ (U.skeleton.freeze a) (lawAt U i.val t) t t = pivot U i.val t := by
    rw [popGram, pivot, VarDim.Program.pivot, qStar]
    have hn := h.simple.no_same i.val (ht.1.trans hk)
    unfold VarDim.Program.keep at hn
    simp only [resStar,hn,sum_empty,sub_zero,sq]
    rfl
  rw [← he',he]
  simp only [popGram,pop,inp,dite_eq_left ht.1.le,a,moment_free_freeze,feature,dite_eq_left ht.1,
    moving,Pi.one_apply,one_mul,sq]
  rfl

lemma proj_D (x : Sample U K R k) (t : ℕ) (j : Fin (width x.i outC)) :
    proj x t j j = feature U k t (rows x (Fin.castLE (le_outerWidth _ outC) j))^2 /
      (width x.i outC * empiricalD x t) := by
  unfold proj project empiricalD emp
  rw [winAvg_eq (le_outerWidth _ outC), ← mul_assoc, mul_inv_cancel₀ (width_pos _ _).ne', one_mul, sq]
  rfl

lemma proj_nonneg (x : Sample U K R k) (t : ℕ) (j : Fin (width x.i outC)) :
    0 ≤ proj x t j j := by
  rw [proj_D]
  exact div_nonneg (sq_nonneg _) (mul_nonneg (width_pos _ _).le (emp_square x _ _))

end TensorEngine.DyckTracking
