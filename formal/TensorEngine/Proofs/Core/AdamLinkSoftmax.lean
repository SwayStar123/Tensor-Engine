/- Positive mass calculus. Use binary logadd on the nonempty terms and
   clip only at the end, after proving each log ratio nonpositive.
   Neither the mask nor the key order is fixed by the compiler. -/
import TensorEngine.Proofs.Core.AdamLinkScalar

noncomputable section
namespace TensorEngine.Core.AdamCompile.Link
open Programs AdamNet.LocalHead GenX Finset
open private lipExp lipLogistic from TensorEngine.Proofs.LocalHead.Softmax

variable {W : Type} [Scope W]

def exponential (x : Jet) : Jet :=
  if x.live then ⟨Real.exp x.x,Real.exp x.x*x.d+0,true⟩ else ⟨0,0,true⟩

theorem exp_mass {x : W → Jet} (h : Visible x) : Mass (fun w => exponential (x w)) := by
  obtain ⟨b,hb⟩ := h.on
  cases b
  · exact ⟨Or.inl (fun w => by simp [exponential,hb]),_,D.zero,fun w => by simp [exponential,hb]⟩
  · exact ⟨Or.inr ⟨_,h.val,fun w => by simp [exponential,hb]⟩,
      _,h.der,fun w => by simp [exponential,hb]⟩

private def Log (x : W → ℝ) :=
  (∀ w, x w = 0) ∨ ∃ l, R l ∧ ∀ w, x w = Real.exp (l w)

private lemma Log.add {x y : W → ℝ} (hx : Log x) (hy : Log y) :
    Log (fun w => x w + y w) := by
  rcases hx with h|⟨a,ha,ea⟩
  · simp only [h,zero_add]; exact hy
  rcases hy with h|⟨b,hb,eb⟩
  · simp only [h,add_zero]; exact Or.inr ⟨_,ha,ea⟩
  right
  refine ⟨_,ha.add ((ha.sub hb).lip lipLogistic),fun w => ?_⟩
  simp only [ea,eb,logistic,Real.exp_add]
  rw [Real.exp_log (by positivity),mul_add,mul_one,← Real.exp_add,neg_sub,add_sub_cancel]

private lemma Log.norm {x y : W → ℝ} (hx : Log x) (hy : Log y) (hle : ∀ w, x w ≤ y w) :
    R (fun w => x w / y w) := by
  rcases hx with h|⟨a,ha,ea⟩
  · simp only [h,zero_div]; exact R.lit 0
  rcases hy with h|⟨b,hb,eb⟩
  · simp only [h,div_zero]; exact R.lit 0
  convert (ha.sub hb).lip lipExp using 1
  funext w
  have hh : a w ≤ b w := Real.exp_le_exp.mp (by rw [← ea,← eb]; exact hle w)
  rw [ea,eb,min_eq_left (sub_nonpos.mpr hh),Real.exp_sub]

theorem normalized {n : ℕ} (x : Fin n → W → Jet) (hx : ∀ i, Mass (x i)) (j : Fin n) :
    Reg fun w => quotient (x j w)
      ⟨∑ i, (x i w).x,∑ i, (x i w).d,true⟩ := by
  let Z := fun w => ∑ i, (x i w).x
  have hz : Log Z := by
    suffices ∀ s : Finset (Fin n), Log (fun w => ∑ i ∈ s, (x i w).x) from this _
    intro s
    induction s using Finset.induction_on with
    | empty => exact Or.inl (fun w => by simp)
    | @insert i s hi ih =>
      simp only [sum_insert hi]
      exact Log.add (hx i).log ih
  have prob (i : Fin n) : R (fun w => (x i w).x / Z w) := by
    apply Log.norm (hx i).log hz
    intro w
    apply single_le_sum _ (mem_univ i)
    intro l _
    rcases (hx l).log with h|⟨_,_,h⟩
    · exact le_of_eq (h w).symm
    · rw [h]; positivity
  have ds (i : Fin n) : D (fun w => (x i w).d / Z w) := by
    obtain ⟨v,hv,he⟩ := (hx i).der
    convert (prob i).mulD hv using 1
    funext w
    rw [he]
    ring
  refine ⟨prob j,?_,fun _ => rfl⟩
  convert (ds j).add ((prob j).neg.mulD (D.sum _ ds)) using 1
  funext w
  simp only [quotient,Z,← sum_div]
  ring

end TensorEngine.Core.AdamCompile.Link
