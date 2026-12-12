import TensorEngine.Proofs.BorelFeedback.VarDim.Hypotheses
import TensorEngine.Proofs.BorelFeedback.ExactReduction
import TensorEngine.Proofs.Programs.Measurable.ACZero

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}

/-- Positive Convention I ratios provide common nonzero scales in each orientation. -/
lemma balanced_class_scales (P₀ : Program C M L) {r : C → ℝ} (hr : ∀ b, 0 < r b) :
    ClassScales P₀ (P₀.balanced r) := by
  refine ⟨localScale (layoutSpec P₀) r, fun w => (localScale_pos (S := layoutSpec P₀) hr w).ne', ?_⟩
  rw [balanced_eq_local] <;> rfl

/-- Moment-free gates give the constant-c* exactness hypothesis, including Borel gates. -/
lemma moment_free_constant (P₀ : Program C M 0) (p : Scales)
    (hm : ∀ k < K, Measurable (fun u => P₀.gate k u 0))
    (hg : ∀ k < K, PolyBounded (fun u => P₀.gate k u 0)) (hs : ClassScales P₀ p) :
    ConstantHyp P₀ p K := by
  classical
  refine ⟨hs, ⟨fun j => Fin.elim0 j, fun j => Fin.elim0 j⟩, ⟨?_, fun j => Fin.elim0 j⟩, ?_⟩
  · intro k hk
    have he : (fun x : Row k × Row 0 => P₀.gate k x.1 x.2) =
        (fun x => P₀.gate k x.1 0) := funext fun x => by rw [Subsingleton.elim x.2 0]
    rw [he]
    exact h1_parameterFree (hm k hk) (hg k hk) _ _
  · intro k hk hq
    let f : (a : ℕ) → Row a → ℝ := fun a =>
      if a < K then P₀.freeze p a else fun _ => 0
    have hfreeze (a : ℕ) : P₀.freeze p a = fun u => P₀.gate a u 0 := by
      funext u
      unfold Program.freeze
      rw [Subsingleton.elim (P₀.pop p a).θ 0]
    have hclip (a : ℕ) (ha : a < K) : f a = P₀.freeze p a := ite_eq_left ha
    have hfm (a : ℕ) : Measurable (f a) := by
      by_cases ha : a < K
      · rw [hclip a ha, hfreeze]
        exact hm a ha
      · simpa [f, ha] using (measurable_const : Measurable fun _ : Row a => (0 : ℝ))
    have hfg (a : ℕ) : PolyBounded (f a) := by
      by_cases ha : a < K
      · rw [hclip a ha, hfreeze]
        exact hg a ha
      · simpa [f, ha] using (PolyBounded.const (k := a) 0)
    let μ := (P₀.pop p k).law
    have hμ : PolyMoments μ := by
      change PolyMoments (P₀.pop p k).law
      rw [pop_law_of_frozen P₀ p f (fun a ha => hclip a (ha.trans hk))]
      exact polyMoments_limLaw hfm hfg k
    have hinp (a : ℕ) : inp p.σ f k a = inp p.σ (P₀.freeze p) k a := by
      unfold inp
      split_ifs with ha
      · rw [hclip a (ha.trans_lt hk)]
      · rfl
    have hG : popGram p.σ f μ = popGram p.σ (P₀.freeze p) μ := by
      funext a b
      unfold popGram
      rw [hinp a, hinp b]
    have hb (w : Fin (2*M)) : retained P₀.mat P₀.tr p.σ f μ w =
        retained P₀.mat P₀.tr p.σ (P₀.freeze p) μ w := by
      unfold retained
      rw [hG]
    have hc : cStar P₀.mat P₀.tr p.σ f μ = cStar P₀.mat P₀.tr p.σ (P₀.freeze p) μ := by
      simp only [cStar, hb, hG]
    have hres : resStar P₀.mat P₀.tr p.σ f μ = resStar P₀.mat P₀.tr p.σ (P₀.freeze p) μ := by
      funext u
      simp only [resStar, hb, hc, hinp]
    have hR : PolyBounded (resStar P₀.mat P₀.tr p.σ f μ) := by
      unfold resStar
      let J := retained P₀.mat P₀.tr p.σ f μ (cls P₀.mat P₀.tr k)
      have hsum : PolyBounded (fun u : Row k =>
          ∑ a ∈ J, cStar P₀.mat P₀.tr p.σ f μ a * inp p.σ f k a u) :=
        PolyBounded.sum J fun a _ => (PolyBounded.const _).mul (polyBounded_inp (σ := p.σ) hfg a)
      have hneg := (PolyBounded.const (-1)).mul hsum
      simpa only [J, neg_one_mul, sub_eq_add_neg] using
        (polyBounded_inp (k := k) (σ := p.σ) hfg k).add hneg
    have hint : Integrable (fun u => resStar P₀.mat P₀.tr p.σ f μ u ^ 2) μ := by
      apply hμ.integrable ((measurable_resStar hfm).pow_const _).aestronglyMeasurable
      simpa only [pow_two] using hR.mul hR
    have hq' : qStar P₀.mat P₀.tr p.σ f μ = 0 := by
      unfold qStar
      rw [hres]
      exact hq
    have hae := resStar_ae_zero hint hq'
    have haz : μ {u | resStar P₀.mat P₀.tr p.σ f μ u ≠ 0} = 0 := ae_iff.1 hae
    refine ⟨1, one_pos, {u | resStar P₀.mat P₀.tr p.σ f μ u ≠ 0},
      (measurableSet_eq_fun (measurable_resStar hfm) measurable_const).compl, haz, ?_⟩
    intro u hu t _
    have ht : t = 0 := Subsingleton.elim _ _
    subst t
    have hr : resStar P₀.mat P₀.tr p.σ f μ u = 0 := not_ne_iff.mp hu
    rw [hres] at hr
    unfold resStar at hr
    have hz (a : ℕ) (ha : a ≤ k) :
        inp p.σ (P₀.freeze p) k a u = p.σ a * P₀.gate a (GenX.restrRow ha u) 0 := by
      simp only [inp, dite_eq_left ha, hfreeze] <;> rfl
    obtain ⟨σc, hn, he⟩ := hs
    apply mul_left_cancel₀ (show p.σ k ≠ 0 by rw [he]; exact hn _)
    rw [Finset.mul_sum]
    rw [hz k le_rfl] at hr
    have hsumeq :
        (∑ a ∈ P₀.keep p k (cls P₀.mat P₀.tr k),
          P₀.coef p k a * inp p.σ (P₀.freeze p) k a u) =
        ∑ a ∈ P₀.keep p k (cls P₀.mat P₀.tr k),
          p.σ k * (P₀.coef p k a * (if h : a ≤ k then P₀.gate a (GenX.restrRow h u) 0 else 0)) := by
      refine Finset.sum_congr rfl ?_
      intro a ha
      have hb := mem_retained_iff.1 ha
      have ha' : a ≤ k := hb.1.le
      have hsc : p.σ a = p.σ k := by rw [congrFun he a, congrFun he k, hb.2.1]
      rw [hz a ha', dite_eq_left ha', hsc]
      ring
    rw [← hsumeq]
    exact sub_eq_zero.mp hr

end TensorEngine.BorelFeedback.VarDim
