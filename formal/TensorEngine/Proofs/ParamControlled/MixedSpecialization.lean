-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.DrivenDefs
import TensorEngine.Proofs.ParamControlled.Modes

open Filter MeasureTheory Topology

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NoRank

variable {M : ℕ} (p : Spec M)

/-- The fixed program as a parameter family on the zero-dimensional parameter space. -/
abbrev Spec.noExternal := p.withReadoutParam (0 : Fin 0 → ℝ)

/-- The constant parameter sequence used in the no-external-parameters specialization. -/
def zeroExternal (M : ℕ) : ℕ → (∀ n, Idx M n → ℝ) → Fin 0 → ℝ := fun _ _ => 0

lemma zeroExternal_rate : ParamCvI ProbRate (productLaw M) (zeroExternal M) p.noExternal.center := by
  intro ε hε
  have hempty : ∀ n, {ω | ε ≤ ‖zeroExternal M n ω - p.noExternal.center‖} = ∅ := by
    intro n
    exact Set.eq_empty_iff_forall_notMem.mpr fun ω hω => by
      change ε ≤ ‖(0 : Fin 0 → ℝ) - 0‖ at hω
      exact (not_le_of_gt hε) (by simpa only [sub_self, norm_zero] using hω)
  simp only [hempty, measure_empty, ProbRate]
  exact tendsto_const_nhds

lemma noExternal_prefixFree (S : Set ℕ) : PrefixFree p.noExternal S := by
  intro c hc hs a ha θ n G i
  rfl

/-- Move the opposite pivot control to the product coupling, preserving the single-width law. -/
lemma noExternal_opp {S : Set ℕ} (hA : ClassALoc p) (h : OppCondition p S) :
    DrivenOpp p.noExternal (productCoupling M) (zeroExternal M) S := by
  intro c hc hcS t ht htc
  obtain ⟨hp, δ, hδ, C, r, hC, hg⟩ := h c hc hcS t ht htc
  refine ⟨?_, δ, hδ, C, r, hC, ?_⟩
  · refine hp.imp id fun hp' => rateIdeal_probRate.mono (fun n => ?_) hp'
    let Q := productCoupling M
    have hmap := Measure.le_map_apply (μ := productLaw M) (Q.measurable n).aemeasurable {W | p.pivot n t W ≠ 0}
    rw [Q.marginal n] at hmap
    exact hmap
  · intro m u hm
    exact hg m.1 u ((norm_fst_le _).trans hm)

lemma admissible_prod_ignore_dims {a k q : ℕ} {S : Set ℕ}
    {f : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} {c : Fin a → ℝ} {z : (Fin k → ℝ) → Fin k → ℝ}
    (h : Admissible S q f c z) :
    Admissible S q (fun (x : (Fin a → ℝ) × (Fin 0 → ℝ)) => f x.1) (c, 0) z := by
  obtain ⟨δ, hδ, C, α, r, s, hC, hα, hαq, hb⟩ := h.2
  refine ⟨localRegAt_prod_ignore 0 h.1, δ, hδ, C, α, r, s, hC, hα, hαq, ?_⟩
  intro m u hmu
  exact hb m.1 u ((norm_fst_le _).trans hmu)

lemma admissible_prod_ignore {a q : ℕ} {S : Set ℕ}
    {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {c : Fin a → ℝ} {z : (Fin a → ℝ) → Fin a → ℝ}
    (h : Admissible S q f c z) :
    Admissible S q (fun (x : (Fin a → ℝ) × (Fin 0 → ℝ)) => f x.1) (c, 0) z := admissible_prod_ignore_dims h

lemma cvI_of_product_marginals {F : ∀ n, (Idx M n → ℝ) → ℝ} {c : ℝ} (hm : ∀ n, Measurable (F n))
      (h' : CvI ProbRate (fun _ => productLaw M) (fun n ω => F n (ω n)) c) :
      CvI ProbRate (matsLaw M) F c := by
    let Q := productCoupling M
    intro ε hε
    have heq (n : ℕ) : productLaw M {ω | ε ≤ |F n (Q.weights n ω) - c|} =
        matsLaw M n {W | ε ≤ |F n W - c|} :=
      have hmε := measurableSet_le measurable_const ((hm n).sub_const c).abs
      calc
        _ = ((productLaw M).map (Q.weights n)) {W | ε ≤ |F n W - c|} :=
          (Measure.map_apply (Q.measurable n) hmε).symm
        _ = _ := by rw [Q.marginal n]
    have hh := h' ε hε
    change ProbRate (fun n => productLaw M {ω | ε ≤ |F n (Q.weights n ω) - c|}) at hh
    simpa only [heq] using hh

/-- Remove the coupling from a statement about the marginal at each width. -/
lemma mixedStage_of_noExternal (hA : ClassALoc p) {a : ℕ} {S : Set ℕ} (ha : a ≤ p.K)
    (h : DrivenStage p.noExternal (productCoupling M) (zeroExternal M) S a) :
    MixedStage p S a := by
  let Q := productCoupling M
  have hpre (n : ℕ) (A : Set (Idx M n → ℝ)) (hA : MeasurableSet A) :
      productLaw M (Q.weights n ⁻¹' A) = matsLaw M n A := by
    rw [← Measure.map_apply (Q.measurable n) hA, Q.marginal n]
  obtain ⟨hφ, hψ⟩ := classA_measurable_maps p hA
  have hφf (k : ℕ) :
      Measurable (fun x : (Fin k → ℝ) × (Fin k → ℝ) =>
        phiFrozen p.mat p.tr p.σ p.φ p.ψ p.K k x.1 x.2) := by
    by_cases hk : k < p.K
    · have hpull : Measurable (fun x : (Fin k → ℝ) × (Fin k → ℝ) =>
          ((fun b : Fin k => p.mstar b), x.2)) := measurable_const.prodMk measurable_snd
      have hm := (hφ k).comp hpull
      change Measurable (fun x : (Fin k → ℝ) × (Fin k → ℝ) =>
        if k < p.K then p.φ k (fun b => p.mstar b) x.2 else 0)
      simp only [if_pos hk]
      exact hm
    · simp only [phiFrozen, if_neg hk]
      exact measurable_const
  have hG (n : ℕ) : Measurable (p.rows a n) :=
    measurable_gvarsTM p.mat p.tr p.σ (meas_xM_of_meas p.σ hφ hψ) a
  have hF (n : ℕ) : Measurable (p.frozenRows a n) :=
    measurable_gvarsTM p.mat p.tr p.σ (meas_xM_of_meas p.σ hφf hψ) a
  refine ⟨?_, ?_, ?_⟩
  · intro b hb
    exact cvI_of_product_marginals (fun n => (measurable_momF_of_meas hψ b).comp (hG n)) (h.1 b hb)
  · refine cvI_of_product_marginals (fun n => (Finset.measurable_sum _ fun i _ => ?_).div_const _) h.2.1
    exact ((((measurable_pi_apply i).comp (hG n)).sub
      ((measurable_pi_apply i).comp (hF n))).norm).pow_const 2
  · intro j hj r ε hε
    obtain ⟨B, hB⟩ := h.2.2 j hj r ε hε
    refine ⟨B, hB.mono fun n hn => ?_⟩
    let F (W : Idx M n → ℝ) := (∑ i, |p.rows a n W i j|^r) / n
    have hFm : Measurable F :=
      (Finset.measurable_sum _ fun i _ =>
        (((measurable_pi_apply j).comp ((measurable_pi_apply i).comp (hG n))).abs).pow_const r).div_const _
    rw [← hpre n {W | B < F W} (measurableSet_lt measurable_const hFm)]
    exact hn

/-- Move tightness of the already controlled columns to the product coupling. -/
lemma noExternal_masked (hA : ClassALoc p) {S : Set ℕ} {a : ℕ}
    (h : MaskedMomBdd (matsLaw M) S (p.rows a)) :
    MaskedMomBdd (fun _ => productLaw M) S (fun n ω => p.rows a n (ω n)) := by
  intro j hj q ε hε
  obtain ⟨B, hB⟩ := h j hj q ε hε
  refine ⟨B, hB.mono fun n hn => ?_⟩
  let Q := productCoupling M
  have hmap := Measure.le_map_apply (μ := productLaw M) (Q.measurable n).aemeasurable
    {W | B < (∑ i, |p.rows a n W i j|^q) / n}
  rw [Q.marginal n] at hmap
  exact hmap.trans hn

end TensorEngine.Programs.GenX.ParamControlled
