/- The actual scalar correction lies in the earlier opposite-use input span; Gaussian-row
   normal equations determine its pointwise representative even for singular input Grams. -/
import TensorEngine.Proofs.Blocks.CDCZdotFunctional
import TensorEngine.Proofs.Blocks.CDCRegressionClass

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

section Span

variable {E : Type*} [AddCommGroup E] [Module ℝ E] {N : ℕ}

/-- Total triangular substitution stays in the span even when its diagonal vanishes. -/
lemma cholSolve_mem_span (c : ℕ → Fin N) (L : ℕ → ℕ → ℝ) (X : ℕ → E)
    (w : Fin N) (K : ℕ) :
    ∀ s < K, c s = w → cholSolve c L X w s ∈
      Submodule.span ℝ (Set.range fun t : Fin K => if c t = w then X t else 0) := by
  intro s
  induction s using Nat.strong_induction_on with
  | h s ih =>
    intro hs hc
    rw [cholSolve_eq]
    refine Submodule.smul_mem _ _ (Submodule.sub_mem _ ?_ (Submodule.sum_mem _ fun t _ => ?_))
    · exact Submodule.subset_span ⟨⟨s, hs⟩, by simp only [hc, ite_true]⟩
    · split_ifs with ht
      · exact Submodule.smul_mem _ _ (ih t t.isLt (t.isLt.trans hs) ht)
      · exact Submodule.zero_mem _

end Span

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

lemma scalarDirection_mem_span {K n t : ℕ} (ht : t < n) (w : Fin (2 * S.M))
    (hc : cls S.mat S.tr t = w) :
    scalarDirection S K t ∈ Submodule.span ℝ
      (Set.range fun s : Fin n => if cls S.mat S.tr s = w then scalarInput S K s else 0) := by
  have he : scalarDirection S K t =
      cholSolve (cls S.mat S.tr) (scalarChol S K) (scalarInput S K) w t := by
    funext r
    rw [scalarDirection, hc]
    exact (cholSolve_map (LinearMap.proj r : ((Fin K → ℝ) → ℝ) →ₗ[ℝ] ℝ)
      (cls S.mat S.tr) (scalarChol S K) (scalarInput S K) w t).symm
  rw [he]
  exact cholSolve_mem_span _ _ _ _ _ t ht hc

/-- Membership is an identity of scalar functions, before sampling any class law. -/
theorem dotTest_mem_span {K : ℕ} (k : Fin K) :
    dotTest S k ∈ Submodule.span ℝ
      (Set.range fun t : Fin k => if cls S.mat S.tr t = oppClass S.mat S.tr k then
        scalarInput S K t else 0) := by
  have he : dotTest S k = ∑ t : Fin k,
      if cls S.mat S.tr t = oppClass S.mat S.tr k then
        directionCoeff S k ⟨0, S.hD⟩ t • scalarDirection S K t else 0 := by
    funext r
    simp only [dotTest, Finset.sum_apply]
    apply sum_congr rfl
    intro t _
    split_ifs
    · rfl
    · rfl
  rw [he]
  apply Submodule.sum_mem
  intro t _
  split_ifs with hc
  · exact Submodule.smul_mem _ _ (scalarDirection_mem_span S t.isLt _ hc)
  · exact Submodule.zero_mem _

/-- A finite source-normalized input representation of the actual scalar correction. -/
theorem dotTest_eq_scalarInput_sum {K : ℕ} (k : Fin K) :
    ∃ a : Fin k → ℝ, ∀ r,
      dotTest S k r = ∑ t : Fin k,
        if cls S.mat S.tr t = oppClass S.mat S.tr k then
          a t * scalarInput S K t r else 0 := by
  obtain ⟨a, ha⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 (dotTest_mem_span S k)
  refine ⟨a, fun r => ?_⟩
  have he := congrFun ha r
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul] at he
  rw [← he]
  apply sum_congr rfl
  intro t _
  split_ifs
  · rfl
  · simp

/-- The actual correction is a linear combination of earlier original inputs, with no rank
    assumption and no chosen inverse or coefficients supplied as a hypothesis. -/
theorem dotTest_eq_input_sum {K : ℕ} (k : Fin K) :
    ∃ a : Fin k → ℝ, ∀ r,
      dotTest S k r = ∑ t : Fin k,
        if cls S.mat S.tr t = oppClass S.mat S.tr k then
          a t * inputTest S t (t.isLt.trans k.isLt).le r else 0 := by
  obtain ⟨b, hb⟩ := dotTest_eq_scalarInput_sum S k
  refine ⟨fun t => b t * (1 / Real.sqrt (S.size (S.source (S.mat t)))), fun r => ?_⟩
  rw [hb]
  apply sum_congr rfl
  intro t _
  split_ifs
  · simp only [scalarInput, dite_eq_left (t.isLt.trans k.isLt)]
    ring
  · simp

/-- Every active output coordinate has one common original-input linear representation. -/
theorem blockDot_eq_input_sum (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) :
    ∃ a : Fin k → ℝ, ∀ (b : Fin D), b.val < S.blocks.outD k →
      ∀ ξ : Fin (K * (D * D)) → ℝ,
        blockDot S k b ξ = ∑ t : Fin k,
          if cls S.mat S.tr t = oppClass S.mat S.tr k then
            a t * inputTest S t (t.isLt.trans k.isLt).le
              (S.history (S.outputClass k) (blockZ S.blocks K ξ) b) else 0 := by
  obtain ⟨a, ha⟩ := dotTest_eq_input_sum S k
  refine ⟨a, fun b hb ξ => ?_⟩
  rw [blockDot_eq_dotTest S hPL hMF k b hb ξ, ha]

section GaussianRows

/-- Gaussian full support upgrades zero L² norm of a PL function to pointwise zero. -/
lemma plSub_eq_zero_of_l2Form_zero {u : ℕ} (f : plSub u) (hz : l2Form u f f = 0) :
    f = 0 := by
  have hf : ∀ ξ, (f : (Fin u → ℝ) → ℝ) ξ = 0 := by
    obtain ⟨L, p, hpl⟩ := f.2.pl
    by_contra hne
    obtain ⟨y, hy⟩ := not_forall.1 hne
    have := isOpenPosMeasure_stdPi u
    have hp := integral_pos_of_integrable_nonneg_nonzero (μ := stdPi u) (x := y)
      (hpl.continuous.mul hpl.continuous) (integrable_sq_of_pl hpl)
      (fun ξ => mul_self_nonneg _) (mul_ne_zero hy hy)
    simp only [Pi.mul_apply] at hp
    rw [← l2Form_apply, hz] at hp
    exact (lt_irrefl _ hp)
  exact Subtype.ext (funext hf)

/-- The normal equations determine the PL function on every Gaussian row, including at
    singular Grams. Apply to histories pulled back to the actual latent Gaussian row. -/
theorem pl_selectedSpan_eq_of_normal_eq {u N : ℕ} (c : ℕ → Fin N)
    (X : ℕ → plSub u) (K : ℕ) (w : Fin N) {f g : plSub u}
    (hf : f ∈ selectedSpan c X K w) (hg : g ∈ selectedSpan c X K w)
    (heq : ∀ a < K, c a = w → l2Form u (X a) f = l2Form u (X a) g) : f = g := by
  apply sub_eq_zero.mp
  exact plSub_eq_zero_of_l2Form_zero _
    (selectedSpan_null_of_normal_eq (l2Form u) c X K w hf hg heq)

/-- Any solution of the scaled normal equations represents the same correction function. -/
theorem pl_selectedSpan_eq_of_scaled_normal_eq {u N : ℕ} (c : ℕ → Fin N)
    (X : ℕ → plSub u) (K : ℕ) (w : Fin N) {f g : plSub u} (β : ℝ) (hβ : β ≠ 0)
    (rhs : ℕ → ℝ) (hf : f ∈ selectedSpan c X K w) (hg : g ∈ selectedSpan c X K w)
    (hfEq : ∀ a < K, c a = w → β * l2Form u (X a) f = rhs a)
    (hgEq : ∀ a < K, c a = w → β * l2Form u (X a) g = rhs a) : f = g := by
  apply pl_selectedSpan_eq_of_normal_eq c X K w hf hg
  intro a ha hc
  exact mul_left_cancel₀ hβ ((hfEq a ha hc).trans (hgEq a ha hc).symm)

/-- Any coefficient solution of the Gram normal equations gives the same pointwise PL
    correction. No nonsingularity or particular inverse is required. -/
theorem pl_selectedSpan_eq_sum_of_scaled_normal_eq {u N : ℕ} (c : ℕ → Fin N)
    (X : ℕ → plSub u) (K : ℕ) (w : Fin N) {f : plSub u} (β : ℝ) (hβ : β ≠ 0)
    (rhs : ℕ → ℝ) (hf : f ∈ selectedSpan c X K w)
    (hfEq : ∀ i < K, c i = w → β * l2Form u (X i) f = rhs i)
    (a : Fin K → ℝ)
    (ha : ∀ i < K, c i = w → β *
      (∑ j : Fin K, if c j = w then a j * l2Form u (X i) (X j) else 0) = rhs i) :
    f = ∑ j : Fin K, if c j = w then a j • X j else 0 := by
  apply pl_selectedSpan_eq_of_scaled_normal_eq c X K w β hβ rhs hf
  · apply Submodule.sum_mem
    intro j _
    split_ifs with hj
    · exact Submodule.smul_mem _ _ (Submodule.subset_span ⟨j, by simp only [hj, ite_true]⟩)
    · exact Submodule.zero_mem _
  · exact hfEq
  · intro i hi hc
    rw [map_sum]
    convert ha i hi hc using 2
    apply sum_congr rfl
    intro j _
    split_ifs
    · rw [map_smul, smul_eq_mul]
    · rw [map_zero]

end GaussianRows

#print axioms dotTest_eq_input_sum
#print axioms blockDot_eq_input_sum
#print axioms pl_selectedSpan_eq_of_scaled_normal_eq
#print axioms pl_selectedSpan_eq_sum_of_scaled_normal_eq

end TensorEngine.Blocks.CDC
