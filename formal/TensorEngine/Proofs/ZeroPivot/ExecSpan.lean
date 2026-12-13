import TensorEngine.Proofs.ZeroPivot.ExecEmbed

open Finset

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {N n : ℕ} {c : ℕ → Fin N} {x : ℕ → Fin n → ℝ}

/-- Gram-Schmidt directions stay in the span of the earlier same-class vectors. -/
lemma gsDir_mem_span (t : ℕ) :
    gsDir c x t ∈ Submodule.span ℝ {y | ∃ r ≤ t, c r = c t ∧ y = x r} := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  rw [gsDir_eq]
  refine Submodule.smul_mem _ _ ?_
  rw [gsRes]
  refine Submodule.sub_mem _ (Submodule.subset_span ⟨t, le_rfl, rfl, rfl⟩) (Submodule.sum_mem _ fun s hs => ?_)
  by_cases hc : c s = c t
  · refine Submodule.smul_mem _ _ ?_
    have hst : s < t := mem_range.1 hs
    refine Submodule.span_mono ?_ (ih s hst)
    rintro y ⟨r, hr, hcr, rfl⟩
    exact ⟨r, hr.trans hst.le, hcr.trans hc, rfl⟩
  · rw [gsCoef_of_ne c x hc, zero_smul]
    exact Submodule.zero_mem _

/-- A vanishing Gram-Schmidt residual puts the vector in the span of earlier same-class vectors. -/
lemma exists_comb_of_gsNrm_zero {k : ℕ} {S : Finset ℕ} (hnrm : gsNrm c x k = 0)
    (hspan : ∀ r < k, c r = c k → x r ∈ Submodule.span ℝ (x '' (S : Set ℕ))) :
    ∃ b : ℕ → ℝ, x k = ∑ a ∈ S, b a • x a := by
  have hres : gsRes c x k = 0 := by
    rw [gsRes_eq, hnrm, zero_smul]
  have hxk : x k = ∑ s ∈ range k, gsCoef c x k s • gsDir c x s := by
    have := hres
    rw [gsRes, sub_eq_zero] at this
    exact this
  have hmem : x k ∈ Submodule.span ℝ (x '' (S : Set ℕ)) := by
    rw [hxk]
    refine Submodule.sum_mem _ fun s hs => ?_
    by_cases hc : c s = c k
    · refine Submodule.smul_mem _ _ ?_
      have hsk : s < k := mem_range.1 hs
      refine (Submodule.span_le.2 ?_) (gsDir_mem_span s)
      rintro y ⟨r, hr, hcr, rfl⟩
      exact hspan r (hr.trans_lt hsk) (hcr.trans hc)
    · rw [gsCoef_of_ne c x hc, zero_smul]
      exact Submodule.zero_mem _
  obtain ⟨t, hts, c', hc'⟩ := (Submodule.mem_span_image_iff_exists_fun ℝ).1 hmem
  classical
  refine ⟨fun a => if h : a ∈ t then c' ⟨a, h⟩ else 0, ?_⟩
  rw [← hc', ← Finset.sum_subset (s₁ := t) (fun a ha => hts ha)
    (fun a _ ha => by simp [ha]), ← Finset.sum_coe_sort t]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp [a.2]

end TensorEngine.BorelFeedback
