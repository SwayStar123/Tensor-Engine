import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Proofs.BorelFeedback.EnvelopeAlgebra

open Filter MeasureTheory Finset
open scoped Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable

variable {d e l : ℕ} {ν : Measure (Row d)} {A : Row d →L[ℝ] Row e}
  {θ : Row l} {F G : (Row d × Row e) × Row l → ℝ}

private lemma h2b_abs {d e l : ℕ} {μ : Measure (Row d)} {θ : Row l}
    {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ} (h : H2b μ A θ F) :
    H2b μ A θ (fun x => |F x|) := by
  obtain ⟨r,C,p,N,D,h⟩ := h
  refine ⟨r,C,p,N,D,⟨h.measurable.abs,h.envelope,h.nullMeas,h.null,?_,?_⟩⟩
  · intro u v t ht
    simpa only [abs_abs] using h.growth u v t ht
  · intro ρ hρ hρr u hu v t hv ht
    exact (abs_abs_sub_abs_le_abs_sub _ _).trans (h.osc ρ hρ hρr u hu v t hv ht)

lemma oscillation_add (hf : H2b ν A θ F) (hg : H2b ν A θ G) :
    H2b ν A θ (fun x => F x + G x) := by
  simpa only [one_mul] using oscillation_linear hf hg 1 1

lemma oscillation_sum {ι : Type*} (s : Finset ι) (g : ι → (Row d × Row e) × Row l → ℝ)
    (hg : ∀ i ∈ s, H2b ν A θ (g i)) : H2b ν A θ (fun x => ∑ i ∈ s, g i x) := by
  induction s using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    exact oscillation_const A 0
  | @insert i s hi ih =>
    simp only [Finset.sum_insert hi]
    exact oscillation_add (hg _ (Finset.mem_insert_self _ _))
      (ih fun j hj => hg _ (Finset.mem_insert_of_mem hj))

lemma oscillation_pow (hν : PolyMoments ν) (hf : H2b ν A θ F) (p : ℕ) :
    H2b ν A θ (fun x => F x ^ p) := by
  induction p with
  | zero =>
    simp only [pow_zero]
    exact oscillation_const A 1
  | succ p ih =>
    simp only [pow_succ]
    exact oscillation_product hν ih hf

lemma oscillation_max (hf : H2b ν A θ F) (hg : H2b ν A θ G) :
    H2b ν A θ (fun x => max (F x) (G x)) := by
  have he (x : (Row d × Row e) × Row l) :
      max (F x) (G x) = 1/2 * (F x + G x) + 1/2 * |1 * F x + (-1) * G x| := by
    rw [one_mul,neg_one_mul,← sub_eq_add_neg]
    rcases le_total (F x) (G x) with h | h
    · rw [max_eq_right h,abs_of_nonpos (sub_nonpos.2 h)]
      ring
    · rw [max_eq_left h,abs_of_nonneg (sub_nonneg.2 h)]
      ring
  simp_rw [he]
  exact oscillation_linear (oscillation_add hf hg) (h2b_abs (oscillation_linear hf hg 1 (-1))) _ _

/-- Coordinatewise admitted tests control the finite sup norm, including the empty vector. -/
lemma oscillation_norm {k : ℕ} {u : (Row d × Row e) × Row l → Row k}
    (hu : ∀ i, H2b ν A θ (fun x => u x i)) : H2b ν A θ (fun x => ‖u x‖) := by
  let v (s : Finset (Fin k)) (x : (Row d × Row e) × Row l) : Row k :=
    fun i => if i ∈ s then u x i else 0
  have h (s : Finset (Fin k)) : H2b ν A θ (fun x => ‖v s x‖) := by
    induction s using Finset.induction_on with
    | empty =>
      have hz (x) : v ∅ x = 0 := by
        ext
        simp [v]
      simp only [hz,norm_zero]
      exact oscillation_const A 0
    | @insert i s hi ih =>
      have he (x) : ‖v (insert i s) x‖ = max |u x i| ‖v s x‖ := by
        apply le_antisymm
        · apply (pi_norm_le_iff_of_nonneg (le_sup_of_le_right (norm_nonneg _))).2
          intro j
          by_cases hj : j = i
          · subst j
            simp [v,Real.norm_eq_abs]
          · have hv : v (insert i s) x j = v s x j := by simp [v,hj]
            rw [hv]
            exact (norm_le_pi_norm _ _).trans (le_max_right _ _)
        · apply max_le
          · simpa only [v,Finset.mem_insert_self,ite_true,Real.norm_eq_abs] using
              norm_le_pi_norm (v (insert i s) x) i
          · apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2
            intro j
            by_cases hj : j ∈ s
            · have hv : v s x j = v (insert i s) x j := by simp [v,hj]
              rw [hv]
              exact norm_le_pi_norm _ _
            · simp [v,hj]
      simp_rw [he]
      exact oscillation_max (h2b_abs (hu i)) ih
  have hall (x) : v Finset.univ x = u x := by
        ext
        simp [v]
  simpa only [hall] using h Finset.univ

/-- Uniform parameter-only oscillation needs continuity at the centre, not on a neighbourhood. -/
lemma oscillation_parameter [IsProbabilityMeasure ν] {g : Row l → ℝ}
    (hm : Measurable g) (hc : ContinuousAt g θ) : H2b ν A θ (fun x => g x.2) := by
  let S (r : ℝ) := (fun t => |g t - g θ|) '' Metric.closedBall θ r
  let D (r : ℝ) := sSup (S r)
  have near (ε : ℝ) (hε : 0 < ε) : ∃ δ > 0, ∀ t, ‖t-θ‖ ≤ δ → |g t - g θ| ≤ ε := by
    obtain ⟨δ,hδ,h⟩ := Metric.continuousAt_iff.mp hc ε hε
    refine ⟨δ/2,half_pos hδ,fun t ht => ?_⟩
    rw [← Real.dist_eq]
    refine (h ?_).le
    rw [dist_eq_norm]
    exact ht.trans_lt (half_lt_self hδ)
  obtain ⟨r₀,hr₀,h₀⟩ := near 1 one_pos
  have mem (r : ℝ) (hr : 0 < r) : 0 ∈ S r :=
    ⟨θ,Metric.mem_closedBall_self hr.le,by simp⟩
  have hub (r : ℝ) (h : r ≤ r₀) : ∀ a ∈ S r, a ≤ 1 := by
    rintro _ ⟨t,ht,rfl⟩
    exact h₀ t ((show ‖t-θ‖ ≤ r by simpa only [Metric.mem_closedBall,dist_eq_norm] using ht).trans h)
  have hD (r : ℝ) (hr : 0 < r) (h : r ≤ r₀) : 0 ≤ D r ∧ D r ≤ 1 :=
    ⟨le_csSup ⟨1,hub r h⟩ (mem r hr),csSup_le ⟨0,mem r hr⟩ (hub r h)⟩
  refine ⟨r₀,1+|g θ|,0,∅,fun r _ => D r,⟨hm.comp measurable_snd,
    ⟨hr₀,⟨1,0,fun r hr h => ⟨measurable_const,fun _ => by simpa using hD r hr h⟩⟩,
      fun r _ _ => integrable_const (D r),?_⟩,MeasurableSet.empty,measure_empty,?_,?_⟩⟩
  · simp only [integral_const,probReal_univ,one_smul]
    apply Metric.tendsto_nhds.2
    intro ε hε
    obtain ⟨δ,hδ,h⟩ := near (ε/2) (half_pos hε)
    filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (Iic_mem_nhds (lt_min hδ hr₀))] with r hr hle
    have hr' : 0 < r := hr
    have hr₁ := (le_min_iff.mp (show r ≤ min δ r₀ from hle))
    rw [Real.dist_eq,sub_zero,abs_of_nonneg (hD r hr' hr₁.2).1]
    refine lt_of_le_of_lt (csSup_le ⟨0,mem r hr'⟩ ?_) (half_lt_self hε)
    rintro _ ⟨t,ht,rfl⟩
    exact h t ((show ‖t-θ‖ ≤ r by simpa only [Metric.mem_closedBall,dist_eq_norm] using ht).trans hr₁.1)
  · intro u v t ht
    rw [pow_zero,mul_one]
    simpa only [sub_add_cancel] using (abs_add_le (g t-g θ) (g θ)).trans (add_le_add (h₀ t ht) le_rfl)
  · intro r hr hr' u _ v t _ ht
    exact le_csSup ⟨1,hub r hr'⟩ ⟨t,Metric.mem_closedBall.2 (by rwa [dist_eq_norm]),rfl⟩

end TensorEngine.BorelFeedback.VarDim
