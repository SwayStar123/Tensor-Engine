import TensorEngine.Proofs.VardimRate.BorelTails.Prefix

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

variable {p : A.ι → ℝ≥0∞}

/-- A fixed power cost puts an exceptional probability below one half above a fixed width. -/
lemma Cheap.small (hβ : 0 < β) (h : Cheap A (.power β) p) :
    ∃ L : ℝ, ∀ᶠ z in A.F, L ≤ (A.m z : ℝ) → p z < ENNReal.ofReal (1/2) := by
  obtain ⟨K,hK,a,ha,he⟩ := h
  have ht : Tendsto (fun x : ℝ => K*Real.exp (-(a*x^β))) atTop (𝓝 0) := by
    simpa using (Real.tendsto_exp_neg_atTop_nhds_zero.comp
      ((tendsto_rpow_atTop hβ).const_mul_atTop ha)).const_mul K
  obtain ⟨L,hl⟩ := eventually_atTop.1 (ht.eventually (gt_mem_nhds (by norm_num : (0:ℝ) < 1/2)))
  exact ⟨L,he.mono fun z hz hL => hz.trans_lt ((ENNReal.ofReal_lt_ofReal_iff
    (by norm_num : (0:ℝ) < 1/2)).2 (hl _ hL))⟩

lemma Design.rate_small (h : Rate.FilterRate A.F A.m p) :
    ∃ L : ℝ, ∀ᶠ z in A.F, L ≤ (A.m z : ℝ) → p z < ENNReal.ofReal (1/2) := by
  obtain ⟨K,hK,he⟩ := h 1
  refine ⟨2*K.toReal+1,he.mono fun z hz hL => hz.trans_lt ?_⟩
  have hm : 0 < (A.m z:ℝ) := Nat.cast_pos.2 (A.m_pos z)
  rw [pow_one,← ENNReal.ofReal_toReal hK,← ENNReal.ofReal_natCast,← ENNReal.ofReal_div_of_pos hm]
  exact (ENNReal.ofReal_lt_ofReal_iff (by norm_num : (0:ℝ) < 1/2)).2
    ((div_lt_iff₀ hm).2 (by linarith))

lemma centers_near {Ω : Type} {m : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
    {Y : Ω → ℝ} {a b t : ℝ}
    (ha : μ {w | t ≤ |Y w - a|} < ENNReal.ofReal (1/2))
    (hb : μ {w | t ≤ |Y w - b|} < ENNReal.ofReal (1/2)) : |a-b| < 2*t := by
  by_contra hn
  have hsub : Set.univ ⊆ {w | t ≤ |Y w - a|} ∪ {w | t ≤ |Y w - b|} := by
    intro w _
    by_contra h
    simp only [Set.mem_union,Set.mem_ofPred_eq,not_or,not_le] at h
    exact hn (by linarith [abs_sub_le a (Y w) b, abs_sub_comm a (Y w)])
  have h := ((measure_mono hsub).trans (measure_union_le _ _)).trans_lt (ENNReal.add_lt_add ha hb)
  rw [measure_univ, ← ENNReal.ofReal_add (by norm_num) (by norm_num),add_halves,ENNReal.ofReal_one] at h
  exact lt_irrefl _ h

end TensorEngine.Programs.Measurable
