import TensorEngine.Proofs.BorelFeedback.FirstRepeat
import TensorEngine.Proofs.BorelFeedback.DyadicCode
import TensorEngine.Proofs.BorelFeedback.ExactReduction
import TensorEngine.Proofs.Programs.Measurable.RestrictedStep

open Filter MeasureTheory ProbabilityTheory
open scoped Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K k : ℕ} {P : Program M L}

/-- Reading a selected coordinate is Borel, including its zero extension. -/
lemma measurable_selected {k : ℕ} (S : Finset (Fin k)) (j : ℕ) :
    Measurable (fun u => picked S u j) := by
  unfold picked
  split_ifs <;> fun_prop

/-- A bounded Borel test of a positive coordinate has zero oscillation envelope. -/
lemma osc_borel_positive {j : Fin k} (hj : j ∈ P.pos k) {f : ℝ → ℝ}
    (hm : Measurable f) (hb : ∀ x, |f x| ≤ 1) :
    P.osc (fun x : Row k × Row L => f (x.1 j)) := by
  have he (u : Row (Fintype.card ↑(P.pos k))) v : P.merge k u v j = picked (P.pos k) u j.val := by
    simp [Program.merge, hj]
  refine ⟨1, 1, 0, ∅, (fun _ _ => 0), ⟨?_, ?_, MeasurableSet.empty, measure_empty, ?_, ?_⟩⟩
  · simp only [he]
    exact hm.comp ((measurable_selected _ _).comp (measurable_fst.comp measurable_fst))
  · refine ⟨one_pos, ⟨1, 0, fun _ _ _ => ⟨measurable_const,fun _ => by norm_num⟩⟩,
      fun _ _ _ => integrable_zero _ ℝ _, ?_⟩
    simpa using (tendsto_const_nhds : Tendsto (fun _ : ℝ => (0 : ℝ)) _ (𝓝 0))
  · intro u v t _
    simpa using hb (P.merge k u v j)
  · intro r _ _ u _ v t _ _
    simp [he]

/-- A Borel scalar transform dominated by the distance from the population parameter is admissible. -/
lemma osc_small_parameter (hs : Standing P K) (hk : k ≤ K) {f : Row L → ℝ}
    (hm : Measurable f) (hb : ∀ t, |f t| ≤ ‖t - (P.pop k).θ‖) :
    P.osc (fun x : Row k × Row L => f x.2) := by
  haveI := (reduced_probability_moments hs k hk).1
  have h₀ : f (P.pop k).θ = 0 := by
    have h := hb (P.pop k).θ
    rw [sub_self, norm_zero] at h
    exact abs_eq_zero.mp (le_antisymm h (abs_nonneg _))
  refine ⟨1, 1, 0, ∅, (fun r _ => r), ⟨hm.comp measurable_snd, ?_,
    MeasurableSet.empty, measure_empty, ?_, ?_⟩⟩
  · refine ⟨one_pos, ⟨1, 0, fun r hr hrr => ⟨measurable_const, fun _ => ?_⟩⟩,
      fun r _ _ => integrable_const r, ?_⟩
    · simpa using ⟨hr.le,hrr⟩
    · simp only [integral_const, probReal_univ, one_smul]
      exact tendsto_id.mono_left nhdsWithin_le_nhds
  · intro u v t ht
    simpa using (hb t).trans ht
  · intro r _ _ u _ v t _ ht
    simpa only [h₀, sub_zero] using (hb t).trans ht

/-- The code oscillation bound transports to a singular copy of the first Gaussian coordinate. -/
lemma osc_code_singular (hp : (0 : Fin 2) ∈ P.pos 2) (hz : P.pivot 1 = 0)
    (hS : P.same 1 = {0}) (hc : P.coef 1 0 = 1)
    (hLaw : (P.reducedLaw 2).map (fun u => picked (P.pos 2) u 0) = gaussianReal 0 1) :
    P.osc (fun x : Row 2 × Row L => independentMoment (x.1 1)) := by
  let S := P.deadAt Set.univ 2
  let A := P.surrogate Set.univ 2
  let U (u : Row (Fintype.card ↑(P.pos 2))) : Row 1 := fun _ => picked (P.pos 2) u 0
  let V (v : Row (Fintype.card ↑S)) : Row 1 := fun _ => picked S v 1
  have hU : Measurable U := measurable_pi_iff.2 fun _ => measurable_selected _ _
  have hV : Measurable V := measurable_pi_iff.2 fun _ => measurable_selected _ _
  have hμ : (P.reducedLaw 2).map U = (gaussianReal 0 1).map (fun z (_ : Fin 1) => z) := by
    have hM : Measurable (fun z : ℝ => fun _ : Fin 1 => z) :=
      measurable_pi_iff.2 fun _ => measurable_id
    rw [← hLaw, Measure.map_map hM (measurable_selected (P.pos 2) 0)]
    rfl
  have hUle (u) : ‖U u‖ ≤ ‖u‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun _ => norm_picked_le_reduced _ _ _
  have hp' : (1 : Fin 2) ∉ P.pos 2 := by simp [Program.pos, hz]
  have hd : (1 : Fin 2) ∈ S := by simp [S, Program.deadAt, Program.zeros, hz]
  have he (u : Row (Fintype.card ↑(P.pos 2))) (v : Row (Fintype.card ↑S)) :
      P.merge 2 u v 1 = V v 0 := by simp [Program.merge, hp', V, S]
  have hA (u : Row (Fintype.card ↑(P.pos 2))) : V (A u) = U u := by
    funext j
    have h := congrFun (exact_zero_map_merge (P := P) (c := fun a _ => P.coef a) 2 0 u) (1 : Fin 2)
    change P.embed ∅ (fun a _ => P.coef a) 2 0 u 0 1 = P.merge 2 u (A u) 1 at h
    have h' : P.merge 2 u (A u) 1 = picked (P.pos 2) u 0 := by
      rw [← h]
      simp [Program.embed, hp', Program.deadAt, hS, hc]
    have hh := (he u (A u)).symm.trans h'
    exact hh
  obtain ⟨r₀, C, p, N, D, hD⟩ := code_h2b code_oscillation
  have hI (r : ℝ) (hr : 0 < r) (hrr : r ≤ r₀) :
      (∫ u, D r (U u) ∂P.reducedLaw 2) =
        ∫ u, D r u ∂(gaussianReal 0 1).map (fun z (_ : Fin 1) => z) := by
    rw [← hμ]
    exact (integral_map hU.aemeasurable ((hD.envelope.bound.choose_spec.choose_spec r hr hrr).1.aestronglyMeasurable)).symm
  have hEnv : Envelope (P.reducedLaw 2) r₀ (fun r u => D r (U u)) := by
    refine ⟨hD.envelope.positive, ?_, ?_, ?_⟩
    · obtain ⟨B,d,hB⟩ := hD.envelope.bound
      refine ⟨|B|,d,fun r hr hrr => ?_⟩
      obtain ⟨hm,hb⟩ := hB r hr hrr
      refine ⟨hm.comp hU,fun u => ⟨(hb (U u)).1, (hb (U u)).2.trans ?_⟩⟩
      have hbase : 0 ≤ 1 + ‖U u‖ := by positivity
      exact mul_le_mul (le_abs_self _) (pow_le_pow_left₀ hbase (by linarith [hUle u] : 1 + ‖U u‖ ≤ 1 + ‖u‖) _)
        (pow_nonneg hbase d) (abs_nonneg _)
    · intro r hr hrr
      obtain ⟨B,d,hB⟩ := hD.envelope.bound
      have hi := hD.envelope.integrable r hr hrr
      rw [← hμ] at hi
      exact (integrable_map_measure ((hB r hr hrr).1.aestronglyMeasurable) hU.aemeasurable).1 hi
    · apply hD.envelope.vanishes.congr'
      filter_upwards [self_mem_nhdsWithin (s := Set.Ioi (0:ℝ)),
        nhdsWithin_le_nhds (Iic_mem_nhds hD.envelope.positive)] with r hr hrr
      exact (hI r hr hrr).symm
  have hN : P.reducedLaw 2 (U ⁻¹' N) = 0 := by
    rw [← Measure.map_apply hU hD.nullMeas, hμ]
    exact hD.null
  refine ⟨r₀, 1, 0, U ⁻¹' N, (fun r u => D r (U u)), ⟨?_,hEnv,
    hD.nullMeas.preimage hU,hN,?_ ,?_⟩⟩
  · simp only [he]
    exact code_borel.comp ((measurable_pi_apply (0 : Fin 1)).comp
      (hV.comp (measurable_snd.comp measurable_fst)))
  · intro u v t _
    have h := code_bounded (P.merge 2 u v 1)
    simpa only [pow_zero, mul_one, abs_of_nonneg h.1] using h.2
  · intro r hr hrr u hu v t hv _
    have hVle : ‖V v - U u‖ ≤ r := by
      rw [← hA u]
      refine (pi_norm_le_iff_of_nonneg hr.le).2 fun j => ?_
      have hsub : V v j - V (A u) j = picked S (v - A u) 1 := by
        unfold V picked
        split_ifs <;> simp
      change ‖V v j - V (A u) j‖ ≤ r
      rw [hsub]
      exact (norm_picked_le_reduced _ _ _).trans hv
    simp only [he]
    change |independentMoment (V v 0) - independentMoment (V (A u) 0)| ≤ D r (U u)
    rw [hA]
    simpa only [ContinuousLinearMap.id_apply] using
      hD.osc r hr hrr (U u) hu (V v) (0 : Row 0)
        (by simpa only [ContinuousLinearMap.id_apply] using hVle) (by
          rw [show (0 : Row 0) - _ = 0 from Subsingleton.elim _ _, norm_zero]
          exact hr.le)

/-- A positive-pivot population output avoids every Borel Lebesgue-null set. -/
lemma population_last_avoids_null (hs : Standing P K) (hk : k < K) (hp : 0 < P.pivot k)
    {T : Set ℝ} (hT : MeasurableSet T) (hn : volume T = 0) :
    ∀ᵐ u ∂(P.pop (k+1)).law, u (Fin.last k) ∉ T := by
  let μ := (P.pop k).law
  let f := Programs.Measurable.stepRow P.mat P.tr 1 P.freeze 1 μ
  have hf : Measurable f := by
    rw [show f = Programs.Measurable.stepRow P.mat P.tr 1 (clipFrozen P K) 1 μ from
      (stepRow_congr_prefix _ _ _ (fun a ha => if_pos (ha.trans_lt hk))).symm]
    exact Programs.Measurable.measurable_stepRow (measurable_clipFrozen hs) μ
  have he : (P.pop (k+1)).law = (μ.prod (gaussianReal 0 1)).map f := by
    dsimp only [f, μ]
    rw [pop_eq_frozen hs (k+1) hk, pop_eq_frozen hs k hk.le]
    rfl
  have hM : MeasurableSet {u : Row (k+1) | u (Fin.last k) ∉ T} :=
    (hT.preimage (measurable_pi_apply _)).compl
  rw [he]
  apply (ae_map_iff hf.aemeasurable hM).2
  apply (Measure.ae_prod_iff_ae_ae (hf hM)).2
  refine ae_of_all _ fun u => ?_
  apply ae_iff.2
  let m := Programs.Measurable.meanStar P.mat P.tr 1 P.freeze 1 μ u
  change gaussianReal 0 1 {z | ¬ f (u,z) (Fin.last k) ∉ T} = 0
  have hlast (z : ℝ) : f (u,z) (Fin.last k) = m + Real.sqrt (P.pivot k) * z := by
    simp [f,m,Program.pivot,μ,Programs.Measurable.stepRow]
  rw [show {z | ¬ f (u,z) (Fin.last k) ∉ T} =
    (fun z => m + Real.sqrt (P.pivot k) * z) ⁻¹' T by ext z; simp [hlast]]
  exact Programs.Measurable.gaussian_affine_preimage_null (Real.sqrt_pos.2 hp).ne' hn

end TensorEngine.BorelFeedback
