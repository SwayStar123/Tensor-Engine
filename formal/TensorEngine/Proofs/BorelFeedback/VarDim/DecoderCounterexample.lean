import TensorEngine.Proofs.BorelFeedback.VarDim.DecoderDrift
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectCore
import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenReconstruction
import TensorEngine.Proofs.ElementwiseBasic

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

/-- The G-only graph has no refocusing trees despite feedback through the scalar DAG. -/
lemma decoder76_usage (D : Decoder76) :
    ∃ U : Usage (Fin 2) 2,
      let P := program76 D
      U.skeleton.mat = P.mat ∧ U.skeleton.tr = P.tr ∧
      U.skeleton.source = P.source ∧ U.skeleton.target = P.target ∧
      U.reads 0 = ∅ ∧ U.reads 1 = ∅ ∧ U.reads 2 = {0} ∧
      (∀ k < 3, ∀ r, U.Opp r k → IsEmpty (Derivation U k r)) ∧
      (∀ k < 3, ∀ (u v : Row k) (t : Row 4),
        (∀ j : Fin k, j.val ∈ U.reads k → u j = v j) → P.gate k u t = P.gate k v t) := by
  let P := program76 D
  let U : Usage (Fin 2) 2 :=
    { skeleton :=
        { mat := P.mat
          tr := P.tr
          source := P.source
          target := P.target
          time := Fin.elim0
          ordered := fun i => i.elim0
          scalar := fun i => i.elim0
          momentClass := Fin.elim0
          φ := fun _ _ => 0 }
      reads := fun j => if j = 2 then {0} else ∅
      causal := by
        intro j i hi
        by_cases hj : j = 2
        · subst j
          have hi₀ : i = 0 := by simpa using hi
          subst i
          exact ⟨by decide, rfl⟩
        · simp [hj] at hi }
  have hreads {a b : ℕ} (h : a ∈ U.reads b) : a = 0 ∧ b = 2 := by
    by_cases hb : b = 2
    · exact ⟨by simpa [U, hb] using h, hb⟩
    · simp [U, hb] at h
  refine ⟨U, rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · intro k _ r hr
    refine ⟨fun T => ?_⟩
    cases T with
    | leaf h =>
      obtain ⟨rfl, rfl⟩ := hreads h
      have hne : cls U.skeleton.mat U.skeleton.tr 0 ≠
          oppClass U.skeleton.mat U.skeleton.tr 2 := by
        change cls (program76 D).mat (program76 D).tr 0 ≠
          oppClass (program76 D).mat (program76 D).tr 2
        simp [program76, cls, oppClass, fClass]
      exact hne hr.2
    | node h hs _ _ =>
      exact (Nat.not_lt_zero _) ((hreads h).1 ▸ hs.1)
  · intro k _ u v t h
    by_cases hk : k = 2
    · subst k
      have h0 := h (0 : Fin 2) (by simp [U])
      simpa [P, Program.gate, TensorEngine.BorelFeedback.Program.input, program76, eg,
        Program.mask, Program.outputClass, Program.inputClass, h0]
    · simp [P, Program.gate, TensorEngine.BorelFeedback.Program.input, program76, hk]

/-- With zero cross-weight a fresh unit input appends an independent standard normal. -/
private lemma fresh_normal_step {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L k : ℕ}
    (P : Program C M L) (hnew : ∀ i < k, cls P.mat P.tr i ≠ cls P.mat P.tr k)
    (hgate : ∀ u, P.freeze (P.edgeScales 0) k u = 1)
    [IsProbabilityMeasure (P.pop (P.edgeScales 0) k).law] :
    let p := P.edgeScales 0
    P.pivot p k = 1 ∧ (P.pop p (k+1)).law =
      ((P.pop p k).law.prod (gaussianReal 0 1)).map
        (fun x => Fin.snoc (α := fun _ => ℝ) x.1 x.2) := by
  let p := P.edgeScales 0
  let μ := (P.pop p k).law
  let f := P.freeze p
  have hS : retained P.mat P.tr p.σ f μ (cls P.mat P.tr k) = ∅ := by
    apply Finset.eq_empty_of_forall_notMem
    intro i hi
    obtain ⟨hlt, hc, _⟩ := mem_retained_iff.1 hi
    exact hnew i hlt hc
  have hi (u : Row k) : inp p.σ f k k u = 1 := by
    rw [inp, dite_eq_left le_rfl, show f k = (fun _ => 1) from funext hgate]
    exact one_mul 1
  have hq : qStar P.mat P.tr p.σ f μ = 1 := by
    simp only [qStar, resStar, hS, Finset.sum_empty, sub_zero, hi]
    simp [μ, p]
  have hd (i : ℕ) : dStar P.mat P.tr p.σ f p.γ μ i = 0 := by
    have hg : p.γ k = 0 := rfl
    simp only [dStar, hg, zero_mul, solveMat]
    split
    · rw [show (fun _ : ↥(retained P.mat P.tr p.σ f μ (oppClass P.mat P.tr k)) => (0 : ℝ)) = 0
        from rfl, Matrix.mulVec_zero]
      rfl
    · rfl
  refine ⟨hq, ?_⟩
  rw [population_step_law]
  congr 1
  funext x
  change stepRow P.mat P.tr p.σ f p.γ μ x = _
  simp only [stepRow, meanStar, hS, Finset.sum_empty, hd, zero_mul, Finset.sum_const_zero,
    add_zero, hq, Real.sqrt_one, one_mul, zero_add]

private lemma decoder76_law (D : Decoder76) :
    let P := program76 D
    let p := P.edgeScales 0
    let N := gaussianReal 0 1
    P.pivot p 0 = 1 ∧ P.pivot p 1 = 1 ∧
      (P.pop p 2).law = (N.prod N).map (fun x => ![x.1,x.2]) := by
  let P := program76 D
  let p := P.edgeScales 0
  let N := gaussianReal 0 1
  have : IsProbabilityMeasure (P.pop p 0).law :=
    inferInstanceAs (IsProbabilityMeasure (Measure.dirac (Fin.elim0 : Row 0)))
  obtain ⟨hq, hl⟩ := fresh_normal_step (k := 0) P (fun _ h => (Nat.not_lt_zero _ h).elim)
    (fun _ => rfl)
  let single (x : ℝ) : Row 1 := fun _ => x
  have hs : Measurable single := measurable_pi_iff.2 fun _ => measurable_id
  have h₁ : (P.pop p 1).law = N.map single := by
    rw [hl]
    have he : (fun x : Row 0 × ℝ => Fin.snoc (α := fun _ => ℝ) x.1 x.2) =
        single ∘ Prod.snd := by
      funext x i
      rw [show i = Fin.last 0 from Fin.fin_one_eq_zero i, Fin.snoc_last]
      rfl
    rw [he, ← Measure.map_map hs measurable_snd, Measure.map_snd_prod, measure_univ, one_smul]
  have : IsProbabilityMeasure (P.pop p 1).law := by
    rw [h₁]
    exact (Measure.isProbabilityMeasure_map_iff hs.aemeasurable).2 inferInstance
  have hnew : ∀ i < 1, cls P.mat P.tr i ≠ cls P.mat P.tr 1 := by
    intro i hi
    have : i = 0 := by omega
    subst i
    change (2 : Fin 4) ≠ 0
    decide
  obtain ⟨hq', hl'⟩ := fresh_normal_step P hnew (fun _ => rfl)
  refine ⟨hq, hq', ?_⟩
  have hprod := Measure.map_prod_map N N hs (measurable_id (α := ℝ))
  rw [Measure.map_id] at hprod
  rw [hl', h₁, hprod, Measure.map_map (measurable_snoc 1) (hs.prodMap measurable_id)]
  congr 1
  funext x i
  refine Fin.lastCases ?_ (fun j => ?_) i
  · rw [Function.comp_apply, Fin.snoc_last]
    rfl
  · rw [Function.comp_apply, Fin.snoc_castSucc]
    fin_cases j
    rfl

private lemma decoder76_theta (D : Decoder76) (h : GoodDecoder76 D) :
    let P := program76 D
    let p := P.edgeScales 0
    let t := (P.pop p 2).θ
    let z : Row 2 := ![∫ u, ∫ v, D.paired u v ∂gaussianReal 0 1 ∂gaussianReal 0 1, 0]
    decoderProj (prior (2 : Fin 4) t) = z ∧ decoderProj (prior (3 : Fin 4) t) = z ∧ t 2 = 0 := by
  let P := program76 D
  let p := P.edgeScales 0
  let t := (P.pop p 2).θ
  let N := gaussianReal 0 1
  let z : Row 2 := ![∫ u, ∫ v, D.paired u v ∂N ∂N, 0]
  let pair (x : ℝ × ℝ) : Row 2 := ![x.1,x.2]
  have hm : Measurable pair := by
    apply measurable_pi_iff.2
    intro i
    fin_cases i
    · exact measurable_fst
    · exact measurable_snd
  have hl : (P.pop p 2).law = (N.prod N).map pair := (decoder76_law D).2.2
  have h0 : t 0 = z 0 := by
    refine (windowPopulation_instruction (P := P) p 0 (k := 2) rfl).trans ?_
    change (∫ u : Row 2, D.paired (u 0) (u 1) ∂(P.pop p 2).law) =
      ∫ u, ∫ v, D.paired u v ∂N ∂N
    have hc : Measurable (fun u : Row 2 => (u 0, u 1)) :=
      (measurable_pi_apply 0).prodMk (measurable_pi_apply 1)
    have hf : Measurable (fun u : Row 2 => D.paired (u 0) (u 1)) := h.1.comp hc
    rw [hl, integral_map hm.aemeasurable hf.aestronglyMeasurable]
    apply integral_prod (fun x : ℝ × ℝ => D.paired x.1 x.2)
    exact Integrable.of_bound h.1.aestronglyMeasurable 1 (ae_of_all _ fun x => by
      rw [Real.norm_eq_abs, abs_of_nonneg (h.2.1 x.1 x.2).1]
      exact (h.2.1 x.1 x.2).2)
  have h1 : t 1 = z 1 := by
    refine (windowPopulation_instruction (P := P) p 1 (k := 2) rfl).trans ?_
    change (∫ u : Row 2, u 0 ∂(P.pop p 2).law) = 0
    rw [hl, integral_map hm.aemeasurable (measurable_pi_apply (0 : Fin 2)).aestronglyMeasurable]
    change (∫ x : ℝ × ℝ, x.1 ∂N.prod N) = 0
    have he := integral_map (μ := N.prod N) measurable_fst.aemeasurable (measurable_id (α := ℝ)).aestronglyMeasurable
    rw [Measure.map_fst_prod, measure_univ, one_smul] at he
    exact he.symm.trans integral_id_gaussianReal
  have h2 : decoderProj (prior (2 : Fin 4) t) = z := by
    funext i
    fin_cases i
    · exact h0
    · exact h1
  refine ⟨h2, ?_, ?_⟩
  · funext i
    fin_cases i
    · exact h0
    · exact h1
  · refine (windowPopulation_instruction (P := P) p 2 (k := 2) rfl).trans ?_
    change D.amplitude (decoderProj (prior (2 : Fin 4) t)) = 0
    rw [h2]
    exact h.2.2.2.2.2.1

private lemma decoder76_h1 (D : Decoder76) (μ : Measure (Row 2)) [IsProbabilityMeasure μ]
    (θ : Row 4) (hz : θ 2 = 0) :
    H1 μ θ (fun x => (program76 D).gate 2 x.1 x.2) := by
  simp only [decoder76_input]
  have hb (u : Row 2) (t : Row 4) : |t 2 * Real.sin (u 0 / t 3)| ≤ ‖t - θ‖ := by
    rw [abs_mul]
    refine (mul_le_of_le_one_right (abs_nonneg _) (Real.abs_sin_le_one _)).trans ?_
    simpa only [Pi.sub_apply, hz, sub_zero, Real.norm_eq_abs] using norm_le_pi_norm (t - θ) 2
  refine ⟨⟨by fun_prop, 1, one_pos, 2, 0, ?_⟩, 1, fun r _ => r, ?_, ∅,
    MeasurableSet.empty, measure_empty, ?_⟩
  · intro u t ht
    refine (abs_add_le _ _).trans ?_
    rw [abs_one, pow_zero, mul_one]
    linarith [hb u t]
  · refine ⟨one_pos, ⟨1, 0, fun r hr hr' => ⟨measurable_const, fun _ => ⟨hr.le, by simpa using hr'⟩⟩⟩,
      fun _ _ _ => integrable_const _, ?_⟩
    simp only [integral_const, probReal_univ, one_smul]
    exact nhdsWithin_le_nhds
  · intro r _ _ u _ t ht
    simpa only [hz, zero_mul, add_zero, add_sub_cancel_left] using (hb u t).trans ht

/-- Bounded scalar-amplitude perturbation satisfies H1 and leaves all population pivots positive. -/
lemma decoder76_population (D : Decoder76) (h : GoodDecoder76 D) :
    let P := program76 D
    ExactHyp P (P.edgeScales 0) 3 1 (fun x => x.1 2) ∧
      (∀ k < 3, 0 < P.pivot (P.edgeScales 0) k) ∧
      P.realLimit (P.edgeScales 0) 1 (fun x : Row 3 × Row 4 => x.1 2) = 0 ∧
      ExactHyp P (P.edgeScales 0) 3 1 (fun x => Real.tanh (x.1 2)) ∧
      (∀ x : Row 3 × Row 4, |Real.tanh (x.1 2)| ≤ 1) ∧
      P.realLimit (P.edgeScales 0) 1 (fun x : Row 3 × Row 4 => Real.tanh (x.1 2)) = 0 := by
  let P := program76 D
  let p := P.edgeScales 0
  let N := gaussianReal 0 1
  let t := (P.pop p 2).θ
  obtain ⟨h0, h1, hl⟩ := decoder76_law D
  obtain ⟨ha, hb, hz⟩ := decoder76_theta D h
  have : IsProbabilityMeasure (P.pop p 2).law := by
    rw [hl]
    have hm : Measurable (fun x : ℝ × ℝ => (![x.1, x.2] : Row 2)) := by
      apply measurable_pi_iff.2
      intro i
      fin_cases i
      · exact measurable_fst
      · exact measurable_snd
    exact (Measure.isProbabilityMeasure_map_iff hm.aemeasurable).2 inferInstance
  have hgate (u : Row 2) : P.freeze p 2 u = 1 := by
    rw [Program.freeze, decoder76_input, hz, zero_mul, add_zero]
  have hnew : ∀ i < 2, cls P.mat P.tr i ≠ cls P.mat P.tr 2 := by
    intro i hi
    interval_cases i
    · change (2 : Fin 4) ≠ 1
      decide
    · change (0 : Fin 4) ≠ 1
      decide
  obtain ⟨h2, hl3⟩ := fresh_normal_step P hnew hgate
  have hpos : ∀ k < 3, 0 < P.pivot p k := by
    intro k hk
    interval_cases k
    · exact one_pos.trans_eq h0.symm
    · exact one_pos.trans_eq h1.symm
    · exact one_pos.trans_eq h2.symm
  have hs : P.scalarRegular p 3 := by
    refine ⟨fun _ => by exact (show 2 ≤ 3 by decide), ?_⟩
    intro j
    fin_cases j
    · trivial
    · trivial
    · change Measurable (D.amplitude ∘ decoderProj (l := 2)) ∧
        ContinuousAt (D.amplitude ∘ decoderProj) (prior (2 : Fin 4) t)
      refine ⟨h.2.2.1.comp continuous_decoderProj.measurable,
        ContinuousAt.comp ?_ continuous_decoderProj.continuousAt⟩
      rw [ha]
      exact h.2.2.2.2.2.2.2.1
    · change Measurable (D.frequency ∘ decoderProj (l := 3)) ∧
        ContinuousAt (D.frequency ∘ decoderProj) (prior (3 : Fin 4) t)
      refine ⟨h.2.2.2.1.comp continuous_decoderProj.measurable,
        ContinuousAt.comp ?_ continuous_decoderProj.continuousAt⟩
      rw [hb]
      exact h.2.2.2.2.2.2.2.2.1
  have hc : ConstantHyp P p 3 := by
    refine ⟨⟨1, fun _ => one_ne_zero, rfl⟩, hs, ⟨?_, ?_⟩, fun k hk he => ((hpos k hk).ne' he).elim⟩
    · intro k hk
      interval_cases k
      · exact h1_const _ _ 1
      · exact h1_const _ _ 1
      · exact decoder76_h1 D _ _ hz
    · intro j
      fin_cases j
      · change H1 (P.pop p 2).law t (fun x => D.paired (x.1 0) (x.1 1))
        refine h1_parameterFree (h.1.comp ((measurable_pi_apply 0).prodMk (measurable_pi_apply 1)))
          ⟨1, 0, fun u => ?_⟩ _ _
        simpa only [Function.comp_apply, pow_zero, mul_one, abs_of_nonneg (h.2.1 (u 0)
            (u 1)).1] using (h.2.1 (u 0) (u 1)).2
      · change H1 (P.pop p 2).law t (fun x => x.1 0)
        exact h1_parameterFree (measurable_pi_apply 0) (by simpa [eg] using (polyBounded_eg (k := 2) 0)) _ _
      · trivial
      · trivial
  have last (g : ℝ → ℝ) (hm : Measurable g) :
      P.realLimit p 1 (fun x : Row 3 × Row 4 => g (x.1 2)) = ∫ z, g z ∂N := by
    change (∫ u : Row 3, g (u (Fin.last 2)) ∂(P.pop p 3).law) = _
    rw [hl3, integral_map (f := fun u : Row 3 => g (u (Fin.last 2)))
      (measurable_snoc 2).aemeasurable
      (hm.comp (measurable_pi_apply (Fin.last 2))).aestronglyMeasurable]
    simp only [Fin.snoc_last]
    have he := integral_map (μ := (P.pop p 2).law.prod N) (φ := Prod.snd) measurable_snd.aemeasurable
      hm.aestronglyMeasurable
    rw [Measure.map_snd_prod, measure_univ, one_smul] at he
    exact he.symm
  have ht := continuous_tanh'.measurable
  refine ⟨constant_to_exact hc ?_, hpos, (last id measurable_id).trans integral_id_gaussianReal,
    constant_to_exact hc ?_, fun _ => (Real.abs_tanh_lt_one _).le,
    (last _ ht).trans (integral_odd_gaussian 1 _ ht Real.tanh_neg)⟩
  · change H1 (P.pop p 3).law (P.pop p 3).θ (fun x => x.1 2)
    exact h1_parameterFree (measurable_pi_apply 2) (by simpa [eg] using (polyBounded_eg (k := 3) 2)) _ _
  · change H1 (P.pop p 3).law (P.pop p 3).θ (fun x => Real.tanh (x.1 2))
    exact h1_parameterFree (ht.comp (measurable_pi_apply 2))
      ⟨1,0,fun u => by simpa using (Real.abs_tanh_lt_one (u 2)).le⟩ _ _

/-- Scalar feedback can hide the opposite read in moment scalars although it is absent from the G-only graph. -/
theorem vardim_counterexample_76 :
    ∃ (P : Program (Fin 2) 2 4) (U : Usage (Fin 2) 2),
      U.skeleton.mat = P.mat ∧ U.skeleton.tr = P.tr ∧
      U.skeleton.source = P.source ∧ U.skeleton.target = P.target ∧
      U.reads 0 = ∅ ∧ U.reads 1 = ∅ ∧ U.reads 2 = {0} ∧
      (∀ k < 3, ∀ r, U.Opp r k → IsEmpty (Derivation U k r)) ∧
      (∀ k < 3, ∀ (u v : Row k) (t : Row 4),
        (∀ j : Fin k, j.val ∈ U.reads k → u j = v j) → P.gate k u t = P.gate k v t) ∧
      ExactHyp P (P.edgeScales 0) 3 1 (fun x => x.1 2) ∧
      (∀ k < 3, 0 < P.pivot (P.edgeScales 0) k) ∧
      P.realLimit (P.edgeScales 0) 1 (fun x : Row 3 × Row 4 => x.1 2) = 0 ∧
      ExactHyp P (P.edgeScales 0) 3 1 (fun x => Real.tanh (x.1 2)) ∧
      (∀ x : Row 3 × Row 4, |Real.tanh (x.1 2)| ≤ 1) ∧
      P.realLimit (P.edgeScales 0) 1 (fun x : Row 3 × Row 4 => Real.tanh (x.1 2)) = 0 ∧
      (∀ B : ℝ, Tendsto (fun j => let n := profile76 j
        matsLaw 2 (Width n) {W | P.average .input n 1 (fun x : Row 3 × Row 4 => x.1 2) W ≤ B}) atTop (𝓝 0)) ∧
      (∀ ε > (0 : ℝ), Tendsto (fun j => let n := profile76 j
        matsLaw 2 (Width n) {W | ε ≤
          |P.average .input n 1 (fun x : Row 3 × Row 4 => Real.tanh (x.1 2)) W - 1|}) atTop (𝓝 0)) := by
  obtain ⟨D, hD⟩ := decoder76_exists
  obtain ⟨U, hm, ht, hs, hd, hg₀, hg₁, hg₂, hopp, hread⟩ := decoder76_usage D
  obtain ⟨hpop, hpos, hz, htanh, hbound, hzt⟩ := decoder76_population D hD
  obtain ⟨hr, hb⟩ := decoder76_drift D hD
  exact ⟨program76 D, U, hm, ht, hs, hd, hg₀, hg₁, hg₂, hopp, hread, hpop, hpos, hz,
    htanh, hbound, hzt, hr, hb⟩

#print axioms vardim_counterexample_76

end TensorEngine.BorelFeedback.VarDim
