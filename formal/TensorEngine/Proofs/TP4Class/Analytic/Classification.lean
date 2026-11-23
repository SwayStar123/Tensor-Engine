import TensorEngine.Proofs.TP4Class.Analytic.Witnesses

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory ProbabilityTheory
open scoped Topology

variable {k d : ℕ}

/-- A positive eventual lower bound survives squaring and passage to the limit. -/
private theorem not_uniformLower_of_sq_limit_zero (N : Network k d) (s : Statistic k d)
    (hzero : AtLimit (fun n z => (s n z) ^ 2) 0) : ¬ UniformLower N s := by
  rintro ⟨A, hA⟩
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  unfold AtLimit at hzero
  have hbad : ∀ᵐ z ∂widthLaw k d, False := by
    filter_upwards [hzero, hA] with z hz hAz
    obtain ⟨hpos, hlower⟩ := hAz
    have hsq : ∀ᶠ n in atTop, (A (initialHistory N z)) ^ 2 ≤ (s n (z n)) ^ 2 := by
      filter_upwards [hlower] with n hn
      rw [← sq_abs (s n (z n))]
      exact pow_le_pow_left₀ hpos.le hn 2
    exact (not_le_of_gt (pow_pos hpos 2)) (ge_of_tendsto hz hsq)
  obtain ⟨_, h⟩ := hbad.exists
  exact h

theorem incompatible_observations (N : Network k d) (kind o) (l : Layer k) :
    Fixes N kind o l → ¬ UniformMoves N kind o l := by
  intro hfix hmove
  cases o with
  | displacement =>
    obtain ⟨u, t, _, ξ, hlower⟩ := hmove
    exact not_uniformLower_of_sq_limit_zero N _ (hfix u t ξ) hlower
  | kernel =>
    obtain ⟨u, t, _, ξ, ζ, hlower⟩ := hmove
    have hlimit : AtLimit (gramChange N kind u t l ξ ζ) 0 := hfix u t ξ ζ
    have hsq : AtLimit (fun n z => (gramChange N kind u t l ξ ζ n z) ^ 2) 0 := by
      unfold AtLimit at hlimit ⊢
      filter_upwards [hlimit] with z hz
      simpa only [zero_pow (show (2 : ℕ) ≠ 0 from Nat.succ_ne_zero 1)] using hz.pow 2
    exact not_uniformLower_of_sq_limit_zero N _ hsq hlower

/-- The last hidden layer includes the entire body in its prefix. -/
private theorem prefixRate_last (p : AbcParam (k + 1)) :
    prefixRate p (Fin.last k) = p.r := by
  simp [prefixRate, AbcParam.r, Fin.le_last]

/-- Enlarging a prefix can only decrease its minimum. -/
private theorem prefixRate_antitone (p : AbcParam (k + 1)) : Antitone (prefixRate p) := by
  intro l j hlj
  have hl : (Finset.univ.filter (· ≤ l)).Nonempty :=
    ⟨l, Finset.mem_filter.mpr ⟨Finset.mem_univ l, le_rfl⟩⟩
  unfold prefixRate
  refine (Finset.le_inf'_iff hl p.layerR).2 ?_
  intro i hi
  have hi' : i ∈ Finset.univ.filter (· ≤ j) :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ i, (Finset.mem_filter.mp hi).2.trans hlj⟩
  exact Finset.inf'_le p.layerR hi'

/-- The full-body minimum bounds each prefix from below. -/
private theorem r_le_prefixRate (p : AbcParam (k + 1)) (l : Layer k) :
    p.r ≤ prefixRate p l := by
  rw [← prefixRate_last p]
  exact prefixRate_antitone p (Fin.le_last l)

/-- A zero prefix rate gives a nonzero diagonal and a displacement witness in that layer [MP:1086–1104]. -/
theorem moves_of_zero_prefix (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (l : Layer k) (hz : prefixRate p l = 0) :
    ∀ᶠ φ in paperActivations, ∀ kind o,
      UniformMoves (model p d φ) kind o l ∧ Moves (model p d φ) kind o l := by
  have hdiag : ∀ᶠ φ in paperActivations, ∀ kind, ∃ t : ℕ, 0 < t ∧
      DiagonalWitness (model p d φ) l kind t := by
    rcases le_or_gt (p.initCost (Fin.last _)) (p.stepCost (Fin.last _)) with h | h
    · filter_upwards [immediate_diagonal p d hp h l hz] with φ hw
      exact fun kind => ⟨1, by norm_num, hw kind⟩
    · filter_upwards [delayed_diagonal p d hp h l hz] with φ hw
      exact fun kind => ⟨2, by norm_num, hw kind⟩
  filter_upwards [smooth_paper, activation_witnesses, hdiag] with φ hφ ha hw
  intro kind o
  obtain ⟨t, ht, h⟩ := hw kind
  exact moves_of_diagonal _ ((initial_iff (model p d φ) hφ ha.1).mpr hp.1) ht h o

/-- Local width-uniform classification on the strict readout face [MP:612–618, 1086–1104]. -/
theorem layer_modes (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hs : 1/2 < p.initCost (Fin.last _)) : ∀ᶠ φ in paperActivations, ∀ l kind o,
    (UniformMoves (model p d φ) kind o l ↔ prefixRate p l = 0) ∧
    (Fixes (model p d φ) kind o l ↔ 0 < prefixRate p l) := by
  have moving (l : Layer k) : ∀ᶠ φ in paperActivations, prefixRate p l = 0 →
      ∀ kind o, UniformMoves (model p d φ) kind o l := by
    by_cases hz : prefixRate p l = 0
    · filter_upwards [moves_of_zero_prefix p d hp l hz] with φ hw
      exact fun _ kind o => (hw kind o).1
    · exact Eventually.of_forall fun _ h => (hz h).elim
  filter_upwards [smooth_paper, Filter.eventually_all.2 moving] with φ hφ hw
  intro l kind o
  have hnonneg : 0 ≤ prefixRate p l := le_trans hp.2.1 (r_le_prefixRate p l)
  have move_of_zero (hz : prefixRate p l = 0) := hw l hz kind o
  have fix_of_pos (hpos : 0 < prefixRate p l) : Fixes (model p d φ) kind o l :=
    fixes_of_prefix_pos (model p d φ) hφ hp hs l hpos kind o
  refine ⟨⟨?_, move_of_zero⟩, ⟨?_, fix_of_pos⟩⟩
  · intro hm
    refine le_antisymm (le_of_not_gt ?_) hnonneg
    intro hpos
    exact incompatible_observations (model p d φ) kind o l (fix_of_pos hpos) hm
  · intro hf
    refine lt_of_le_of_ne hnonneg ?_
    intro hzero
    exact incompatible_observations (model p d φ) kind o l hf (move_of_zero hzero.symm)

/-- A tight readout facet gives logit motion, including on the GP face [MP:84–87]. -/
theorem nontrivial_of_readout_tight (p : AbcParam (k + 1)) (d : ℕ) [NeZero d]
    (hp : p.Pseudostable) (ht : p.ReadoutTight) :
    ∀ᶠ φ in paperActivations, Nontrivial (model p d φ) := by
  by_cases hr : p.r = 0
  · filter_upwards [zero_r_response p d hp hr ht] with φ h
    exact h.1
  · filter_upwards [smooth_paper, activation_witnesses] with φ hφ ha
    exact positive_r_nontrivial _ hφ ha.2 hp (lt_of_le_of_ne hp.2.1 (Ne.symm hr)) ht

/-- The strict-readout specialization of TP4 Thm 3.4 [TP4:711–713, MP:84–87]. -/
theorem nontriviality_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, UniformStable (model p d φ) →
      (Nontrivial (model p d φ) ↔ p.ReadoutTight) := by
  by_cases hc : p.Pseudostable ∧ 1/2 < p.initCost (Fin.last _)
  · obtain ⟨hp, hs⟩ := hc
    by_cases hf : p.ReadoutTight
    · filter_upwards [nontrivial_of_readout_tight p d hp hf] with φ h
      exact fun _ => ⟨fun _ => hf, fun _ => h⟩
    · filter_upwards [smooth_paper] with φ hφ
      exact fun _ => ⟨fun h => (h (trivial_of_strict_facets _ hφ hp hs hf)).elim,
        fun h => (hf h).elim⟩
  · filter_upwards [uniform_stability_iff p d] with φ h
    exact fun s => (hc (h.1 s)).elim

/-- The nontrivial kernel regime on the pseudostable region [TP4:745–747, MP:725–765, 1086–1104]. -/
theorem kernel_regime_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable) :
    ∀ᶠ φ in paperActivations, Nontrivial (model p d φ) →
      (KernelRegime (model p d φ) ↔ 0 < p.r) := by
  by_cases hr : p.r = 0
  · by_cases ht : p.ReadoutTight
    · filter_upwards [zero_r_response p d hp hr ht] with φ h
      exact fun _ => ⟨fun hK => (h.2 hK).elim, fun hpos => ((ne_of_gt hpos) hr).elim⟩
    · have hs : 1 / 2 < p.initCost (Fin.last _) := by linarith [hp.2.2.2]
      filter_upwards [smooth_paper] with φ hφ
      exact fun nt => (nt (trivial_of_strict_facets _ hφ hp hs ht)).elim
  · have hpos := lt_of_le_of_ne hp.2.1 (Ne.symm hr)
    filter_upwards [smooth_paper] with φ hφ
    exact fun _ => ⟨fun _ => hpos, fun _ => ⟨_, positive_r_kernel (model p d φ) hφ hp hpos⟩⟩

structure UniformLayerClassification (N : Network k d) : Prop where
  moving : ∀ kind o, ((∃ l, UniformMoves N kind o l) ↔ N.param.r = 0) ∧
    (UniformMoves N kind o (Fin.last k) ↔ N.param.r = 0)
  fixed : ∀ kind o, ((∀ l, Fixes N kind o l) ↔ 0 < N.param.r) ∧
    (Fixes N kind o (Fin.last k) ↔ 0 < N.param.r)
  propagation : ∀ l j, l ≤ j → (∃ kind o, UniformMoves N kind o l) → ∀ kind o, UniformMoves N kind o j

theorem classify_prefixes (N : Network k d) (hp : N.param.Pseudostable)
    (hl : ∀ l kind o, (UniformMoves N kind o l ↔ prefixRate N.param l = 0) ∧
      (Fixes N kind o l ↔ 0 < prefixRate N.param l)) : UniformLayerClassification N := by
  have hr_nonneg : 0 ≤ N.param.r := hp.2.1
  have zero_of_le (l j : Layer k) (hlj : l ≤ j) (hz : prefixRate N.param l = 0) :
      prefixRate N.param j = 0 := by
    exact le_antisymm ((prefixRate_antitone N.param hlj).trans_eq hz)
      (hr_nonneg.trans (r_le_prefixRate N.param j))
  refine ⟨?_, ?_, ?_⟩
  · intro kind o
    have hlast : UniformMoves N kind o (Fin.last k) ↔ N.param.r = 0 := by
      simpa only [prefixRate_last] using (hl (Fin.last k) kind o).1
    refine ⟨⟨?_, fun hr => ⟨Fin.last k, hlast.mpr hr⟩⟩, hlast⟩
    rintro ⟨l, hm⟩
    rw [← prefixRate_last N.param]
    exact zero_of_le l (Fin.last k) (Fin.le_last l) ((hl l kind o).1.mp hm)
  · intro kind o
    have hlast : Fixes N kind o (Fin.last k) ↔ 0 < N.param.r := by
      simpa only [prefixRate_last] using (hl (Fin.last k) kind o).2
    refine ⟨⟨fun hf => hlast.mp (hf (Fin.last k)), ?_⟩, hlast⟩
    intro hr l
    exact (hl l kind o).2.mpr (hr.trans_le (r_le_prefixRate N.param l))
  · rintro l j hlj ⟨kind, o, hm⟩ kind' o'
    exact (hl j kind' o').1.mpr (zero_of_le l j hlj ((hl l kind o).1.mp hm))

/-- TP4 thm:main (1)–(5) [MP:146–178], on the strict readout face, with the last-layer kernel recursion on the readout-only face. -/
theorem classification (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      UniformStable N → Nontrivial N → UniformLayerClassification N ∧ (KernelRegime N ↔ 0 < p.r) ∧
      (p.r = 0 → (∀ ξ, AtLimit (initialLogit N ξ) 0) ∧ ∀ u t ξ, ∃ a, AtLimit (logits N u t ξ) a) ∧
      (0 < p.r → 1 < p.initCost (Fin.last _) + p.r → p.stepCost (Fin.last _) = 1 → KernelDynamics N (featureCov φ (k+1))) := by
  by_cases hc : p.Pseudostable ∧ 1/2 < p.initCost (Fin.last _)
  · filter_upwards [smooth_paper, layer_modes p d hc.1 hc.2, kernel_regime_iff p d hc.1] with φ hφ hl hK
    exact fun _ nt => ⟨classify_prefixes _ hc.1 hl, hK nt,
      fun hr => deterministic_of_zero_r (model p d φ) hφ hc.1 hr,
      fun hr hh ho => readout_only_kernel (model p d φ) hφ hc.1 hr hh ho⟩
  · filter_upwards [uniform_stability_iff p d] with φ h
    exact fun s _ => (hc (h.1 s)).elim

/-- TP4 Thm 3.6 on the last-layer feature and feature kernel [TP4:720–732, thm:featurelearningMain]. -/
theorem feature_learning_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      UniformStable N → Nontrivial N →
      (UniformMoves N .post .displacement (Fin.last k) ↔ p.r = 0) ∧
      (UniformMoves N .post .kernel (Fin.last k) ↔ p.r = 0) := by
  filter_upwards [classification p d] with φ h
  exact fun s nt => ⟨((h s nt).1.moving _ _).2, ((h s nt).1.moving _ _).2⟩

/-- The width marginals identify a deterministic almost-sure limit when the tails vanish. -/
private lemma atLimit_eq_zero_of_tail {s : Statistic k d} {a : ℝ}
    (hm : ∀ n, AEMeasurable (s n) (drawLaw k d n)) (ha : AtLimit s a)
    (ht : ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => drawLaw k d n {z | ε ≤ |s n z|}) atTop (𝓝 0)) : a = 0 := by
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  let X : ℕ → Samples k d → ℝ := fun n z => s n (z n)
  have hX (n : ℕ) : AEStronglyMeasurable (X n) (widthLaw k d) := by
    have hproj : MeasurePreserving (fun z : Samples k d => z n) (widthLaw k d) (drawLaw k d n) :=
      measurePreserving_eval_infinitePi (drawLaw k d) n
    have hm' : AEMeasurable (s n) ((widthLaw k d).map (fun z : Samples k d => z n)) := by
      rw [hproj.map_eq]
      exact hm n
    exact (hm'.comp_measurable hproj.measurable).aestronglyMeasurable
  have h₁ : TendstoInMeasure (widthLaw k d) X atTop (fun _ => a) :=
    tendstoInMeasure_of_tendsto_ae hX ha
  have h₀ : TendstoInMeasure (widthLaw k d) X atTop (fun _ => (0 : ℝ)) := by
    apply tendstoInMeasure_iff_norm.mpr
    intro ε hε
    have htail (n : ℕ) : widthLaw k d {z | ε ≤ |X n z|} =
        drawLaw k d n {z | ε ≤ |s n z|} := by
      have hset : NullMeasurableSet {z | ε ≤ |s n z|} (drawLaw k d n) :=
        (continuous_abs.measurable.comp_aemeasurable (hm n)).nullMeasurableSet_preimage
          measurableSet_Ici
      exact (measurePreserving_eval_infinitePi (drawLaw k d) n).measure_preimage hset
    simpa only [sub_zero, Real.norm_eq_abs, htail] using ht ε hε
  obtain ⟨_, heq⟩ := (tendstoInMeasure_ae_unique h₁ h₀).exists
  exact heq

/-- At the unit input the one-layer tanh diagonal is a positive Gaussian second moment. -/
private lemma tanh_featureCov_one_pos (hc : Continuous Real.tanh) (hne : ∃ x, Real.tanh x ≠ 0) :
    0 < featureCov Real.tanh 1 (1 : Input 1) 1 := by
  have hgram : Programs.Training.gram (1 : Input 1) 1 = 1 := by
    norm_num [Programs.Training.gram, Fin.sum_univ_one]
  have hmap : (Programs.stdPi 2).map (fun z : Fin 2 → ℝ => z 0) = gaussianReal 0 1 :=
    (measurePreserving_eval (fun _ : Fin 2 => gaussianReal 0 1) 0).map_eq
  have havg : Limits.gaussAvg (fun x => Real.tanh x ^ 2) 1 =
      ∫ z : Fin 2 → ℝ, Real.tanh (z 0) ^ 2 ∂Programs.stdPi 2 := by
    unfold Limits.gaussAvg
    rw [← hmap]
    exact integral_map (measurable_pi_apply (0 : Fin 2)).aemeasurable
      (hc.pow 2).aestronglyMeasurable
  have hdiag : featureCov Real.tanh 1 (1 : Input 1) 1 =
      Limits.gaussAvg (fun x => Real.tanh x ^ 2) 1 := by
    rw [havg]
    simp [featureCov, gaussianPair, hgram, pow_two]
  rw [hdiag]
  refine Limits.gaussAvg_sq_pos hc (C := 1) (p := 0) ?_ hne one_ne_zero
  intro x
  calc
    |Real.tanh x| ≤ 1 := (Real.abs_tanh_lt_one x).le
    _ ≤ 1 * (1 + |x| ^ (0 : ℕ)) := by norm_num

-- MP:781 says “then for all $\xi\in\isp$, $\mathring f_t(\xi) \asto 0$”; here s=q=r=1 and the slope is one.
/-- The converse of thm:main (4) fails on a nontrivial readout-only face [MP:172–178, 780–787]. -/
theorem deterministic_positive_r_example :
    let p : AbcParam 1 := ⟨Fin.lastCases (motive := fun _ => ℝ) (1/2) (fun _ => 0), Fin.lastCases (motive := fun _ => ℝ) (1/2) (fun _ => 0), 0⟩
    let N := model p 1 Real.tanh
    0 < p.r ∧ p.ReadoutMaxUpdate ∧ 1 < p.initCost (Fin.last 1) + p.r ∧
      Stable N ∧ Nontrivial N ∧ KernelDynamics N (featureCov Real.tanh 1) ∧
      (∀ ξ, AtLimit (initialLogit N ξ) 0) ∧ (∀ u t ξ, ∃ a, AtLimit (logits N u t ξ) a) ∧
      ∃ a, a ≠ 0 ∧ AtLimit (logits N (probe (1 : Input 1) 1) 1 1) a := by
  intro p N
  have ha1 : p.a (Fin.last 1) = 1 / 2 := by
    show Fin.lastCases (motive := fun _ => ℝ) (1 / 2) (fun _ => 0) (Fin.last 1) = 1 / 2
    exact Fin.lastCases_last ..
  have hb1 : p.b (Fin.last 1) = 1 / 2 := by
    show Fin.lastCases (motive := fun _ => ℝ) (1 / 2) (fun _ => 0) (Fin.last 1) = 1 / 2
    exact Fin.lastCases_last ..
  have ha0 : p.a (Fin.castSucc (0 : Fin 1)) = 0 := by
    show Fin.lastCases (motive := fun _ => ℝ) (1 / 2) (fun _ => 0) (Fin.castSucc (0 : Fin 1)) = 0
    exact Fin.lastCases_castSucc ..
  have hb0 : p.b (Fin.castSucc (0 : Fin 1)) = 0 := by
    show Fin.lastCases (motive := fun _ => ℝ) (1 / 2) (fun _ => 0) (Fin.castSucc (0 : Fin 1)) = 0
    exact Fin.lastCases_castSucc ..
  have hc : p.c = 0 := rfl
  have hs : p.initCost (Fin.last 1) = 1 := by
    rw [AbcParam.initCost, ha1, hb1]
    norm_num
  have hq : p.stepCost (Fin.last 1) = 1 := by
    rw [AbcParam.stepCost, ha1, hc]
    norm_num
  have hlayer (i : Fin 1) : p.layerR i = 1 := by
    have hi : i = 0 := Subsingleton.elim _ _
    rw [AbcParam.layerR, hs, hq, hi, AbcParam.bodyCost, AbcParam.stepCost, ha0, hc]
    norm_num [AbcParam.firstIndicator]
  have hr : p.r = 1 := by
    rw [AbcParam.r]
    apply le_antisymm
    · calc
        _ ≤ p.layerR (0 : Fin 1) := Finset.inf'_le _ (Finset.mem_univ _)
        _ = 1 := hlayer 0
    · exact (Finset.le_inf'_iff _ _).2 (fun i _ => (hlayer i).ge)
  have hinit : p.InitStable := by
    constructor
    · intro i
      have hi : i = 0 := Subsingleton.elim _ _
      subst hi
      rw [AbcParam.initCost, ha0, hb0]
      norm_num [AbcParam.firstIndicator]
    · rw [hs]
      norm_num
  have hrpos : 0 < p.r := by norm_num [hr]
  have hspos : 1 / 2 < p.initCost (Fin.last 1) := by
    rw [hs]
    norm_num
  have hh : 1 < p.initCost (Fin.last 1) + p.r := by
    rw [hs, hr]
    norm_num
  have hp : p.Pseudostable := ⟨hinit, hrpos.le, hq.ge, hh.le⟩
  have htanh : pure Real.tanh ≤ paperActivations := by
    unfold paperActivations
    exact le_sup_left
  have hφ : Smooth Real.tanh := Filter.eventually_pure.mp (smooth_paper.filter_mono htanh)
  have hne : ∃ x, Real.tanh x ≠ 0 :=
    (Filter.eventually_pure.mp (activation_witnesses.filter_mono htanh)).1
  have hzero := initial_zero N hφ hinit hspos
  have hdet := deterministic_logit N hφ hp hspos
  let ξ : Input 1 := 1
  let u := probe ξ 1
  let Q := featureCov Real.tanh 1 ξ ξ
  have hQ : 0 < Q := tanh_featureCov_one_pos hφ.1.continuous hne
  have hK : tangentKernel N ξ ξ = Q := by
    unfold tangentKernel
    rw [if_pos (show N.param.stepCost (Fin.last 1) = 1 from hq)]
    have hoff (l : Layer 0) : N.param.initCost (Fin.last 1) + N.param.layerR l ≠ 1 := by
      change p.initCost (Fin.last 1) + p.layerR l ≠ 1
      rw [hs, hlayer l]
      norm_num
    simp only [hoff, if_false, Finset.sum_const_zero, add_zero]
    rfl
  have hres := positive_r_residual N hφ hp hrpos
  let e : Statistic 0 1 := fun n z => logits N u 1 ξ n z - logits N u 0 ξ n z + Q
  have hme (n : ℕ) : AEMeasurable (e n) (drawLaw 0 1 n) :=
    ((hres.measurable u 1 ξ n).sub (hres.measurable u 0 ξ n)).add aemeasurable_const
  have htail (ε : ℝ) (hε : 0 < ε) :
      Tendsto (fun n => drawLaw 0 1 n {z | ε ≤ |e n z|}) atTop (𝓝 0) := by
    simpa only [u, probe, one_mul, deriv_id, mul_one, hK, e] using hres.error u 0 ξ ε hε
  obtain ⟨a, ha⟩ := hdet u 1 ξ
  have h₀ : AtLimit (logits N u 0 ξ) 0 := hzero ξ
  have he : AtLimit e (a + Q) := by
    unfold AtLimit at ha h₀ ⊢
    filter_upwards [ha, h₀] with z h₁z h₀z
    have hQconst : Tendsto (fun _ : ℕ => Q) atTop (𝓝 Q) := tendsto_const_nhds
    simpa only [e, sub_zero] using (h₁z.sub h₀z).add hQconst
  have haQ : a = -Q := by linarith [atLimit_eq_zero_of_tail hme he htail]
  rw [haQ] at ha
  have hnt : Nontrivial N := by
    intro ht
    letI : IsProbabilityMeasure (widthLaw 0 1) := by
      unfold widthLaw
      infer_instance
    have hinit₀ := hzero ξ
    have hdiff := ht u 1 ξ
    unfold AtLimit at ha hinit₀ hdiff
    have h : ∀ᵐ z ∂widthLaw 0 1, -Q = 0 := by
      filter_upwards [ha, hinit₀, hdiff] with z h₁z h₀z htz
      have hlim := h₁z.sub h₀z
      rw [sub_zero] at hlim
      exact tendsto_nhds_unique hlim htz
    obtain ⟨_, hz⟩ := h.exists
    exact (neg_ne_zero.mpr hQ.ne') hz
  exact ⟨hrpos, hq, hh, stable_of_conditions N hφ hne hp hspos, hnt,
    readout_only_kernel N hφ hp hrpos hh hq, hzero, hdet, -Q, neg_ne_zero.mpr hQ.ne', ha⟩

/-- Every fixed-time logit change vanishes under the marginal law at that width. -/
def TrivialInProbability (N : Network k d) : Prop :=
  ∀ (u : Routine d) t ξ, Programs.CvP (drawLaw k d)
    (fun n z => logits N u t ξ n z - initialLogit N ξ n z) 0

open private cvp_of_width_limit continuous_logits from TensorEngine.Proofs.TP4Class.Analytic.Kernel

/-- A tight facet yields logit motion in probability, including on the GP face [MP:766–772, 1079–1085]. -/
theorem not_trivialInProbability_of_readout_tight (p : AbcParam (k + 1)) (d : ℕ) [NeZero d]
    (hp : p.Pseudostable) (ht : p.ReadoutTight) :
    ∀ᶠ φ in paperActivations, ¬ TrivialInProbability (model p d φ) := by
  by_cases hr : p.r = 0
  · filter_upwards [smooth_paper, zero_r_response p d hp hr ht] with φ hφ hw
    let N := model p d φ
    obtain ⟨hinit, hlog⟩ := deterministic_of_zero_r N hφ hp hr
    obtain ⟨_, _, hPL⟩ := hφ.2 (deriv φ) (by simp)
    have hdφ : Continuous (deriv φ) :=
      hPL.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)
    intro htriv
    apply hw.1
    intro u t ξ
    obtain ⟨a, ha⟩ := hlog u t ξ
    let X : Statistic k d := fun n z => logits N u t ξ n z - initialLogit N ξ n z
    have hX : AtLimit X a := by
      filter_upwards [ha, hinit ξ] with z hf h₀
      simpa only [X, sub_zero] using hf.sub h₀
    have hm (n : ℕ) : Measurable (X n) :=
      (continuous_logits N u t ξ n hφ.1.continuous hdφ).measurable.sub
        (continuous_logits N u 0 ξ n hφ.1.continuous hdφ).measurable
    have heq : a = 0 := Programs.CvP.unique (cvp_of_width_limit hX hm) (htriv u t ξ)
    simpa only [heq] using hX
  · have hpos := lt_of_le_of_ne hp.2.1 (Ne.symm hr)
    filter_upwards [smooth_paper, activation_witnesses] with φ hφ ha
    let N := model p d φ
    let ξ : Input d := fun _ => 1
    let u := probe ξ 1
    let X : Statistic k d := fun n z => logits N u 1 ξ n z - initialLogit N ξ n z
    have hdiag : 0 < tangentKernel N ξ ξ := tangentKernel_unit_pos N hφ ha.2 ht
    have hstep : Programs.CvP (drawLaw k d) X (-(tangentKernel N ξ ξ)) := by
      intro ε hε
      have h : Tendsto (fun n => drawLaw k d n
          {z | ε ≤ |logits N u 1 ξ n z - initialLogit N ξ n z + tangentKernel N ξ ξ|}) atTop (𝓝 0) := by
        have h' := (positive_r_residual N hφ hp hpos).error (probe ξ 1) 0 ξ ε hε
        simp only [probe, deriv_id, one_mul, mul_one] at h'
        exact h'
      simpa only [X, sub_neg_eq_add] using h
    intro htriv
    have heq : -(tangentKernel N ξ ξ) = 0 := Programs.CvP.unique hstep (htriv u 1 ξ)
    exact hdiag.ne' (neg_eq_zero.mp heq)

end TensorEngine.TP4Class.Analytic
