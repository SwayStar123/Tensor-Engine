/- Slutsky and the almost-everywhere continuous routed-Gram map. -/
import TensorEngine.Proofs.CLT.VectorDelta
import TensorEngine.Proofs.CLT.JointGaussian
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.Readout
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.RoutedMap

open MeasureTheory Filter Topology Set

noncomputable section

namespace TensorEngine.TopKLimit

variable {B N : ℕ}

private lemma inProb_det {d : ℕ → ℝ} {a : ℝ} (hd : Tendsto d atTop (𝓝 a)) :
    Programs.CvP (moeLaw N) (fun n _ => d n) a := by
  intro ε hε
  refine tendsto_const_nhds.congr' ?_
  filter_upwards [hd.eventually (Metric.ball_mem_nhds a hε)] with n hn
  have hn' : ¬ ε ≤ |d n - a| := by simpa [Metric.mem_ball, Real.dist_eq, not_le] using hn
  simp [hn']

private lemma joint_routeGramInput {act : ℝ → ℝ} (ha : Continuous act)
    (xs : Fin B → Fin 2 → ℝ) (R V : Fin B → Fin B → ℝ) (b b' : Fin B)
    {d : ℕ → ℝ} {a : ℝ} (hd : Tendsto d atTop (𝓝 a))
    (hG : InLawTo (moeLaw N) (fun _ θ => initReadout act xs θ) (gaussField N R))
    (hV : ∀ e f, Programs.CvP (moeLaw N) (fun _ θ => expertGram act xs b b' θ e f)
      (if e = f then V b b' else 0)) :
    InLawTo (moeLaw N) (fun n θ => (d n, initReadout act xs θ, expertGram act xs b b' θ) : ∀ n, MoeW N n → _)
      ((gaussField N R).map (fun G => (a, G, fun e f => if e = f then V b b' else 0))) := by
  let M : Fin N → Fin N → ℝ := fun e f => if e = f then V b b' else 0
  let C n (θ : MoeW N n) := (d n, expertGram act xs b b' θ)
  have hCm n : Measurable (C n) := measurable_const.prodMk (measurable_expertGram ha xs b b')
  let unpack (z : Unit ⊕ (Fin N × Fin N) → ℝ) : ℝ × (Fin N → Fin N → ℝ) :=
    (z (.inl ()), fun e f => z (.inr (e,f)))
  let coord n (θ : MoeW N n) : Unit ⊕ (Fin N × Fin N) → ℝ :=
    Sum.elim (fun _ => d n) (fun ef => expertGram act xs b b' θ ef.1 ef.2)
  let lim : Unit ⊕ (Fin N × Fin N) → ℝ := Sum.elim (fun _ => a) (fun ef => M ef.1 ef.2)
  have hcoord (j : Unit ⊕ (Fin N × Fin N)) : Programs.CvP (moeLaw N) (fun n θ => coord n θ j) (lim j) := by
    cases j with
    | inl v => exact inProb_det hd
    | inr ef => exact hV ef.1 ef.2
  have hu : Continuous unpack := by unfold unpack; fun_prop
  have hdist : CLT.CvPDist (moeLaw N) C (a,M) := by
    have hh := Blocks.CvP.comp_pi hcoord (fun z => dist (unpack z) (a,M))
      (hu.dist continuous_const).continuousAt
    intro ε hε
    simpa [unpack, C, coord, lim, abs_of_nonneg dist_nonneg] using hh ε hε
  have hW : TendstoInDistribution (fun _ θ => initReadout act xs θ) atTop id
      (moeLaw N) (gaussField N R) := inLawTo_iff_tendstoInDistribution.1 hG
  let g (p : (Fin N → Fin B → ℝ) × (ℝ × (Fin N → Fin N → ℝ))) : RouteGramInput N B :=
    (p.2.1, p.1, p.2.2)
  have hg : Continuous g := by unfold g; fun_prop
  have HH := CLT.varying_continuous_comp_prodMk_cvpDist hW hCm hdist hg
  apply inLawTo_iff_tendstoInDistribution.2
  refine ⟨HH.forall_aemeasurable, aemeasurable_id, ?_⟩
  let ν := (gaussField N R).map (fun G => (a, G, M))
  change Tendsto (β := ProbabilityMeasure (RouteGramInput N B))
    (fun n => ⟨(moeLaw N n).map (fun θ => g (initReadout act xs θ, C n θ)), inferInstance⟩)
    atTop (𝓝 (⟨ν.map id, inferInstance⟩ : ProbabilityMeasure (RouteGramInput N B)))
  rw [show (⟨ν.map id, inferInstance⟩ : ProbabilityMeasure (RouteGramInput N B)) =
    ⟨ν, inferInstance⟩ from Subtype.ext Measure.map_id]
  exact HH.tendsto

/-- Transfer the joint law of logits and expert Gram entries through normalized top-k routing. -/
theorem execGram_inLaw_of_expertGram {act φ : ℝ → ℝ} {L : NNReal} (hact : LipschitzWith L act)
    (hφ : Continuous φ) (hmono : StrictMono φ) (hposφ : ∀ z, 0 < φ z)
    (k : ℕ) (xs : Fin B → Fin 2 → ℝ) (R V : Fin B → Fin B → ℝ)
    (hR : ∀ b b', streamKer act xs b b' = ∑ l, R b l * R b' l)
    (hpos : ∀ b, 0 < streamKer act xs b b) (cR : ℕ → ℝ) (hcR : ∀ᶠ n in atTop, 0 < cR n)
    (c0 : ℝ) (hlim : Tendsto (fun n : ℕ => Real.sqrt n * cR n) atTop (𝓝 c0)) (b b' : Fin B)
    (hV : ∀ e f, Programs.CvP (moeLaw N) (fun _ θ => expertGram act xs b b' θ e f)
      (if e = f then V b b' else 0)) :
    InLawTo (moeLaw N)
      (fun n θ => (1 / (n : ℝ)) * ∑ i, moeRouteExec act φ k (cR n) none θ (xs b) i * moeRouteExec act φ k (cR n) none θ (xs b') i)
      ((gaussField N R).map fun G => routedGram φ k c0 V G b b') := by
  let P (G : Fin N → Fin B → ℝ) : RouteGramInput N B :=
    (c0, G, fun e f => if e = f then V b b' else 0)
  let F := routedCrossGram (N := N) φ k b b'
  have hPm : Measurable P := by unfold P; fun_prop
  have hFm : Measurable F := measurable_routedCrossGram hφ hposφ k b b'
  have hh := joint_routeGramInput hact.continuous xs R V b b' hlim (initReadout_inLaw hact xs R hR) hV
  have hmTie : MeasurableSet {p : RouteGramInput N B | TieFree p.2.1} := by
    have heq : {p : RouteGramInput N B | TieFree p.2.1} =
        ⋂ j, ⋂ e, ⋂ f, {p : RouteGramInput N B | e ≠ f → p.2.1 e j ≠ p.2.1 f j} := by
      ext p
      simp [TieFree]
    rw [heq]
    refine MeasurableSet.iInter fun j => MeasurableSet.iInter fun e => MeasurableSet.iInter fun f => ?_
    by_cases h : e = f
    · simp [h]
    · refine (measurableSet_eq_fun
          (show Measurable (fun p : RouteGramInput N B => p.2.1 e j) by fun_prop)
          (show Measurable (fun p : RouteGramInput N B => p.2.1 f j) by fun_prop)).compl.congr ?_
      ext p
      simp only [mem_compl_iff, mem_ofPred_eq]
      exact ⟨fun hp _ => hp, fun hp => hp h⟩
  have htie := (ae_map_iff hPm.aemeasurable hmTie).2
    (gaussField_ae_tieFree (N := N) R (fun j => hR j j ▸ hpos j))
  have hcont : ∀ᵐ p ∂(gaussField N R).map P, ContinuousAt F p :=
    htie.mono fun _ hG => continuousAt_routedCrossGram hφ hposφ k b b' hG
  have h := hh.comp_ae_continuous hFm hcont
  have hlimMap : ((gaussField N R).map P).map F =
      (gaussField N R).map (fun G => routedGram φ k c0 V G b b') := by
    rw [Measure.map_map hFm hPm]
    congr 1
    exact funext fun G => routedCrossGram_diagonal φ k c0 V G b b'
  rw [hlimMap] at h
  have hc := hact.continuous
  refine ⟨fun n => Measurable.aemeasurable ?_, fun g hg hb => (h.2 g hg hb).congr' ?_⟩
  · let logit (θ : MoeW N n) e j := moeLogit act (cR n) θ (xs j) e
    have hl : Measurable logit := by
      unfold logit moeLogit wQ moeH moeH1 Ops.linear wU
      simp only [Ops.dot_eq]
      fun_prop
    have hm : Measurable (fun θ : MoeW N n => ((1 : ℝ), logit θ, expertGram act xs b b' θ)) :=
      measurable_const.prodMk (hl.prodMk (measurable_expertGram hc xs b b'))
    have he (θ : MoeW N n) := moeRouteExec_gram_eq_cross act φ k (cR n) θ xs b b' 1 (logit θ)
      (fun j => routeSel_eq_of_lt_iff k (fun _ _ => hmono.lt_iff_lt))
      (fun _ _ => one_mul _)
    convert hFm.comp hm using 1
    funext θ
    exact he θ
  · filter_upwards [hcR, eventually_gt_atTop 0] with n hn hn'
    apply integral_congr_ae
    refine ae_of_all _ fun θ => congrArg g ?_
    exact (moeRouteExec_gram_eq_cross act φ k (cR n) θ xs b b' (Real.sqrt n * cR n) (initReadout act xs θ)
      (moeSel_eq_initReadout hmono k hn xs θ hn')
      (fun e j => (moeLogit_eq_initReadout xs θ hn' (cR n) e j).symm)).symm

/-- A real-valued law converging to a point mass converges in probability. -/
lemma inProb_of_inLaw_dirac {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {P : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (P n)] {X : ∀ n, Ω n → ℝ} {a : ℝ}
    (h : InLawTo P X (Measure.dirac a)) : Programs.CvP P X a := by
  intro ε hε
  let S := {x : ℝ | ε ≤ |x - a|}
  have hs : IsClosed S := isClosed_le continuous_const ((continuous_id.sub continuous_const).abs)
  have hz : (Measure.dirac a) S = 0 := by
    rw [Measure.dirac_apply' _ hs.measurableSet]
    simp [S, not_le.mpr hε]
  have ht := ProbabilityMeasure.tendsto_measure_of_null_frontier_of_tendsto'
    (inLawTo_iff_tendstoInDistribution.1 h).tendsto
    (by simpa only [ProbabilityMeasure.coe_mk, Measure.map_id] using measure_mono_null hs.frontier_subset hz)
  simpa only [ProbabilityMeasure.coe_mk, Measure.map_id, hz,
    Measure.map_apply_of_aemeasurable (h.1 _) hs.measurableSet, S, Set.preimage_ofPred_eq] using ht

end TensorEngine.TopKLimit
