import TensorEngine.Proofs.VardimRate.BorelTails.SeedTracking

open Filter MeasureTheory Finset Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {H : TailScale} {k : ℕ} {G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} {R X : ℕ → ℝ → ℝ}

/-- Simultaneous fixed-tolerance control of the two regressions and normalized innovation. -/
lemma BorelTailInvariant.parameters (hφ : ∀ a, Measurable (φ a))
    (hI : BorelTailInvariant A H G R X k)
    (hΓ : ∀ j ≤ k, ∀ l ≤ k, cls mat tr j = cls mat tr l →
      G k (fun u => inp σ φ k j u * inp σ φ k l u))
    (hΞ : ∀ t < k, cls mat tr t = oppClass mat tr k → ∀ j ≤ k, cls mat tr j = cls mat tr k →
      G k (fun u => eg u t * inp σ φ k j u))
    {δ : ℝ} (hδ : 0 < δ) :
    let ν := limLaw mat tr σ φ θ k
    let SU := retained mat tr σ φ ν (oppClass mat tr k)
    let Γ₀ := popGram σ φ ν
    let Ξ₀ := fun t a => θ k * crossGram σ φ ν t a
    Typical A H k fun z e => PositivePrefix A k z e →
      let x := GenX.xin (A.X z) (prefixRows A k z e)
      ‖regCoefN mat tr σ φ ν (A.X z) (A.ω z (oppClass mat tr k)) e -
        coefF mat tr σ φ ν Γ₀ Ξ₀‖ < δ ∧
      |gsNrm (cls mat tr) x k - Real.sqrt (qStar mat tr σ φ ν)| < δ ∧
      invNormF SU (fun i j => ip (x i) (x j)) ≤ invNormF SU Γ₀ + δ := by
  intro ν SU Γ₀ Ξ₀
  by_cases hv : Cheap A H (fun _ => 1)
  · refine Cheap.mono hv fun z => ?_
    have : IsProbabilityMeasure (Limits.weightLaw (A.N z) k) := by
      unfold Limits.weightLaw
      infer_instance
    exact prob_le_one
  let SX := retained mat tr σ φ ν (cls mat tr k)
  have hl₂ := hI.inputs hφ hΓ hv
  have hdet (w) : detF (retained mat tr σ φ ν w) Γ₀ ≠ 0 :=
    (isUnit_det_gramMat_retained hl₂ subset_rfl).ne_zero
  have hg := hI.gram hφ hΓ
  have hx := hI.cross hφ hΞ
  have hc := (continuousAt_coefF (hdet (cls mat tr k)) (hdet (oppClass mat tr k))).tendsto.comp
    (hg.prodMk_nhds hx)
  have hs := (Real.continuous_sqrt.continuousAt.comp
    (continuousAt_qF SX (hdet _) k)).tendsto.comp hg
  have hi := (continuousAt_invNormF SU (hdet _)).tendsto.comp hg
  rw [← typical_iff (p := fun p : Samples A k => PositivePrefix A k p.1 p.2 →
    ‖regCoefN mat tr σ φ ν (A.X p.1) (A.ω p.1 (oppClass mat tr k)) p.2 -
        coefF mat tr σ φ ν Γ₀ Ξ₀‖ < δ ∧
    |gsNrm (cls mat tr) (sampleInput p) k - Real.sqrt (qStar mat tr σ φ ν)| < δ ∧
    invNormF SU (sampleGram p) ≤ invNormF SU Γ₀ + δ)]
  filter_upwards [Metric.tendsto_nhds.1 hc δ hδ, Metric.tendsto_nhds.1 hs δ hδ,
    Metric.tendsto_nhds.1 hi δ hδ] with p ha hq hu hp
  obtain ⟨hspan,_,hC,_,_,_⟩ := hp.1
  let Γ := blockGram mat tr σ φ ν (sampleGram p)
  change dist (coefF mat tr σ φ ν (blockGram mat tr σ φ ν (sampleGram p))
    (blockCross mat tr k (sampleCross p) Ξ₀)) (coefF mat tr σ φ ν Γ₀ Ξ₀) < δ at ha
  change dist (Real.sqrt (qF SX k Γ)) (Real.sqrt (qF SX k Γ₀)) < δ at hq
  change dist (invNormF SU Γ) (invNormF SU Γ₀) < δ at hu
  rw [coefF_block,dist_eq_norm] at ha
  unfold Γ SX at hq
  unfold Γ SU at hu
  rw [Real.dist_eq,qF_blockGram] at hq
  rw [Real.dist_eq,invNormF_blockGram] at hu
  refine ⟨?_,?_,?_⟩
  · rw [regCoefN_eq_coefF]
    exact ha
  · have he : gsNrm (cls mat tr) (sampleInput p) k = Real.sqrt (qF SX k (sampleGram p)) := by
      rw [show qF SX k (sampleGram p) = _ from (gsNrm_sq_eq_qF (cls mat tr) (sampleInput p)
        (fun j hj => (mem_retained_iff.1 hj).imp_right And.left) hspan hC).symm,
        Real.sqrt_sq (show 0 ≤ gsNrm (cls mat tr) (sampleInput p) k from Real.sqrt_nonneg _)]
    rw [he,qStar_eq_qF hl₂]
    exact hq
  · have hh := (abs_lt.1 hu).2
    exact (sub_lt_iff_lt_add'.1 hh).le

end TensorEngine.Programs.Measurable
