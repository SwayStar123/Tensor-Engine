import TensorEngine.Proofs.VardimRate.BorelTails.MovingSeeds
import TensorEngine.Proofs.VardimRate.BorelTails.ScaledRegression

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

variable {B : ℝ} {d : ℕ → ℝ} {Z : Predictor k} {R X : ℕ → ℝ → ℝ}

section

variable (mat tr σ φ) (ν : Measure (Fin k → ℝ)) (Z : Predictor k) (p : Multipliers)

def predictedCoef : EuclideanSpace ℝ (RegIdx mat tr σ φ ν) :=
  coefF mat tr σ φ ν (predictedGram σ φ Z p) (predictedCross σ φ Z p)

def predictedScale : ℝ :=
  Real.sqrt (qF (retained mat tr σ φ ν (cls mat tr k)) k (predictedGram σ φ Z p))

end

private lemma scaled_parameters {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {ι : Type} {l : Filter ι} {t s s' : ι → ℝ} {a b : ι → E} {s₀ : ℝ} {a₀ : E}
    (ht : ∀ᶠ z in l, 0 < t z) (hs : ScaledPair l t s s' s₀) (h₀ : 0 < s₀)
    (ha : Tendsto a l (𝓝 a₀)) (hb : Tendsto b l (𝓝 a₀))
    (he : Tendsto (fun z => (t z)⁻¹ • (a z - b z)) l (𝓝 0)) :
    ∃ r > (0:ℝ), ∃ L ≥ r, ∀ δ > (0:ℝ), ∀ᶠ z in l,
      ‖a z‖ ≤ L ∧ ‖b z‖ ≤ L ∧ s z ∈ Set.Icc r L ∧ s' z ∈ Set.Icc r L ∧
      ‖a z - b z‖ ≤ δ*t z ∧ |s z - s' z| ≤ δ*t z := by
  let L := ‖a₀‖ + s₀ + 1
  have hn : ‖a₀‖ < L := by
    unfold L
    linarith
  have hu : s₀ < L := by
    unfold L
    linarith [norm_nonneg a₀]
  have hl := half_lt_self h₀
  refine ⟨_,half_pos h₀,L,(hl.trans hu).le,fun δ hδ => ?_⟩
  filter_upwards [ht,ha.norm.eventually (gt_mem_nhds hn),hb.norm.eventually (gt_mem_nhds hn),
    hs.left.eventually (Icc_mem_nhds hl hu), hs.right.eventually (Icc_mem_nhds hl hu),
    Metric.tendsto_nhds.1 he δ hδ,Metric.tendsto_nhds.1 hs.error δ hδ] with z h h₁ h₂ h₃ h₄ h₅ h₆
  rw [dist_zero_right,norm_smul,Real.norm_eq_abs,abs_inv,abs_of_pos h,← div_eq_inv_mul,div_lt_iff₀ h] at h₅
  rw [Real.dist_eq,sub_zero,abs_div,abs_of_pos h,div_lt_iff₀ h] at h₆
  exact ⟨le_of_lt h₁,le_of_lt h₂,h₃,h₄,h₅.le,h₆.le⟩

set_option maxHeartbeats 550000 in
/-- A fixed local basis and a moving right-hand side; no hypothesis on pivots at other ratios. -/
lemma JointTests.parameters (h : JointTests A β d B k Z) (hβ : 0 ≤ β) (hφ : ∀ a, Measurable (φ a))
    (hI : BorelTailInvariant A (.power β) (WeightedTest d B) R X k)
    (hB : StageBudget A (.power β) (WeightedTest d B) R X k)
    (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k)) :
    let ν := limLaw mat tr σ φ θ k
    ∃ r > (0:ℝ), ∃ L ≥ r, ∀ δ > (0:ℝ), JointEvent A β k fun z t e =>
      PositivePrefix A k z e →
      let a := regCoefN mat tr σ φ ν (A.X z) (A.ω z (oppClass mat tr k)) e
      let b := predictedCoef mat tr σ φ ν Z (A.factors z)
      let s := gsNrm (cls mat tr) (GenX.xin (A.X z) (prefixRows A k z e)) k
      let s' := predictedScale mat tr σ φ ν Z (A.factors z)
      ‖a‖ ≤ L ∧ ‖b‖ ≤ L ∧ s ∈ Set.Icc r L ∧ s' ∈ Set.Icc r L ∧
      ‖a-b‖ ≤ δ*t ∧ |s-s'| ≤ δ*t := by
  intro ν
  by_cases hv : Cheap A (.power β) fun _ => 1
  · refine ⟨1,one_pos,1,le_rfl,fun _ _ => JointRate.mono (JointRate.of_fixed hβ hv) (Eventually.of_forall fun z _ _ _ => ?_)⟩
    have : IsProbabilityMeasure (Limits.weightLaw (A.N z) k) := by
      unfold Limits.weightLaw
      infer_instance
    exact prob_le_one
  have hl₂ := hI.inputs hφ hB.grammar hv
  have hdet (w) : detF (retained mat tr σ φ ν w) (popGram σ φ ν) ≠ 0 :=
    (isUnit_det_gramMat_retained hl₂ subset_rfl).ne_zero
  have hg := h.gram hβ hφ hI hB
  have hx := h.cross hβ hφ hI hB
  let SX := retained mat tr σ φ ν (cls mat tr k)
  have he := hg.coefficients hx (hdet (cls mat tr k)) (hdet (oppClass mat tr k))
  have hs := (hg.pivot (hdet (cls mat tr k)) k).sqrt ((qStar_eq_qF hl₂) ▸ hq)
  have hc := (continuousAt_coefF (hdet (cls mat tr k)) (hdet (oppClass mat tr k))
    (Ξ₀ := fun j a => θ k * crossGram σ φ ν j a)).tendsto
  obtain ⟨r,hr,L,hL,hb⟩ := scaled_parameters (query_tol.mono fun _ h => h.1)
    hs (Real.sqrt_pos.2 ((qStar_eq_qF hl₂) ▸ hq))
    (hc.comp (hg.left.prodMk_nhds hx.left)) (hc.comp (hg.right.prodMk_nhds hx.right)) he
  refine ⟨r,hr,L,hL,fun δ hδ => ?_⟩
  refine JointEvent.mono (joint_iff.1 (hb δ hδ)) ?_
  intro z t _ _ e hz hp
  obtain ⟨hspan,_,hC,_,_,_⟩ := hp.1
  let p : Samples A k := ⟨z,e⟩
  have hscale : gsNrm (cls mat tr) (sampleInput p) k = Real.sqrt (qF SX k (sampleGram p)) := by
    rw [show qF SX k (sampleGram p) = _ from (gsNrm_sq_eq_qF (cls mat tr) (sampleInput p)
      (fun j hj => (mem_retained_iff.1 hj).imp_right And.left) hspan hC).symm,
      Real.sqrt_sq (show 0 ≤ gsNrm (cls mat tr) (sampleInput p) k from Real.sqrt_nonneg _)]
  dsimp only
  rw [regCoefN_eq_coefF,show gsNrm (cls mat tr) (GenX.xin (A.X z) (prefixRows A k z e)) k =
    Real.sqrt (qF SX k (sampleGram p)) from hscale]
  simp only [ν,Function.comp_apply,coefF_block,qF_blockGram] at hz
  exact hz

end TensorEngine.Programs.Measurable
