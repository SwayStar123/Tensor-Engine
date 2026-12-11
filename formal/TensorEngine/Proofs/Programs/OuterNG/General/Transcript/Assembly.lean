import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Velocity
import TensorEngine.Proofs.Programs.OuterNG.Gluing
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

open MeasureTheory Filter Set
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d K n : ℕ}

def markedOutputs (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) {n : ℕ}
    (ν : Measure (PrimitiveDraw M V n)) : Measure (Inputs V n × Rows n K) :=
  markedLaw ν Prod.fst (matMulOutputs P K c)

def cutOutputs (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M)
    (κ : ℝ) (n : ℕ) : Measure (Inputs V n × Rows n K) :=
  markedLaw (mixLaw E V n) (fun z => z.1.1) (fun z => matMulOutputs P K c (mixDraw (stopAngle κ n) z))

def Cost {n : ℕ} {μ ν : Measure (Inputs V n × Rows n K)} (π : MarkedPlan μ ν) (p : ℝ) : ℝ≥0∞ :=
  eLpNorm (fun z => traceDistance z.2.1 z.2.2) (ENNReal.ofReal p) π.law

def MarkedRate (V K : ℕ) (μ ν : (n : ℕ) → Measure (Inputs V n × Rows n K)) (p δ : ℝ) : Prop :=
  ∃ (π : ∀ n, MarkedPlan (μ n) (ν n)) (C : ℝ), ∀ᶠ n : ℕ in atTop,
    Cost (π n) p ≤ ENNReal.ofReal (C * (n : ℝ)^(-(1 / 2 : ℝ) + δ))

private def flipPlan {A H : Type*} [MeasurableSpace A] [MeasurableSpace H]
    {μ ν : Measure (A × H)} (π : MarkedPlan μ ν) : MarkedPlan ν μ where
  law := π.law.map (Prod.map id Prod.swap)
  prob := (Measure.isProbabilityMeasure_map_iff
    (measurable_id.prodMap measurable_swap).aemeasurable).2 π.prob
  left := (Measure.map_map measurable_leftPoint (measurable_id.prodMap measurable_swap)).trans π.right
  right := (Measure.map_map measurable_rightPoint (measurable_id.prodMap measurable_swap)).trans π.left

private lemma cost_flip {μ ν : Measure (Inputs V n × Rows n K)} (π : MarkedPlan μ ν) (p : ℝ) :
    Cost (flipPlan π) p = Cost π p := by
  let f : MarkedSpace (Inputs V n) (Rows n K) → ℝ := fun z => traceDistance z.2.1 z.2.2
  have hf : Measurable f := measurable_traceDistance.comp measurable_snd
  change eLpNorm f (ENNReal.ofReal p) (π.law.map (Prod.map id Prod.swap)) = eLpNorm f (ENNReal.ofReal p) π.law
  rw [eLpNorm_map_measure hf.aestronglyMeasurable (measurable_id.prodMap measurable_swap).aemeasurable]
  congr 1
  exact funext fun z => traceDistance_symm z.2.2 z.2.1

lemma marked_rate_symm {μ ν : (n : ℕ) → Measure (Inputs V n × Rows n K)} {p δ : ℝ}
    (h : MarkedRate V K μ ν p δ) : MarkedRate V K ν μ p δ := by
  obtain ⟨π, C, hC⟩ := h
  exact ⟨fun n => flipPlan (π n), C, hC.mono fun n hn => (cost_flip (π n) p).trans_le hn⟩

private lemma gluePlans {μ ν ξ : Measure (Inputs V n × Rows n K)}
    (π₁ : MarkedPlan μ ν) (π₂ : MarkedPlan ν ξ) {p : ℝ} (hp : 1 ≤ p) :
    ∃ π : MarkedPlan μ ξ, Cost π p ≤ Cost π₁ p + Cost π₂ p := by
  let A := Inputs V n
  let H := Rows n K
  let Z := A × H × H
  have : StandardBorelSpace A := inferInstanceAs (StandardBorelSpace (Inputs V n))
  have : StandardBorelSpace H := inferInstanceAs (StandardBorelSpace (Rows n K))
  have : StandardBorelSpace (H × H) := StandardBorelSpace.prod
  have : StandardBorelSpace Z := (StandardBorelSpace.prod : StandardBorelSpace (A × (H × H)))
  have : StandardBorelSpace (A × H) := StandardBorelSpace.prod
  let Δ : A × H → (A × H) × (A × H) := fun s => (s, s)
  have hΔ : Measurable Δ := measurable_id.prodMk measurable_id
  let diag := ν.map Δ
  have h₁ : diag.fst = π₁.law.map rightPoint := by
    rw [Measure.fst, Measure.map_map measurable_fst hΔ, π₁.right]
    exact Measure.map_id
  have h₂ : diag.snd = π₂.law.map leftPoint := by
    rw [Measure.snd, Measure.map_map measurable_snd hΔ, π₂.left]
    exact Measure.map_id
  obtain ⟨Γ, hΓ₁, hΓ₂, hΓ⟩ := exists_lift_coupling measurable_rightPoint measurable_leftPoint h₁ h₂
  haveI : IsProbabilityMeasure Γ := ⟨by rw [← Measure.fst_univ, hΓ₁, measure_univ]⟩
  have hmid : ∀ᵐ z : Z × Z ∂Γ, rightPoint z.1 = leftPoint z.2 := by
    have heq : ∀ᵐ z ∂diag, z.1 = z.2 :=
      (ae_map_iff hΔ.aemeasurable (measurableSet_eq_fun measurable_fst measurable_snd)).2
        (ae_of_all _ fun _ => rfl)
    rw [← hΓ] at heq
    exact ae_of_ae_map (measurable_rightPoint.prodMap measurable_leftPoint).aemeasurable heq
  let J : Z × Z → Z := fun z => (z.1.1, z.1.2.1, z.2.2.2)
  have hJ : Measurable J :=
    measurable_fst.fst.prodMk (measurable_fst.snd.fst.prodMk measurable_snd.snd.snd)
  have hl : (Γ.map J).map leftPoint = μ := by
    rw [Measure.map_map measurable_leftPoint hJ, ← π₁.left, ← hΓ₁, Measure.fst,
      Measure.map_map measurable_leftPoint measurable_fst]
    rfl
  have hr : (Γ.map J).map rightPoint = ξ := by
    rw [Measure.map_map measurable_rightPoint hJ, ← π₂.right, ← hΓ₂, Measure.snd,
      Measure.map_map measurable_rightPoint measurable_snd]
    refine Measure.map_congr ?_
    filter_upwards [hmid] with z hz
    have hmark := congrArg (Prod.fst : A × H → A) hz
    change z.1.1 = z.2.1 at hmark
    change (z.1.1,z.2.2.2) = (z.2.1,z.2.2.2)
    rw [hmark]
  refine ⟨⟨Γ.map J, (Measure.isProbabilityMeasure_map_iff hJ.aemeasurable).2 inferInstance, hl, hr⟩, ?_⟩
  let f : Z → ℝ := fun z => traceDistance z.2.1 z.2.2
  have hf : Measurable f := measurable_traceDistance.comp measurable_snd
  change eLpNorm f (ENNReal.ofReal p) (Γ.map J) ≤ _
  rw [eLpNorm_map_measure hf.aestronglyMeasurable hJ.aemeasurable]
  have ht : eLpNorm (f ∘ J) (ENNReal.ofReal p) Γ ≤
      eLpNorm ((f ∘ Prod.fst) + (f ∘ Prod.snd)) (ENNReal.ofReal p) Γ := by
    apply eLpNorm_mono_ae_real (hf.comp hJ).aestronglyMeasurable
    filter_upwards [hmid] with z hz
    simp only [Function.comp_apply, Pi.add_apply, Real.norm_eq_abs]
    rw [abs_of_nonneg (show 0 ≤ f (J z) from Real.sqrt_nonneg _)]
    have hrow : z.1.2.2 = z.2.2.1 := congrArg (Prod.snd : A × H → H) hz
    change traceDistance z.1.2.1 z.2.2.2 ≤ traceDistance z.1.2.1 z.1.2.2 +
      traceDistance z.2.2.1 z.2.2.2
    rw [← hrow]
    exact traceDistance_triangle _ _ _
  refine ht.trans ((eLpNorm_add_le (ENNReal.one_le_ofReal.2 hp)).trans_eq ?_)
  rw [← eLpNorm_map_measure hf.aestronglyMeasurable measurable_fst.aemeasurable,
    ← eLpNorm_map_measure hf.aestronglyMeasurable measurable_snd.aemeasurable,
    ← Measure.fst, ← Measure.snd, hΓ₁, hΓ₂]
  rfl

lemma marked_rate_trans {μ ν ξ : (n : ℕ) → Measure (Inputs V n × Rows n K)} {p δ : ℝ}
    (hp : 1 ≤ p) (hμν : MarkedRate V K μ ν p δ) (hνξ : MarkedRate V K ν ξ p δ) :
    MarkedRate V K μ ξ p δ := by
  classical
  obtain ⟨π₁, C₁, h₁⟩ := hμν
  obtain ⟨π₂, C₂, h₂⟩ := hνξ
  choose π hπ using fun n => gluePlans (π₁ n) (π₂ n) hp
  refine ⟨π, max C₁ 0 + max C₂ 0, ?_⟩
  filter_upwards [h₁, h₂] with n hn₁ hn₂
  let r := (n : ℝ)^(-(1 / 2 : ℝ) + δ)
  have hr : 0 ≤ r := by dsimp [r]; positivity
  refine (hπ n).trans ((add_le_add hn₁ hn₂).trans ?_)
  change ENNReal.ofReal (C₁*r) + ENNReal.ofReal (C₂*r) ≤ _
  calc
    _ ≤ ENNReal.ofReal (max C₁ 0*r) + ENNReal.ofReal (max C₂ 0*r) :=
      add_le_add (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left _ _) hr))
        (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left _ _) hr))
    _ = _ := by rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← add_mul]

lemma marked_rate_relax {μ ν : (n : ℕ) → Measure (Inputs V n × Rows n K)} {p p' δ δ' : ℝ}
    (hp : 1 ≤ p) (hpp : p ≤ p') (hδδ : δ ≤ δ') (h : MarkedRate V K μ ν p' δ) :
    MarkedRate V K μ ν p δ' := by
  obtain ⟨π, C, hC⟩ := h
  refine ⟨π, max C 0, ?_⟩
  filter_upwards [hC, eventually_ge_atTop (1 : ℕ)] with n hn hn₁
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
  refine (eLpNorm_le_eLpNorm_of_exponent_le (ENNReal.ofReal_le_ofReal hpp)).trans (hn.trans ?_)
  apply ENNReal.ofReal_le_ofReal
  refine (mul_le_mul_of_nonneg_right (le_max_left C 0) (by positivity)).trans ?_
  exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hn' (by linarith)) (le_max_right _ _)

private def unpackRows (a : EuclideanSpace ℝ (Fin n × Fin K)) : Rows n K :=
  fun i j => a (i, j)

private lemma measurable_unpackRows :
    Measurable (unpackRows : EuclideanSpace ℝ (Fin n × Fin K) → Rows n K) := by
  unfold unpackRows
  exact measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j =>
    (PiLp.continuous_apply 2 _ (i, j)).measurable

private lemma traceDistance_unpackRows (a b : EuclideanSpace ℝ (Fin n × Fin K)) :
    traceDistance (unpackRows a) (unpackRows b) = (Real.sqrt n)⁻¹ * dist a b := by
  let S := ∑ j : Fin K, ∑ i : Fin n, (a (i, j) - b (i, j))^2
  have hS : 0 ≤ S := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have he : dist a b = Real.sqrt S := by
    rw [PiLp.dist_eq_of_L2, Fintype.sum_prod_type_right]
    simp only [S, Real.dist_eq, sq_abs]
  change Real.sqrt (∑ j : Fin K, (∑ i : Fin n, (a (i, j) - b (i, j))^2) / n) = _
  rw [← Finset.sum_div, Real.sqrt_div hS, he, div_eq_mul_inv, mul_comm]

private lemma stopped_speed_integral {κ β δ C : ℝ} (hκ : 0 < κ) (hκ' : κ < 1 / 2)
    (hβ : β < δ) (hδ : 0 < δ) (hC : 0 ≤ C) (hn : 1 ≤ n)
    (hcos : ∀ t ∈ Icc 0 (stopAngle κ n), (n : ℝ)^(-(1 / 2 : ℝ) + κ) ≤ Real.cos t) :
    let f := fun t => C * (1 + (n : ℝ)^β / Real.cos t)
    ContinuousOn f (Icc 0 (stopAngle κ n)) ∧ (∀ t ∈ Icc 0 (stopAngle κ n), 0 ≤ f t) ∧
      (∫ t in (0 : ℝ)..stopAngle κ n, f t) + 1 ≤
        (C * (Real.pi / 2 + 1 + (δ - max β 0)⁻¹) + 1) * (n : ℝ)^δ := by
  let τ := stopAngle κ n
  let f := fun t => C * (1 + (n : ℝ)^β / Real.cos t)
  let F := fun t => C * (t + (n : ℝ)^β * (Real.log (1 + Real.sin t) - Real.log (Real.cos t)))
  let b := (n : ℝ)^(-(1 / 2 : ℝ) + κ)
  let s := δ - max β 0
  have hs : 0 < s := sub_pos.2 (max_lt hβ hδ)
  have hn₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hn₀ : (0 : ℝ) < n := zero_lt_one.trans_le hn₁
  have hb : 0 < b := Real.rpow_pos_of_pos hn₀ _
  have hb' : b ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hn₁ (by linarith)
  have hτ : 0 ≤ τ := Real.arccos_nonneg _
  have hτ' : τ ≤ Real.pi / 2 := (Real.arccos_le_pi_div_two).2 hb.le
  have hcos' (t : ℝ) (ht : t ∈ Icc 0 τ) : 0 < Real.cos t := hb.trans_le (hcos t ht)
  have hsin (t : ℝ) (ht : t ∈ Icc 0 τ) : 0 ≤ Real.sin t :=
    Real.sin_nonneg_of_nonneg_of_le_pi ht.1 (ht.2.trans (by linarith [Real.pi_pos]))
  have hF (t : ℝ) (ht : t ∈ Icc 0 τ) : HasDerivAt F (f t) t := by
    have hd₁ := (Real.hasDerivAt_log (by linarith [hsin t ht] : 1 + Real.sin t ≠ 0)).comp t
      ((Real.hasDerivAt_sin t).const_add 1)
    have hd₂ := (Real.hasDerivAt_log (hcos' t ht).ne').comp t (Real.hasDerivAt_cos t)
    have hd := (((hasDerivAt_id t).add ((hd₁.sub hd₂).const_mul ((n : ℝ)^β))).const_mul C)
    convert hd using 1
    · rfl
    · change C * (1 + (n : ℝ)^β / Real.cos t) =
        C * (1 + (n : ℝ)^β * ((1 + Real.sin t)⁻¹ * Real.cos t - (Real.cos t)⁻¹ * -Real.sin t))
      have hsec : (1 + Real.sin t)⁻¹ * Real.cos t - (Real.cos t)⁻¹ * -Real.sin t =
          1 / Real.cos t := by
        field_simp [(hcos' t ht).ne', (by linarith [hsin t ht] : 1 + Real.sin t ≠ 0)]
        nlinarith [Real.sin_sq_add_cos_sq t]
      rw [hsec, one_div, div_eq_mul_inv]
  have hf : ContinuousOn f (Icc 0 τ) :=
    continuousOn_const.mul (continuousOn_const.add (continuousOn_const.div Real.continuous_cos.continuousOn
      (fun t ht => (hcos' t ht).ne')))
  refine ⟨hf, fun t ht => mul_nonneg hC (add_nonneg zero_le_one
    (div_nonneg (Real.rpow_nonneg hn₀.le _) (hcos' t ht).le)), ?_⟩
  have hi : (∫ t in (0 : ℝ)..τ, f t) = F τ - F 0 :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun t ht => hF t (by simpa only [uIcc_of_le hτ] using ht))
      (hf.intervalIntegrable_of_Icc hτ)
  have hF₀ : F 0 = 0 := by simp [F]
  have hlog₂ : Real.log (1 + Real.sin τ) ≤ 1 := by
    have := Real.log_le_sub_one_of_pos (show 0 < 1 + Real.sin τ by linarith [hsin τ ⟨hτ, le_rfl⟩])
    linarith [Real.sin_le_one τ]
  have hlogn : Real.log (n : ℝ) ≤ (n : ℝ)^s / s := by
    apply (le_div_iff₀ hs).2
    have h := Real.log_le_sub_one_of_pos (Real.rpow_pos_of_pos hn₀ s)
    rw [Real.log_rpow hn₀] at h
    linarith
  have hs₁ : 1 ≤ (n : ℝ)^s := Real.one_le_rpow hn₁ hs.le
  have hδ₁ : 1 ≤ (n : ℝ)^δ := Real.one_le_rpow hn₁ hδ.le
  have hL : Real.log (1 + Real.sin τ) - Real.log (Real.cos τ) ≤ (1 + s⁻¹) * (n : ℝ)^s := by
    rw [show Real.cos τ = b from Real.cos_arccos (by linarith) hb', Real.log_rpow hn₀]
    have hln := Real.log_nonneg hn₁
    have hk := mul_nonneg (show 0 ≤ 1 - (1 / 2 - κ) by linarith) hln
    simp only [add_mul, one_mul, mul_comm s⁻¹, ← div_eq_mul_inv]
    nlinarith
  have hpow : (n : ℝ)^β * (n : ℝ)^s ≤ (n : ℝ)^δ := by
    rw [← Real.rpow_add hn₀]
    exact Real.rpow_le_rpow_of_exponent_le hn₁ (by dsimp [s]; linarith [le_max_left β 0])
  rw [hi, hF₀, sub_zero]
  calc
    F τ + 1 ≤ C * (Real.pi / 2 + (n : ℝ)^β * ((1 + s⁻¹) * (n : ℝ)^s)) + 1 := by
      unfold F
      gcongr
    _ ≤ C * (Real.pi / 2 * (n : ℝ)^δ + (1 + s⁻¹) * (n : ℝ)^δ) + (n : ℝ)^δ := by
      rw [mul_left_comm ((n : ℝ)^β)]
      exact add_le_add (mul_le_mul_of_nonneg_left (add_le_add
        (le_mul_of_one_le_right Real.pi_div_two_pos.le hδ₁)
        (mul_le_mul_of_nonneg_left hpow (by positivity))) hC) hδ₁
    _ = _ := by ring

private lemma measurable_mixDraw_at (t : ℝ) :
    Measurable (mixDraw (M := M) (V := V) (n := n) t) :=
  measurable_fst.fst.prodMk ((measurable_fst.snd.const_smul (Real.sin t)).add
    (measurable_snd.const_smul (Real.cos t)))

/-- Transport a raw mesh plan back to rows and pay the integral of the secant on the cut interval. -/
lemma gaussian_to_cut (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M)
    {κ γ ε p δ : ℝ} (hκ : 0 < κ) (hκ' : κ < 1 / 2) (hp : 2 ≤ p)
    (hslack : 2 * γ + ε < δ) (hδ : 0 < δ)
    (hreg : ∀ n, MeshRegular (mixLaw E V n) (transcriptPath P K c) (transcriptVelocity P K c) (stopAngle κ n))
    (hvel : ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ n : ℕ in atTop, ∀ θ ∈ Icc 0 (stopAngle κ n),
      let b := Real.cos θ
      (n : ℝ)^(-(1 / 2 : ℝ) + κ) ≤ b ∧
        eLpNorm (markedMean (mixLaw E V n) (fun z => z.1.1) (transcriptPath P K c θ)
          (transcriptVelocity P K c θ)) (ENNReal.ofReal p) (mixLaw E V n)
          ≤ ENNReal.ofReal (C * (1 + (n : ℝ)^(2 * γ + ε) / b))) :
    MarkedRate V K (fun n => markedOutputs P K c (primitiveLaw M V n)) (cutOutputs P K c E κ) p δ := by
  classical
  let X (n : ℕ) (t : ℝ) (z : MixDraw M V n) := matMulOutputs P K c (mixDraw t z)
  let mark (n : ℕ) : MixDraw M V n → Inputs V n := fun z => z.1.1
  have hm (n : ℕ) : Measurable (mark n) := measurable_fst.comp measurable_fst
  have hX (n : ℕ) (t : ℝ) : Measurable (X n t) :=
    (measurable_matMulOutputs P K c n).comp (measurable_mixDraw_at t)
  have hbase (n : ℕ) : markedLaw (mixLaw E V n) (mark n) (X n 0) =
      markedOutputs P K c (primitiveLaw M V n) := by
    let Y : MixDraw M V n → PrimitiveDraw M V n := fun z => (z.1.1, z.2)
    have hY : Measurable Y := (hm n).prodMk measurable_snd
    have hYlaw : (mixLaw E V n).map Y = primitiveLaw M V n := by
      haveI : IsProbabilityMeasure (Univ.prodLaw (E.law n)) := by
        unfold Univ.prodLaw
        infer_instance
      have h := (measurePreserving_fst (μ := Measure.pi fun _ : Fin n => stdPi V)
        (ν := Univ.prodLaw (E.law n))).prod (MeasurePreserving.id (matsLaw M n))
      exact h.map_eq
    have h0 : X n 0 = matMulOutputs P K c ∘ Y := by
      funext z
      simp [X, mixDraw, Y]
    rw [h0, markedLaw, markedOutputs, markedLaw]
    change (mixLaw E V n).map ((fun x => (x.1, matMulOutputs P K c x)) ∘ Y) = _
    rw [← Measure.map_map (measurable_fst.prodMk (measurable_matMulOutputs P K c n)) hY, hYlaw]
  let μ (n : ℕ) := markedOutputs P K c (primitiveLaw M V n)
  let ν (n : ℕ) := cutOutputs P K c E κ n
  let Plan (n : ℕ) := MarkedPlan (μ n) (ν n)
  let raw (n : ℕ) := MarkedPlan.ofDraw (μ := mixLaw E V n) (hm n) (hX n 0) (hX n (stopAngle κ n))
  let fallback (n : ℕ) : Plan n := ⟨(raw n).law, (raw n).prob, (raw n).left.trans (hbase n), (raw n).right⟩
  obtain ⟨C, hC, hvel⟩ := hvel
  let D := C * (Real.pi / 2 + 1 + (δ - max (2*γ + ε) 0)⁻¹) + 1
  let bound (n : ℕ) := ENNReal.ofReal (D * (n : ℝ)^(-(1 / 2 : ℝ) + δ))
  have hsmall : ∀ᶠ n : ℕ in atTop, ∃ π : Plan n, Cost π p ≤ bound n := by
    filter_upwards [hvel, eventually_ge_atTop (1 : ℕ)] with n hn hn₁
    let τ := stopAngle κ n
    let f := fun t => C * (1 + (n : ℝ)^(2*γ + ε) / Real.cos t)
    obtain ⟨hf, hfn, hi⟩ := stopped_speed_integral hκ hκ' hslack hδ hC hn₁
      (fun t ht => (hn t ht).1)
    obtain ⟨π, hπ⟩ := marked_mesh (mixLaw E V n) (hm n) (Real.arccos_nonneg _) hp
      (by norm_num : 0 < (1 : ℝ)) (hreg n) hf (fun t ht => (hn t ht).2) hfn
    let J : MarkedSpace (Inputs V n) (EuclideanSpace ℝ (Fin n × Fin K)) →
        MarkedSpace (Inputs V n) (Rows n K) := fun z => (z.1, unpackRows z.2.1, unpackRows z.2.2)
    have hU : Measurable (unpackRows : EuclideanSpace ℝ (Fin n × Fin K) → Rows n K) := measurable_unpackRows
    have hJ : Measurable J := measurable_fst.prodMk ((hU.comp measurable_snd.fst).prodMk
      (hU.comp measurable_snd.snd))
    let Pmap := Prod.map (id : Inputs V n → Inputs V n) (unpackRows (n := n) (K := K))
    have hPm : Measurable Pmap := measurable_id.prodMap hU
    have hpush (t : ℝ) :
        (markedLaw (mixLaw E V n) (mark n) (transcriptPath P K c t)).map Pmap =
          markedLaw (mixLaw E V n) (mark n) (X n t) := by
      unfold markedLaw
      rw [Measure.map_map hPm ((hm n).prodMk ((hreg n).measurable_X t))]
      rfl
    have hl : (π.law.map J).map leftPoint = μ n := by
      rw [Measure.map_map measurable_leftPoint hJ,
        show leftPoint ∘ J = Pmap ∘ leftPoint from rfl,
        ← Measure.map_map hPm measurable_leftPoint, π.left, hpush, hbase]
    have hr : (π.law.map J).map rightPoint = ν n := by
      rw [Measure.map_map measurable_rightPoint hJ,
        show rightPoint ∘ J = Pmap ∘ rightPoint from rfl,
        ← Measure.map_map hPm measurable_rightPoint, π.right, hpush]
      rfl
    refine ⟨⟨π.law.map J, (Measure.isProbabilityMeasure_map_iff hJ.aemeasurable).2 π.prob, hl, hr⟩, ?_⟩
    change eLpNorm (fun z : MarkedSpace (Inputs V n) (Rows n K) => traceDistance z.2.1 z.2.2)
      (ENNReal.ofReal p) (π.law.map J) ≤ bound n
    have hcostm : Measurable (fun z : MarkedSpace (Inputs V n) (Rows n K) => traceDistance z.2.1 z.2.2) :=
      measurable_traceDistance.comp measurable_snd
    rw [eLpNorm_map_measure hcostm.aestronglyMeasurable hJ.aemeasurable]
    simp only [Function.comp_def, J, traceDistance_unpackRows]
    change eLpNorm ((Real.sqrt n)⁻¹ • fun z : MarkedSpace (Inputs V n)
      (EuclideanSpace ℝ (Fin n × Fin K)) => dist z.2.1 z.2.2) (ENNReal.ofReal p) π.law ≤ _
    rw [eLpNorm_const_smul, Real.enorm_of_nonneg (inv_nonneg.2 (Real.sqrt_nonneg _))]
    have hn₀ : (0 : ℝ) < n := by exact_mod_cast (zero_lt_one.trans_le hn₁)
    refine (mul_le_mul_right (hπ.trans (ENNReal.ofReal_le_ofReal hi)) _).trans_eq ?_
    rw [← ENNReal.ofReal_mul (inv_nonneg.2 (Real.sqrt_nonneg _))]
    unfold bound
    congr 1
    rw [Real.sqrt_eq_rpow, ← Real.rpow_neg hn₀.le, mul_left_comm, ← Real.rpow_add hn₀]
  let π (n : ℕ) : Plan n :=
    if h : ∃ π : Plan n, Cost π p ≤ bound n then h.choose else fallback n
  refine ⟨π, D, hsmall.mono fun n hn => ?_⟩
  change Cost (π n) p ≤ bound n
  rw [show π n = hn.choose from dif_pos hn]
  exact hn.choose_spec

lemma cut_to_truncated (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M)
    (κ ε p : ℝ)
    (hcost : ∃ C : ℝ, ∀ᶠ n : ℕ in atTop,
      eLpNorm (fun z => traceDistance (matMulOutputs P K c (mixDraw (stopAngle κ n) z))
        (matMulOutputs P K c z.1)) (ENNReal.ofReal p) (mixLaw E V n)
          ≤ ENNReal.ofReal (C * (n : ℝ)^(-(1 / 2 : ℝ) + κ + ε))) :
    MarkedRate V K (cutOutputs P K c E κ)
      (fun n => markedOutputs P K c (drawLaw E V n)) p (κ + ε) := by
  let X (n : ℕ) (z : MixDraw M V n) := matMulOutputs P K c (mixDraw (stopAngle κ n) z)
  let Y (n : ℕ) (z : MixDraw M V n) := matMulOutputs P K c z.1
  let mark (n : ℕ) : MixDraw M V n → Inputs V n := fun z => z.1.1
  have hXm (n : ℕ) : Measurable (X n) :=
    (measurable_matMulOutputs P K c n).comp (measurable_mixDraw_at (stopAngle κ n))
  have hYm (n : ℕ) : Measurable (Y n) := (measurable_matMulOutputs P K c n).comp measurable_fst
  have hm (n : ℕ) : Measurable (mark n) := measurable_fst.comp measurable_fst
  let raw (n : ℕ) := MarkedPlan.ofDraw (μ := mixLaw E V n) (hm n) (hXm n) (hYm n)
  have hY (n : ℕ) : markedLaw (mixLaw E V n) (mark n) (Y n) = markedOutputs P K c (drawLaw E V n) := by
    change (mixLaw E V n).map ((fun x => (x.1, matMulOutputs P K c x)) ∘ Prod.fst) = _
    rw [← Measure.map_map (measurable_fst.prodMk (measurable_matMulOutputs P K c n)) measurable_fst,
      mixLaw, (measurePreserving_fst (μ := drawLaw E V n) (ν := matsLaw M n)).map_eq]
    rfl
  let π (n : ℕ) : MarkedPlan (cutOutputs P K c E κ n) (markedOutputs P K c (drawLaw E V n)) :=
    ⟨(raw n).law, (raw n).prob, (raw n).left, (raw n).right.trans (hY n)⟩
  obtain ⟨C, hC⟩ := hcost
  refine ⟨π, C, hC.mono fun n hn => ?_⟩
  change eLpNorm (fun z : MarkedSpace (Inputs V n) (Rows n K) => traceDistance z.2.1 z.2.2)
    (ENNReal.ofReal p) ((mixLaw E V n).map (fun z => (mark n z, X n z, Y n z))) ≤ _
  have hf : Measurable (fun z : MarkedSpace (Inputs V n) (Rows n K) => traceDistance z.2.1 z.2.2) :=
    measurable_traceDistance.comp measurable_snd
  rw [eLpNorm_map_measure hf.aestronglyMeasurable
    ((hm n).prodMk ((hXm n).prodMk (hYm n))).aemeasurable,
    show -(1 / 2 : ℝ) + (κ + ε) = -(1 / 2 : ℝ) + κ + ε by ring]
  exact hn

lemma truncated_to_original (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M)
    (ρ p δ : ℝ)
    (hcost : ∃ C : ℝ, ∀ᶠ n : ℕ in atTop,
      eLpNorm (fun x => traceDistance (matMulOutputs P K c x) (matMulOutputs P K c (truncateDraw E ρ x)))
          (ENNReal.ofReal p) (drawLaw E V n)
        ≤ ENNReal.ofReal (C * (n : ℝ)^(-(1 / 2 : ℝ) + δ))) :
    MarkedRate V K (fun n => markedOutputs P K c (drawLaw (truncated E ρ) V n))
      (fun n => markedOutputs P K c (drawLaw E V n)) p δ := by
  let X (n : ℕ) (x : PrimitiveDraw M V n) := matMulOutputs P K c (truncateDraw E ρ x)
  let Y (n : ℕ) := matMulOutputs P K c (n := n)
  have hXm (n : ℕ) : Measurable (X n) :=
    (measurable_matMulOutputs P K c n).comp (truncateDraw_law E ρ V n).measurable
  let raw (n : ℕ) := MarkedPlan.ofDraw (μ := drawLaw E V n) measurable_fst
    (hXm n) (measurable_matMulOutputs P K c n)
  have hX (n : ℕ) : markedLaw (drawLaw E V n) Prod.fst (X n) =
      markedOutputs P K c (drawLaw (truncated E ρ) V n) := by
    change (drawLaw E V n).map ((fun x => (x.1, matMulOutputs P K c x)) ∘ truncateDraw E ρ) = _
    rw [← Measure.map_map (measurable_fst.prodMk (measurable_matMulOutputs P K c n))
      (truncateDraw_law E ρ V n).measurable, (truncateDraw_law E ρ V n).map_eq]
    rfl
  let π (n : ℕ) : MarkedPlan (markedOutputs P K c (drawLaw (truncated E ρ) V n))
      (markedOutputs P K c (drawLaw E V n)) :=
    ⟨(raw n).law, (raw n).prob, (raw n).left.trans (hX n), (raw n).right⟩
  obtain ⟨C, hC⟩ := hcost
  refine ⟨π, C, hC.mono fun n hn => ?_⟩
  change eLpNorm (fun z : MarkedSpace (Inputs V n) (Rows n K) => traceDistance z.2.1 z.2.2)
    (ENNReal.ofReal p) ((drawLaw E V n).map (fun x => (x.1, X n x, Y n x))) ≤ _
  have hf : Measurable (fun z : MarkedSpace (Inputs V n) (Rows n K) => traceDistance z.2.1 z.2.2) :=
    measurable_traceDistance.comp measurable_snd
  rw [eLpNorm_map_measure hf.aestronglyMeasurable
    (measurable_fst.prodMk ((hXm n).prodMk (measurable_matMulOutputs P K c n))).aemeasurable]
  change eLpNorm (fun x => traceDistance (X n x) (Y n x)) (ENNReal.ofReal p) (drawLaw E V n) ≤ _
  rw [show (fun x => traceDistance (X n x) (Y n x)) = fun x => traceDistance (Y n x) (X n x)
    from funext fun _ => traceDistance_symm _ _]
  exact hn

/-- Theorem B: the original two marked marginals with a shared initial draw and small tensor cost. -/
theorem theorem_B (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (E : EntryLaws M)
    (c : Fin d → ℝ) (hnd : NonDegenerateKets P K c) {p δ : ℝ} (hp : 1 ≤ p) (hδ : 0 < δ) :
    MarkedRate V K (fun n => markedOutputs P K c (drawLaw E V n))
      (fun n => markedOutputs P K c (primitiveLaw M V n)) p δ := by
  let κ := min (δ / 4) (1 / 8)
  let ρ := κ / 4
  let γ := κ / 4
  let ε := κ / 2
  let p' := max p 2
  have hκ : 0 < κ := lt_min (by linarith) (by norm_num)
  have hκδ : κ ≤ δ / 4 := min_le_left _ _
  have hκ' : κ < 1 / 2 := (min_le_right _ _).trans_lt (by norm_num)
  have hρ : 0 < ρ := div_pos hκ (by norm_num)
  have hγ : 0 < γ := div_pos hκ (by norm_num)
  have hε : 0 < ε := div_pos hκ (by norm_num)
  have hgap : ρ + γ < κ := by
    dsimp [ρ, γ]
    linarith
  have hp' : 2 ≤ p' := le_max_right _ _
  have hpp' : p ≤ p' := le_max_left _ _
  have hp₁ : 1 ≤ p' := (by norm_num : (1 : ℝ) ≤ 2).trans hp'
  have hslack : 2 * γ + ε < δ := by
    dsimp [γ, ε]
    linarith
  have hend : κ + ε ≤ δ := by
    dsimp [ε]
    linarith
  have hmesh := gaussian_to_cut P K c (truncated E ρ) hκ hκ' hp' hslack hδ
    (fun n => path_regular P hs c (truncated E ρ) n _) (stopped_velocity P hs c hnd E hκ hκ' hρ hγ hgap hε hp')
  have hcut := cut_to_truncated P K c (truncated E ρ) κ ε p'
    (stopped_endpoint_cost P hs c (truncated E ρ) hκ hκ' hε hp₁)
  have hclip := truncated_to_original P K c E ρ p' δ
    (truncation_cost P hs c E hρ hp₁ ((1 / 2 : ℝ) - δ) |>.imp fun C h => by
      rw [show -((1 / 2 : ℝ) - δ) = -(1 / 2 : ℝ) + δ by ring] at h
      exact h)
  have h := marked_rate_trans hp₁ (marked_rate_trans hp₁ hmesh
    (marked_rate_relax hp₁ le_rfl hend hcut)) hclip
  exact marked_rate_relax hp hpp' le_rfl (marked_rate_symm h)

end TensorEngine.Programs.OuterNG.Transcript
