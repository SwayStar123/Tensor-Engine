import TensorEngine.Proofs.VardimRate.BorelTails.Calibration
import TensorEngine.Proofs.VardimRate.BorelTails.RatioRays
import TensorEngine.Proofs.VardimRate.BorelTails.WeightedTests
import TensorEngine.Proofs.VardimRate.BorelWindow

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

variable {P : Observable C} {r : C → ℝ} {β B : ℝ} {d : ℕ → ℝ} {k : ℕ} {Z : Predictor k}

abbrev ownDesign (P : Observable C) (hp : MeasProgram P.spec P.D) (z : PosProfile C) :=
  localDesign P hp (minimumRatios z.1) (positive_minimum_ratios z.2)

omit [DecidableEq C] in
private lemma on_ray {z w : PosProfile C} {r : C → ℝ} {p : PosProfile C → Prop}
    (h : ∀ᶠ v in ratioFilter C r, p v) (hz : minimumRatios z.1 = r)
    (hw : minimumRatios w.1 = minimumRatios z.1) : p w := by
  obtain ⟨S,hS,he⟩ := mem_comap.1 h
  exact @he w (show minimumRatios w.1 ∈ S from (hw.trans hz).symm ▸ mem_of_mem_nhds hS)

/-- At each profile in a fixed chart the predictor must equal the population mean at its own ratio.
Use larger integer multiples to identify it without comparing bases from different charts. -/
lemma calibrate_ray (hp : MeasProgram P.spec P.D) (hr : ∀ c, 0 < r c)
    (hφ : ∀ j, PolyBounded (rowGate P.spec P.D j)) (hβ : (TailScale.power β).Valid)
    (z : PosProfile C) {o : C} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hg : PolyBounded f)
    (ha : (localDesign P hp r hr).Adm o f) {K a : ℝ} (hK : 0 < K) (ha' : 0 < a)
    (h : ∀ w : PosProfile C, minimumRatios w.1 = minimumRatios z.1 →
      ∀ t : ℝ, 0 < t → t ≤ 1 →
      Limits.weightLaw (outerWidth w.1) k (movingEvent (localDesign P hp r hr) k Z w o f t) ≤
        ENNReal.ofReal (K*Real.exp (-(a*twoScale β (minDim w.1) t)))) :
    ∀ t, movingEvent (localDesign P hp r hr) k Z z o f t = devEvent (ownDesign P hp z) k z o f t := by
  let A := localDesign P hp r hr
  let A' := ownDesign P hp z
  let ρ := minimumRatios z.1
  let ν := limLaw P.spec.mat P.spec.tr
    (fun j => localScale P.spec ρ (cls P.spec.mat P.spec.tr j)) (rowGate P.spec P.D)
    (localTheta P.spec P.spec.tr ρ) k
  let u := Z (A.factors z) f
  let v := ∫ y, f y ∂ν
  have he : u = v := by
    by_contra hn
    have hg₀ := abs_pos.2 (sub_ne_zero.2 hn)
    let t := min (|u-v|/3) 1
    have ht : 0 < t := lt_min (by positivity) one_pos
    have ht₁ : t ≤ 1 := min_le_right _ _
    have hb : JointRate A' β (fun w t => ENNReal.ofReal (K*Real.exp (-(a*twoScale β (minDim w.1) t)))) :=
      ⟨K,hK,a,ha',Eventually.of_forall fun _ _ _ _ => le_rfl⟩
    obtain ⟨L,hL⟩ := (hb.fixed hβ.2 ht ht₁).small hβ.1
    have hpoly := vardim_poly_rates (tr := P.spec.tr) (fun _ _ => rfl) hp
      (localScale_pos (positive_minimum_ratios z.2)) (localLimits (positive_minimum_ratios z.2)) hφ
      k f hf hg o ha t ht
    obtain ⟨N,hN⟩ := Design.rate_small (A := A') hpoly
    obtain ⟨w,hw,hsize⟩ := large_on_ray z (max L N)
    have h₁ := on_ray (z := z) hL rfl hw ((le_max_left _ _).trans hsize)
    have h₂ := on_ray (z := z) hN rfl hw ((le_max_right _ _).trans hsize)
    have hu := (h w hw t ht ht₁).trans_lt h₁
    have heq : A.factors w = A.factors z := factors_ray hp hr hw
    let Y := fun e => winAvg (A.r w o) (fun i => f (prefixRows A k w e i))
    have hu' : Limits.weightLaw (outerWidth w.1) k {e | t ≤ |Y e - u|} < ENNReal.ofReal (1/2) := by
      unfold u
      rw [← heq]
      exact hu
    have hprob : IsProbabilityMeasure (Limits.weightLaw (outerWidth w.1) k) := by
      unfold Limits.weightLaw
      infer_instance
    have hd := @centers_near _ _ (Limits.weightLaw (outerWidth w.1) k) hprob Y u v t hu' h₂
    linarith [show t ≤ |u-v|/3 from min_le_left _ _]
  intro t
  change {e | t ≤ |winAvg (A.r z o) (fun i => f (prefixRows A k z e i)) - u|} =
    {e | t ≤ |winAvg (A.r z o) (fun i => f (prefixRows A k z e i)) - v|}
  rw [he]

/-- Joint prefix bound in a neighborhood, now centered at the actual ratio for every profile. -/
lemma local_joint (hp : MeasProgram P.spec P.D) (hr : ∀ c, 0 < r c)
    (hφ : ∀ j, PolyBounded (rowGate P.spec P.D j)) (hβ : (TailScale.power β).Valid)
    (hd : ∀ j, 1 ≤ d j) (h : JointTests (localDesign P hp r hr) β d B k Z)
    {L : ℝ} (hL : 0 < L) :
    ∃ K > (0:ℝ), ∃ a > (0:ℝ), ∀ᶠ z in ratioFilter C r, ∀ t : ℝ, 0 < t → t ≤ 1 →
      ∀ (o : C) f, Measurable f → (ownDesign P hp z).Adm o f → RowBound d B L f →
        Limits.weightLaw (outerWidth z.1) k (devEvent (ownDesign P hp z) k z o f t) ≤
          ENNReal.ofReal (K*Real.exp (-(a*twoScale β (minDim z.1) t))) := by
  obtain ⟨b,⟨K,hK,a,ha,he⟩,hb⟩ := h L hL
  obtain ⟨S,hS,hs⟩ := mem_comap.1 (he.and hb)
  refine ⟨K,hK,a,ha,?_⟩
  filter_upwards [show ∀ᶠ z in ratioFilter C r, minimumRatios z.1 ∈ S from tendsto_comap hS]
    with z hz t ht hu o f hf had hrow
  have hg := WeightedTest.poly (f := f) (B := B) ⟨L,hL,hrow⟩ hd
  have hb' (w : PosProfile C) (hw : minimumRatios w.1 = minimumRatios z.1) :=
    @hs w (show minimumRatios w.1 ∈ S from hw.symm ▸ hz)
  have heq := calibrate_ray (Z := Z) hp hr hφ hβ z hf hg (o := o) had hK ha
    (fun w hw t ht hu => ((hb' w hw).2 t ht hu o f hf had hrow).trans ((hb' w hw).1 t ht hu))
  rw [← heq]
  exact ((hb' z rfl).2 t ht hu o f hf had hrow).trans ((hb' z rfl).1 t ht hu)

end TensorEngine.VardimReal.BorelTails
