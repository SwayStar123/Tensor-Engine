-- owner: S-G5b
import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
import TensorEngine.Proofs.ParamControlled.Clamp
import TensorEngine.Proofs.ParamControlled.OffRank
import TensorEngine.Proofs.Programs.NonSmooth.Osc
import TensorEngine.Proofs.Programs.NonSmooth.PB

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {M l k : ℕ} {I : (ℕ → ℝ≥0∞) → Prop}

/-- A final-test problem, allowing arbitrary dependence between Θ and the rows. -/
structure TestData (Ω : Type*) (k l : ℕ) where
  rows : ∀ n, Ω → Fin n → Fin k → ℝ
  limit : (Fin k → ℝ) → Fin k → ℝ
  measurableLimit : Measurable limit
  Θ : ℕ → Ω → Fin l → ℝ
  center : Fin l → ℝ

variable (d : TestData Ω k l)

/-- Average holding the parameter fixed for a row-only test. -/
def TestData.read (h : (Fin k → ℝ) → ℝ) (n : ℕ) (ω : Ω) :=
  (∑ i, h (d.rows n ω i)) / n

/-- Anticipative final test average. -/
def TestData.readExt (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ) (n : ℕ) (ω : Ω) :=
  (∑ i, f (d.Θ n ω) (d.rows n ω i)) / n

/-- Parameter control at Θ₀ in the sense of P70, with the polynomial row envelope. -/
def ParamControl (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ) (θ₀ : Fin l → ℝ) : Prop :=
  ∃ (g : (Fin l → ℝ) → ℝ) (C : ℝ) (q : ℕ), g θ₀ = 0 ∧ ContinuousAt g θ₀ ∧ 0 ≤ C ∧
    ∀ᶠ θ in 𝓝 θ₀, ∀ u, |f θ u - f θ₀ u| ≤ g θ * (C * (1 + ‖u‖)^q)

/-- Clamp Θ before averaging open-ball oscillation over a row cube. -/
def cubeOsc (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ) (θ₀ : Fin l → ℝ)
    (δ r : ℝ) (u : Fin k → ℝ) : ℝ :=
  (∫ w in Metric.closedBall (0 : Fin k → ℝ) r,
    osc (fun v => f (clampBox θ₀ δ (fun i => v (Fin.castAdd k i)))
      (fun j => v (Fin.natAdd l j))) (Fin.append θ₀ (u + w)) (2*r)) / (2*r)^k

private lemma norm_append_sub_le {a b : ℕ} (x x' : Fin a → ℝ) (y y' : Fin b → ℝ) :
    ‖Fin.append x y - Fin.append x' y'‖ ≤ ‖x-x'‖ + ‖y-y'‖ := by
  have he : Fin.append x y - Fin.append x' y' = Fin.append (x-x') (y-y') := by
    funext j
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j <;> simp
  rw [he]
  exact norm_append_le _ _

private lemma continuous_moving_cube {H : (Fin k → ℝ) → ℝ} (hm : Measurable H)
    {C : ℝ} {p : ℕ} (hC : 0 ≤ C) (hb : ∀ u, |H u| ≤ C*(1+‖u‖)^p)
    {r : ℝ} (hr : 0 < r) : Continuous (fun u => ∫ w in Metric.closedBall (0 : Fin k → ℝ) r, H (u+w)) := by
  have hshift (u : Fin k → ℝ) :
      (∫ w in Metric.closedBall 0 r, H (u+w)) = ∫ w in Metric.closedBall u r, H w := by
    rw [← integral_indicator measurableSet_closedBall, ← integral_indicator measurableSet_closedBall,
      ← integral_add_left_eq_self u (f := (Metric.closedBall u r).indicator H)]
    apply integral_congr_ae
    refine Eventually.of_forall fun w => ?_
    change (Metric.closedBall 0 r).indicator (fun a => H (u+a)) w =
      (Metric.closedBall u r).indicator H (u+w)
    have he : w ∈ Metric.closedBall 0 r ↔ u+w ∈ Metric.closedBall u r := by
      simp [Metric.mem_closedBall, dist_eq_norm, add_comm u w]
    by_cases h : w ∈ Metric.closedBall 0 r
    · rw [Set.indicator_of_mem h, Set.indicator_of_mem (he.mp h)]
    · rw [Set.indicator_of_notMem h, Set.indicator_of_notMem (fun h' => h (he.mpr h'))]
  simp_rw [hshift, ← integral_indicator measurableSet_closedBall]
  rw [continuous_iff_continuousAt]
  intro u
  let B := Metric.closedBall u (r+1)
  let D := C*(1+‖u‖+r+1)^p
  have hD : 0 ≤ D := by dsimp [D]; positivity
  refine continuousAt_of_dominated (bound := B.indicator (fun _ => D))
    (Eventually.of_forall fun v => (hm.indicator measurableSet_closedBall).aestronglyMeasurable) ?_ ?_ ?_
  · filter_upwards [Metric.ball_mem_nhds u one_pos] with v hv
    refine Eventually.of_forall fun w => ?_
    by_cases h : w ∈ Metric.closedBall v r
    · have hw : w ∈ B := (dist_triangle w v u).trans
        (add_le_add (Metric.mem_closedBall.1 h) (Metric.mem_ball.1 hv).le)
      rw [Set.indicator_of_mem h, Set.indicator_of_mem hw, Real.norm_eq_abs]
      refine (hb w).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ p) hC)
      have hd : ‖w-u‖ ≤ r+1 := by simpa only [dist_eq_norm] using (show dist w u ≤ r+1 from hw)
      have ht := norm_add_le (w-u) u
      rw [sub_add_cancel] at ht
      linarith
    · rw [Set.indicator_of_notMem h, norm_zero]
      by_cases hw : w ∈ B
      · rw [Set.indicator_of_mem hw]
        exact hD
      · rw [Set.indicator_of_notMem hw]
  · exact (integrableOn_const (C := D) measure_closedBall_lt_top.ne).integrable_indicator measurableSet_closedBall
  · have hnull : volume (Metric.sphere u r) = 0 := Measure.addHaar_sphere_of_ne_zero volume u hr.ne'
    filter_upwards [measure_eq_zero_iff_ae_notMem.1 hnull] with w hw
    have hneq : dist w u ≠ r := hw
    rcases lt_or_gt_of_ne hneq with h | h
    · refine (show ContinuousAt (fun _ : Fin k → ℝ => H w) u from continuousAt_const).congr_of_eventuallyEq ?_
      filter_upwards [((continuous_const.dist continuous_id).continuousAt :
        ContinuousAt (fun v => dist w v) u).eventually_lt_const h] with v hv
      exact Set.indicator_of_mem (Metric.mem_closedBall.2 hv.le) _
    · refine (show ContinuousAt (fun _ : Fin k → ℝ => (0 : ℝ)) u from continuousAt_const).congr_of_eventuallyEq ?_
      filter_upwards [((continuous_const.dist continuous_id).continuousAt :
        ContinuousAt (fun v => dist w v) u).eventually_const_lt h] with v hv
      exact Set.indicator_of_notMem (fun hi => (not_le_of_gt hv) (Metric.mem_closedBall.1 hi)) _

private lemma osc_compare {a : ℕ} {g : (Fin a → ℝ) → ℝ} {C : ℝ} {p : ℕ} (hC : 0 ≤ C)
    (hg : ∀ u, |g u| ≤ C*(1+‖u‖)^p) {x y z : Fin a → ℝ} {r : ℝ}
    (hy : dist y x < r) (hz : dist z x < r) : |g y-g z| ≤ osc g x r := by
  have h (u : Fin a → ℝ) (hu : u ∈ Metric.ball x r) : |g u| ≤ C*(1+‖x‖+r)^p := by
    have hd : ‖u-x‖ < r := by simpa only [Metric.mem_ball, dist_eq_norm] using hu
    have ht := norm_add_le (u-x) x
    rw [sub_add_cancel] at ht
    exact (hg u).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) p) hC)
  have hb₁ : BddAbove (g '' Metric.ball x r) := ⟨_, fun _ ⟨u, hu, hu'⟩ => hu' ▸ (le_abs_self _).trans (h u hu)⟩
  have hb₂ : BddAbove ((fun v => -g v) '' Metric.ball x r) := by
    refine ⟨C*(1+‖x‖+r)^p, ?_⟩
    rintro _ ⟨u, hu, rfl⟩
    exact (neg_le_abs _).trans (h u hu)
  have h1 := le_csSup hb₁ ⟨y, Metric.mem_ball.2 hy, rfl⟩
  have h2 := le_csSup hb₁ ⟨z, Metric.mem_ball.2 hz, rfl⟩
  have h3 := le_csSup hb₂ ⟨y, Metric.mem_ball.2 hy, rfl⟩
  have h4 := le_csSup hb₂ ⟨z, Metric.mem_ball.2 hz, rfl⟩
  rw [abs_le, osc]
  constructor <;> linarith

set_option maxHeartbeats 1800000 in
private lemma measurable_row_osc {l k : ℕ} {g : (Fin (l+k) → ℝ) → ℝ}
    {C : ℝ} {q : ℕ} (hg : ∀ v, |g v| ≤ C*(1+‖v‖)^q) (m : Fin l → ℝ) (r : ℝ) :
    Measurable (fun u : Fin k → ℝ => osc g (Fin.append m u) r) := by
  have hAppend : Continuous (fun u : Fin k → ℝ => Fin.append m u) := by
    refine continuous_pi fun j => ?_
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simpa only [Fin.append_left] using (continuous_const : Continuous fun _ : Fin k → ℝ => m i)
    · simpa only [Fin.append_right] using (continuous_apply i : Continuous fun u : Fin k → ℝ => u i)
  have hm : Measurable (fun u : Fin k → ℝ => (Fin.append m u, r)) :=
    (hAppend.prodMk continuous_const).measurable
  have ho : Measurable (fun z : (Fin (l+k) → ℝ) × ℝ => osc g z.1 z.2) :=
    measurable_osc (g := g) (C := C) (p := q) hg
  exact Measurable.comp
    (g := fun z : (Fin (l+k) → ℝ) × ℝ => osc g z.1 z.2)
    (f := fun u : Fin k → ℝ => (Fin.append m u, r)) ho hm

set_option maxHeartbeats 1600000 in
lemma cubeOsc_spec {f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ} (hf : LocalRegAt f d.center d.limit)
    {δ : ℝ} (hδ : 0 < δ) (hG : ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ θ u, ‖θ - d.center‖ ≤ δ →
      |f θ u| ≤ C * (1 + ‖u‖)^q)
    (hMom : ∀ q : ℕ, Integrable (fun ξ => (1 + ‖d.limit ξ‖)^q) (stdPi k)) :
    (∀ r, 0 < r → r ≤ δ / 3 → Continuous (cubeOsc f d.center δ r) ∧
      PB (cubeOsc f d.center δ r) ∧ ∀ θ u, ‖θ - d.center‖ < r →
        |f θ u - f d.center u| ≤ cubeOsc f d.center δ r u) ∧
    Tendsto (fun r => ∫ ξ, cubeOsc f d.center δ r (d.limit ξ) ∂(stdPi k)) (𝓝[>] 0) (𝓝 0) := by
  obtain ⟨C, q, hC, hb⟩ := hG
  let split (v : Fin (l+k) → ℝ) : (Fin l → ℝ) × (Fin k → ℝ) :=
    (clampBox d.center δ (fun i => v (Fin.castAdd k i)), fun j => v (Fin.natAdd l j))
  let g (v : Fin (l+k) → ℝ) := Function.uncurry f (split v)
  have hg (v : Fin (l+k) → ℝ) : |g v| ≤ C*(1+‖v‖)^q := by
    have h0 : ‖(split v).2‖ ≤ ‖v‖ := (pi_norm_le_iff_of_nonneg (norm_nonneg v)).2
      fun j => norm_le_pi_norm v (Fin.natAdd l j)
    exact (hb _ _ (clampBox_dist_le _ _ hδ.le)).trans
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl h0) q) hC)
  let H (r : ℝ) (u : Fin k → ℝ) := osc g (Fin.append d.center u) (2*r)
  have hHm (r : ℝ) : Measurable (H r) :=
    measurable_row_osc (g := g) (C := C) (q := q) hg d.center (2*r)
  have hH0 (r : ℝ) (u : Fin k → ℝ) : 0 ≤ H r u :=
    osc_nonneg (g := g) (C := C) (p := q) hg (Fin.append d.center u) (2*r)
  have hHb {r : ℝ} (hr : 0 < r) (u : Fin k → ℝ) :
      |H r u| ≤ (2*C*(1+‖d.center‖+2*r)^q)*(1+‖u‖)^q := by
    rw [abs_of_nonneg (hH0 _ _)]
    refine (osc_le (g := g) (C := C) (p := q) hg _ (by positivity)).trans ?_
    have h := norm_append_le d.center u
    have hp : 1 + ‖Fin.append d.center u‖ + 2*r ≤ (1+‖d.center‖+2*r)*(1+‖u‖) := by
      nlinarith [norm_nonneg d.center, norm_nonneg u,
        mul_nonneg (norm_nonneg d.center) (norm_nonneg u), mul_nonneg hr.le (norm_nonneg u)]
    simpa only [mul_pow, ← mul_assoc] using
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hp q) (show 0 ≤ 2*C by positivity)
  have hcont {r : ℝ} (hr : 0 < r) : Continuous (cubeOsc f d.center δ r) :=
    (continuous_moving_cube (hHm r) (by positivity) (hHb hr) hr).div_const _
  let D := 2*C*(1+‖d.center‖+δ)^q
  have hD : 0 ≤ D := by dsimp [D]; positivity
  have hdom {r : ℝ} (hr : 0 < r) (hrd : r ≤ δ/3) (u w : Fin k → ℝ)
      (hw : w ∈ Metric.closedBall (0 : Fin k → ℝ) r) : H r (u+w) ≤ D*(1+‖u‖)^q := by
    have hw' : ‖w‖ ≤ r := by simpa only [Metric.mem_closedBall, dist_zero_right] using hw
    have hp : 1 + ‖Fin.append d.center (u+w)‖ + 2*r ≤ (1+‖d.center‖+δ)*(1+‖u‖) := by
      nlinarith [norm_append_le d.center (u+w), norm_add_le u w, norm_nonneg u,
        mul_nonneg (norm_nonneg d.center) (norm_nonneg u), mul_nonneg hδ.le (norm_nonneg u)]
    refine (osc_le (g := g) (C := C) (p := q) hg _ (by positivity)).trans ?_
    simpa only [D, mul_pow, ← mul_assoc] using
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hp q) (show 0 ≤ 2*C by positivity)
  have hmean {r : ℝ} (hr : 0 < r) (hrd : r ≤ δ/3) (u : Fin k → ℝ) :
      0 ≤ cubeOsc f d.center δ r u ∧
      ∀ c₁ c₂ : ℝ, (∀ w ∈ Metric.closedBall (0 : Fin k → ℝ) r, c₁ ≤ H r (u+w) ∧ H r (u+w) ≤ c₂) →
        c₁ ≤ cubeOsc f d.center δ r u ∧ cubeOsc f d.center δ r u ≤ c₂ := by
    let B := Metric.closedBall (0 : Fin k → ℝ) r
    have hv : volume B = ENNReal.ofReal ((2*r)^k) := by simp [B, Real.volume_pi_closedBall _ hr.le]
    have hp : 0 < (2*r)^k := by positivity
    have hi : IntegrableOn (fun w => H r (u+w)) B := by
      have hAdd : Continuous (fun w : Fin k → ℝ => u + w) := continuous_const.add continuous_id
      have hm : Measurable (fun w : Fin k → ℝ => H r (u+w)) := (hHm r).comp hAdd.measurable
      refine (integrableOn_const (C := D*(1+‖u‖)^q) measure_closedBall_lt_top.ne).mono'
        hm.aestronglyMeasurable ?_
      apply (ae_restrict_iff' measurableSet_closedBall).2 (Eventually.of_forall fun w hw => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (hH0 r _)]
      exact hdom hr hrd u w hw
    have he (c : ℝ) : ∫ _ in B, c = (2*r)^k * c := by
      rw [setIntegral_const, measureReal_def, hv, ENNReal.toReal_ofReal hp.le, smul_eq_mul]
    refine ⟨div_nonneg (setIntegral_nonneg measurableSet_closedBall fun w _ => hH0 _ _) hp.le,
      fun c₁ c₂ h => ?_⟩
    constructor
    · change c₁ ≤ (∫ w in B, H r (u+w)) / (2*r)^k
      apply (le_div_iff₀ hp).2
      rw [mul_comm c₁ ((2*r)^k), ← he c₁]
      exact setIntegral_mono_on (integrableOn_const measure_closedBall_lt_top.ne) hi measurableSet_closedBall
        fun w hw => (h w hw).1
    · change (∫ w in B, H r (u+w)) / (2*r)^k ≤ c₂
      apply (div_le_iff₀ hp).2
      rw [mul_comm c₂ ((2*r)^k), ← he c₂]
      exact setIntegral_mono_on hi (integrableOn_const measure_closedBall_lt_top.ne) measurableSet_closedBall
        fun w hw => (h w hw).2
  refine ⟨fun r hr hrd => ?_, ?_⟩
  · have hu (u : Fin k → ℝ) := hmean hr hrd u
    refine ⟨hcont hr, ⟨(hcont hr).measurable, D, q, hD, fun u => ?_⟩, ?_⟩
    · rw [abs_of_nonneg (hu u).1]
      exact ((hu u).2 0 _ (fun w hw => ⟨hH0 _ _, hdom hr hrd u w hw⟩)).2
    · intro θ u hθ
      refine ((hu u).2 _ _ (fun w hw => ⟨?_, hdom hr hrd u w hw⟩)).1
      have hn : ‖w‖ ≤ r := by simpa only [Metric.mem_closedBall, dist_zero_right] using hw
      have hd (t : Fin l → ℝ) (ht : ‖t-d.center‖ < r) :
          dist (Fin.append t u) (Fin.append d.center (u+w)) < 2*r := by
        rw [dist_eq_norm]
        have h := norm_append_sub_le t d.center u (u+w)
        rw [show u-(u+w) = -w by abel, norm_neg] at h
        linarith
      have h1 := osc_compare hC hg (hd θ hθ) (hd d.center (by simpa only [sub_self, norm_zero] using hr))
      have hθc : clampBox d.center δ θ = θ := clampBox_eq (by linarith)
      have hcc : clampBox d.center δ d.center = d.center :=
        clampBox_eq (by simpa only [sub_self, norm_zero] using hδ.le)
      simpa only [g, split, H, Function.uncurry, Fin.append_left, Fin.append_right, hθc, hcc] using h1
  · let L := 𝓝[>] (0 : ℝ)
    have hpositive : ∀ᶠ r in L, 0 < r := self_mem_nhdsWithin
    have hsmall : ∀ᶠ r in L, 0 < r ∧ r ≤ δ/3 :=
      hpositive.and (nhdsWithin_le_nhds (Iic_mem_nhds (by positivity : 0 < δ/3)))
    have hpoint : ∀ᵐ ξ ∂(stdPi k), Tendsto (fun r => cubeOsc f d.center δ r (d.limit ξ)) L (𝓝 0) := by
      filter_upwards [hf.continuous] with ξ hξ
      let u := d.limit ξ
      let v := Fin.append d.center u
      have hc : clampBox d.center δ d.center = d.center :=
        clampBox_eq (by simpa only [sub_self, norm_zero] using hδ.le)
      have hsplit : Continuous split :=
        ((continuous_clampBox _ _).comp (continuous_pi fun i => continuous_apply (Fin.castAdd k i))).prodMk
          (continuous_pi fun j => continuous_apply (Fin.natAdd l j))
      have hsp : split v = (d.center,u) := by simp only [v, split, Fin.append_left, Fin.append_right, hc]
      have hGc : ContinuousAt g v := by
        have hh : ContinuousAt (Function.uncurry f) (split v) := by
          rw [hsp]
          exact hξ
        exact hh.comp (x := v) hsplit.continuousAt
      apply Metric.tendsto_nhds.2
      intro ε hε
      obtain ⟨η, hη, hball⟩ := Metric.continuousAt_iff.1 hGc (ε/4) (by positivity)
      have hηr : ∀ᶠ r in L, r < η/3 :=
        nhdsWithin_le_nhds (Iio_mem_nhds (by positivity : 0 < η/3))
      filter_upwards [hsmall, hηr] with r ⟨hr, hrd⟩ hrr
      have hb (w : Fin k → ℝ) (hw : w ∈ Metric.closedBall (0 : Fin k → ℝ) r) :
          H r (u+w) ≤ ε/2 := by
        let x := Fin.append d.center (u+w)
        have hne : (Metric.ball x (2*r)).Nonempty :=
          ⟨x, Metric.mem_ball_self (by positivity)⟩
        have hw' : ‖w‖ ≤ r := by simpa only [Metric.mem_closedBall, dist_zero_right] using hw
        have hxv : dist x v ≤ r := by
          rw [dist_eq_norm]
          have h := norm_append_sub_le d.center d.center (u+w) u
          rw [sub_self, norm_zero, zero_add, show u+w-u=w by abel] at h
          exact h.trans hw'
        have hb' (y : Fin (l+k) → ℝ) (hy : y ∈ Metric.ball x (2*r)) : |g y-g v| < ε/4 := by
          have ht : dist y v < η := by linarith [dist_triangle y x v, Metric.mem_ball.1 hy]
          simpa only [Real.dist_eq] using hball ht
        have h1 : sSup (g '' Metric.ball x (2*r)) ≤ g v + ε/4 := by
          refine csSup_le (hne.image _) ?_
          rintro _ ⟨y, hy, rfl⟩
          linarith [(abs_lt.mp (hb' y hy)).2]
        have h2 : sSup ((fun y => -g y) '' Metric.ball x (2*r)) ≤ -g v + ε/4 := by
          refine csSup_le (hne.image _) ?_
          rintro _ ⟨y, hy, rfl⟩
          linarith [(abs_lt.mp (hb' y hy)).1]
        change sSup (g '' Metric.ball x (2*r)) + sSup ((fun y => -g y) '' Metric.ball x (2*r)) ≤ ε/2
        linarith
      have hm' := hmean hr hrd u
      rw [Real.dist_eq, sub_zero, abs_of_nonneg hm'.1]
      exact ((hm'.2 0 _ fun w hw => ⟨hH0 _ _, hb w hw⟩).2).trans_lt (by linarith)
    have ht := tendsto_integral_filter_of_dominated_convergence (μ := stdPi k) (l := L)
      (F := fun r ξ => cubeOsc f d.center δ r (d.limit ξ)) (f := fun _ => 0)
      (fun ξ => D*(1+‖d.limit ξ‖)^q)
      (hsmall.mono fun r hr => ((hcont hr.1).measurable.comp d.measurableLimit).aestronglyMeasurable)
      (hsmall.mono fun r hr => Eventually.of_forall fun ξ => by
        have hh := hmean hr.1 hr.2 (d.limit ξ)
        rw [Real.norm_eq_abs, abs_of_nonneg hh.1]
        exact (hh.2 0 _ fun w hw => ⟨hH0 _ _, hdom hr.1 hr.2 _ w hw⟩).2)
      ((hMom q).const_mul D) hpoint
    simpa using ht

private lemma readExt_diff_le (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    {r : ℝ} {U : (Fin k → ℝ) → ℝ}
    (hU : ∀ θ u, ‖θ - d.center‖ < r → |f θ u - f d.center u| ≤ U u)
    (n : ℕ) (ω : Ω) (hn : ‖d.Θ n ω - d.center‖ < r) :
    |d.readExt f n ω - d.read (f d.center) n ω| ≤ d.read U n ω := by
  have hn' : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  unfold TestData.readExt TestData.read
  rw [← sub_div, abs_div, abs_of_nonneg hn', ← Finset.sum_sub_distrib]
  exact div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun i _ => hU _ _ hn)) hn'

/-- Transfer via a countable family of envelopes, for either a rate ideal or pathwise convergence. -/
lemma transfer_test_envelopes (hI : RateIdeal I 2)
    (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    (hF : Measurable (f d.center) ∧ RegAt (f d.center) d.limit)
    (hE : ∀ η > 0, ∃ r > 0, ∃ U : (Fin k → ℝ) → ℝ, Measurable U ∧ RegAt U d.limit ∧
      (∫ ξ, U (d.limit ξ) ∂(stdPi k)) < η ∧
      ∀ θ u, ‖θ - d.center‖ < r → |f θ u - f d.center u| ≤ U u) :
    ((∀ h, Measurable h → RegAt h d.limit → CvI I (fun _ => P) (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ParamCvI I P d.Θ d.center → CvI I (fun _ => P) (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) ∧
    ((∀ h, Measurable h → RegAt h d.limit → ConvergesAS P (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ConvergesAS P d.Θ d.center → ConvergesAS P (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) := by
  have hbound {ε r : ℝ} {U : (Fin k → ℝ) → ℝ}
      (hUE : (∫ ξ, U (d.limit ξ) ∂(stdPi k)) < ε/4)
      (hU : ∀ θ u, ‖θ - d.center‖ < r → |f θ u - f d.center u| ≤ U u)
      {n : ℕ} {ω : Ω} (hθ : ‖d.Θ n ω - d.center‖ < r)
      (hf : |d.read (f d.center) n ω - ∫ ξ, f d.center (d.limit ξ) ∂(stdPi k)| < ε/2)
      (hU' : |d.read U n ω - ∫ ξ, U (d.limit ξ) ∂(stdPi k)| < ε/4) :
      |d.readExt f n ω - ∫ ξ, f d.center (d.limit ξ) ∂(stdPi k)| < ε := by
    have hdiff := readExt_diff_le d f hU n ω hθ
    have htri := abs_sub_le (d.readExt f n ω) (d.read (f d.center) n ω)
      (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))
    linarith [(abs_lt.mp hU').2]
  constructor
  · intro hbase hθ ε hε
    obtain ⟨r, hr, U, hUm, hUr, hUE, hU⟩ := hE (ε/4) (by positivity)
    have h1 := hbase _ hF.1 hF.2 (ε/2) (by positivity)
    have h2 := hbase U hUm hUr (ε/4) (by positivity)
    refine hI.mono (fun n => ?_) (hI.add (hI.add (hθ r hr) h1) h2)
    refine (measure_mono (t := ({ω | r ≤ ‖d.Θ n ω - d.center‖} ∪ {ω | ε/2 ≤
      |d.read (f d.center) n ω - ∫ ξ, f d.center (d.limit ξ) ∂(stdPi k)|}) ∪
      {ω | ε/4 ≤ |d.read U n ω - ∫ ξ, U (d.limit ξ) ∂(stdPi k)|}) ?_).trans
      ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl))
    intro ω hω
    by_contra hh
    have hn := not_or.mp hh
    have hn' := not_or.mp hn.1
    exact (not_le_of_gt (hbound hUE hU (lt_of_not_ge hn'.1) (lt_of_not_ge hn'.2) (lt_of_not_ge hn.2))) hω
  · intro hbase hθ
    have hEv (j : ℕ) : ∀ᵐ ω ∂P, ∀ᶠ n in atTop,
        |d.readExt f n ω - (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))| < 1 / ((j : ℝ)+1) := by
      let ε : ℝ := 1 / ((j : ℝ)+1)
      have hε : 0 < ε := by positivity
      obtain ⟨r, hr, U, hUm, hUr, hUE, hU⟩ := hE (ε/4) (by positivity)
      filter_upwards [hθ, hbase _ hF.1 hF.2, hbase U hUm hUr] with ω ht hf hU'
      have h1 := Metric.tendsto_nhds.1 ht r hr
      have h2 := Metric.tendsto_nhds.1 hf (ε/2) (by positivity)
      have h3 := Metric.tendsto_nhds.1 hU' (ε/4) (by positivity)
      filter_upwards [h1, h2, h3] with n hn1 hn2 hn3
      exact hbound hUE hU (by simpa only [dist_eq_norm] using hn1)
        (by simpa only [Real.dist_eq] using hn2) (by simpa only [Real.dist_eq] using hn3)
    filter_upwards [ae_all_iff.2 hEv] with ω hω
    apply Metric.tendsto_nhds.2
    intro ε hε
    obtain ⟨k, hk⟩ := exists_nat_one_div_lt hε
    filter_upwards [hω k] with n hn
    simpa only [Real.dist_eq] using hn.trans hk

lemma ext_envelopes (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    (hMom : ∀ q : ℕ, Integrable (fun ξ => (1 + ‖d.limit ξ‖)^q) (stdPi k))
    (hf : (ParamControl f d.center ∧ Measurable (f d.center) ∧ RegAt (f d.center) d.limit) ∨
      LocalRegAt f d.center d.limit) :
    (Measurable (f d.center) ∧ RegAt (f d.center) d.limit) ∧
    (∀ η > 0, ∃ r > 0, ∃ U : (Fin k → ℝ) → ℝ, Measurable U ∧ RegAt U d.limit ∧
      (∫ ξ, U (d.limit ξ) ∂(stdPi k)) < η ∧
      ∀ θ u, ‖θ - d.center‖ < r → |f θ u - f d.center u| ≤ U u) := by
  rcases hf with ⟨⟨g, C, q, hg0, hg, hC, hdom⟩, hF⟩ | hF
  · refine ⟨hF, fun η hη => ?_⟩
    let B := ∫ ξ, (1 + ‖d.limit ξ‖)^q ∂(stdPi k)
    have hB : 0 ≤ B := integral_nonneg fun _ => by positivity
    let α := η / (C * B + 1)
    have hα : 0 < α := div_pos hη (by positivity)
    have hgsmall : ∀ᶠ θ in 𝓝 d.center, |g θ| < α :=
      hg.abs.eventually_lt continuousAt_const (by simpa only [hg0, abs_zero] using hα)
    obtain ⟨r, hr, hball⟩ := Metric.eventually_nhds_iff.1 (hdom.and hgsmall)
    let U (u : Fin k → ℝ) := α * C * (1 + ‖u‖)^q
    have hU : Continuous U := continuous_const.mul ((continuous_const.add continuous_norm).pow q)
    refine ⟨r, hr, U, hU.measurable, ⟨⟨α * C, q, by positivity, fun u => ?_⟩,
      ae_of_all _ fun _ => hU.continuousAt⟩, ?_, ?_⟩
    · exact le_of_eq (abs_of_nonneg (by unfold U; positivity))
    · change (∫ ξ, (α*C) * (1 + ‖d.limit ξ‖)^q ∂(stdPi k)) < η
      rw [integral_const_mul]
      change α * C * B < η
      have hmul : α * (C * B + 1) = η := div_mul_cancel₀ _ (by positivity)
      linarith [show α * C * B = α * (C * B + 1) - α by ring]
    · intro θ u hθ
      have ⟨hb, hsmall⟩ := hball (show dist θ d.center < r by rwa [dist_eq_norm])
      exact (hb u).trans (by
        unfold U
        rw [mul_assoc]
        exact mul_le_mul_of_nonneg_right ((le_abs_self _).trans hsmall.le) (by positivity))
  · obtain ⟨δ, hδ, C, q, hC, hb⟩ := hF.growth
    have hcenter : Measurable (f d.center) ∧ RegAt (f d.center) d.limit := by
      refine ⟨hF.measurable.comp (measurable_const.prodMk measurable_id),
        ⟨C, q, hC, fun u => hb d.center u (by simpa only [sub_self, norm_zero] using hδ.le)⟩, ?_⟩
      have hc : Continuous fun u : Fin k → ℝ => (d.center, u) :=
        continuous_const.prodMk continuous_id
      filter_upwards [hF.continuous] with ξ hξ
      exact hξ.comp (x := d.limit ξ) hc.continuousAt
    obtain ⟨hU, hT⟩ := cubeOsc_spec d hF hδ ⟨C, q, hC, hb⟩ hMom
    refine ⟨hcenter, fun η hη => ?_⟩
    have hnear : ∀ᶠ r in 𝓝[>] (0 : ℝ), r < δ/3 :=
      nhdsWithin_le_nhds (Iio_mem_nhds (by positivity : 0 < δ/3))
    have hpositive : ∀ᶠ r in 𝓝[>] (0 : ℝ), 0 < r := self_mem_nhdsWithin
    have hsmall := hT.eventually (Iio_mem_nhds hη)
    obtain ⟨r, ⟨hr, hrl⟩, hrs⟩ := ((hpositive.and hnear).and hsmall).exists
    obtain ⟨hc, hPB, hdom⟩ := hU r hr hrl.le
    exact ⟨r, hr, _, hPB.1, ⟨hPB.2, ae_of_all _ fun _ => hc.continuousAt⟩, hrs, hdom⟩

/-- P447b Prop 1.8: states the integrability of the limit rows explicitly for generic TestData. -/
theorem external_test_transfer (hI : RateIdeal I 2) (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    (hMom : ∀ q : ℕ, Integrable (fun ξ => (1 + ‖d.limit ξ‖)^q) (stdPi k))
    (hf : (ParamControl f d.center ∧ Measurable (f d.center) ∧ RegAt (f d.center) d.limit) ∨
      LocalRegAt f d.center d.limit) :
    ((∀ h, Measurable h → RegAt h d.limit → CvI I (fun _ => P) (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ParamCvI I P d.Θ d.center → CvI I (fun _ => P) (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) ∧
    ((∀ h, Measurable h → RegAt h d.limit → ConvergesAS P (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ConvergesAS P d.Θ d.center → ConvergesAS P (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) :=
  let h := ext_envelopes d f hMom hf
  transfer_test_envelopes d hI f h.1 h.2

variable (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

lemma moment_projection_local (he : ExtLocal e) (b : Fin (e.K+1)) :
    e.LocalTest (fun x _ => x.1 b) := by
  let c : (Fin (e.K+1) → ℝ) × (Fin l → ℝ) := ((fun j => e.limit.mstar j), e.center)
  have hc : Continuous (fun x : ((Fin (e.K+1) → ℝ) × (Fin l → ℝ)) × (Fin e.K → ℝ) => x.1.1 b) :=
    (continuous_apply b).comp (continuous_fst.comp continuous_fst)
  refine ⟨hc.measurable, ae_of_all _ fun _ => hc.continuousAt, 1, one_pos,
    1 + |c.1 b|, 0, by positivity, ?_⟩
  intro m u hm
  have hb := (norm_le_pi_norm (m.1-c.1) b).trans ((norm_fst_le (m-c)).trans hm)
  rw [Real.norm_eq_abs] at hb
  simp only [pow_zero, mul_one]
  have h := abs_add_le (m.1 b - c.1 b) (c.1 b)
  rw [sub_add_cancel] at h
  exact h.trans (add_le_add hb le_rfl)

/-- Rate transfer from the off-rank and off-parameter-tail estimate. -/
lemma rate_of_independent_bound (hI : RateIdeal I 2) (hΘ : ParamCvI I P Θ e.center)
    (hR : I fun n => P {ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n})
    (f : e.Test)
    (hb : ∀ ε > 0, ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n ≥ 1,
      P ({ω | ε ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|} \
        ({ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n} ∪ {ω | δ ≤ ‖Θ n ω - e.center‖}))
        ≤ C / (n : ℝ≥0∞)^2) :
    CvI I (fun _ => P) (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f) := by
  intro ε hε
  obtain ⟨δ, hδ, C, hC, hC'⟩ := hb ε hε
  let R (n : ℕ) := {ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n}
  let T (n : ℕ) := {ω | δ ≤ ‖Θ n ω - e.center‖}
  let E (n : ℕ) := {ω | ε ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|}
  have hgood : I (fun n => P (E n \ (R n ∪ T n))) :=
    hI.of_le_div_pow (fun _ => prob_le_one) hC hC'
  refine hI.mono (fun n => ?_) (hI.add (hI.add hR (hΘ δ hδ)) hgood)
  refine (measure_mono (t := (R n ∪ T n) ∪ (E n \ (R n ∪ T n))) ?_).trans
    ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl))
  intro ω hω
  by_cases h : ω ∈ R n ∪ T n
  · exact Or.inl h
  · exact Or.inr ⟨hω, h⟩

lemma moments_of_ext_tests {J : (ℕ → ℝ≥0∞) → Prop} (hJ : RateIdeal J 2) (he : ExtLocal e)
    (h : ∀ f : e.Test, e.LocalTest f → CvI J (fun _ => P)
      (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f)) :
    ExtConclusion e J W Θ := by
  refine ⟨?_, h⟩
  intro b hb
  let j : Fin (e.K+1) := ⟨b, Nat.lt_succ_of_le hb⟩
  let f : e.Test := fun m _ => m.1 j
  have heq : e.expect f = e.limit.mstar b := by simp [ExtSpec.expect, Spec.expect, f, j]
  have hh := (h f (moment_projection_local e he j)).congr_lim heq
  intro ε hε
  refine hJ.mono_eventually (fun _ => prob_le_one) ((eventually_ge_atTop 1).mono fun n hn =>
    measure_mono fun ω hω => ?_) (hh ε hε)
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  have hK : (e.atParam (Θ n ω)).K = e.K := rfl
  simpa only [Set.mem_ofPred_eq, ExtSpec.average, Spec.average, f, j, Finset.sum_const, nsmul_eq_mul,
    Finset.card_univ, Fintype.card_fin, mul_div_cancel_left₀ _ hn', hK] using hω

/-- P447b Prop 1.9(1), rate version with the driven-program rank-failure event. -/
theorem internal_independent_rate (he : ExtLocal e) (hI : RateIdeal I 2)
    (hm : ∀ n, Measurable (Θ n)) (hi : ∀ n, IndepFun (Θ n) (W.weights n) P)
    (hΘ : ParamCvI I P Θ e.center)
    (hR : I fun n => P {ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n}) :
    ExtConclusion e I W Θ :=
  moments_of_ext_tests e W Θ hI he fun f hf =>
    rate_of_independent_bound e W Θ hI hΘ hR f (independent_off_rank e W Θ he hm hi f hf)

/-- Insert the stage's external parameter as a continuous function of earlier moments. -/
def ExtSpec.internalize (H : (k : ℕ) → (Fin k → ℝ) → Fin l → ℝ) : Spec M :=
  { e.limit with φ := fun a m => e.φ a (m, H a m), ψ := fun a m => e.ψ a (m, H a m) }

lemma internalize_local (he : ExtLocal e) (H : (k : ℕ) → (Fin k → ℝ) → Fin l → ℝ)
    (hm : ∀ a, Measurable (H a))
    (hH : ∀ a ≤ e.K, ContinuousAt (H a) (fun b => e.limit.mstar b) ∧
      H a (fun b => e.limit.mstar b) = e.center) :
    ClassALoc (e.internalize H) ∧
    ∀ k ≤ e.K, (e.internalize H).star k = e.limit.star k ∧ (e.internalize H).row k = e.limit.row k := by
  let p := e.limit
  let q := e.internalize H
  have hφ (k a : ℕ) (ha : a ≤ k) (haK : a ≤ e.K) (v : Fin a → ℝ) :
      q.φ a (fun b => pg (p.star k) 4 b b) v = p.φ a (fun b => pg (p.star k) 4 b b) v := by
    have hm : (fun b : Fin a => pg (p.star k) 4 b b) = fun b : Fin a => p.mstar b :=
      funext fun b => pg_star4_eq p.mat p.tr p.σ p.φ p.ψ (b.isLt.trans_le ha)
    rw [hm]
    exact congrArg (fun θ => e.φ a ((fun b => p.mstar b), θ) v) (hH a haK).2
  have hψ (k a : ℕ) (ha : a ≤ k) (haK : a ≤ e.K) (v : Fin a → ℝ) :
      q.ψ a (fun b => pg (p.star k) 4 b b) v = p.ψ a (fun b => pg (p.star k) 4 b b) v := by
    have hm : (fun b : Fin a => pg (p.star k) 4 b b) = fun b : Fin a => p.mstar b :=
      funext fun b => pg_star4_eq p.mat p.tr p.σ p.φ p.ψ (b.isLt.trans_le ha)
    rw [hm]
    exact congrArg (fun θ => e.ψ a ((fun b => p.mstar b), θ) v) (hH a haK).2
  have hs (k : ℕ) (hk : k ≤ e.K) : q.star k = p.star k :=
    thetaStarG_congr_at e.mat e.tr e.σ e.K k fun a ha v =>
      ⟨(hφ a a le_rfl (ha.le.trans hk) v).symm, (hψ a a le_rfl (ha.le.trans hk) v).symm⟩
  have hz (k : ℕ) (hk : k ≤ e.K) : q.row k = p.row k := by
    change zG e.mat e.tr e.σ q.φ k (q.star k) = p.row k
    rw [hs k hk]
    exact zG_congr_phi e.mat e.tr e.σ _ fun a ha v => hφ k a ha.le (ha.le.trans hk) v
  have hmstar (a : ℕ) (ha : a ≤ e.K) : q.mstar a = p.mstar a := by
    change (∫ ξ, q.ψ a (fun b => pg (q.star a) 4 b b) (q.row a ξ) ∂(stdPi a)) =
      ∫ ξ, p.ψ a (fun b => pg (p.star a) 4 b b) (p.row a ξ) ∂(stdPi a)
    rw [hs a ha, hz a ha]
    exact integral_congr_ae (Eventually.of_forall fun ξ => hψ a a le_rfl ha _)
  let lift (a : ℕ) (x : (Fin a → ℝ) × (Fin a → ℝ)) := ((x.1, H a x.1), x.2)
  have hLift (a : ℕ) : Measurable (lift a) :=
    (measurable_fst.prodMk ((hm a).comp measurable_fst)).prodMk measurable_snd
  have hStack {a : ℕ} {f : (Fin a → ℝ) × (Fin l → ℝ) → (Fin a → ℝ) → ℝ}
      (hf : Measurable (Function.uncurry f)) :
      Measurable (stacked (fun m u => f (m, H a m) u)) := by
    let split (v : Fin (a+a) → ℝ) :=
      ((fun b : Fin a => v (Fin.castAdd a b)), (fun b : Fin a => v (Fin.natAdd a b)))
    have hS : Measurable split :=
      (measurable_pi_iff.2 fun b => measurable_pi_apply (Fin.castAdd a b)).prodMk
        (measurable_pi_iff.2 fun b => measurable_pi_apply (Fin.natAdd a b))
    change Measurable ((Function.uncurry f ∘ lift a) ∘ split)
    exact (hf.comp (hLift a)).comp hS
  have hLocal {a : ℕ} (ha : a ≤ e.K) {f : (Fin a → ℝ) × (Fin l → ℝ) → (Fin a → ℝ) → ℝ}
      (hf : LocalRegAt f ((fun b => p.mstar b), e.center) (p.row a)) :
      LocalRegAt (fun m u => f (m, H a m) u) (fun b => q.mstar b) (q.row a) := by
    have heq : (fun b : Fin a => q.mstar b) = fun b : Fin a => p.mstar b :=
      funext fun b => hmstar b (b.isLt.le.trans ha)
    rw [heq, hz a ha]
    let c (b : Fin a) := p.mstar b
    obtain ⟨δ, hδ, C, r, hC, hg⟩ := hf.growth
    obtain ⟨ρ, hρ, hball⟩ := Metric.continuousAt_iff.1 (hH a ha).1 δ hδ
    refine ⟨hf.measurable.comp (hLift a), ?_, min δ (ρ/2), lt_min hδ (by positivity), C, r, hC, ?_⟩
    · filter_upwards [hf.continuous] with ξ hξ
      have hc : ContinuousAt (lift a) (c, p.row a ξ) :=
        (continuous_fst.continuousAt.prodMk ((hH a ha).1.comp (x := (c, p.row a ξ))
          continuous_fst.continuousAt)).prodMk continuous_snd.continuousAt
      have hcenter : lift a (c, p.row a ξ) = ((c, e.center), p.row a ξ) := by
        simp only [lift, show H a c = e.center from (hH a ha).2]
      have hξ' : ContinuousAt (Function.uncurry f) (lift a (c, p.row a ξ)) := by
        rw [hcenter]
        exact hξ
      exact hξ'.comp hc
    · intro m u hmu
      have hnear : dist m c < ρ := by rw [dist_eq_norm]; linarith [hmu.trans (min_le_right _ _)]
      apply hg
      refine norm_prod_le_iff.2 ⟨hmu.trans (min_le_left _ _), ?_⟩
      change ‖H a m - e.center‖ ≤ δ
      have hh := hball hnear
      rw [(hH a ha).2, dist_eq_norm] at hh
      exact hh.le
  exact ⟨⟨fun a _ => hStack (he.measPhi a), fun a _ => hStack (he.measPsi a),
    fun a ha => hLocal ha.le (he.inputs a ha), fun a ha => hLocal ha (he.moments a ha)⟩,
    fun k hk => ⟨hs k hk, hz k hk⟩⟩

/-- P447b Prop 1.9(2), one Borel parameter function per stage with the same frozen center. -/
theorem internal_moments_rate (he : ExtLocal e) (hI : RateIdeal I 2)
    (H : (k : ℕ) → (Fin k → ℝ) → Fin l → ℝ) (hm : ∀ a, Measurable (H a))
    (hH : ∀ a ≤ e.K, ContinuousAt (H a) (fun b => e.limit.mstar b) ∧
      H a (fun b => e.limit.mstar b) = e.center)
    (hR : (e.internalize H).rank I) :
    LocalConclusion (e.internalize H) I :=
  local_master_rate _ hI (internalize_local e he H hm hH).1 hR

#print axioms external_test_transfer
#print axioms internal_independent_rate
#print axioms internal_moments_rate

end TensorEngine.Programs.GenX.ParamControlled
