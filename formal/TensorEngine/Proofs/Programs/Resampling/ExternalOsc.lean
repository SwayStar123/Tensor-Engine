/- Continuous envelopes for the oscillation of an external test near its limiting parameter. -/
import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
import TensorEngine.Proofs.Programs.NonSmooth.Osc
import TensorEngine.Proofs.Programs.NonSmooth.PB
import TensorEngine.Proofs.Programs.Resampling.ClampExecution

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

/-- Parameter control at Θ₀ with a polynomial row envelope. -/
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

set_option maxHeartbeats 1000000 in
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

set_option maxHeartbeats 1000000 in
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

end TensorEngine.Programs.GenX.ParamControlled
