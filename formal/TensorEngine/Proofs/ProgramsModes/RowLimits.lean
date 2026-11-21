import Mathlib.MeasureTheory.Function.LpSeminorm.LpNorm
import TensorEngine.Proofs.ProgramsModes.Dist
import TensorEngine.Proofs.ProgramsModes.WidthConditioning

open MeasureTheory Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsModes

open Rate

/-- The finite row array and the seed of one limiting row, with their sampling laws. -/
structure RowModel (A : ℕ → Type) [∀ m, MeasurableSpace (A m)] (Ξ : Type) [MeasurableSpace Ξ]
    (width : ℕ → ℕ) (d : ℕ) where
  law : ∀ m, Measure (A m)
  row : ∀ m, A m → Fin (width m) → Fin d → ℝ
  noise : Measure Ξ
  limitRow : Ξ → Fin d → ℝ
  law_prob : ∀ m, IsProbabilityMeasure (law m)
  noise_prob : IsProbabilityMeasure noise

namespace RowModel

universe u

variable {A : ℕ → Type} [∀ m, MeasurableSpace (A m)] {Ξ : Type} [MeasurableSpace Ξ]
  {width : ℕ → ℕ} {d : ℕ} (D : RowModel A Ξ width d)

def average (f : (Fin d → ℝ) → ℝ) (m : ℕ) (a : A m) : ℝ :=
  (∑ i, f (D.row m a i)) / width m

def expectation (f : (Fin d → ℝ) → ℝ) : ℝ := ∫ ξ, f (D.limitRow ξ) ∂D.noise

def ForPL (Q : ((Fin d → ℝ) → ℝ) → Prop) : Prop :=
  ∀ (f : (Fin d → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → Q f

/-- Sampling without replacement from the executed array, compared with independent limit seeds. -/
def SampleLimit {r : ℕ} (F : (Fin r → Fin d → ℝ) → ℝ) : Prop :=
  ∀ ε > 0, ∀ᶠ m in atTop, ∀ β : Fin r ↪ Fin (width m),
    |∫ a, F (fun i => D.row m a (β i)) ∂D.law m -
      ∫ ξ, F (fun i => D.limitRow (ξ i)) ∂Measure.pi (fun _ : Fin r => D.noise)| < ε

def SingleMean (f : (Fin d → ℝ) → ℝ) : Prop :=
  (∀ m (i : Fin (width m)),
    Integrable (fun a => f (D.row m a i)) (D.law m) ∧
      (∫ a, f (D.row m a i) ∂D.law m) = ∫ a, D.average f m a ∂D.law m) ∧
    ∀ ε > 0, ∀ᶠ m in atTop, ∀ i : Fin (width m),
      |∫ a, f (D.row m a i) ∂D.law m - D.expectation f| < ε

def IntegrableRows : Prop :=
  ForPL fun f => ∀ m (i : Fin (width m)), Integrable (fun a => f (D.row m a i)) (D.law m)

def PowerMeans : Prop :=
  ForPL fun f => ∀ r : ℕ, 1 ≤ r → MeanPower D.law (D.average f) (D.expectation f) r

def RealPowerMeans : Prop :=
  ForPL fun f => ∀ r : ℝ, 1 ≤ r →
    let Y := fun m (a : A m) => D.average f m a - D.expectation f
    (∀ᶠ m in atTop, MemLp (Y m) (ENNReal.ofReal r) (D.law m)) ∧
      Tendsto (fun m => lpNorm (Y m) (ENNReal.ofReal r) (D.law m)) atTop (𝓝 0)

def CompleteAverages : Prop :=
  ForPL fun f => CvI InvSqRate D.law (D.average f) (D.expectation f)

structure SymmetricRows : Prop where
  measurable_row : ∀ m, Measurable (D.row m)
  measurable_limit : Measurable D.limitRow
  integrable_limit : ForPL fun f => Integrable (f ∘ D.limitRow) D.noise
  exchangeable : ∀ m, Blocks.Exchangeable ((D.law m).map (D.row m))

/-- P71's mean and TP3's sampling conclusions along a diverging width sequence. -/
structure MeanModes : Prop where
  exchangeable : ∀ m, Blocks.Exchangeable ((D.law m).map (D.row m))
  integrable_limit : ForPL fun f => Integrable (f ∘ D.limitRow) D.noise
  averages : D.PowerMeans
  averages_real : D.RealPowerMeans
  mean : ForPL D.SingleMean
  conditionalL1 : ForPL fun f => ∀ {Ω : Type u} [mΩ : MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (W : ∀ m, Ω → A m), (∀ m, MeasurePreserving (W m) P (D.law m)) →
    ∀ B : ℕ → MeasurableSpace Ω, (∀ m, B m ≤ mΩ) →
      Tendsto (fun m => ∫ ω, |condExp (B m) P (D.average f m ∘ W m) ω - D.expectation f| ∂P)
        atTop (𝓝 0)
  distinct : ∀ r (F : BoundedContinuousFunction (Fin r → Fin d → ℝ) ℝ), D.SampleLimit F

/-- The inverse-square rate also controls moving conditional means almost surely. -/
structure Modes : Prop extends MeanModes.{u} D where
  conditionalAS : ForPL fun f => ∀ {Ω : Type u} [mΩ : MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (W : ∀ m, Ω → A m), (∀ m, MeasurePreserving (W m) P (D.law m)) →
    ∀ B : ℕ → MeasurableSpace Ω, (∀ m, B m ≤ mΩ) →
      ∀ᵐ ω ∂P, Tendsto (fun m => condExp (B m) P (D.average f m ∘ W m) ω) atTop (𝓝 (D.expectation f))

theorem measurable_average {f : (Fin d → ℝ) → ℝ} (hf : Measurable f) (m : ℕ) (hrow : Measurable (D.row m)) :
    Measurable (D.average f m) :=
  (Finset.measurable_sum _ fun i _ => hf.comp ((measurable_pi_apply i).comp hrow)).div_const _

/-- On probability marginals the ceiling moment bounds the norm at every finite real exponent. -/
theorem realMean_of_powerMeans (hrow : ∀ m, Measurable (D.row m)) (hm : D.PowerMeans) : D.RealPowerMeans := by
  intro f L p hf r hr
  let Y := fun m (a : A m) => D.average f m a - D.expectation f
  let q := ⌈r⌉₊
  have hq : 1 ≤ q := Nat.one_le_ceil_iff.mpr (zero_lt_one.trans_le hr)
  have hq0 : 0 < (q : ℝ) := Nat.cast_pos.mpr (by omega)
  have hqE : (q : ℝ≥0∞) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hrq : ENNReal.ofReal r ≤ q := by
    simpa only [ENNReal.ofReal_natCast] using ENNReal.ofReal_le_ofReal (Nat.le_ceil r)
  haveI : ∀ m, IsProbabilityMeasure (D.law m) := D.law_prob
  have hY (m : ℕ) : AEStronglyMeasurable (Y m) (D.law m) :=
    ((D.measurable_average hf.continuous.measurable m (hrow m)).sub measurable_const).aestronglyMeasurable
  obtain ⟨hint, hlim⟩ := hm f L p hf q hq
  have hmem : ∀ᶠ m in atTop, MemLp (Y m) q (D.law m) := by
    filter_upwards [hint] with m hi
    apply (integrable_norm_rpow_iff (hY m) hqE (ENNReal.natCast_ne_top q)).mp
    simpa only [Y, ENNReal.toReal_natCast, Real.norm_eq_abs, Real.rpow_natCast] using hi
  have hroot := (Real.continuous_rpow_const (inv_nonneg.mpr hq0.le)).continuousAt.tendsto.comp hlim
  have hnorm_eq (m : ℕ) : lpNorm (Y m) q (D.law m) =
      (∫ a, |D.average f m a - D.expectation f| ^ q ∂D.law m) ^ (q : ℝ)⁻¹ := by
    rw [lpNorm_eq_integral_norm_rpow_toReal hqE (ENNReal.natCast_ne_top q) (hY m)]
    simp only [Y, ENNReal.toReal_natCast, Real.norm_eq_abs, Real.rpow_natCast]
  have hnorm : Tendsto (fun m => lpNorm (Y m) q (D.law m)) atTop (𝓝 0) := by
    simpa only [hnorm_eq, Function.comp_def, Real.zero_rpow (inv_pos.mpr hq0).ne'] using hroot
  refine ⟨hmem.mono fun m hi => hi.mono_exponent hrq,
    tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hnorm
      (.of_forall fun m => lpNorm_nonneg) ?_⟩
  exact hmem.mono fun m hi => ENNReal.toReal_mono hi.eLpNorm_ne_top
    (eLpNorm_le_eLpNorm_of_exponent_le hrq)

/-- At a single width a transposition identifies each integrable row mean with the empirical mean. -/
theorem row_integral_eq_average (m : ℕ) (i : Fin (width m)) (hrow : Measurable (D.row m))
    (hex : Blocks.Exchangeable ((D.law m).map (D.row m))) {f : (Fin d → ℝ) → ℝ} (hf : Measurable f)
    (hi : ∀ j, Integrable (fun a => f (D.row m a j)) (D.law m)) :
    (∫ a, f (D.row m a i) ∂D.law m) = ∫ a, D.average f m a ∂D.law m := by
  classical
  let μ := (D.law m).map (D.row m)
  have hproj (j : Fin (width m)) : Measurable fun x : Fin (width m) → Fin d → ℝ => f (x j) :=
    hf.comp (measurable_pi_apply j)
  have heq (j : Fin (width m)) :
      (∫ a, f (D.row m a j) ∂D.law m) = ∫ a, f (D.row m a i) ∂D.law m := by
    have hperm : Measurable (fun x : Fin (width m) → Fin d → ℝ => fun k => x (Equiv.swap j i k)) :=
      measurable_pi_iff.2 fun k => measurable_pi_apply _
    have he : (∫ x, f (x j) ∂μ) = ∫ x, f (x i) ∂μ := by
      calc
        _ = ∫ x, f (x i) ∂(μ.map (fun x k => x (Equiv.swap j i k))) := by
          rw [integral_map hperm.aemeasurable (hproj i).aestronglyMeasurable]
          simp only [Equiv.swap_apply_right]
        _ = _ := congrArg (fun ν => ∫ x, f (x i) ∂ν) (hex (Equiv.swap j i))
    simpa only [μ, integral_map hrow.aemeasurable (hproj j).aestronglyMeasurable,
      integral_map hrow.aemeasurable (hproj i).aestronglyMeasurable] using he
  simp only [average]
  rw [integral_div, integral_finsetSum _ fun j _ => hi j, sum_congr rfl fun j _ => heq j,
    sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr (Fin.pos i).ne')]

/-- TP3 [X:34-37] combines the finite-width identity with convergence in first mean. -/
theorem singleMean_of_exchangeable (h : D.SymmetricRows) (hi : D.IntegrableRows) (hm : D.PowerMeans) :
    ForPL D.SingleMean := by
  intro f L p hf
  haveI : ∀ m, IsProbabilityMeasure (D.law m) := D.law_prob
  have hint := hi f L p hf
  have heq (m : ℕ) (i : Fin (width m)) :
      (∫ a, f (D.row m a i) ∂D.law m) = ∫ a, D.average f m a ∂D.law m :=
    D.row_integral_eq_average m i (h.measurable_row m) (h.exchangeable m) hf.continuous.measurable (hint m)
  refine ⟨fun m i => ⟨hint m i, heq m i⟩, ?_⟩
  intro ε hε
  have hlim := (hm f L p hf 1 le_rfl).2
  simp only [pow_one] at hlim
  filter_upwards [(tendsto_order.1 hlim).2 ε hε] with m hεm i
  have hav : Integrable (D.average f m) (D.law m) :=
    (integrable_finsetSum _ fun j _ => hint m j).div_const _
  have hsub : (∫ a, D.average f m a - D.expectation f ∂D.law m) =
      (∫ a, D.average f m a ∂D.law m) - D.expectation f := by
    rw [integral_sub hav (integrable_const _)]
    simp
  rw [heq m i, ← hsub]
  exact abs_integral_le_integral_abs.trans_lt hεm

/-- The collision estimate transfers products of empirical means to distinct rows (TP3 [X:118-142]). -/
theorem sampleLimit_products (hw : Tendsto width atTop atTop) (h : D.SymmetricRows) (hm : D.PowerMeans)
    {r : ℕ} (G : BoundedContinuousFunction (Fin r → Fin d → ℝ) ℝ) (hG : G ∈ prodTests r d) :
    D.SampleLimit G := by
  sorry

/-- Uniform first moments control tightness along every subsequence of injective row selections. -/
theorem tight_selected_rows (h : D.SymmetricRows) (hmean : ForPL D.SingleMean) {r : ℕ}
    (s : ℕ → ℕ) (hs : StrictMono s) (β : ∀ j, Fin r ↪ Fin (width (s j))) :
    IsTightMeasureSet {((D.law (s j)).map (fun a i => D.row (s j) a (β j i))) | j} := by
  classical
  haveI : ∀ m, IsProbabilityMeasure (D.law m) := D.law_prob
  let X (j : ℕ) (a : A (s j)) (i : Fin r) := D.row (s j) a (β j i)
  have hX (j : ℕ) : Measurable (X j) :=
    measurable_pi_iff.2 fun i => (measurable_pi_apply (β j i)).comp (h.measurable_row (s j))
  -- The norm is a degree-zero test, so its selected-row means are eventually bounded.
  let f := fun u : Fin d → ℝ => ‖u‖
  have hf : Limits.PseudoLipschitz f 1 0 := fun u v => by
    simpa [f] using abs_norm_sub_norm_le u v
  obtain ⟨hint, hlim⟩ := hmean f 1 0 hf
  let B := D.expectation f + 1
  have htail : ∀ᶠ j in atTop, ∀ (i : Fin r) (R : ℝ), 0 < R →
      D.law (s j) {a | R < ‖X j a i‖} ≤ ENNReal.ofReal (B / R) := by
    filter_upwards [hs.tendsto_atTop.eventually (hlim 1 one_pos)] with j hj i R hR
    have hB : (∫ a, ‖X j a i‖ ∂D.law (s j)) ≤ B :=
      (sub_lt_iff_lt_add'.mp (abs_lt.mp (hj (β j i))).2).le
    -- Markov's inequality uses integrability at the selected index.
    calc
      D.law (s j) {a | R < ‖X j a i‖} ≤ D.law (s j) {a | R ≤ ‖X j a i‖} :=
        measure_mono fun a (ha : R < ‖X j a i‖) => ha.le
      _ ≤ ENNReal.ofReal ((∫ a, ‖X j a i‖ ∂D.law (s j)) / R) :=
        Programs.Univ.meas_ge_le_ofReal_integral (hint (s j) (β j i)).1 (fun a => norm_nonneg _) hR
      _ ≤ _ := ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right hB hR.le)
  -- The limsup criterion absorbs the finite prefix of the sequence of laws.
  refine isTightMeasureSet_range_of_tendsto_limsup_measure_norm_gt
    (μ := fun j => (D.law (s j)).map (X j)) ?_
  have hdiv : Tendsto (fun R : ℝ => B / R) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_id
  have hzero : Tendsto (fun R : ℝ => ENNReal.ofReal (B / R)) atTop (𝓝 0) := by
    simpa only [ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal hdiv
  have hup : Tendsto (fun R : ℝ => (r : ℝ≥0∞) * ENNReal.ofReal (B / R)) atTop (𝓝 0) := by
    simpa only [mul_zero] using ENNReal.Tendsto.const_mul hzero (Or.inr (ENNReal.natCast_ne_top r))
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hup
    (Eventually.of_forall fun _ => zero_le) ((eventually_gt_atTop 0).mono fun R hR => ?_)
  refine limsup_le_of_le (by isBoundedDefault) (htail.mono fun j hj => ?_)
  change ((D.law (s j)).map (X j)) {x | R < ‖x‖} ≤ _
  rw [Measure.map_apply (hX j) (measurableSet_lt measurable_const measurable_norm)]
  -- The tuple tail lies in the union of its row tails, which is empty when r = 0.
  calc
    D.law (s j) ((X j) ⁻¹' {x | R < ‖x‖}) ≤ D.law (s j) (⋃ i, {a | R < ‖X j a i‖}) := by
      refine measure_mono fun a ha => ?_
      by_contra hnone
      simp only [Set.mem_iUnion, Set.mem_ofPred_eq, not_exists, not_lt] at hnone
      exact absurd ha (not_lt.2 ((pi_norm_le_iff_of_nonneg hR.le).2 hnone))
    _ ≤ ∑ i, D.law (s j) {a | R < ‖X j a i‖} := measure_iUnion_fintype_le _ _
    _ ≤ ∑ _i : Fin r, ENNReal.ofReal (B / R) := sum_le_sum fun i _ => hj i R hR
    _ = _ := by simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- Tightness and the separating product algebra give bounded continuous tests (TP3 [X:103-116]). -/
theorem sampleLimit_of_products (h : D.SymmetricRows) (hmean : ForPL D.SingleMean) {r : ℕ}
    (hp : ∀ G ∈ prodTests r d, D.SampleLimit G) (F : BoundedContinuousFunction (Fin r → Fin d → ℝ) ℝ) :
    D.SampleLimit F := by
  sorry

/-- Conditional contraction and exchangeable sampling use only the marginal mean estimates. -/
theorem meanModes_of_estimates (hw : Tendsto width atTop atTop) (h : D.SymmetricRows)
    (hi : D.IntegrableRows) (hm : D.PowerMeans) : D.MeanModes := by
  have hmean := D.singleMean_of_exchangeable h hi hm
  refine ⟨h.exchangeable, h.integrable_limit, hm, D.realMean_of_powerMeans h.measurable_row hm, hmean, ?_, fun r F =>
    D.sampleLimit_of_products h hmean (fun G hG => D.sampleLimit_products hw h hm G hG) F⟩
  intro f L p hf Ω mΩ P hP W hW B hB
  exact condMean_l1_of_meanPower (fun m => D.measurable_average hf.continuous.measurable m (h.measurable_row m))
    (hm f L p hf 1 le_rfl) hW hB

/-- P68's inverse-square estimate adds the moving-field a.s. clause of TP3 [X:24]. -/
theorem modes_of_estimates (hw : Tendsto width atTop atTop) (h : D.SymmetricRows)
    (hi : D.IntegrableRows) (hm : D.PowerMeans) (hc : D.CompleteAverages) : D.Modes := by
  haveI : ∀ m, IsProbabilityMeasure (D.law m) := D.law_prob
  refine ⟨D.meanModes_of_estimates hw h hi hm, ?_⟩
  intro f L p hf Ω mΩ P hP W hW B hB
  exact (conditional_modes_of_invSq (fun m => D.measurable_average hf.continuous.measurable m (h.measurable_row m))
    (hm f L p hf 1 le_rfl) (hm f L p hf 4 (by norm_num)) (hc f L p hf) hW hB).2

#print axioms realMean_of_powerMeans
#print axioms singleMean_of_exchangeable

end RowModel
end TensorEngine.ProgramsModes
