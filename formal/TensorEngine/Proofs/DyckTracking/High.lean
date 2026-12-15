/- Samples of a profile in the Dyck region: class widths, floor scales, and empirical and population averages. -/
import TensorEngine.Proofs.DyckTracking.Uniform

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : WithTop ℝ} {U : Usage C M 0} {rd : PosProfile C → ℝ}

abbrev StageSeed (i : Region U K R) (k : ℕ) := Fin (Width i.val) → Row k

structure Sample (U : Usage C M 0) (K : ℕ) (R : WithTop ℝ) (k : ℕ) where
  i : Region U K R
  e : StageSeed i k

abbrev width (i : Region U K R) (c : C) := i.val.val c
abbrev least (i : Region U K R) := minDim i.val.val

def floorScale (i : Region U K R) (c : C) := √((least i : ℝ) / width i c)

omit [DecidableEq C] in
lemma least_pos (i : Region U K R) : 0 < least i := minDim_pos i.val.property

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma width_pos (i : Region U K R) (c) : 0 < (width i c : ℝ) := Nat.cast_pos.mpr (i.val.property c)

omit [DecidableEq C] in
lemma floor_pos (i : Region U K R) (c) : 0 < floorScale i c :=
  sqrt_pos.mpr (div_pos (Nat.cast_pos.mpr (least_pos i)) (width_pos i c))

omit [DecidableEq C] in
lemma floor_le (i : Region U K R) (c) : floorScale i c ≤ 1 :=
  sqrt_le_one.mpr ((div_le_one (width_pos i c)).mpr (Nat.cast_le.mpr (minDim_le _ _)))

abbrev seedLaw (i : Region U K R) (k : ℕ) := Limits.weightLaw (Width i.val) k

def Sample.prev (x : Sample U K R (k+1)) : Sample U K R k := ⟨x.i,initCol x.e⟩

abbrev rows (x : Sample U K R k) : Fin (Width x.i.val) → Row k :=
  U.skeleton.resampled .input x.i.val x.e

lemma rows_meas (h : Admissible U K rd) (hk : k ≤ K) (i : Region U K R) :
    Measurable (U.skeleton.resampled .input i.val (k := k)) :=
  measurable_window_resampled h.borel hk _

def emp (x : Sample U K R k) (c : C) (f : Row k → ℝ) :=
  winAvg (width x.i c) fun j => f (rows x j)

def pop (i : Region U K R) (f : Row k → ℝ) := ∫ u, f u ∂laws U K R k i

omit [Nonempty C] in
/-- A bad set of a longer seed is bounded by the bad prefixes plus the conditional probability of the new column. -/
lemma seedLaw_cond (i : Region U K R) {D : Set (StageSeed i (k+1))} (hD : MeasurableSet D) (G : Set (StageSeed i k))
    {b : ℝ≥0∞} (hG : ∀ e ∈ G, stdPi (Width i.val) {z | snocCol (e,z) ∈ D} ≤ b) :
    seedLaw i (k+1) D ≤ seedLaw i k Gᶜ + b := by
  let T := toMeasurable (seedLaw i k) Gᶜ
  have ht := measurableSet_toMeasurable (seedLaw i k) Gᶜ
  have hh : seedLaw i (k+1) (initCol ⁻¹' T) = seedLaw i k Gᶜ := by
    rw [← Measure.map_apply (measurable_initCol _ _) ht, weightLaw_map_initCol]
    exact measure_toMeasurable _
  refine (measure_mono (show D ⊆ (initCol ⁻¹' T) ∪ (D \ initCol ⁻¹' T) from
    fun e he => or_iff_not_imp_left.mpr fun hn => ⟨he,hn⟩)).trans
    ((measure_union_le _ _).trans (add_le_add hh.le ?_))
  have hd := hD.diff ((measurable_initCol _ _) ht)
  rw [seedLaw, weightLaw_eq_snocCol, Measure.map_apply (measurable_snocCol _ _) hd,
    Measure.prod_apply ((measurable_snocCol _ _) hd)]
  refine (lintegral_mono fun e => ?_).trans_eq (by rw [lintegral_const, measure_univ, mul_one])
  by_cases he : e ∈ T
  · exact (measure_mono_null (fun z hz => hz.2 (by simpa using he)) measure_empty).le.trans bot_le
  · exact (measure_mono fun z hz => hz.1).trans (hG e (by_contra fun hn => he (subset_toMeasurable _ _ hn)))

omit [Nonempty C] in
/-- The seed law of a prefix event pulled back to a longer seed does not grow. -/
lemma seedLaw_initCol_le (i : Region U K R) (T : Set (StageSeed i k)) :
    seedLaw i (k+1) (initCol ⁻¹' T) ≤ seedLaw i k T := by
  refine (measure_mono (Set.preimage_mono (subset_toMeasurable (seedLaw i k) T))).trans ?_
  rw [← Measure.map_apply (measurable_initCol _ _) (measurableSet_toMeasurable _ _), seedLaw,
    weightLaw_map_initCol, measure_toMeasurable]

end TensorEngine.DyckTracking
