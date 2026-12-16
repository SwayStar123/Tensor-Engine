/- P484 Lemma 3.1 (←): on the Dyck region each gate is either null at every centre of the population scalars, in a
neighbourhood, or active at every centre; the first gives a zero pivot, the second a uniform pivot floor. -/
import TensorEngine.Proofs.DyckTracking.Centres
import TensorEngine.Proofs.DyckTracking.Nondegenerate

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical ENNReal

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ} {R : WithTop ℝ} {U : Usage C M L}

abbrev laws (U : Usage C M L) (K : ℕ) (R : WithTop ℝ) (k : ℕ) := lawsAt U (fun i : Region U K R => i.val) k

/-- The gate of step `k` is active at every centre: nonnull against the active Lebesgue measure. -/
def Active (U : Usage C M L) (K : ℕ) (R : WithTop ℝ) (k : ℕ) : Prop :=
  ∀ η ∈ centres U R K k, 0 < actLeb (act U (DyckRegion U K R) k) {u | gate U k u η ≠ 0}

/-- The gate of step `k` vanishes almost everywhere at every scalar vector of an open set around the centres. -/
def Inactive (U : Usage C M L) (K : ℕ) (R : WithTop ℝ) (k : ℕ) : Prop :=
  ∃ O : Set (Row L), IsOpen O ∧ centres U R K k ⊆ O ∧
    ∀ η ∈ O, ∀ᵐ u ∂actLeb (act U (DyckRegion U K R) k), gate U k u η = 0

/-- Every gate of the prefix is inactive or active. -/
def Dich (U : Usage C M L) (K : ℕ) (R : WithTop ℝ) : Prop := ∀ k < K, Inactive U K R k ∨ Active U K R k

/-- Where the gate is inactive the pivot vanishes at every profile of the region. -/
theorem pivot_zero_of_inactive (h : Admissible U K) (hk : k < K) (hd : LiveAgree U (DyckRegion U K R) k)
    (hI : Inactive U K R k) : ∀ n ∈ DyckRegion U K R, pivot U n k = 0 := fun n hn => by
  obtain ⟨O, -, hO, hz⟩ := hI
  rw [h.simple.pivot_eq n hk]
  have hae : ∀ᵐ u ∂lawAt U n k, gate U k u (thetaStar U n k) = 0 :=
    (lawAt_equiv_actLeb h hk.le hd hn).1.ae_le (hz _ (hO (subset_centres hn)))
  exact integral_eq_zero_of_ae (hae.mono fun u hu => by simp [hu])

omit [Fintype C] [Nonempty C] in
lemma Reusable.gate_continuous (h : Reusable U K) (hk : k < K) (u : Row k) : Continuous (gate U k u) := by
  obtain ⟨A, d, e, Γ, hT⟩ := h.gate_jet k hk
  exact continuous_iff_continuousAt.mpr fun η =>
    ((hT η 1 one_pos le_rfl).continuousOn one_pos u).continuousAt (Metric.closedBall_mem_nhds η one_pos)

/-- Where the gate is active the pivot is uniformly positive over the region. -/
theorem pivot_floor_of_active (h : Admissible U K) (hk : k < K) (hd : LiveAgree U (DyckRegion U K R) k)
    {w : Row k → ℝ≥0∞} (hw : Minor (laws U K R k) (act U (DyckRegion U K R) k) w)
    (hB : ∃ B, ∀ i : Region U K R, ‖thetaStar U i.val k‖ ≤ B) (hA : Active U K R k) :
    ∃ δ > 0, ∀ n ∈ DyckRegion U K R, δ ≤ pivot U n k := by
  obtain ⟨g, hg0, hgm, hgi⟩ := exists_pos_lintegral_lt_of_sigmaFinite (actLeb (act U (DyckRegion U K R) k))
    (one_ne_zero : (1 : ℝ≥0∞) ≠ 0)
  set f : Row k → ℝ≥0∞ := fun u => min (w u) (g u) with hf
  set μ := (actLeb (act U (DyckRegion U K R) k)).withDensity f
  have hfm : Measurable f := hw.meas.min (measurable_coe_nnreal_ennreal.comp hgm)
  have hfp (u) : 0 < f u := lt_min (hw.pos u) (by simpa using hg0 u)
  have : IsFiniteMeasure μ := isFiniteMeasure_withDensity
    ((lintegral_mono fun u => min_le_right _ _).trans_lt (hgi.trans ENNReal.one_lt_top)).ne
  have hμw : μ ≤ (actLeb (act U (DyckRegion U K R) k)).withDensity w :=
    withDensity_mono (ae_of_all _ fun u => min_le_left _ _)
  have hac : actLeb (act U (DyckRegion U K R) k) ≪ μ :=
    withDensity_absolutelyContinuous' hfm.aemeasurable (ae_of_all _ fun u => (hfp u).ne')
  obtain ⟨A, p, e, -, hs⟩ := gate_sq h hk
  have hm : Measurable fun z : Row k × Row L => gate U k z.1 z.2 := h.borel.1.1 k hk
  have hmin (η : Row L) : Measurable fun u => min 1 (gate U k u η ^ 2) :=
    measurable_const.min ((hm.comp (measurable_id.prodMk measurable_const)).pow_const 2)
  have hint (η : Row L) : Integrable (fun u => min 1 (gate U k u η ^ 2)) μ :=
    (integrable_const (1 : ℝ)).mono' (hmin η).aestronglyMeasurable
      (ae_of_all _ fun u => by
        rw [Real.norm_eq_abs, abs_of_nonneg (le_min zero_le_one (sq_nonneg _))]
        exact min_le_left _ _)
  obtain ⟨δ, hδ, hfl⟩ := family_floor hm (h.toReusable.gate_continuous hk) μ (centres_compact hB) fun η hη => by
    refine (integral_pos_iff_support_of_nonneg (fun u => le_min zero_le_one (sq_nonneg _)) (hint η)).mpr ?_
    have hsupp : Function.support (fun u => min 1 (gate U k u η ^ 2)) = {u | gate U k u η ≠ 0} := by
      ext u
      refine not_congr ⟨fun h0 => ?_, fun h0 => by simp [h0]⟩
      by_contra hx
      have : 0 < gate U k u η ^ 2 := by positivity
      exact (lt_min one_pos this).ne' h0
    rw [hsupp]
    exact pos_iff_ne_zero.mpr fun h0 => (hA η hη).ne' (hac h0)
  refine ⟨δ, hδ, fun n hn => (hfl _ (subset_centres hn)).trans ?_⟩
  have hpoly : PolyMoments (lawAt U n k) := polynomial_population h.borel (h.growth n) hk.le
  have hI : Integrable (fun u => gate U k u (thetaStar U n k) ^ 2) (lawAt U n k) :=
    hpoly.integrable (hs _).1.aestronglyMeasurable ⟨_, _, (hs _).2⟩
  have hI' : Integrable (fun u => min 1 (gate U k u (thetaStar U n k) ^ 2)) (lawAt U n k) :=
    hI.mono' (hmin _).aestronglyMeasurable (ae_of_all _ fun u => by
      rw [Real.norm_eq_abs, abs_of_nonneg (le_min zero_le_one (sq_nonneg _))]
      exact min_le_right _ _)
  rw [h.simple.pivot_eq n hk]
  exact (integral_mono_measure (hμw.trans (hw.le ⟨n, hn⟩)) (ae_of_all _ fun u => le_min zero_le_one (sq_nonneg _))
    hI').trans (integral_mono hI' hI fun u => min_le_right _ _)

/-- Without scalars every gate is inactive or active. -/
theorem dich_zero {U : Usage C M 0} {K : ℕ} {R : WithTop ℝ} : Dich U K R := fun k _ => by
  by_cases hz : actLeb (act U (DyckRegion U K R) k) {u | gate U k u 0 ≠ 0} = 0
  · refine .inl ⟨Set.univ, isOpen_univ, Set.subset_univ _, fun η _ => ?_⟩
    rw [Subsingleton.elim η 0]
    exact (measure_eq_zero_iff_ae_notMem.mp hz).mono fun u hu => by simpa using hu
  · exact .inr fun η _ => by
      rw [Subsingleton.elim η 0]
      exact pos_iff_ne_zero.mpr hz

end TensorEngine.DyckTracking
