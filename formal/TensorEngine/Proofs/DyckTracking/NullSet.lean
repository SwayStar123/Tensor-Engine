/- P485 §6, P484 §11.4: a gate that vanishes almost everywhere at each scalar vector of a ball vanishes off one common
null set, so an inactive step fits exactly zero at the empirical scalars. -/
import TensorEngine.Proofs.DyckTracking.Avoid

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

/-- A jointly measurable family continuous in its parameter on `B`, null for each parameter of `B`, vanishes at every
parameter of `B` off one null set: that of a countable dense subset. -/
lemma common_null {α β : Type*} [MeasurableSpace α] [MeasurableSpace β] [TopologicalSpace β] [SecondCountableTopology β]
    {μ : Measure α} {g : α → β → ℝ} {B : Set β} (hm : Measurable (Function.uncurry g))
    (hc : ∀ u, ContinuousOn (g u) B) (h0 : ∀ η ∈ B, (g · η) =ᵐ[μ] 0) :
    ∃ D : Set β, D.Countable ∧ D ⊆ B ∧ MeasurableSet {u | ∃ η ∈ D, g u η ≠ 0} ∧ μ {u | ∃ η ∈ D, g u η ≠ 0} = 0 ∧
      ∀ u, (∀ η ∈ D, g u η = 0) → ∀ η ∈ B, g u η = 0 := by
  obtain ⟨s, hs, hd⟩ := TopologicalSpace.exists_countable_dense B
  have hD : (Subtype.val '' s).Countable := hs.image _
  have hU : {u | ∃ η ∈ Subtype.val '' s, g u η ≠ 0} = ⋃ η ∈ Subtype.val '' s, {u | g u η ≠ 0} := by
    ext u
    simp
  refine ⟨Subtype.val '' s, hD, Subtype.coe_image_subset B s, ?_, ?_, fun u hu η hη => ?_⟩
  · rw [hU]
    exact MeasurableSet.biUnion hD fun η _ =>
      (hm.comp (measurable_id.prodMk measurable_const)) (MeasurableSet.singleton 0).compl
  · rw [hU, measure_biUnion_null_iff hD]
    rintro _ ⟨η, hη, rfl⟩
    simpa using ae_iff.mp (h0 η η.2)
  · have hf : Continuous fun η : B => g u η := continuousOn_iff_continuous_domRestrict.mp (hc u)
    exact congrFun (hf.ext_on hd continuous_const fun η hη => hu η ⟨η, hη, rfl⟩) ⟨η, hη⟩

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ} {R : WithTop ℝ} {U : Usage C M L}
  {N : ι → PosProfile C} {r : ι → ℝ}

/-- An inactivity radius for each profile of a family: at a zero pivot the gate vanishes almost everywhere at every
scalar vector within `r` of the population one. -/
structure InactiveRadius (U : Usage C M L) (K : ℕ) (N : ι → PosProfile C) (r : ι → ℝ) : Prop where
  pos : ∀ i, 0 < r i ∧ r i ≤ 1
  dead : ∀ i, ∀ k < K, pivot U (N i) k = 0 → ∀ θ ∈ Metric.closedBall (thetaStar U (N i) k) (r i),
    (fun u => gate U k u θ) =ᵐ[lawAt U (N i) k] 0

/-- Without scalars every profile has radius one: the only scalar vector is the population one. -/
lemma InactiveRadius.zero {U : Usage C M 0} (h : Admissible U K) (N : ι → PosProfile C) :
    InactiveRadius U K N fun _ => 1 :=
  ⟨fun _ => ⟨one_pos, le_rfl⟩, fun i k hk hz θ _ => by
    rw [Subsingleton.elim θ (thetaStar U (N i) k)]
    exact gate_ae_zero_of h.simple h.borel (h.growth (N i)) hk hz⟩

/-- On a profile with an inactivity radius, the input-class null function of a dead step exists for every scalar
record of that radius. -/
theorem DeadNull.of_inactive (h : Admissible U K) (hI : InactiveRadius U K N r) {i : Region U K R} {ix : ι}
    (hix : i.val = N ix) {ε : ℝ} (hε : ε ≤ r ix) : DeadNull U K R ε i := by
  intro k hk hz
  obtain ⟨hr0, hr1⟩ := hI.pos ix
  have hdead : ∀ θ ∈ Metric.closedBall (thetaStar U i.val k) (r ix),
      (fun u => gate U k u θ) =ᵐ[laws U K R k i] 0 := by
    have := hI.dead ix k hk
    rw [← hix] at this
    exact this hz
  obtain ⟨Γ, A, d, e, hT⟩ := h.gate_jet k hk
  have hJ := hT (thetaStar U i.val k) (r ix) hr0 hr1
  have hm : Measurable (Function.uncurry (gate U k)) := by
    have := hJ.meas (base L)
    simp only [fun z : Row k × Row L => congrFun (hJ.at_base z.1) z.2] at this
    exact this
  obtain ⟨D, hDc, hDB, hSm, hS0, hD0⟩ := common_null (μ := laws U K R k i) hm (fun u => hJ.continuousOn hr0 u) hdead
  set S := {u : Row k | ∃ η ∈ D, gate U k u η ≠ 0}
  refine ⟨S.indicator 1, measurable_one.indicator hSm, fun u v huv => ?_, ?_, fun e hr hZ j hj => ?_⟩
  · have hiff : u ∈ S ↔ v ∈ S := by
      simp only [S, Set.mem_setOf_eq, gate_reads U k _ u v huv]
    simp [Set.indicator_apply, hiff]
  · exact (measure_eq_zero_iff_ae_notMem.mp hS0).mono fun u hu => by simp [hu]
  · have hS : rows (⟨i, e⟩ : Sample U K R k) j ∉ S := fun hs => by simpa [hs] using hZ j hj
    have hD : ∀ η ∈ D, gate U k (rows (⟨i, e⟩ : Sample U K R k) j) η = 0 := fun η hη =>
      by_contra fun hx => hS ⟨η, hη, hx⟩
    rw [gate_visible U k _ (θ' := fun ℓ => if U.skeleton.time ℓ ≤ k then thetaHat (⟨i, e⟩ : Sample U K R k) ℓ
      else thetaStar U i.val k ℓ) fun ℓ hℓ => by simp [hℓ]]
    refine hD0 _ hD _ (Metric.mem_closedBall.mpr ((dist_pi_le_iff hr0.le).mpr fun ℓ => ?_))
    by_cases hℓ : U.skeleton.time ℓ ≤ k
    · simpa [hℓ, Real.dist_eq, θerr] using (hr ℓ hℓ).trans hε
    · simp [hℓ, hr0.le]

/-- At an inactive step the fitted scale and slope are exactly zero, off the failures of the earlier steps' records and
of the scalar record at the step itself. -/
theorem dead_zero_of_inactive {tt : ℕ → ℕ} {ε : ℝ} (h : Admissible U K) (htt : ∀ j < K, Link U j (tt j))
    (hb : BoundedSteps U K R) (hI : InactiveRadius U K N r) {i : Region U K R} {ix : ι} (hix : i.val = N ix)
    (hε : ε ≤ r ix) (hk : k < K) (hz : pivot U i.val k = 0) (t : ℕ) :
    seedLaw i k {e | ¬ (scaleHat (⟨i, e⟩ : Sample U K R k) = 0 ∧ slopeHat (⟨i, e⟩ : Sample U K R k) t = 0)} ≤
      2 ^ k * ∑ j ∈ range k, StepFail tt ε i j + seedLaw i k {e | ¬ ThetaRecord ε (⟨i, e⟩ : Sample U K R k)} :=
  dead_zero h htt hb i (DeadNull.of_inactive h hI hix hε) hk hz t

end TensorEngine.DyckTracking
