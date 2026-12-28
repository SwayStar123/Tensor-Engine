import TensorEngine.Proofs.BorelFeedback.VarDim.ClassFactor
import TensorEngine.Proofs.DyckTracking.FeedbackWitness
import TensorEngine.Proofs.Programs.Measurable.WitnessLimit

/-! A usage whose gate zero set depends on θ: the gate `u_0 · max (θ - 2) 0` reads the mean square of `u_0`, which is
one at every profile. The gate is inactive around the centres and nonzero above two, so `Dich` holds through the
`Inactive` branch, outside the reach of `dich_of_zero_iff`. -/

open MeasureTheory ProbabilityTheory Set Filter Finset Real
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

/-- A function vanishing on the unit interval forms an absolutely continuous pair with zero. -/
lemma acPair_of_zero_on {f : ℝ → ℝ} (hf : ∀ t ∈ Icc (0 : ℝ) 1, f t = 0) : acPair f fun _ => 0 := by
  refine acPair.of_hasDerivAt ((acPair.const 0).1.congr fun t ht => ?_) ?_
  · rw [Set.uIcc_of_le zero_le_one] at ht
    exact (hf t ht).symm
  have h1 : ∀ᵐ t ∂(volume : Measure ℝ), t ≠ 1 := by simp [ae_iff, measure_singleton]
  filter_upwards [ae_restrict_of_ae h1, ae_restrict_mem measurableSet_Ioc] with t ht1 ht
  refine (hasDerivAt_const t (0 : ℝ)).congr_of_eventuallyEq ?_
  filter_upwards [Ioo_mem_nhds ht.1 (lt_of_le_of_ne ht.2 ht1)] with s hs
  exact hf s (Ioo_subset_Icc_self hs)

section Usage

/-- The mean-square usage, whose transposed use reads the first row coordinate through `max (θ - 2) 0`. -/
def dichProgram : Program Bool 1 1 :=
  { rmsProgram with
    φ := fun k x => if k = 0 then 1 else eg x.1 0 * max ((if h : 1 ≤ k then x.2 ⟨0, h⟩ else 0) - 2) 0 }

def dichUsage : Usage Bool 1 1 where
  skeleton := dichProgram
  reads := rmsUsage.reads
  causal := rmsUsage.causal

lemma dich_gate_zero (u : Row 0) (θ : Row 1) : dichUsage.skeleton.gate 0 u θ = 1 := rfl

lemma dich_gate_one (u : Row 1) (θ : Row 1) : dichUsage.skeleton.gate 1 u θ = eg u 0 * max (θ 0 - 2) 0 := by
  have hm : dichUsage.skeleton.mask (dichUsage.skeleton.inputClass 1) u = u := by
    funext j
    obtain rfl : j = 0 := Subsingleton.elim _ _
    rfl
  simp only [BorelFeedback.VarDim.Program.gate, hm]
  rfl

/-- The scalars below two, where the gate of step one vanishes. -/
def dichDomain : Set (Row 1) := {θ | θ 0 ∈ Set.Iio 2}

lemma isOpen_dichDomain : IsOpen dichDomain :=
  isOpen_Iio.preimage (continuous_apply 0)

lemma measurable_dich_gate : ∀ k < 2, Measurable fun z : Row k × Row 1 => dichUsage.skeleton.gate k z.1 z.2 := by
  intro k hk
  interval_cases k
  · exact measurable_const
  · simp only [dich_gate_one]
    exact ((measurable_eg _ _).comp measurable_fst).mul
      ((((measurable_pi_apply 0).comp measurable_snd).sub_const 2).max measurable_const)

/-- Both gates have polynomial θ-jets on the scalars below two. -/
lemma dich_gate_jet : ∀ k < 2, PolyJet dichDomain (dichUsage.skeleton.gate k) := by
  intro k hk
  interval_cases k
  · have e : dichUsage.skeleton.gate 0 = fun (_ : Row 0) (_ : Row 1) => (1 : ℝ) := by
      funext u θ
      exact dich_gate_zero u θ
    rw [e]
    exact (polyJet_const 1).mono_set (fun _ _ => trivial)
  · have e : dichUsage.skeleton.gate 1 = fun (u : Row 1) (θ : Row 1) => eg u 0 * max (θ 0 - 2) 0 := by
      funext u θ
      exact dich_gate_one u θ
    rw [e]
    refine polyJet_mul (k := 1) (α := fun u => eg u 0) (G := fun s => max (s - 2) 0) (G' := fun _ => 0)
      (T := Set.Iio 2) (B := 0) (measurable_eg _ _) (polyBounded_eg 0)
      ((measurable_id.sub_const 2).max measurable_const) measurable_const
      (fun s hs => by
        rw [max_eq_right (by linarith [Set.mem_Iio.1 hs]), abs_zero]
        exact ⟨le_rfl, le_rfl⟩)
      fun b r hr hT => ?_
    simp only [mul_zero]
    refine acPair_of_zero_on fun t ht => max_eq_right ?_
    have h2 : b + r < 2 := hT (right_mem_Icc.2 (by linarith))
    nlinarith [mul_le_mul_of_nonneg_left ht.2 hr.le]

lemma dich_borel : dichUsage.skeleton.jointBorel 2 :=
  ⟨⟨measurable_dich_gate, borel.1.2⟩, fun _ => trivial⟩

theorem dich_admissible : Admissible dichUsage 2 where
  borel := dich_borel
  reads k hk θ u v h := by
    interval_cases k
    · rfl
    · change dichUsage.skeleton.gate 1 u θ = dichUsage.skeleton.gate 1 v θ
      rw [dich_gate_one, dich_gate_one]
      have := h 0 (by simp [dichUsage, rmsUsage])
      simp [eg, this]
  map_bdd _ _ h := nomatch h
  simple := rms_admissible.simple

/-- The first row coordinate of the population is standard Gaussian, so the moment scalar is one at every profile. -/
lemma dich_thetaStar (n : PosProfile Bool) {k : ℕ} (hk : 1 ≤ k) : thetaStar dichUsage n k 0 = 1 := by
  change (dichUsage.skeleton.pop (moving dichUsage n) k).θ 0 = 1
  rw [windowPopulation_slot_preserved (moving dichUsage n) hk 0 (show dichUsage.skeleton.time 0 ≤ 1 from le_rfl),
    windowPopulation_instruction (P := dichUsage.skeleton) (moving dichUsage n) 0 (k := 1) rfl]
  change ∫ u : Row 1, eg u 0 ^ 2 ∂(dichUsage.skeleton.pop (moving dichUsage n) 1).law = 1
  set p := moving dichUsage n
  have hm : ∀ a, Measurable (dichUsage.skeleton.freeze p a) := fun a => by
    rcases a with _ | a
    · exact measurable_const
    change Measurable fun u : Row (a + 1) =>
      eg (dichUsage.skeleton.mask (dichUsage.skeleton.inputClass (a + 1)) u) 0 *
        max ((dichUsage.skeleton.pop p (a + 1)).θ 0 - 2) 0
    exact ((measurable_eg (a + 1) 0).comp
      (BorelFeedback.VarDim.measurable_mask (P := dichUsage.skeleton) _)).mul_const _
  have hlaw : (dichUsage.skeleton.pop p 1).law =
      limLaw dichUsage.skeleton.mat dichUsage.skeleton.tr p.σ (dichUsage.skeleton.freeze p) 1 1 := by
    rw [pop_law_of_frozen dichUsage.skeleton p (dichUsage.skeleton.freeze p) fun _ _ => rfl]
    refine congrArg (Measure.map · _) (funext fun z => ?_)
    simp only [Programs.Measurable.stepRow, meanStar, retained, Finset.range_zero, filter_empty, sum_empty]
    rfl
  rw [hlaw, integral_limLaw_one hm _ ((measurable_eg _ _).pow_const 2)]
  · have h := variance_of_integral_eq_zero (μ := gaussianReal 0 1) aemeasurable_id integral_id_gaussianReal
    rw [variance_id_gaussianReal] at h
    simpa [eg] using h.symm
  · change (1 * (1 : ℝ)) ^ 2 = 1
    norm_num

/-- Every centre has a scalar at most one, after step zero and at it. -/
lemma dich_centres_subset {R : WithTop ℝ} (j : ℕ) : centres dichUsage 2 R j ⊆ dichDomain := fun θ hθ => by
  have hT : centres dichUsage 2 R j ⊆ {θ : Row 1 | θ 0 ≤ 1} :=
    closure_minimal (by
      rintro _ ⟨n, -, rfl⟩
      rcases Nat.eq_zero_or_pos j with rfl | hj
      · have h0 : thetaStar dichUsage n 0 0 = 0 :=
          windowPopulation_future_zero (moving dichUsage n) 0 Nat.one_pos
        exact h0.le.trans zero_le_one
      · exact (dich_thetaStar n hj).le)
      (isClosed_le (continuous_apply 0) continuous_const)
  show θ 0 < 2
  exact lt_of_le_of_lt (hT hθ) one_lt_two

theorem dich_localJets {R : WithTop ℝ} : LocalJets dichUsage 2 R :=
  ⟨fun k hk => ⟨dichDomain, isOpen_dichDomain.mem_nhdsSet.2 (iUnion₂_subset fun j _ => dich_centres_subset j),
    dich_gate_jet k hk⟩, fun ℓ ψ h => ⟨univ, univ_mem, moment_jet ℓ ψ h⟩⟩

theorem dich_mapsCont {R : WithTop ℝ} : MapsCont dichUsage 2 R := fun _ _ h => nomatch h

/-- The gate of step one is null on an open set around its centres. -/
theorem dich_inactive_one {R : WithTop ℝ} : Inactive dichUsage 2 R 1 :=
  ⟨dichDomain, isOpen_dichDomain, dich_centres_subset 1, fun η hη => Eventually.of_forall fun u => by
    have h : η 0 < 2 := hη
    change dichUsage.skeleton.gate 1 u η = 0
    rw [dich_gate_one, max_eq_right (by linarith), mul_zero]⟩

/-- The constant gate of step zero is active. -/
theorem dich_active_zero {R : WithTop ℝ} : Active dichUsage 2 R 0 := fun η _ => by
  have h : {u : Row 0 | gate dichUsage 0 u η ≠ 0} = univ :=
    eq_univ_of_forall fun u => by
      change dichUsage.skeleton.gate 0 u η ≠ 0
      rw [dich_gate_zero]
      exact one_ne_zero
  rw [h, actLeb, Measure.map_apply (measurable_insertZero _) MeasurableSet.univ, preimage_univ]
  exact pos_iff_ne_zero.2 (Measure.measure_univ_ne_zero.2 (NeZero.ne _))

theorem dich_dich {R : WithTop ℝ} : Dich dichUsage 2 R := fun k hk => by
  interval_cases k
  exacts [.inr dich_active_zero, .inl dich_inactive_one]

/-- The hypotheses of `dyck_feedback_rate` hold at a usage whose gate zero set depends on θ. Its moment scalar is one
at every profile, the gate of step one is inactive there and nonzero on a set of positive Lebesgue measure at scalar
three, so `dich_of_zero_iff` does not apply. Every Dyck region of radius at least one is nonempty. -/
theorem dich_usage_witness : Admissible dichUsage 2 ∧ (∀ ℓ : Fin 1, dichUsage.skeleton.time ℓ ≤ 2) ∧
    (∀ R : WithTop ℝ, LocalJets dichUsage 2 R ∧ MapsCont dichUsage 2 R ∧ Dich dichUsage 2 R ∧
      Inactive dichUsage 2 R 1) ∧
    (∀ R : ℝ, 1 ≤ R → ∃ n, n ∈ DyckRegion dichUsage 2 R) ∧
    (∀ n : PosProfile Bool, thetaStar dichUsage n 1 0 = 1) ∧
    (∀ u : Row 1, dichUsage.skeleton.gate 1 u (fun _ => 1) = 0) ∧
    0 < volume {u : Row 1 | dichUsage.skeleton.gate 1 u (fun _ => 3) ≠ 0} ∧
    ¬ ∀ k < 2, ∀ (u : Row k) (θ θ' : Row 1),
      dichUsage.skeleton.gate k u θ = 0 ↔ dichUsage.skeleton.gate k u θ' = 0 := by
  have h1 (u : Row 1) : dichUsage.skeleton.gate 1 u (fun _ => 1) = 0 := by
    rw [dich_gate_one, max_eq_right (by norm_num), mul_zero]
  have h3 (u : Row 1) : dichUsage.skeleton.gate 1 u (fun _ => 3) = u 0 := by
    rw [dich_gate_one, max_eq_left (by norm_num), show (3 : ℝ) - 2 = 1 by norm_num, mul_one]
    simp [eg]
  refine ⟨dich_admissible, fun _ => Nat.le_succ 1,
    fun _ => ⟨dich_localJets, dich_mapsCont, dich_dich, dich_inactive_one⟩,
    fun R hR => ⟨_, unit_mem_dyckRegion dichUsage (WithTop.coe_le_coe.2 hR)⟩,
    fun n => dich_thetaStar n le_rfl, h1, ?_, fun h => ?_⟩
  · simp only [h3]
    exact (isOpen_ne_fun (continuous_apply 0) continuous_const).measure_pos volume
      ⟨fun _ => 1, one_ne_zero⟩
  · have e := (h 1 one_lt_two (fun _ => 1) (fun _ => 1) (fun _ => 3)).1 (h1 _)
    rw [h3] at e
    exact one_ne_zero e

end Usage

end TensorEngine.DyckTracking
