import TensorEngine.Proofs.BorelFeedback.VarDim.ClassFactor
import TensorEngine.Proofs.DyckTracking.FeedbackWitness
import TensorEngine.Proofs.Programs.Measurable.WitnessLimit

/-! A usage whose gate zero set moves with θ near the centres: the gate `max (u_0 - θ) 0` reads the mean square of
`u_0`, which is one at every profile. Both gates are active, and on no neighbourhood of the centres is the zero set of
the second gate constant up to null sets, so no local form of `dich_of_zero_iff` applies. -/

open MeasureTheory ProbabilityTheory Set Filter Finset Real
open scoped Classical Topology ENNReal

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

section Usage

/-- The mean-square usage, whose transposed use reads `max (u_0 - θ) 0`. -/
def dichProgram : Program Bool 1 1 :=
  { rmsProgram with
    φ := fun k x => if k = 0 then 1 else max (eg x.1 0 - if h : 1 ≤ k then x.2 ⟨0, h⟩ else 0) 0 }

def dichUsage : Usage Bool 1 1 where
  skeleton := dichProgram
  reads := rmsUsage.reads
  causal := rmsUsage.causal

lemma dich_gate_zero (u : Row 0) (θ : Row 1) : dichUsage.skeleton.gate 0 u θ = 1 := rfl

lemma dich_gate_one (u : Row 1) (θ : Row 1) : dichUsage.skeleton.gate 1 u θ = max (u 0 - θ 0) 0 := by
  have hm : dichUsage.skeleton.mask (dichUsage.skeleton.inputClass 1) u = u := by
    funext j
    obtain rfl : j = 0 := Subsingleton.elim _ _
    rfl
  simp only [BorelFeedback.VarDim.Program.gate, hm]
  rfl

lemma dich_gate_jet : ∀ k < 2, PolyJet Set.univ (dichUsage.skeleton.gate k) := by
  intro k hk
  interval_cases k
  · have e : dichUsage.skeleton.gate 0 = fun (_ : Row 0) (_ : Row 1) => (1 : ℝ) := by
      funext u θ
      exact dich_gate_zero u θ
    rw [e]
    exact polyJet_const 1
  · have e : dichUsage.skeleton.gate 1 = fun (u : Row 1) (θ : Row 1) => max (u 0 - θ 0) 0 := by
      funext u θ
      exact dich_gate_one u θ
    rw [e]
    have h0 : (fun u : Row 1 => eg u 0) = fun u => u 0 := by
      funext u
      simp [eg]
    exact polyJet_posPart_sub (measurable_pi_apply 0) (h0 ▸ polyBounded_eg 0)

lemma dich_borel : dichUsage.skeleton.jointBorel 2 :=
  ⟨⟨fun k hk => (dich_gate_jet k hk).measurable, borel.1.2⟩, fun _ => trivial⟩

theorem dich_admissible : Admissible dichUsage 2 where
  borel := dich_borel
  reads k hk θ u v h := by
    interval_cases k
    · rfl
    · change dichUsage.skeleton.gate 1 u θ = dichUsage.skeleton.gate 1 v θ
      rw [dich_gate_one, dich_gate_one, h 0 (by simp [dichUsage, rmsUsage])]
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
      max (eg (dichUsage.skeleton.mask (dichUsage.skeleton.inputClass (a + 1)) u) 0 -
        (dichUsage.skeleton.pop p (a + 1)).θ 0) 0
    exact (((measurable_eg (a + 1) 0).comp
      (BorelFeedback.VarDim.measurable_mask (P := dichUsage.skeleton) _)).sub_const _).max measurable_const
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

/-- The population scalar vector after step zero. -/
lemma dich_thetaStar_eq (n : PosProfile Bool) : thetaStar dichUsage n 1 = fun _ => 1 := by
  funext j
  obtain rfl : j = 0 := Subsingleton.elim _ _
  exact dich_thetaStar n le_rfl

/-- On a nonempty region the only centre of step one is the scalar one. -/
lemma dich_centres_one {R : WithTop ℝ} (hne : (DyckRegion dichUsage 2 R).Nonempty) :
    centres dichUsage 2 R 1 = {fun _ => 1} := by
  have e : (fun n => thetaStar dichUsage n 1) '' DyckRegion dichUsage 2 R = {fun _ => 1} := by
    simp only [dich_thetaStar_eq, hne.image_const]
  rw [centres, e, closure_singleton]

/-- On a nonempty region the row coordinate read by step one is live, so its active Lebesgue measure charges every
interval of positive length. -/
lemma dich_actLeb_pos {R : WithTop ℝ} (hne : (DyckRegion dichUsage 2 R).Nonempty) {s : Set ℝ} (hs : volume s ≠ 0) :
    0 < actLeb (act dichUsage (DyckRegion dichUsage 2 R) 1) (Set.univ.pi fun _ => s) := by
  have hact (j : Fin 1) : j ∈ act dichUsage (DyckRegion dichUsage 2 R) 1 := by
    obtain ⟨n, hn⟩ := hne
    obtain rfl : j = 0 := Subsingleton.elim _ _
    refine mem_filter.2 ⟨mem_univ _, n, hn, ?_⟩
    have : IsProbabilityMeasure (lawAt dichUsage n 0) := by
      change IsProbabilityMeasure (Measure.dirac _)
      infer_instance
    change 0 < pivot dichUsage n 0
    rw [dich_admissible.simple.pivot_eq n two_pos]
    simp [gate, dich_gate_zero]
  rw [actLeb_eq_pi, Measure.pi_pi]
  simpa [actCoord, hact, pos_iff_ne_zero] using hs

theorem dich_mapsCont {R : WithTop ℝ} : MapsCont dichUsage 2 R := fun _ _ h => nomatch h

/-- The constant gate of step zero is active. -/
theorem dich_active_zero {R : WithTop ℝ} : Active dichUsage 2 R 0 := fun η _ => by
  have h : {u : Row 0 | gate dichUsage 0 u η ≠ 0} = Set.univ.pi fun _ => Set.univ :=
    Set.ext fun u => by simp [gate, dich_gate_zero]
  rw [h, actLeb_eq_pi, Measure.pi_pi]
  simp

/-- The gate of step one is nonzero above the scalar, on a set of positive measure. -/
theorem dich_active_one {R : WithTop ℝ} : Active dichUsage 2 R 1 := fun η hη => by
  have hne : (DyckRegion dichUsage 2 R).Nonempty := (closure_nonempty_iff.1 ⟨η, hη⟩).of_image
  refine (dich_actLeb_pos hne (s := Set.Ioi (η 0)) (by simp)).trans_le (measure_mono fun u hu => ?_)
  have h : η 0 < u 0 := hu 0 trivial
  change dichUsage.skeleton.gate 1 u η ≠ 0
  rw [dich_gate_one]
  exact (lt_max_of_lt_left (sub_pos.2 h)).ne'

theorem dich_dich {R : WithTop ℝ} : Dich dichUsage 2 R := fun k hk => by
  interval_cases k
  exacts [.inr dich_active_zero, .inr dich_active_one]

/-- On no neighbourhood of the centres of a nonempty region is the zero set of the step-one gate the same, up to
active-Lebesgue null sets, at all scalars. -/
theorem dich_zero_set_moves {R : WithTop ℝ} (hne : (DyckRegion dichUsage 2 R).Nonempty) :
    ¬ ∃ O : Set (Row 1), IsOpen O ∧ centres dichUsage 2 R 1 ⊆ O ∧ ∀ θ ∈ O, ∀ θ' ∈ O,
      ∀ᵐ u ∂actLeb (act dichUsage (DyckRegion dichUsage 2 R) 1),
        (dichUsage.skeleton.gate 1 u θ = 0 ↔ dichUsage.skeleton.gate 1 u θ' = 0) := by
  rintro ⟨O, hO, hsub, hiff⟩
  have h1 : (fun _ => 1 : Row 1) ∈ O := hsub (by rw [dich_centres_one hne]; rfl)
  obtain ⟨ε, hε, hball⟩ := Metric.isOpen_iff.1 hO _ h1
  have h2 : (fun _ => 1 + ε / 2 : Row 1) ∈ O := hball <| by
    rw [Metric.mem_ball, dist_pi_lt_iff hε]
    intro _
    rw [Real.dist_eq, add_sub_cancel_left, abs_of_pos (half_pos hε)]
    exact half_lt_self hε
  have h0 := ae_iff.1 (hiff _ h2 _ h1)
  refine (dich_actLeb_pos hne (s := Set.Ioc 1 (1 + ε / 2)) (by simp [hε])).ne' (measure_mono_null ?_ h0)
  intro u hu h
  have hu0 : u 0 ∈ Set.Ioc 1 (1 + ε / 2) := hu 0 trivial
  rw [dich_gate_one, dich_gate_one, max_eq_right (sub_nonpos.2 hu0.2)] at h
  exact (lt_max_of_lt_left (sub_pos.2 hu0.1)).ne' (h.1 rfl)

/-- The hypotheses of `dyck_feedback_rate` on the usage and its region hold at a usage whose gate zero set moves with θ
near the centres: its moment scalar is one at every profile, the gate of step one is active, and on a region of radius
at least one (nonempty) its zero set is not locally constant at the centre. -/
theorem dich_usage_witness : Admissible dichUsage 2 ∧ (∀ ℓ : Fin 1, dichUsage.skeleton.time ℓ ≤ 2) ∧
    (∀ R : WithTop ℝ, LocalJets dichUsage 2 R ∧ MapsCont dichUsage 2 R ∧ Dich dichUsage 2 R ∧
      Active dichUsage 2 R 1) ∧
    ∀ R : ℝ, 1 ≤ R → (∃ n, n ∈ DyckRegion dichUsage 2 R) ∧ centres dichUsage 2 R 1 = {fun _ => 1} ∧
      ¬ ∃ O : Set (Row 1), IsOpen O ∧ centres dichUsage 2 R 1 ⊆ O ∧ ∀ θ ∈ O, ∀ θ' ∈ O,
        ∀ᵐ u ∂actLeb (act dichUsage (DyckRegion dichUsage 2 R) 1),
          (dichUsage.skeleton.gate 1 u θ = 0 ↔ dichUsage.skeleton.gate 1 u θ' = 0) := by
  refine ⟨dich_admissible, fun _ => Nat.le_succ 1,
    fun _ => ⟨.of_univ dich_gate_jet moment_jet, dich_mapsCont, dich_dich, dich_active_one⟩, fun R hR => ?_⟩
  have hn := const_mem_dyckRegion (K := 2) dichUsage (WithTop.coe_le_coe.2 hR) 1 Nat.one_pos
  exact ⟨⟨_, hn⟩, dich_centres_one ⟨_, hn⟩, dich_zero_set_moves ⟨_, hn⟩⟩

end Usage

end TensorEngine.DyckTracking
