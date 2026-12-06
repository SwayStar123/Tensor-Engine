/- Gaussian initial vectors with moment feedback beyond proportional schedules. A `ClassSeeds` program executes as the
   constant-input program `E.encoded` read through the seed decoding (`average_sample`), so the rank-free feedback
   tracking theorems transfer through the joint Gaussian sample law (`gaussian_class_inputs`). -/
import TensorEngine.Proofs.Programs.BPLikePlus.VarDimAS
import TensorEngine.Proofs.VardimRate.BalancedTracking

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

open Programs VardimRate ProgramsModes

variable {C : Type} [DecidableEq C] [Fintype C] {S : Spec C} {D T : ℕ} (E : ClassSeeds S D T) {L : ℝ} {p : ℕ}

namespace ClassSeeds

/-- The encoded program's register-and-row test that reads the class row through the seed decoding. -/
def rowTest (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (v : Fin (T + T) → ℝ) : ℝ :=
  f (fun b => v (Fin.castAdd T b)) (E.decode c fun j => v (Fin.natAdd T j))

/-- The decoded frozen limit at ratios ρ, which `class_zdot_identification` identifies with TP3's Z. -/
def rowLimit (ρ : C → ℝ) (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) : ℝ :=
  ∫ h, f (fun b => E.encoded.alpha ρ b) (E.decode c (E.encoded.feedbackRow ρ T c h)) ∂(E.encoded.feedbackHats ρ T)

omit [Fintype C] in
theorem classAverage_rowTest (N : C → ℕ) (W : WIdx S N → ℝ) (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) :
    classAverage E.encoded T c N (E.rowTest c f) W = E.average N (E.sample N W) c f := by
  rw [E.average_sample]
  simp only [classAverage, classRows, rowTest, Spec.feedbackAverage, empiricalAverage, Fin.append_left,
    Fin.append_right]

omit [Fintype C] in
theorem classRowLimit_rowTest (ρ : C → ℝ) (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) :
    E.encoded.classRowLimit T ρ c (E.rowTest c f) = E.rowLimit ρ c f := by
  rw [← classRowModel_expectation E.encoded T c ρ fun _ _ => 0]
  simp only [RowModel.expectation, classRowModel, rowTest, rowLimit, Fin.append_left, Fin.append_right]

/-- Bad events of a sampled class average are those of the encoded program once every class is nonempty. -/
theorem sampleLaw_deviation (P : FeedbackPLProgram E.body T L p) {N : C → ℕ} (hN : ∀ c, 0 < N c) (c : C)
    {f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ} (hf : JointRowPL f) (a ε : ℝ) :
    E.sampleLaw N {q | ε ≤ |E.average N q c f - a|} =
      law E.encoded N {W | ε ≤ |classAverage E.encoded T c N (E.rowTest c f) W - a|} := by
  rw [← (gaussian_class_inputs E N hN).hasLaw.measure_eq
    (measurableSet_le measurable_const (((E.measurable_average P N c f hf.continuous).sub_const a).abs))]
  refine congrArg (law S N) (Set.ext fun W => ?_)
  change ε ≤ |E.average N (E.sample N W) c f - a| ↔ ε ≤ |classAverage E.encoded T c N (E.rowTest c f) W - a|
  rw [E.classAverage_rowTest]

/-- The moving limit is bounded over a balanced box. -/
theorem rowLimit_bounded [Nonempty C] (P : FeedbackPLProgram E.body T L p) (c : C) {f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ}
    (hf : JointRowPL f) (R : ℝ) :
    ∃ B, ∀ n : C → ℕ, Balanced n R (minDim n) → ‖E.rowLimit (minimumRatios n) c f‖ ≤ B := by
  obtain ⟨L', p', PE⟩ := E.encoded_feedback_pl P
  obtain ⟨Lg, pg, hg⟩ := E.decode_test c f hf
  -- The normalized ratios of a balanced profile lie in the compact cube [1, R]^C of positive ratios.
  obtain ⟨B, hB⟩ := (isCompact_univ_pi fun _ : C => isCompact_Icc (a := (1 : ℝ)) (b := R)).exists_bound_of_continuousOn
    (f := fun ρ => E.encoded.classRowLimit T ρ c (E.rowTest c f)) fun ρ hρ =>
      (PE.classRowLimit_continuousAt (f := E.rowTest c f) hg c
        fun d => zero_lt_one.trans_le (hρ d (Set.mem_univ d)).1).continuousWithinAt
  refine ⟨B, fun n hn => ?_⟩
  have hpos : (0 : ℝ) < minDim n := zero_lt_one.trans_le hn.one_le
  rw [← E.classRowLimit_rowTest]
  refine hB _ fun d _ => ⟨?_, ?_⟩
  · rw [minimumRatios.eq_1, le_div_iff₀ hpos, one_mul]
    exact hn.lower d
  · rw [minimumRatios.eq_1, div_le_iff₀ hpos]
    exact hn.upper d

/-- Under TP2 parity the decoded limit is TP2's class Gaussian N(μ^c, Σ^c) at every positive ratio. -/
theorem rowLimit_bplike (P : FeedbackPLProgram E.body T L p) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c)
    (rd : Fin S.M → Bool) (hBP : E.BPLike rd) :
    E.Covariance ρ ∧ ∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), JointRowPL f →
      E.rowLimit ρ c f = ∫ u, f (fun b => E.encoded.alpha ρ b) u ∂(E.rowLaw ρ c) := by
  obtain ⟨hcov, hu⟩ := E.decoded_bplike_law ρ P hρ rd hBP
  exact ⟨hcov, fun c f hf => (hu c).integral_comp
    (hf.continuous.measurable.comp (measurable_const.prodMk measurable_id)).aestronglyMeasurable⟩

end ClassSeeds

private theorem tsum_ne_top_of_eventuallyEq {a b : ℕ → ℝ≥0∞} (ha : ∀ m, a m ≠ ∞) (hab : a =ᶠ[atTop] b)
    (hb : ∑' m, b m ≠ ∞) : ∑' m, a m ≠ ∞ := by
  obtain ⟨N, hN⟩ := eventually_atTop.1 hab
  -- The finitely many early terms do not affect summability.
  rw [← ENNReal.summable.sum_add_tsum_nat_add' (k := N)]
  refine ENNReal.add_ne_top.2 ⟨ENNReal.sum_ne_top.2 fun m _ => ha m, ?_⟩
  rw [tsum_congr fun m => hN (m + N) (Nat.le_add_left N m)]
  exact ne_top_of_le_ne_top hb (ENNReal.tsum_comp_le_tsum_of_injective (add_left_injective N) _)

variable [Nonempty C] {R : ℝ}

/-- `vardim_feedback_balanced_rate` with Gaussian initial vectors: every-order tails to the moving decoded limit,
    uniformly over a balanced box. -/
theorem vardim_feedback_initial_balanced_rate (P : FeedbackPLProgram E.body T L p) (c : C)
    {f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ} (hf : JointRowPL f) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ, Balanced n R (minDim n) →
      E.sampleLaw n {q | ε ≤ |E.average n q c f - E.rowLimit (minimumRatios n) c f|} ≤
        ENNReal.ofReal (K * (minDim n : ℝ) ^ (-(s : ℤ))) := by
  obtain ⟨L', p', PE⟩ := E.encoded_feedback_pl P
  obtain ⟨Lg, pg, hg⟩ := E.decode_test c f hf
  obtain ⟨K, hK, h⟩ := vardim_feedback_balanced_rate (R := R) (f := E.rowTest c f) E.encoded PE hg c hε s
  refine ⟨K, hK, fun n hn => ?_⟩
  rw [E.sampleLaw_deviation P hn.pos c hf, ← E.classRowLimit_rowTest]
  exact h n hn

/-- `vardim_feedback_as_of_summable` with Gaussian initial vectors, and tests jointly PL in a.s. convergent
    external parameters. -/
theorem vardim_feedback_initial_as_of_summable (P : FeedbackPLProgram E.body T L p) (c : C) (n : ℕ → C → ℕ)
    (hbox : ∀ m, Balanced (n m) R (minDim (n m))) {s : ℕ} (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (Pr : Measure Ω) (q : ∀ m, Ω → E.Sample (n m))
    (hq : ∀ m, Measurable (q m)) (hlaw : ∀ m, Pr.map (q m) = E.sampleLaw (n m)) :
    (∀ f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ, JointRowPL f → ∀ᵐ ω ∂Pr,
      Tendsto (fun m => E.average (n m) (q m ω) c f - E.rowLimit (minimumRatios (n m)) c f) atTop (𝓝 0)) ∧
    ∀ {l : ℕ} (Θ : ℕ → Ω → Fin l → ℝ) (Θ₀ : Fin l → ℝ),
      (∀ᵐ ω ∂Pr, Tendsto (fun m => Θ m ω) atTop (𝓝 Θ₀)) →
      ∀ f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ, ParamRowPL f → ∀ᵐ ω ∂Pr,
        Tendsto (fun m => E.average (n m) (q m ω) c (f (Θ m ω)) - E.rowLimit (minimumRatios (n m)) c (f Θ₀))
          atTop (𝓝 0) := by
  obtain ⟨L', p', PE⟩ := E.encoded_feedback_pl P
  have has (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) : ∀ᵐ ω ∂Pr,
      Tendsto (fun m => E.average (n m) (q m ω) c f - E.rowLimit (minimumRatios (n m)) c f) atTop (𝓝 0) := by
    obtain ⟨Lg, pg, hg⟩ := E.decode_test c f hf
    refine ProgramsAS.ae_tendsto_of_summable (μ := fun m => E.sampleLaw (n m))
      (X := fun m x => E.average (n m) x c f - E.rowLimit (minimumRatios (n m)) c f) (c := 0)
      (fun ε hε => ne_of_eq_of_ne (tsum_congr fun m => ?_)
        (vardim_feedback_balanced_complete (f := E.rowTest c f) E.encoded PE hg c n hbox hs hε)) Pr q hq hlaw
    simp only [sub_zero]
    rw [E.sampleLaw_deviation P (hbox m).pos c hf, ← E.classRowLimit_rowTest]
  -- The moving target stays bounded on the box.
  refine ⟨has, fun Θ Θ₀ hΘ f hf => E.ae_tendsto_param q c (fun m f => E.rowLimit (minimumRatios (n m)) c f)
    (fun f hf => ?_) has Θ Θ₀ hΘ hf⟩
  obtain ⟨B, hB⟩ := E.rowLimit_bounded P c hf R
  exact isBoundedUnder_of ⟨B, fun m => hB (n m) (hbox m)⟩

/-- `vardim_feedback_as_balanced_profiles` with Gaussian initial vectors: one draw per balanced profile, any joint
    law. -/
theorem vardim_feedback_initial_as_balanced_profiles (P : FeedbackPLProgram E.body T L p) (hR : 1 ≤ R) (c : C)
    {f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ} (hf : JointRowPL f) {Ω : Type*} [MeasurableSpace Ω] (Pr : Measure Ω)
    (q : ∀ n : {n : C → ℕ // Balanced n R (minDim n)}, Ω → E.Sample n.val)
    (hq : ∀ n, Measurable (q n)) (hlaw : ∀ n, Pr.map (q n) = E.sampleLaw n.val) :
    ∀ᵐ ω ∂Pr, ∀ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : {n : C → ℕ // Balanced n R (minDim n)}, N ≤ minDim n.val →
      |E.average n.val (q n ω) c f - E.rowLimit (minimumRatios n.val) c f| < ε := by
  let error (n : C → ℕ) (x : E.Sample n) := |E.average n x c f - E.rowLimit (minimumRatios n) c f|
  refine ae_uniform_of_balanced_tails hR Pr (fun n ω => error n.val (q n ω)) fun ε hε => ?_
  obtain ⟨K, hK, htail⟩ := vardim_feedback_initial_balanced_rate (R := R) E P c hf hε (Fintype.card C + 1)
  refine ⟨ENNReal.ofReal K, ENNReal.ofReal_ne_top, fun n => ?_⟩
  have hpos : (0 : ℝ) < minDim n.val := zero_lt_one.trans_le n.property.one_le
  refine ((Measure.le_map_apply (hq n).aemeasurable {x | ε ≤ error n.val x}).trans_eq (by rw [hlaw n])).trans ?_
  simpa only [ofReal_mul_zpow_neg hK hpos, ENNReal.ofReal_natCast] using htail n.val n.property

/-- `vardim_feedback_as_of_ratio` with Gaussian initial vectors, and tests jointly PL in a.s. convergent external
    parameters. -/
theorem vardim_feedback_initial_as_of_ratio (P : FeedbackPLProgram E.body T L p) (c : C) {ρ : C → ℝ}
    (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ) {w : ℕ → ℝ} (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c)))
    {s : ℕ} (hs : (∑' m, ((ENNReal.ofReal (w m))⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (Pr : Measure Ω) (q : ∀ m, Ω → E.Sample (n m))
    (hq : ∀ m, Measurable (q m)) (hlaw : ∀ m, Pr.map (q m) = E.sampleLaw (n m)) :
    (∀ f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ, JointRowPL f → ∀ᵐ ω ∂Pr,
      Tendsto (fun m => E.average (n m) (q m ω) c f) atTop (𝓝 (E.rowLimit ρ c f))) ∧
    ∀ {l : ℕ} (Θ : ℕ → Ω → Fin l → ℝ) (Θ₀ : Fin l → ℝ),
      (∀ᵐ ω ∂Pr, Tendsto (fun m => Θ m ω) atTop (𝓝 Θ₀)) →
      ∀ f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ, ParamRowPL f → ∀ᵐ ω ∂Pr,
        Tendsto (fun m => E.average (n m) (q m ω) c (f (Θ m ω))) atTop (𝓝 (E.rowLimit ρ c (f Θ₀))) := by
  obtain ⟨L', p', PE⟩ := E.encoded_feedback_pl P
  obtain ⟨R, a, -, hev⟩ := eventually_balanced_minDim hρ hn
  have has (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) : ∀ᵐ ω ∂Pr,
      Tendsto (fun m => E.average (n m) (q m ω) c f) atTop (𝓝 (E.rowLimit ρ c f)) := by
    obtain ⟨Lg, pg, hg⟩ := E.decode_test c f hf
    refine ProgramsAS.ae_tendsto_of_summable (X := fun m x => E.average (n m) x c f)
      (fun ε hε => tsum_ne_top_of_eventuallyEq (fun m => measure_ne_top _ _) ?_
        (vardim_feedback_complete_of_ratio (f := E.rowTest c f) E.encoded PE hg c hρ n hn hs hε)) Pr q hq hlaw
    -- Every class is nonempty from some width on, and only then do the two sample laws match.
    filter_upwards [hev] with m hm
    rw [E.sampleLaw_deviation P hm.1.pos c hf, E.classRowLimit_rowTest]
  refine ⟨has, fun Θ Θ₀ hΘ f hf => ?_⟩
  -- The target does not move, so it is bounded.
  filter_upwards [E.ae_tendsto_param q c (fun _ f => E.rowLimit ρ c f) (fun _ _ => isBoundedUnder_const)
    (fun f hf => (has f hf).mono fun _ h => tendsto_sub_nhds_zero_iff.2 h) Θ Θ₀ hΘ hf] with ω h
  exact tendsto_sub_nhds_zero_iff.1 h

#print axioms vardim_feedback_initial_balanced_rate
#print axioms vardim_feedback_initial_as_of_summable
#print axioms vardim_feedback_initial_as_balanced_profiles
#print axioms vardim_feedback_initial_as_of_ratio
#print axioms ClassSeeds.rowLimit_bplike

end TensorEngine.VardimReal
