import TensorEngine.Proofs.Programs.BPLikePlus.VarDimMaster
import TensorEngine.Proofs.ProgramsAS.InvSq
import TensorEngine.Proofs.ProgramsModes.VarDim

open MeasureTheory ProbabilityTheory Filter Topology
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal

open Programs Rate

variable {C : Type} [DecidableEq C] [Fintype C] {S : Spec C} {D T : ℕ}
  (E : ClassSeeds S D T) (ρ : C → ℝ) {L : ℝ} {p : ℕ}
local notation "α" => E.encoded.alpha ρ

instance ClassSeeds.sampleLaw_isProbabilityMeasure (N : C → ℕ) : IsProbabilityMeasure (E.sampleLaw N) := by
  have (c : C) : IsProbabilityMeasure (IV.ivRow (E.mean c) (E.cov c)) := by
    unfold IV.ivRow
    infer_instance
  unfold ClassSeeds.sampleLaw
  infer_instance

/-- Inverse-square bad events transfer to the joint Gaussian sample once every class is nonempty. -/
theorem ClassSeeds.transfer_invSq (hρ : ∀ c, 0 < ρ c) {n : ℕ → C → ℕ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c)))
    (A : ∀ N, E.Sample N → ℝ) (hm : ∀ N, Measurable (A N)) {a : ℝ}
    (h : CvI InvSqRate (fun m => law S (n m)) (fun m W => A (n m) (E.sample (n m) W)) a) :
    CvI InvSqRate (fun m => E.sampleLaw (n m)) (fun m => A (n m)) a := by
  obtain ⟨R, hR⟩ := eventually_balanced hρ hn
  intro ε hε
  refine rateIdeal_invSqRate.mono_eventually (fun _ => prob_le_one) ?_ (h ε hε)
  filter_upwards [hR] with m ⟨_, hB⟩
  exact ((gaussian_class_inputs E (n m) hB.pos).hasLaw.measure_eq
    (measurableSet_le measurable_const ((hm (n m)).sub_const a).abs)).ge

omit [Fintype C] in
/-- The class row model reads a joint test as the executed class average. -/
private theorem classRowModel_average (c : C) (n : ℕ → C → ℕ) (g : (Fin T → ℝ) → (Fin T → ℝ) → ℝ)
    (m : ℕ) (W : WIdx S (n m) → ℝ) :
    (ProgramsModes.classRowModel S T c ρ n).average
      (fun w => g (fun b => w (Fin.castAdd T b)) (fun j => w (Fin.natAdd T j))) m W =
      S.feedbackAverage (n m) W T c g := by
  simp only [ProgramsModes.RowModel.average, ProgramsModes.classRowModel, ProgramsModes.classRows,
    Spec.feedbackAverage, empiricalAverage, Fin.append_left, Fin.append_right]

omit [Fintype C] in
/-- Its limit seed is the frozen hat law and class row of P71 Theorem 1. -/
private theorem classRowModel_expectation (c : C) (n : ℕ → C → ℕ) (g : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) :
    (ProgramsModes.classRowModel S T c ρ n).expectation
      (fun w => g (fun b => w (Fin.castAdd T b)) (fun j => w (Fin.natAdd T j))) =
      ∫ h, g (fun b => S.alpha ρ b) (S.feedbackRow ρ T c h) ∂(S.feedbackHats ρ T) := by
  simp only [ProgramsModes.RowModel.expectation, ProgramsModes.classRowModel, Fin.append_left, Fin.append_right]

/-- TP3 PL VarDim⁺ [A:366-379] with initial vectors on proportional schedules, rank-free: inverse-square bad events, hence a.s. under every coupling. -/
theorem cdc_plus_initial_master_as (P : FeedbackPLProgram E.body T L p) (hT : E.body.MomentPL T)
    (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), JointRowPL f →
      CvI InvSqRate (fun m => E.sampleLaw (n m)) (fun m q => E.average (n m) q c f)
        (∫ h, f (fun b => α b) (E.decode c (E.encoded.feedbackRow ρ T c h)) ∂(E.encoded.feedbackHats ρ T))) ∧
    (∀ b ≤ T, CvI InvSqRate (fun m => E.sampleLaw (n m)) (fun m q => E.moment (n m) q b) (α b)) ∧
    ∀ {Ω : Type*} [MeasurableSpace Ω] (Pr : Measure Ω) (q : ∀ m, Ω → E.Sample (n m)),
      (∀ m, Measurable (q m)) → (∀ m, Pr.map (q m) = E.sampleLaw (n m)) →
      (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), JointRowPL f →
        ∀ᵐ ω ∂Pr, Tendsto (fun m => E.average (n m) (q m ω) c f) atTop
          (𝓝 (∫ h, f (fun b => α b) (E.decode c (E.encoded.feedbackRow ρ T c h)) ∂(E.encoded.feedbackHats ρ T)))) ∧
      ∀ᵐ ω ∂Pr, ∀ b ≤ T, Tendsto (fun m => E.moment (n m) (q m ω) b) atTop (𝓝 (α b)) := by
  obtain ⟨⟨L', p', PE⟩, hTE⟩ := E.encoded_pl P hT
  have havg (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) :
      CvI InvSqRate (fun m => E.sampleLaw (n m)) (fun m q => E.average (n m) q c f)
        (∫ h, f (fun b => α b) (E.decode c (E.encoded.feedbackRow ρ T c h)) ∂(E.encoded.feedbackHats ρ T)) := by
    obtain ⟨Lg, pg, hg⟩ := E.decode_test c f hf
    -- P68's localized concentration on the encoded program, read back through the sampled inputs.
    have hc : CvI InvSqRate (fun m => law S (n m))
        (fun m W => E.encoded.feedbackAverage (n m) W T c (fun μ u => f μ (E.decode c u)))
        (∫ h, f (fun b => α b) (E.decode c (E.encoded.feedbackRow ρ T c h)) ∂(E.encoded.feedbackHats ρ T)) :=
      (CvI.congr (classRowModel_average ρ c n _) (ProgramsModes.classAverage_complete PE hρ hn c _ Lg pg hg)).congr_lim
        (classRowModel_expectation (S := E.encoded) ρ c n fun μ u => f μ (E.decode c u))
    exact E.transfer_invSq ρ hρ hn (fun N q => E.average N q c f)
      (fun N => E.measurable_average P N c f hf.continuous) (CvI.congr (fun m W => (E.average_sample _ W c f).symm) hc)
  have hmom (b : ℕ) (hb : b ≤ T) :
      CvI InvSqRate (fun m => E.sampleLaw (n m)) (fun m q => E.moment (n m) q b) (α b) := by
    obtain ⟨hp, he, hd⟩ := E.momentTest_spec P hT b hb
    -- Register b is the joint moment test at its own class; its frozen limit is ZMoment.
    refine ((havg _ _ hp).congr fun m q => he (n m) q).congr_lim ?_
    rw [alpha_eq_feedback_expect E.encoded ρ PE hρ hTE b hb]
    exact integral_congr_ae (ae_of_all _ fun h => hd _ _)
  exact ⟨havg, hmom, fun Pr q hq hlaw => ⟨fun c f hf =>
    ProgramsAS.ae_tendsto_of_invSq (havg c f hf) Pr q hq hlaw,
    ProgramsAS.ae_all_tendsto_of_invSq (fun b hb => hmom b hb) Pr q hq hlaw⟩⟩

/-- TP2 BP-like VarDim⁺ [F:577-636] in its corrected PL form on proportional schedules: TP2's Gaussian class laws, inverse-square bad events and a.s. convergence under every coupling. -/
theorem cdc_bplike_plus_master_as (P : FeedbackPLProgram E.body T L p) (hT : E.body.MomentPL T)
    (hρ : ∀ c, 0 < ρ c) (rd : Fin S.M → Bool) (hBP : E.BPLike rd)
    (n : ℕ → C → ℕ) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    E.Covariance ρ ∧
    (∀ (b : ℕ) (hb : b ≤ T), α b = ∫ u : Fin T → ℝ,
      E.body.ψ b (fun j : Fin b => α j) (fun i => u (Fin.castLE hb i)) ∂(E.rowLaw ρ (S.momentClass b))) ∧
    (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), JointRowPL f →
      CvI InvSqRate (fun m => E.sampleLaw (n m)) (fun m q => E.average (n m) q c f)
        (∫ u : Fin T → ℝ, f (fun b : Fin T => α b) u ∂(E.rowLaw ρ c))) ∧
    (∀ b ≤ T, CvI InvSqRate (fun m => E.sampleLaw (n m)) (fun m q => E.moment (n m) q b) (α b)) ∧
    ∀ {Ω : Type*} [MeasurableSpace Ω] (Pr : Measure Ω) (q : ∀ m, Ω → E.Sample (n m)),
      (∀ m, Measurable (q m)) → (∀ m, Pr.map (q m) = E.sampleLaw (n m)) →
      (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), JointRowPL f →
        ∀ᵐ ω ∂Pr, Tendsto (fun m => E.average (n m) (q m ω) c f) atTop
          (𝓝 (∫ u : Fin T → ℝ, f (fun b : Fin T => α b) u ∂(E.rowLaw ρ c)))) ∧
      ∀ᵐ ω ∂Pr, ∀ b ≤ T, Tendsto (fun m => E.moment (n m) (q m ω) b) atTop (𝓝 (α b)) := by
  obtain ⟨hcov, hmoment, hP, -, -⟩ :=
    cdc_bplike_plus_master_real_ratios E ρ P hT hρ rd hBP n (fun m => m) tendsto_id hn
  have hI := (cdc_plus_initial_master_as.{0} E ρ P hT hρ n hn).1
  -- Limits in probability are unique, so the frozen limit is TP2's Gaussian class limit.
  have hlim (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) :
      (∫ h, f (fun b => α b) (E.decode c (E.encoded.feedbackRow ρ T c h)) ∂(E.encoded.feedbackHats ρ T)) =
        ∫ u : Fin T → ℝ, f (fun b : Fin T => α b) u ∂(E.rowLaw ρ c) :=
    CvP.unique (CvI.of_subset rateIdeal_invSqRate.null (hI c f hf)) (hP c f hf).1
  refine ⟨hcov, hmoment, fun c f hf => (hI c f hf).congr_lim (hlim c f hf),
    (cdc_plus_initial_master_as.{0} E ρ P hT hρ n hn).2.1, fun Pr q hq hlaw => ?_⟩
  obtain ⟨has, hmas⟩ := (cdc_plus_initial_master_as E ρ P hT hρ n hn).2.2 Pr q hq hlaw
  exact ⟨fun c f hf => (has c f hf).mono fun ω h => hlim c f hf ▸ h, hmas⟩

end TensorEngine.VardimReal
