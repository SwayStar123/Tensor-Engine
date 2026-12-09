import TensorEngine.Proofs.Programs.BPLikePlus.VarDimMaster
import TensorEngine.Proofs.ProgramsAS.InvSq
import TensorEngine.Proofs.ProgramsModes.VarDimModes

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
theorem classRowModel_average (c : C) (n : ℕ → C → ℕ) (g : (Fin T → ℝ) → (Fin T → ℝ) → ℝ)
    (m : ℕ) (W : WIdx S (n m) → ℝ) :
    (ProgramsModes.classRowModel S T c ρ n).average
      (fun w => g (fun b => w (Fin.castAdd T b)) (fun j => w (Fin.natAdd T j))) m W =
      S.feedbackAverage (n m) W T c g := by
  simp only [ProgramsModes.RowModel.average, ProgramsModes.classRowModel, ProgramsModes.classRows,
    Spec.feedbackAverage, empiricalAverage, Fin.append_left, Fin.append_right]

omit [Fintype C] in
/-- Its limit seed is the frozen hat law and class row of P71 Theorem 1. -/
theorem classRowModel_feedbackHats (c : C) (n : ℕ → C → ℕ)
    (g : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) :
    (ProgramsModes.classRowModel S T c ρ n).expectation
      (fun w => g (fun b => w (Fin.castAdd T b)) (fun j => w (Fin.natAdd T j))) =
      ∫ h, g (fun b => S.alpha ρ b) (S.feedbackRow ρ T c h) ∂(S.feedbackHats ρ T) := by
  simp only [ProgramsModes.RowModel.expectation, ProgramsModes.classRowModel, Fin.append_left, Fin.append_right]

/-- PL jointly in external parameters, the computed registers and one CDC row. -/
def ParamRowPL {l : ℕ} (f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ) : Prop :=
  ∃ L p, Limits.PseudoLipschitz (fun w : Fin (l + (T + T)) → ℝ => f (fun i => w (Fin.castAdd (T + T) i))
    (fun b => w (Fin.natAdd l (Fin.castAdd T b))) (fun j => w (Fin.natAdd l (Fin.natAdd T j)))) L p

omit [DecidableEq C] [Fintype C] in
/-- Fixing the parameters leaves a joint register-and-row test. -/
theorem ParamRowPL.freeze {l : ℕ} {f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ}
    (hf : ParamRowPL f) (θ : Fin l → ℝ) : JointRowPL (f θ) := by
  obtain ⟨Lf, pf, hpl⟩ := hf
  have h := LocPL.comp_pl hpl (Θ := ℝ) (θ₀ := 0)
    (F := fun r _ (w : Fin (T + T) → ℝ) => (Fin.append θ w : Fin (l + (T + T)) → ℝ) r) fun r => by
      induction r using Fin.addCases with
      | left i =>
        simp only [Fin.append_left]
        exact GenX.plx_const (θ i)
      | right j =>
        simp only [Fin.append_right]
        exact GenX.plx_coord j
  simpa only [JointRowPL, Fin.append_left, Fin.append_right] using GenX.Plx.pl h

omit [DecidableEq C] [Fintype C] in
/-- A parameter change moves the test by its size times a polynomial weight of the row. -/
theorem ParamRowPL.gap {l : ℕ} {f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ}
    (hf : ParamRowPL f) : ∃ (K : ℝ) (e : ℕ), ∀ θ θ₀ μ u, |f θ μ u - f θ₀ μ u| ≤
      K * (2 * (1 + ‖θ‖ + ‖θ₀‖)) ^ e * ‖θ - θ₀‖ *
        (1 + ‖(Fin.append μ u : Fin (T + T) → ℝ)‖) ^ (e + 1) := by
  obtain ⟨Lf, e, hpl⟩ := hf
  refine ⟨|Lf|, e, fun θ θ₀ μ u => ?_⟩
  let w : Fin (T + T) → ℝ := Fin.append μ u
  have h := hpl (Fin.append θ w) (Fin.append θ₀ w)
  simp only [Fin.append_left, Fin.append_right, w] at h
  rw [Programs.NoRank.append_sub, sub_self] at h
  have hd : ‖(Fin.append (θ - θ₀) 0 : Fin (l + (T + T)) → ℝ)‖ ≤ ‖θ - θ₀‖ :=
    (Programs.norm_append_le _ _).trans_eq (by rw [norm_zero, add_zero])
  have hθ := Programs.norm_append_le θ w
  have hθ₀ := Programs.norm_append_le θ₀ w
  have hw := norm_nonneg w
  have hA : 1 ≤ 1 + ‖θ‖ + ‖θ₀‖ := by linarith [norm_nonneg θ, norm_nonneg θ₀]
  -- The joint weight splits into a parameter factor and a row factor.
  have hbase : 1 + ‖(Fin.append θ w : Fin (l + (T + T)) → ℝ)‖ +
      ‖(Fin.append θ₀ w : Fin (l + (T + T)) → ℝ)‖ ≤
      2 * (1 + ‖θ‖ + ‖θ₀‖) * (1 + ‖w‖) := by nlinarith
  have hrow : (1 + ‖w‖) ^ e ≤ (1 + ‖w‖) ^ (e + 1) := pow_le_pow_right₀ (by linarith) (Nat.le_succ e)
  calc
    _ ≤ Lf * (1 + ‖(Fin.append θ w : Fin (l + (T + T)) → ℝ)‖ +
          ‖(Fin.append θ₀ w : Fin (l + (T + T)) → ℝ)‖) ^ e *
        ‖(Fin.append (θ - θ₀) 0 : Fin (l + (T + T)) → ℝ)‖ := h
    _ ≤ |Lf| * (2 * (1 + ‖θ‖ + ‖θ₀‖) * (1 + ‖w‖)) ^ e * ‖θ - θ₀‖ :=
      mul_le_mul (mul_le_mul (le_abs_self Lf) (pow_le_pow_left₀ (by positivity) hbase e) (by positivity)
        (abs_nonneg _)) hd (norm_nonneg _) (by positivity)
    _ = |Lf| * (2 * (1 + ‖θ‖ + ‖θ₀‖)) ^ e * ‖θ - θ₀‖ * (1 + ‖w‖) ^ e := by
      rw [mul_pow]
      ring
    _ ≤ _ := mul_le_mul_of_nonneg_left hrow (by positivity)

omit [Fintype C] in
/-- Row-wise control of two tests transfers to their class averages. -/
theorem ClassSeeds.average_sub_le (N : C → ℕ) (q : E.Sample N) (c : C)
    {f g w : (Fin T → ℝ) → (Fin T → ℝ) → ℝ} {K : ℝ} (h : ∀ μ u, |f μ u - g μ u| ≤ K * w μ u) :
    |E.average N q c f - E.average N q c g| ≤ K * E.average N q c w := by
  unfold ClassSeeds.average empiricalAverage
  rw [← sub_div, abs_div, abs_of_nonneg (Nat.cast_nonneg (N c) : (0 : ℝ) ≤ N c), mul_div_assoc', Finset.mul_sum,
    ← Finset.sum_sub_distrib]
  exact div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun i _ => h _ _)) (Nat.cast_nonneg _)

omit [DecidableEq C] [Fintype C] in
/-- If test-monotone averages A_m track bounded targets ℓ_m a.s. for every PL test, they do so for every test PL
    in external parameters Θ_m → Θ₀ a.s., with targets taken at Θ₀. -/
theorem ParamRowPL.ae_tendsto {Ω : Type*} [MeasurableSpace Ω] {Pr : Measure Ω}
    {A : ℕ → Ω → ((Fin T → ℝ) → (Fin T → ℝ) → ℝ) → ℝ}
    (hA : ∀ m ω {f g w : (Fin T → ℝ) → (Fin T → ℝ) → ℝ} {K : ℝ},
      (∀ μ u, |f μ u - g μ u| ≤ K * w μ u) → |A m ω f - A m ω g| ≤ K * A m ω w)
    (ℓ : ℕ → ((Fin T → ℝ) → (Fin T → ℝ) → ℝ) → ℝ)
    (hℓ : ∀ f, JointRowPL f → IsBoundedUnder (· ≤ ·) atTop (fun m => ‖ℓ m f‖))
    (h : ∀ f, JointRowPL f → ∀ᵐ ω ∂Pr, Tendsto (fun m => A m ω f - ℓ m f) atTop (𝓝 0))
    {l : ℕ} (Θ : ℕ → Ω → Fin l → ℝ) (Θ₀ : Fin l → ℝ) (hΘ : ∀ᵐ ω ∂Pr, Tendsto (fun m => Θ m ω) atTop (𝓝 Θ₀))
    {f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ} (hf : ParamRowPL f) :
    ∀ᵐ ω ∂Pr, Tendsto (fun m => A m ω (f (Θ m ω)) - ℓ m (f Θ₀)) atTop (𝓝 0) := by
  obtain ⟨K, e, hgap⟩ := hf.gap
  let g : (Fin T → ℝ) → (Fin T → ℝ) → ℝ :=
    fun μ u => (1 + ‖(Fin.append μ u : Fin (T + T) → ℝ)‖) ^ (e + 1)
  have hg : JointRowPL g := ⟨_, _, by
    simpa only [g, Fin.append_castAdd_natAdd] using Limits.pseudoLipschitz_one_add_norm_pow (k := T + T) e⟩
  filter_upwards [hΘ, h _ (hf.freeze Θ₀), h g hg] with ω hθ h0 hw
  -- The weighted row average stays within a bounded distance of its bounded target.
  have hb : IsBoundedUnder (· ≤ ·) atTop (fun m => ‖A m ω g‖) := by
    obtain ⟨b₁, h₁⟩ := hw.norm.isBoundedUnder_le
    obtain ⟨b₂, h₂⟩ := hℓ g hg
    refine isBoundedUnder_of_eventually_le (a := b₁ + b₂) ?_
    filter_upwards [eventually_map.1 h₁, eventually_map.1 h₂] with m hm₁ hm₂
    calc
      _ = ‖(A m ω g - ℓ m g) + ℓ m g‖ := by rw [sub_add_cancel]
      _ ≤ _ := (norm_add_le _ _).trans (add_le_add hm₁ hm₂)
  -- The parameter factor vanishes while the weighted row average stays bounded.
  have hθ₀ : Tendsto (fun m => K * (2 * (1 + ‖Θ m ω‖ + ‖Θ₀‖)) ^ e * ‖Θ m ω - Θ₀‖) atTop (𝓝 0) := by
    have hn0 : Tendsto (fun m => ‖Θ m ω - Θ₀‖) atTop (𝓝 0) := tendsto_iff_norm_sub_tendsto_zero.1 hθ
    have hA := ((((tendsto_const_nhds (x := (1 : ℝ))).add hθ.norm).add
      (tendsto_const_nhds (x := ‖Θ₀‖))).const_mul 2).pow e
    simpa using (tendsto_const_nhds (x := K)).mul hA |>.mul hn0
  have hK : Tendsto (fun m => K * (2 * (1 + ‖Θ m ω‖ + ‖Θ₀‖)) ^ e * ‖Θ m ω - Θ₀‖ * A m ω g) atTop (𝓝 0) :=
    hθ₀.zero_mul_isBoundedUnder_le hb
  have hdiff : Tendsto (fun m => A m ω (f (Θ m ω)) - A m ω (f Θ₀)) atTop (𝓝 0) :=
    squeeze_zero_norm (fun m => (Real.norm_eq_abs _).trans_le (hA m ω fun μ u => hgap _ _ μ u)) hK
  simpa only [sub_add_sub_cancel, add_zero] using hdiff.add h0

/-- TP3 PL VarDim⁺ [A:366-379] (9a#16) with initial vectors, proportional schedules only: InvSqRate and a.s. -/
theorem cdc_plus_initial_master_as (P : FeedbackPLProgram E.body T L p) (hT : E.body.MomentPL T)
    (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), JointRowPL f →
      CvI InvSqRate (fun m => E.sampleLaw (n m)) (fun m q => E.average (n m) q c f)
        (∫ h, f (fun b => α b) (E.decode c (E.encoded.feedbackRow ρ T c h)) ∂(E.encoded.feedbackHats ρ T))) ∧
    (∀ b ≤ T, CvI InvSqRate (fun m => E.sampleLaw (n m)) (fun m q => E.moment (n m) q b) (α b)) ∧
    ∀ {Ω : Type*} [MeasurableSpace Ω] (Pr : Measure Ω) (q : ∀ m, Ω → E.Sample (n m)),
      (∀ m, Measurable (q m)) → (∀ m, Pr.map (q m) = E.sampleLaw (n m)) →
      (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), JointRowPL f →
        ∀ᵐ ω ∂Pr, Tendsto (fun m => E.average (n m) (q m ω) c f) atTop
          (𝓝 (∫ h, f (fun b => α b) (E.decode c (E.encoded.feedbackRow ρ T c h))
            ∂(E.encoded.feedbackHats ρ T)))) ∧
      (∀ᵐ ω ∂Pr, ∀ b ≤ T, Tendsto (fun m => E.moment (n m) (q m ω) b) atTop (𝓝 (α b))) ∧
      ∀ {l : ℕ} (Θ : ℕ → Ω → Fin l → ℝ) (Θ₀ : Fin l → ℝ),
        (∀ᵐ ω ∂Pr, Tendsto (fun m => Θ m ω) atTop (𝓝 Θ₀)) →
        ∀ (c : C) (f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ), ParamRowPL f →
          ∀ᵐ ω ∂Pr, Tendsto (fun m => E.average (n m) (q m ω) c (f (Θ m ω))) atTop
            (𝓝 (∫ h, f Θ₀ (fun b => α b) (E.decode c (E.encoded.feedbackRow ρ T c h))
              ∂(E.encoded.feedbackHats ρ T))) := by
  obtain ⟨⟨L', p', PE⟩, hTE⟩ := E.encoded_pl P hT
  have havg (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) :
      CvI InvSqRate (fun m => E.sampleLaw (n m)) (fun m q => E.average (n m) q c f)
        (∫ h, f (fun b => α b) (E.decode c (E.encoded.feedbackRow ρ T c h)) ∂(E.encoded.feedbackHats ρ T)) := by
    obtain ⟨Lg, pg, hg⟩ := E.decode_test c f hf
    -- P68's localized concentration on the encoded program, read back through the sampled inputs.
    have hc : CvI InvSqRate (fun m => law S (n m))
        (fun m W => E.encoded.feedbackAverage (n m) W T c (fun μ u => f μ (E.decode c u)))
        (∫ h, f (fun b => α b) (E.decode c (E.encoded.feedbackRow ρ T c h)) ∂(E.encoded.feedbackHats ρ T)) :=
      (CvI.congr (classRowModel_average ρ c n _)
        (ProgramsModes.classAverage_complete PE hρ hn c _ ⟨Lg, pg, hg⟩)).congr_lim
        (classRowModel_feedbackHats (S := E.encoded) ρ c n fun μ u => f μ (E.decode c u))
    exact E.transfer_invSq ρ hρ hn (fun N q => E.average N q c f)
      (fun N => E.measurable_average P N c f hf.continuous) (CvI.congr (fun m W => (E.average_sample _ W c f).symm) hc)
  have hmom (b : ℕ) (hb : b ≤ T) :
      CvI InvSqRate (fun m => E.sampleLaw (n m)) (fun m q => E.moment (n m) q b) (α b) := by
    obtain ⟨hp, he, hd⟩ := E.momentTest_spec P hT b hb
    -- Register b is the joint moment test at its own class; its frozen limit is ZMoment.
    refine ((havg _ _ hp).congr fun m q => he (n m) q).congr_lim ?_
    rw [alpha_eq_feedback_expect E.encoded ρ PE hρ hTE b hb]
    exact integral_congr_ae (ae_of_all _ fun h => hd _ _)
  refine ⟨havg, hmom, fun Pr q hq hlaw => ?_⟩
  have has (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) :=
    ProgramsAS.ae_tendsto_of_invSq (havg c f hf) Pr q hq hlaw
  refine ⟨has, ProgramsAS.ae_all_tendsto_of_invSq (fun b hb => hmom b hb) Pr q hq hlaw, fun Θ Θ₀ hΘ c f hf => ?_⟩
  -- The target does not move, so it is bounded.
  filter_upwards [ParamRowPL.ae_tendsto (A := fun m ω => E.average (n m) (q m ω) c)
    (fun m ω _ _ _ _ h => E.average_sub_le _ _ c h)
    (fun _ f => ∫ h, f (fun b => α b) (E.decode c (E.encoded.feedbackRow ρ T c h)) ∂(E.encoded.feedbackHats ρ T))
    (fun _ _ => isBoundedUnder_const) (fun f hf => (has c f hf).mono fun _ h => tendsto_sub_nhds_zero_iff.2 h)
    Θ Θ₀ hΘ hf] with ω h
  exact tendsto_sub_nhds_zero_iff.1 h

/-- TP2 BP-like VarDim⁺ [F:577-636] (9a#22), PL form, proportional schedules only: InvSqRate and a.s. -/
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
      (∀ᵐ ω ∂Pr, ∀ b ≤ T, Tendsto (fun m => E.moment (n m) (q m ω) b) atTop (𝓝 (α b))) ∧
      ∀ {l : ℕ} (Θ : ℕ → Ω → Fin l → ℝ) (Θ₀ : Fin l → ℝ),
        (∀ᵐ ω ∂Pr, Tendsto (fun m => Θ m ω) atTop (𝓝 Θ₀)) →
        ∀ (c : C) (f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ), ParamRowPL f →
          ∀ᵐ ω ∂Pr, Tendsto (fun m => E.average (n m) (q m ω) c (f (Θ m ω))) atTop
            (𝓝 (∫ u : Fin T → ℝ, f Θ₀ (fun b : Fin T => α b) u ∂(E.rowLaw ρ c))) := by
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
  obtain ⟨has, hmas, hpar⟩ := (cdc_plus_initial_master_as E ρ P hT hρ n hn).2.2 Pr q hq hlaw
  exact ⟨fun c f hf => (has c f hf).mono fun ω h => hlim c f hf ▸ h, hmas, fun Θ Θ₀ hΘ c f hf =>
    (hpar Θ Θ₀ hΘ c f hf).mono fun ω h => hlim c (f Θ₀) (hf.freeze Θ₀) ▸ h⟩

end TensorEngine.VardimReal
