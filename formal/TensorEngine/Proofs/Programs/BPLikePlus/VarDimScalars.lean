/- The claims `vardim_initial_scalars_*` (`tensor_engine/claims/vardim_pl.py`): VarDim⁺ with Gaussian initial vectors
   and random initial scalars. Proof: `encoded_setScalars` masks the registers below `D`, so `scalars_balanced_rate`
   for `E.encoded` bounds the register-uniform bad events (`random_scalars_balanced_rate`); Borel–Cantelli on them
   (`ae_tendsto_of_register_tails`) gives almost-sure tracking on balanced summable and ratio schedules, and their
   decay the in-probability form. -/
import TensorEngine.Proofs.Programs.BPLikePlus.VarDimFeedbackWitness
import TensorEngine.Proofs.VardimPL.ScalarsAS

open MeasureTheory Filter Topology
open scoped ENNReal MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal

open Programs VardimRate ProgramsModes

variable {C : Type} [DecidableEq C] {S : Spec C} {D T r : ℕ}

namespace ClassSeeds

variable (E : ClassSeeds S D T)

/-- The same input seeds for the program reading the registers `c`. -/
def setScalars (c : Fin r → ℝ) : ClassSeeds (S.setScalars c) D T := { E with }

variable (D) in
/-- Registers on input slots read as the slots' zero moments. -/
private def inputMask (c : Fin r → ℝ) : Fin r → ℝ := fun b => if (b : ℕ) < D then 0 else c b

/-- Registers of the user program are the encoded program's registers masked below `D`. -/
private theorem encoded_setScalars (c : Fin r → ℝ) :
    (E.setScalars c).encoded = E.encoded.setScalars (inputMask D c) := by
  have hψ : (E.setScalars c).encoded.ψ = (E.encoded.setScalars (inputMask D c)).ψ := by
    funext k μ u
    simp only [encoded, body, setScalars, Spec.setScalars, inputMask]
    split_ifs <;> rfl
  exact congrArg (fun ψ => { E.encoded with ψ := ψ }) hψ

omit [DecidableEq C] in
/-- The same holds before encoding. -/
private theorem body_setScalars (c : Fin r → ℝ) : (E.setScalars c).body = E.body.setScalars (inputMask D c) := by
  have hψ : (E.setScalars c).body.ψ = (E.body.setScalars (inputMask D c)).ψ := by
    funext k μ u
    simp only [body, Spec.setScalars, inputMask]
    split_ifs <;> rfl
  exact congrArg (fun ψ => { E.body with ψ := ψ }) hψ

omit [DecidableEq C] in
/-- Registers keep the joint PL constants and the final read's regularity, so `cdc_plus_initial_master_as`,
    `cdc_bplike_plus_master_as` and `class_zdot_identification` apply at `E.setScalars c₀`. -/
theorem feedbackPL_setScalars {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.body T L p) (c : Fin r → ℝ) :
    FeedbackPLProgram (E.setScalars c).body T L p ∧ (E.body.MomentPL T → (E.setScalars c).body.MomentPL T) := by
  rw [E.body_setScalars c]
  refine ⟨P.setScalars _, fun hT => ?_⟩
  by_cases h : T < r
  · refine ⟨1, 0, fun v w => ?_⟩
    simp only [Spec.setScalars, dite_eq_left h, sub_self, abs_zero]
    positivity
  · simpa only [Spec.MomentPL, Spec.setScalars, dite_eq_right h] using hT

/-- Input slots do not read moments, so the sampled inputs do not depend on the registers. -/
private theorem sample_setScalars (c : Fin r → ℝ) (N : C → ℕ) (W : WIdx S N → ℝ) :
    (E.setScalars c).sample N W = E.sample N W := by
  have h : (E.setScalars c).rawRows N W = E.rawRows N W := by
    funext a j i
    have hj : (j : ℕ) < N (S.target (S.mat (E.slot ⟨a, i⟩))) := by
      rw [E.target_eq, Equiv.symm_apply_apply]
      exact j.isLt
    exact ((E.setScalars c).execute_seed N W (E.slot ⟨a, i⟩) j hj).trans
      (E.execute_seed N W (E.slot ⟨a, i⟩) j hj).symm
  unfold sample
  rw [h]
  rfl

/-- Masking is 1-Lipschitz in the sup norm. -/
private theorem norm_inputMask_sub_le (c c' : Fin r → ℝ) : ‖inputMask D c - inputMask D c'‖ ≤ ‖c - c'‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun b => by
    simp only [Pi.sub_apply, inputMask]
    split_ifs
    · simp
    · exact norm_le_pi_norm (c - c') b

/-- A class average with registers is the encoded program's with the masked registers. -/
private theorem average_setScalars (c : Fin r → ℝ) (N : C → ℕ) (W : WIdx S N → ℝ) (cl : C)
    (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) :
    (E.setScalars c).average N (E.sample N W) cl f =
      classAverage (E.encoded.setScalars (inputMask D c)) T cl N (E.rowTest cl f) W := by
  rw [← E.sample_setScalars c]
  refine ((E.setScalars c).average_sample N W cl f).trans ?_
  change Spec.feedbackAverage { E.encoded.setScalars (inputMask D c) with ψ := (E.setScalars c).encoded.ψ } N W T
    cl (fun μ u => f μ (E.decode cl u)) = _
  rw [congrArg Spec.ψ (E.encoded_setScalars c)]
  simp only [classAverage, classRows, rowTest, Spec.feedbackAverage, empiricalAverage, Fin.append_left,
    Fin.append_right]

/-- So is its limit. -/
private theorem rowLimit_setScalars [Fintype C] (c : Fin r → ℝ) (ρ : C → ℝ) (cl : C)
    (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) :
    (E.setScalars c).rowLimit ρ cl f =
      (E.encoded.setScalars (inputMask D c)).classRowLimit T ρ cl (E.rowTest cl f) := by
  rw [← (E.setScalars c).classRowLimit_rowTest, E.encoded_setScalars]
  rfl

/-- A moment's coordinate is a joint row test. -/
private theorem jointRowPL_moment (b : Fin T) : JointRowPL fun (μ _ : Fin T → ℝ) => μ b := by
  unfold JointRowPL
  exact ⟨1, 0, pseudoLipschitz_coord (Fin.castAdd T b)⟩

/-- On a nonempty class, a moment below `T` is the class average of its coordinate. -/
private theorem average_moment {N : C → ℕ} (q : E.Sample N) {cl : C} (hN : 0 < N cl) (b : Fin T) :
    E.average N q cl (fun μ _ => μ b) = E.moment N q b := by
  have hN' : (N cl : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hN.ne'
  simp only [average, empiricalAverage, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- The limit of a moment's coordinate is the moment's limit. -/
private theorem rowLimit_moment [Fintype C] (ρ : C → ℝ) (cl : C) (b : Fin T) :
    E.rowLimit ρ cl (fun μ _ => μ b) = E.encoded.alpha ρ b := by
  simp [rowLimit]

variable [Fintype C] [Nonempty C] {L : ℝ} {p : ℕ}

/-- **Random initial scalars on a balanced box**: at every order `s` there is `δ > 0` such that, off an event of mass
    `O((min N)⁻ˢ)`, every register within `δ` of `c₀` gives a class average within `ε` of the limit frozen at `c₀`
    at the profile's own ratios. -/
theorem random_scalars_balanced_rate (P : FeedbackPLProgram E.body T L p) (c₀ : Fin r → ℝ) (c : C)
    {f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ} (hf : JointRowPL f) {R ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ δ : ℝ, 0 < δ ∧ ∃ K : ℝ, 0 ≤ K ∧ ∀ N : C → ℕ, Balanced N R (minDim N) →
      law S N {W | ∃ θ : Fin r → ℝ, ‖θ - c₀‖ ≤ δ ∧
        ε ≤ |(E.setScalars θ).average N (E.sample N W) c f - (E.setScalars c₀).rowLimit (minimumRatios N) c f|} ≤
        ENNReal.ofReal (K * (minDim N : ℝ) ^ (-(s : ℤ))) := by
  obtain ⟨L', p', PE⟩ := E.encoded_feedback_pl P
  obtain ⟨Lg, pg, hg⟩ := E.decode_test c f hf
  obtain ⟨δ, hδ, K, hK, h⟩ := scalars_balanced_rate PE hg c (inputMask D c₀) (R := R) hε s
  refine ⟨δ, hδ, K, hK, fun N hN => (measure_mono ?_).trans (h N hN)⟩
  rintro W ⟨θ, hθ, hW⟩
  refine ⟨inputMask D θ, (norm_inputMask_sub_le θ c₀).trans hθ, ?_⟩
  rwa [E.average_setScalars, E.rowLimit_setScalars] at hW

/-- The almost-sure form on any eventually balanced schedule along which box rates of order `s` sum. -/
private theorem random_scalars_as_core (P : FeedbackPLProgram E.body T L p) (n : ℕ → C → ℕ) {R : ℝ}
    (hev : ∀ᶠ m in atTop, Balanced (n m) R (minDim (n m))) {s : ℕ}
    (hsum : ∀ {bad : (C → ℕ) → ℝ≥0∞} {K : ℝ}, (∀ N, bad N ≠ ∞) → 0 ≤ K →
      (∀ N, Balanced N R (minDim N) → bad N ≤ ENNReal.ofReal (K * (minDim N : ℝ) ^ (-(s : ℤ)))) →
      ∑' m, bad (n m) ≠ ∞)
    (c₀ : Fin r → ℝ) {Ω : Type*} [MeasurableSpace Ω] (Pr : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, Pr.map (W m) = law S (n m)) (θ : ℕ → Ω → Fin r → ℝ)
    (hθ : ∀ᵐ ω ∂Pr, Tendsto (fun m => θ m ω) atTop (𝓝 c₀)) :
    (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), JointRowPL f →
      ∀ᵐ ω ∂Pr, Tendsto (fun m => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c f -
        (E.setScalars c₀).rowLimit (minimumRatios (n m)) c f) atTop (𝓝 0)) ∧
    (∀ᵐ ω ∂Pr, ∀ b < T, Tendsto (fun m => (E.setScalars (θ m ω)).moment (n m) (E.sample (n m) (W m ω)) b -
      (E.setScalars c₀).encoded.alpha (minimumRatios (n m)) b) atTop (𝓝 0)) ∧
    ∀ {l : ℕ} (Θ : ℕ → Ω → Fin l → ℝ) (Θ₀ : Fin l → ℝ),
      (∀ᵐ ω ∂Pr, Tendsto (fun m => Θ m ω) atTop (𝓝 Θ₀)) →
      ∀ (c : C) (f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ), ParamRowPL f →
        ∀ᵐ ω ∂Pr, Tendsto (fun m => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c (f (Θ m ω)) -
          (E.setScalars c₀).rowLimit (minimumRatios (n m)) c (f Θ₀)) atTop (𝓝 0) := by
  have havg (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) : ∀ᵐ ω ∂Pr,
      Tendsto (fun m => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c f -
        (E.setScalars c₀).rowLimit (minimumRatios (n m)) c f) atTop (𝓝 0) :=
    ae_tendsto_of_register_tails (X := fun m x V => (E.setScalars x).average (n m) (E.sample (n m) V) c f)
      (fun ε hε => by
        obtain ⟨δ, hδ, K, hK, h⟩ := E.random_scalars_balanced_rate P c₀ c hf (R := R) hε s
        exact ⟨δ, hδ, hsum (fun _ => measure_ne_top _ _) hK h⟩) Pr W hW hlaw θ hθ
  refine ⟨havg, ?_, fun Θ Θ₀ hΘ c f hf => ?_⟩
  · -- A moment is the class average of its coordinate on any class.
    let cl := Classical.arbitrary C
    filter_upwards [ae_all_iff.2 fun b : Fin T => havg cl _ (jointRowPL_moment b)] with ω hω b hb
    refine (tendsto_congr' ?_).1 (hω ⟨b, hb⟩)
    filter_upwards [hev] with m hm
    exact congrArg₂ (· - ·) ((E.setScalars (θ m ω)).average_moment (E.sample (n m) (W m ω)) (hm.pos cl) ⟨b, hb⟩)
      ((E.setScalars c₀).rowLimit_moment _ cl ⟨b, hb⟩)
  -- The moving target stays bounded on the box.
  refine ParamRowPL.ae_tendsto (A := fun m ω => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c)
    (fun m ω _ _ _ _ h => (E.setScalars (θ m ω)).average_sub_le _ _ c h)
    (fun m f => (E.setScalars c₀).rowLimit (minimumRatios (n m)) c f) (fun f hf => ?_) (havg c) Θ Θ₀ hΘ hf
  obtain ⟨B, hB⟩ := (E.setScalars c₀).rowLimit_bounded (E.feedbackPL_setScalars P c₀).1 c hf R
  exact isBoundedUnder_of_eventually_le (hev.mono fun m hm => hB (n m) hm)

/-- **Random initial scalars with Gaussian initial vectors on balanced summable schedules** (TP2 [F:577-636] under
    [F:298-301], TP3 [A:366-379] with [A:31], with a moving limit in place of ratio convergence): under every
    coupling of the seed and registers `θ_m → c₀` a.s. with no measurability, class averages, moments below `T` and
    tests in external `Θ_m → Θ₀` track their limits frozen at `c₀` at the profile's own ratios. -/
theorem random_scalars_as_of_summable (P : FeedbackPLProgram E.body T L p) (n : ℕ → C → ℕ) {R : ℝ}
    (hbox : ∀ m, Balanced (n m) R (minDim (n m))) {s : ℕ} (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    (c₀ : Fin r → ℝ) {Ω : Type*} [MeasurableSpace Ω] (Pr : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, Pr.map (W m) = law S (n m)) (θ : ℕ → Ω → Fin r → ℝ)
    (hθ : ∀ᵐ ω ∂Pr, Tendsto (fun m => θ m ω) atTop (𝓝 c₀)) :
    (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), JointRowPL f →
      ∀ᵐ ω ∂Pr, Tendsto (fun m => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c f -
        (E.setScalars c₀).rowLimit (minimumRatios (n m)) c f) atTop (𝓝 0)) ∧
    (∀ᵐ ω ∂Pr, ∀ b < T, Tendsto (fun m => (E.setScalars (θ m ω)).moment (n m) (E.sample (n m) (W m ω)) b -
      (E.setScalars c₀).encoded.alpha (minimumRatios (n m)) b) atTop (𝓝 0)) ∧
    ∀ {l : ℕ} (Θ : ℕ → Ω → Fin l → ℝ) (Θ₀ : Fin l → ℝ),
      (∀ᵐ ω ∂Pr, Tendsto (fun m => Θ m ω) atTop (𝓝 Θ₀)) →
      ∀ (c : C) (f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ), ParamRowPL f →
        ∀ᵐ ω ∂Pr, Tendsto (fun m => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c (f (Θ m ω)) -
          (E.setScalars c₀).rowLimit (minimumRatios (n m)) c (f Θ₀)) atTop (𝓝 0) :=
  E.random_scalars_as_core P n (Eventually.of_forall hbox)
    (@fun _ _ _ hK h => tsum_ne_top_of_box_rate hK h n hbox hs) c₀ Pr W hW hlaw θ hθ

/-- Along ratios `n_c / w → ρ_c > 0`, the moving limit frozen at `c₀` tends to the limit at ρ. -/
private theorem rowLimit_ratio_tendsto (P : FeedbackPLProgram E.body T L p) (c₀ : Fin r → ℝ) (c : C)
    {f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ} (hf : JointRowPL f) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ)
    {w : ℕ → ℝ} (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) :
    Tendsto (fun m => (E.setScalars c₀).rowLimit (minimumRatios (n m)) c f) atTop
      (𝓝 ((E.setScalars c₀).rowLimit ρ c f)) := by
  obtain ⟨L', p', PE⟩ := E.encoded_feedback_pl P
  obtain ⟨Lg, pg, hg⟩ := E.decode_test c f hf
  simp only [E.rowLimit_setScalars]
  exact classRowLimit_minimumRatios_tendsto (f := E.rowTest c f) _ (PE.setScalars (inputMask D c₀)) hg c hρ n hn

/-- **Random initial scalars with Gaussian initial vectors on ratio schedules** (TP2 [F:577-636] under
    [F:298-301], TP3 [A:366-379] with [A:31]): with `n_c / w → ρ_c > 0` and summable `w⁻ˢ` (proportional schedules
    are `w = m + 1`), under every coupling of the seed and registers `θ_m → c₀` a.s. with no measurability, class
    averages, moments below `T` and tests in external `Θ_m → Θ₀` converge a.s. to their limits frozen at `c₀`. -/
theorem random_scalars_as (P : FeedbackPLProgram E.body T L p) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ)
    {w : ℕ → ℝ} (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) {s : ℕ}
    (hs : (∑' m, ((ENNReal.ofReal (w m))⁻¹) ^ s) ≠ ∞) (c₀ : Fin r → ℝ) {Ω : Type*} [MeasurableSpace Ω]
    (Pr : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ) (hW : ∀ m, Measurable (W m))
    (hlaw : ∀ m, Pr.map (W m) = law S (n m)) (θ : ℕ → Ω → Fin r → ℝ)
    (hθ : ∀ᵐ ω ∂Pr, Tendsto (fun m => θ m ω) atTop (𝓝 c₀)) :
    (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), JointRowPL f →
      ∀ᵐ ω ∂Pr, Tendsto (fun m => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c f) atTop
        (𝓝 ((E.setScalars c₀).rowLimit ρ c f))) ∧
    (∀ᵐ ω ∂Pr, ∀ b < T,
      Tendsto (fun m => (E.setScalars (θ m ω)).moment (n m) (E.sample (n m) (W m ω)) b) atTop
        (𝓝 ((E.setScalars c₀).encoded.alpha ρ b))) ∧
    ∀ {l : ℕ} (Θ : ℕ → Ω → Fin l → ℝ) (Θ₀ : Fin l → ℝ),
      (∀ᵐ ω ∂Pr, Tendsto (fun m => Θ m ω) atTop (𝓝 Θ₀)) →
      ∀ (c : C) (f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ), ParamRowPL f →
        ∀ᵐ ω ∂Pr, Tendsto
          (fun m => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c (f (Θ m ω)))
          atTop (𝓝 ((E.setScalars c₀).rowLimit ρ c (f Θ₀))) := by
  obtain ⟨R, a, ha, hev⟩ := eventually_balanced_minDim hρ hn
  -- Box rates sum along the schedule, since eventually `min n ≥ a w`.
  have hsum {bad : (C → ℕ) → ℝ≥0∞} {K : ℝ} (hb : ∀ N, bad N ≠ ∞) (hK : 0 ≤ K)
      (h : ∀ N, Balanced N R (minDim N) → bad N ≤ ENNReal.ofReal (K * (minDim N : ℝ) ^ (-(s : ℤ)))) :
      ∑' m, bad (n m) ≠ ∞ := by
    obtain ⟨K', hK', hle⟩ := tail_le_of_minDim (n := n) (bad := fun m => bad (n m)) hK ha
      (hev.mono fun m hm => ⟨hm.2.1, hm.2.2, h _ hm.1⟩)
    refine tsum_ne_top_of_eventually_le (fun m => hb (n m)) hle ?_
    rw [ENNReal.tsum_mul_left]
    exact ENNReal.mul_ne_top hK' hs
  obtain ⟨h1, h2, h3⟩ := E.random_scalars_as_core P n (hev.mono fun m hm => hm.1) hsum c₀ Pr W hW hlaw θ hθ
  refine ⟨fun c f hf => (h1 c f hf).mono fun ω h => ?_, h2.mono fun ω h b hb => ?_,
    fun Θ Θ₀ hΘ c f hf => (h3 Θ Θ₀ hΘ c f hf).mono fun ω h => ?_⟩
  · simpa using h.add (E.rowLimit_ratio_tendsto P c₀ c hf hρ n hn)
  · have hα := E.rowLimit_ratio_tendsto P c₀ (Classical.arbitrary C) (jointRowPL_moment ⟨b, hb⟩) hρ n hn
    simp only [rowLimit_moment] at hα
    simpa using (h b hb).add hα
  · simpa using h.add (E.rowLimit_ratio_tendsto P c₀ c (hf.freeze Θ₀) hρ n hn)

/-- **Random initial scalars in probability on balanced schedules**: with `min n_m → ∞` and no summability, if
    `θ_m → c₀` in outer probability (no measurability), the outer probability that a class average deviates by `ε`
    from its limit frozen at `c₀` at the profile's own ratios tends to 0, under every coupling of the seed. -/
theorem random_scalars_in_probability (P : FeedbackPLProgram E.body T L p) (n : ℕ → C → ℕ) {R : ℝ}
    (hbox : ∀ m, Balanced (n m) R (minDim (n m))) (hmin : Tendsto (fun m => minDim (n m)) atTop atTop)
    (c₀ : Fin r → ℝ) {Ω : Type*} [MeasurableSpace Ω] (Pr : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, Pr.map (W m) = law S (n m)) (θ : ℕ → Ω → Fin r → ℝ)
    (hθ : ∀ δ > (0 : ℝ), Tendsto (fun m => Pr {ω | δ < ‖θ m ω - c₀‖}) atTop (𝓝 0)) (c : C)
    {f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ} (hf : JointRowPL f) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun m => Pr {ω | ε ≤ |(E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c f -
      (E.setScalars c₀).rowLimit (minimumRatios (n m)) c f|}) atTop (𝓝 0) := by
  refine tendsto_measure_of_register_tails (μ := fun m => law S (n m))
    (X := fun m x V => (E.setScalars x).average (n m) (E.sample (n m) V) c f) (fun ε hε => ?_) Pr W hW hlaw θ hθ hε
  obtain ⟨δ, hδ, K, hK, h⟩ := E.random_scalars_balanced_rate P c₀ c hf (R := R) hε 1
  have h0 : Tendsto (fun m => K * (minDim (n m) : ℝ) ^ (-((1 : ℕ) : ℤ))) atTop (𝓝 0) := by
    simpa only [Nat.cast_one, zpow_neg, zpow_one, mul_zero, Function.comp_def] using
      (tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.comp hmin)).const_mul K
  refine ⟨δ, hδ, tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds ?_ (fun _ => zero_le)
    fun m => h (n m) (hbox m)⟩
  simpa only [ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal h0

end ClassSeeds

namespace VarDimWitness

/-- Registers moved by `a / (m + 1)` converge. -/
private theorem moved_tendsto (c₀ : Fin r → ℝ) (a : ℝ) :
    Tendsto (fun m : ℕ => fun b => c₀ b + a / (m + 1)) atTop (𝓝 c₀) := tendsto_pi_nhds.2 fun b => by
  have h := tendsto_const_nhds (x := c₀ b) |>.add (tendsto_one_div_add_atTop_nhds_zero_nat.const_mul a)
  rw [mul_zero, add_zero] at h
  exact h.congr fun m => by rw [mul_one_div]

/-- The headline on `seeds`: the encoded instruction 3 reads register 2, which replaces moment 2, and the class-0
    input has mean 1; widths `n = m` (ratio schedule with `w = m + 1`), the independent coupling, registers moved by
    `1 / (m + 1)` on any set. -/
theorem random_scalars (c₀ : Fin 3 → ℝ) (A : Set (∀ m : ℕ, WIdx spec (fun _ => m) → ℝ)) (c : Fin 2)
    {f : (Fin 4 → ℝ) → (Fin 4 → ℝ) → ℝ} (hf : JointRowPL f) :
    (∀ i, seeds.mean 0 i = 1) ∧ (∀ (x : Fin 3 → ℝ) μ u, (seeds.setScalars x).encoded.ψ 2 μ u = x 2) ∧
      (∀ (x : Fin 3 → ℝ) μ u, (seeds.setScalars x).encoded.φ 3 μ u = (1 + μ 2) * u 1 * u 2) ∧
      ∀ᵐ ω ∂Measure.infinitePi fun m : ℕ => law spec fun _ => m, Tendsto (fun m : ℕ =>
        (seeds.setScalars fun b => c₀ b + A.indicator (fun _ => (1 : ℝ)) ω / (m + 1)).average (fun _ => m)
          (seeds.sample (fun _ => m) (ω m)) c f) atTop
        (𝓝 ((seeds.setScalars c₀).rowLimit (fun _ => 1) c f)) := by
  refine ⟨fun _ => by simp [seeds], fun x μ u => rfl, fun x μ u => ?_, ?_⟩
  · -- The class-1 input coordinate decodes to itself: mean 0, covariance 1.
    have h1 : seeds.decode 1 u 1 = u 1 := by
      let z : Fin (seeds.dim 1) := ⟨0, Nat.one_pos⟩
      have hc : seeds.cov 1 = 1 := rfl
      show (if (1 : Fin 2) = 1 then seeds.mean 1 z +
        ∑ l, CFC.sqrt (seeds.cov 1) z l * eg u (seeds.slot ⟨1, l⟩) else 0) = u 1
      rw [hc, CFC.sqrt_one]
      change (if (1 : Fin 2) = 1 then (if (1 : Fin 2) = 0 then (1 : ℝ) else 0) +
        ∑ l : Fin 1, (1 : Matrix (Fin 1) (Fin 1) ℝ) 0 l * eg u 1 else 0) = u 1
      simp [eg]
    have h2 : seeds.decode 1 u 2 = u 2 := by simp [ClassSeeds.decode]
    change (if 3 < 2 then 1 else (1 + μ 2) * seeds.decode 1 u 1 * seeds.decode 1 u 2) = _
    rw [h1, h2]
    simp
  obtain ⟨⟨L, p, P⟩, -⟩ := regular
  have hn : ∀ a : Fin 2,
      Tendsto (fun m : ℕ => (((fun m _ => m : ℕ → Fin 2 → ℕ) m a : ℕ) : ℝ) / ((m : ℝ) + 1)) atTop (𝓝 1) :=
    fun _ => tendsto_natCast_div_add_atTop (1 : ℝ)
  have hs : (∑' m : ℕ, ((ENNReal.ofReal ((m : ℝ) + 1))⁻¹) ^ 2) ≠ ∞ := by
    simpa only [ENNReal.ofReal_add (Nat.cast_nonneg _) zero_le_one, ENNReal.ofReal_natCast, ENNReal.ofReal_one,
      one_div, ENNReal.inv_pow] using Rate.tsum_inv_sq_ne_top ENNReal.one_ne_top
  exact (seeds.random_scalars_as P (fun _ => one_pos) _ hn hs c₀ _
    (fun m (ω : ∀ m : ℕ, WIdx spec (fun _ => m) → ℝ) => ω m) (fun m => measurable_pi_apply m)
    (fun m => Measure.infinitePi_map_eval _ m) _ (ae_of_all _ fun ω => moved_tendsto c₀ _)).1 c f hf

/-- The balanced summable form on `seeds`: on `widths` (ratios (1, 1 + m mod 2), not convergent), the independent
    coupling and registers moved by `1 / (m + 1)` on any set, class averages track their moving limits frozen at
    `c₀`. -/
theorem random_scalars_alternating (c₀ : Fin 3 → ℝ) (A : Set (∀ m : ℕ, WIdx spec (widths m) → ℝ)) (c : Fin 2)
    {f : (Fin 4 → ℝ) → (Fin 4 → ℝ) → ℝ} (hf : JointRowPL f) :
    ∀ᵐ ω ∂Measure.infinitePi fun m : ℕ => law spec (widths m), Tendsto (fun m : ℕ =>
      (seeds.setScalars fun b => c₀ b + A.indicator (fun _ => (1 : ℝ)) ω / (m + 1)).average (widths m)
        (seeds.sample (widths m) (ω m)) c f - (seeds.setScalars c₀).rowLimit (minimumRatios (widths m)) c f) atTop
      (𝓝 0) := by
  obtain ⟨⟨L, p, P⟩, -⟩ := regular
  exact (seeds.random_scalars_as_of_summable P widths widths_balanced widths_summable c₀ _
    (fun m (ω : ∀ m : ℕ, WIdx spec (widths m) → ℝ) => ω m) (fun m => measurable_pi_apply m)
    (fun m => Measure.infinitePi_map_eval _ m) _ (ae_of_all _ fun ω => moved_tendsto c₀ _)).1 c f hf

end VarDimWitness

end TensorEngine.VardimReal
