import TensorEngine.Proofs.Programs.BPLikePlus.ClassCovariance
import TensorEngine.Proofs.Programs.BPLikePlus.ClassTests

open MeasureTheory ProbabilityTheory Filter Topology
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] [Fintype C] {S : Spec C} {D T : ℕ}
  (E : ClassSeeds S D T) (ρ : C → ℝ) {L : ℝ} {p : ℕ}
local notation "α" => E.encoded.alpha ρ

private theorem decoded_average_limit (P : FeedbackPLProgram E.encoded T L p) (hρ : ∀ c, 0 < ρ c)
    (u : ℕ → C → ℕ) (hr : ∀ c, Tendsto (fun m => (u m c : ℝ) / m) atTop (𝓝 (ρ c)))
    (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) {a : ℝ}
    (ha : (∫ h : EuclideanSpace ℝ (Fin T), f (fun b : Fin T => α b)
      (E.decode c (E.encoded.feedbackRow ρ T c h)) ∂(E.encoded.feedbackHats ρ T)) = a) :
    CvPAndLr (Ω := fun m => WIdx S (u m) → ℝ) (fun m => law S (u m))
      (fun m W => E.average (u m) (E.sample (u m) W) c f) a := by
  let g (m z : Fin T → ℝ) : ℝ := f m (E.decode c z)
  have hg : JointRowPL g := E.decode_test c f hf
  obtain ⟨Lg, pg, hpl⟩ := hg
  -- Apply both convergence results to the same test on the encoded row.
  have hp := feedback_average_cvp E.encoded ρ P hρ u hr c g hpl
  have h := feedback_average_lr (S := E.encoded) ρ P hρ u hr c g ⟨Lg, pg, hpl⟩ hp
  -- Encoding preserves the matrix dimensions, hence the raw index type and product law by definition.
  change CvPAndLr (Ω := fun m => WIdx E.encoded (u m) → ℝ) (fun m => law E.encoded (u m))
    (fun m W => E.average (u m) (E.sample (u m) W) c f) a
  exact CvPAndLr.congr h (fun m W => (E.average_sample (u m) W c f).symm) ha

/-- Under TP2 parity each decoded limit row has TP2's class law N(μ^c, Σ^c) with the covariance of [F:544–564]. -/
theorem ClassSeeds.decoded_bplike_law (P : FeedbackPLProgram E.body T L p) (hρ : ∀ c, 0 < ρ c)
    (rd : Fin S.M → Bool) (hBP : E.BPLike rd) :
    E.Covariance ρ ∧ ∀ c, HasLaw (fun h => E.decode c (E.encoded.feedbackRow ρ T c h)) (E.rowLaw ρ c)
      (E.encoded.feedbackHats ρ T) := by
  obtain ⟨L', p', PE⟩ := E.encoded_feedback_pl P
  have hB := E.encoded_bplike P rd hBP
  have hz := feedback_coef_zero E.encoded ρ PE hρ (feedback_opposite_orthogonal E.encoded ρ PE hρ rd hB
    (fun m c => ⌊ρ c * m⌋₊) (fun c => (tendsto_nat_floor_mul_div_atTop (hρ c).le).comp tendsto_natCast_atTop_atTop))
  have hc := feedback_class_law E.encoded ρ PE hρ hz
  have hu := fun c => E.decoded_class_law ρ c (hc c).1 (hc c).2
  exact ⟨E.decoded_covariance ρ PE hρ hc hu, hu⟩

set_option maxHeartbeats 400000 in
/-- TP2 VarDim⁺ for jointly PL feedback and tests with computed scalars, in probability and every integral Lʳ (r ≥ 1). Almost-sure coverage on general width schedules remains open. -/
theorem cdc_bplike_plus_master_real_ratios (P : FeedbackPLProgram E.body T L p) (hT : E.body.MomentPL T)
    (hρ : ∀ c, 0 < ρ c) (rd : Fin S.M → Bool) (hBP : E.BPLike rd)
    (n : ℕ → C → ℕ) (w : ℕ → ℕ) (hw : Tendsto w atTop atTop)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) :
    E.Covariance ρ ∧
    (∀ (b : ℕ) (hb : b ≤ T), α b = ∫ u : Fin T → ℝ,
      E.body.ψ b (fun j : Fin b => α j) (fun i => u (Fin.castLE hb i)) ∂(E.rowLaw ρ (S.momentClass b))) ∧
    (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), JointRowPL f →
      CvPAndLr (Ω := fun m => E.Sample (n m)) (fun m => E.sampleLaw (n m))
        (fun m q => E.average (n m) q c f) (∫ u : Fin T → ℝ, f (fun b : Fin T => α b) u ∂(E.rowLaw ρ c))) ∧
    (∀ (c : C) {d : ℕ} (v : Fin d → ℝ) (B : Matrix (Fin d) (Fin T) ℝ) (f : (Fin d → ℝ) → ℝ)
      {Lf : ℝ} {pf : ℕ}, Limits.PseudoLipschitz f Lf pf →
      CvPAndLr (Ω := fun m => E.Sample (n m)) (fun m => E.sampleLaw (n m))
        (fun m q => empiricalAverage S (n m) (E.run (n m) q T) c (fun u => f (v + B *ᵥ u)))
        (∫ z : Fin d → ℝ, f z ∂(IV.ivRow (d := d) (v + B *ᵥ E.rowMean c) (B * E.rowCov ρ c * Bᵀ)))) ∧
    ∀ (b : ℕ), b ≤ T → CvPAndLr (Ω := fun m => E.Sample (n m)) (fun m => E.sampleLaw (n m))
      (fun m q => E.moment (n m) q b) (α b) := by
  obtain ⟨⟨L', p', PE⟩, hTE⟩ := E.encoded_pl P hT
  obtain ⟨hcov, hu⟩ := E.decoded_bplike_law ρ P hρ rd hBP
  have hInt (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) :
      (∫ h, f (fun b => α b) (E.decode c (E.encoded.feedbackRow ρ T c h)) ∂(E.encoded.feedbackHats ρ T)) =
        ∫ u, f (fun b => α b) u ∂(E.rowLaw ρ c) := by
    -- Fix the limiting registers before transporting the row test through its Gaussian law.
    have hm : Measurable (f (fun b : Fin T => α b)) :=
      hf.continuous.measurable.comp (measurable_const.prodMk measurable_id)
    exact (hu c).integral_comp hm.aestronglyMeasurable
  have hmoment (b : ℕ) (hb : b ≤ T) :
      α b = ∫ u, E.momentTest b hb (fun j => α j) u ∂(E.rowLaw ρ (S.momentClass b)) := by
    obtain ⟨hp, _, he⟩ := E.momentTest_spec P hT b hb
    -- Compare both tests under the same hat law at register b's own class.
    have hα := alpha_eq_feedback_expect E.encoded ρ PE hρ hTE b hb
    have htest := hInt (S.momentClass b) (E.momentTest b hb) hp
    refine hα.trans (Eq.trans ?_ htest)
    apply integral_congr_ae
    exact ae_of_all _ fun h => (he (fun j => α j) (E.encoded.feedbackRow ρ T (S.momentClass b) h)).symm
  have havg (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) :
      CvPAndLr (Ω := fun m => E.Sample (n m)) (fun m => E.sampleLaw (n m))
        (fun m q => E.average (n m) q c f) (∫ u : Fin T → ℝ, f (fun b : Fin T => α b) u ∂(E.rowLaw ρ c)) :=
    E.transfer_limit ρ hρ n w hw hn (fun N q => E.average N q c f)
      (fun N => E.measurable_average P N c f hf.continuous) _
      (fun u hr => decoded_average_limit E ρ PE hρ u hr c f hf (hInt c f hf))
  refine ⟨hcov, hmoment, havg, ?_, ?_⟩
  · intro c d v B f Lf pf hf
    obtain ⟨hg, he⟩ := affine_class_test (E.rowMean c) (E.rowCov ρ c) (hcov.psd c) v B f hf
    -- Ignoring the registers gives the empirical affine test with the projected Gaussian limit.
    exact CvPAndLr.congr (havg c (fun _ u => f (v + B *ᵥ u)) hg) (fun _ _ => rfl) he
  · intro b hb
    obtain ⟨hp, he, _⟩ := E.momentTest_spec P hT b hb
    -- The full-horizon test reads register b pointwise, including the terminal register.
    exact CvPAndLr.congr (havg (S.momentClass b) (E.momentTest b hb) hp)
      (fun m q => he (n m) q) (hmoment b hb).symm

end TensorEngine.VardimReal
