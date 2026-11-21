import TensorEngine.Proofs.Programs.BPLikePlus.ClassTests

open MeasureTheory ProbabilityTheory Filter Topology
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] [Fintype C] {S : Spec C} {D T : ℕ}
  (E : ClassSeeds S D T) (ρ : C → ℝ) {L : ℝ} {p : ℕ}
local notation "α" => E.encoded.alpha ρ

/-- TP2 VarDim⁺ for jointly PL feedback and tests with computed scalars, in probability and every integral Lʳ (r ≥ 1). Almost-sure coverage on general width schedules remains open. -/
theorem cdc_bplike_plus_master_real_ratios (P : FeedbackPLProgram E.body T L p) (hT : E.body.MomentPL T)
    (hρ : ∀ c, 0 < ρ c) (rd : Fin S.M → Bool) (hBP : E.BPLike rd)
    (n : ℕ → C → ℕ) (w : ℕ → ℕ) (hw : Tendsto w atTop atTop)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) :
    E.Covariance ρ ∧
    (∀ b (hb : b ≤ T), α b = ∫ u, E.body.ψ b (fun j => α j) (fun i => u (Fin.castLE hb i))
      ∂(E.rowLaw ρ (S.momentClass b))) ∧
    (∀ c f, JointRowPL f → CvPAndLr (fun m => E.sampleLaw (n m))
      (fun m q => E.average (n m) q c f) (∫ u, f (fun b => α b) u ∂(E.rowLaw ρ c))) ∧
    (∀ c {d : ℕ} (v : Fin d → ℝ) (B : Matrix (Fin d) (Fin T) ℝ) (f : (Fin d → ℝ) → ℝ)
      {Lf : ℝ} {pf : ℕ}, Limits.PseudoLipschitz f Lf pf →
      CvPAndLr (fun m => E.sampleLaw (n m))
        (fun m q => empiricalAverage S (n m) (E.run (n m) q T) c (fun u => f (v + B *ᵥ u)))
        (∫ z, f z ∂(IV.ivRow (v + B *ᵥ E.rowMean c) (B * E.rowCov ρ c * Bᵀ)))) ∧
    ∀ b ≤ T, CvPAndLr (fun m => E.sampleLaw (n m)) (fun m q => E.moment (n m) q b) (α b) := by
  obtain ⟨⟨L', p', PE⟩, hTE⟩ := E.encoded_pl P hT
  have hB := E.encoded_bplike P rd hBP
  have hz := feedback_coef_zero E.encoded ρ PE hρ (feedback_opposite_orthogonal E.encoded ρ PE hρ rd hB
    (fun m c => ⌊ρ c * m⌋₊) (fun c => (tendsto_nat_floor_mul_div_atTop (hρ c).le).comp tendsto_natCast_atTop_atTop))
  have hc := feedback_class_law E.encoded ρ PE hρ hz
  have hu := fun c => E.decoded_class_law ρ c (hc c).1 (hc c).2
  have hcov := E.decoded_covariance ρ PE hρ hc hu
  have hInt (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) :
      (∫ h, f (fun b => α b) (E.decode c (E.encoded.feedbackRow ρ T c h)) ∂(E.encoded.feedbackHats ρ T)) =
        ∫ u, f (fun b => α b) u ∂(E.rowLaw ρ c) :=
    (hu c).integral_comp (hf.continuous.measurable.comp (measurable_const.prodMk measurable_id)).aestronglyMeasurable
  have hmoment (b : ℕ) (hb : b ≤ T) :
      α b = ∫ u, E.momentTest b hb (fun j => α j) u ∂(E.rowLaw ρ (S.momentClass b)) := by
    obtain ⟨hp, _, he⟩ := E.momentTest_spec P hT b hb
    rw [← hInt _ _ hp, alpha_eq_feedback_expect E.encoded ρ PE hρ hTE b hb]
    apply integral_congr_ae
    exact ae_of_all _ fun h => (he (fun j => α j) (E.encoded.feedbackRow ρ T (S.momentClass b) h)).symm
  have havg (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) :
      CvPAndLr (fun m => E.sampleLaw (n m)) (fun m q => E.average (n m) q c f)
        (∫ u, f (fun b => α b) u ∂(E.rowLaw ρ c)) := by
    apply E.transfer_limit ρ hρ n w hw hn (fun N q => E.average N q c f)
      (fun N => E.measurable_average P N c f hf.continuous)
    intro u hr
    let g := fun (m z : Fin T → ℝ) => f m (E.decode c z)
    have hg : JointRowPL g := E.decode_test c f hf
    obtain ⟨Lg, pg, hpl⟩ := hg
    have hcv := (feedback_average_cvp E.encoded ρ PE hρ u hr c g hpl).congr_lim (hInt c f hf)
    simpa only [E.average_sample] using feedback_average_lr ρ PE hρ u hr c g ⟨Lg, pg, hpl⟩ hcv
  refine ⟨hcov, hmoment, havg, ?_, ?_⟩
  · intro c d v B f Lf pf hf
    obtain ⟨hg, he⟩ := affine_class_test (E.rowMean c) (E.rowCov ρ c) (hcov.psd c) v B f hf
    rw [← he]
    exact havg c _ hg
  · intro b hb
    obtain ⟨hp, he, _⟩ := E.momentTest_spec P hT b hb
    have h := havg (S.momentClass b) (E.momentTest b hb) hp
    simpa only [he, ← hmoment b hb] using h

end TensorEngine.VardimReal
