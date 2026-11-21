import TensorEngine.Proofs.Programs.BPLikePlus.VarDim
import TensorEngine.Proofs.Programs.BPLikePlus.Initial
import TensorEngine.Proofs.Programs.BPLikePlus.Widths

open MeasureTheory ProbabilityTheory Filter Topology Finset
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.VardimReal

open Programs

/-- A PL test of a classwise affine read has the Gaussian target with transported mean and covariance. -/
theorem affine_class_test {T d : ℕ} (Σ : Matrix (Fin T) (Fin T) ℝ) (hΣ : Σ.PosSemidef)
    (μ : Fin d → ℝ) (B : Matrix (Fin d) (Fin T) ℝ) (f : (Fin d → ℝ) → ℝ)
    {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    (∃ L' p', Limits.PseudoLipschitz (fun u => f (μ + B *ᵥ u)) L' p') ∧
    (∫ u, f (μ + B *ᵥ u) ∂(IV.ivRow 0 Σ)) = ∫ v, f v ∂(IV.ivRow μ (B * Σ * Bᵀ)) := by
  sorry

variable {C : Type} [DecidableEq C] [Fintype C] (S : Spec C) (ρ : C → ℝ)
  {T : ℕ} {L : ℝ} {p : ℕ}
local notation "Σ" => S.classCov ρ T
local notation "α" => S.alpha ρ

/-- P71 Theorem 1 (1.3), corrected TP2 thm:selfParamNetsorplusMasterTheoremVarDim [F:577-636]. -/
theorem cdc_bplike_plus_master_real_ratios (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (rd : Fin S.M → Bool) (hBP : S.BPLikeFeedback rd T) (n : ℕ → C → ℕ)
    (w : ℕ → ℕ) (hw : Tendsto w atTop atTop)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) :
    (∀ c, (Σ c).PosSemidef) ∧
    (∀ c (i j : Fin T), Σ c i j = if S.outputClass i = c ∧ S.sameClass i j then
      S.hatScale ρ i * ∫ u, (S.σ i * S.φ i (fun b => α b) (fun t => u (Fin.castLE i.isLt.le t))) *
        (S.σ j * S.φ j (fun b => α b) (fun t => u (Fin.castLE j.isLt.le t)))
        ∂(IV.ivRow 0 (Σ (S.inputClass i))) else 0) ∧
    (∀ b : Fin T, α b = ∫ u, S.ψ b (fun j => α j) (fun i => u (Fin.castLE b.isLt.le i))
      ∂(IV.ivRow 0 (Σ (S.momentClass b)))) ∧
    (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) {Lf : ℝ} {pf : ℕ},
      Limits.PseudoLipschitz (fun w : Fin (T + T) → ℝ =>
        f (fun b => w (Fin.castAdd T b)) (fun t => w (Fin.natAdd T t))) Lf pf →
      CvP (fun m => law S (n m)) (fun m W => S.feedbackAverage (n m) W T c f)
        (∫ u, f (fun b => α b) u ∂(IV.ivRow 0 (Σ c)))) ∧
    (∀ (c : C) {d : ℕ} (μ : Fin d → ℝ) (B : Matrix (Fin d) (Fin T) ℝ)
      (f : (Fin d → ℝ) → ℝ) {Lf : ℝ} {pf : ℕ}, Limits.PseudoLipschitz f Lf pf →
      let A := fun m W => empiricalAverage S (n m) (execute S (n m) W T) c (fun u => f (μ + B *ᵥ u))
      let ℓ := ∫ v, f v ∂(IV.ivRow μ (B * Σ c * Bᵀ))
      CvP (fun m => law S (n m)) A ℓ ∧ ∀ r : ℕ, 1 ≤ r →
        (∀ᶠ m in atTop, Integrable (fun W => |A m W - ℓ| ^ r) (law S (n m))) ∧
        Tendsto (fun m => ∫ W, |A m W - ℓ| ^ r ∂law S (n m)) atTop (𝓝 0)) ∧
    ∀ b < T, CvP (fun m => law S (n m)) (fun m W => outMoment S (n m) W b) (α b) ∧
      ∀ r : ℕ, 1 ≤ r →
        (∀ᶠ m in atTop, Integrable (fun W => |outMoment S (n m) W b - α b| ^ r) (law S (n m))) ∧
        Tendsto (fun m => ∫ W, |outMoment S (n m) W b - α b| ^ r ∂law S (n m)) atTop (𝓝 0) := by
  have hz := feedback_coef_zero S ρ P hρ (feedback_opposite_orthogonal S ρ P hρ rd hBP
    (fun m c => ⌊ρ c * m⌋₊) (fun c => (tendsto_nat_floor_mul_div_atTop (hρ c).le).comp tendsto_natCast_atTop_atTop))
  have hc := feedback_class_law S ρ P hρ hz
  refine ⟨fun c => (hc c).1, feedback_class_covariance S ρ P hρ (fun c => (hc c).2), ?_, ?_, ?_, ?_⟩
  · intro b
    rw [alpha_eq_feedback_expect S ρ P hρ b]
    apply (hc (S.momentClass b)).2.integral_comp (f := fun u =>
      S.ψ b (fun j => α j) (fun i => u (Fin.castLE b.isLt.le i)))
    exact ((P.continuous_moment b.isLt).measurable.comp
      (measurable_const.prodMk (measurable_pi_iff.2 fun i => measurable_pi_apply _))).aestronglyMeasurable
  · intro c f Lf pf hf
    have hm := (pseudoLipschitz_freeze (f := f) hf.abs_const (abs_nonneg Lf)
      (fun b : Fin T => α b)).continuous.measurable
    apply cvp_along_relative_widths hρ hw hn (law S) (fun N W => S.feedbackAverage N W T c f) _
    exact fun u hu => (feedback_average_cvp S ρ P hρ u hu c f hf).congr_lim
      ((hc c).2.integral_comp hm.aestronglyMeasurable)
  · intro c d μ B f Lf pf hf
    obtain ⟨⟨L', p', hg⟩, he⟩ := affine_class_test (Σ c) (hc c).1 μ B f hf
    have hlim := ((hc c).2.integral_comp hg.continuous.measurable.aestronglyMeasurable).trans he
    change (S.freeze α).realLimit ρ c (fun u => f (μ + B *ᵥ u)) = _ at hlim
    let A := fun (N : C → ℕ) (W : WIdx S N → ℝ) =>
      empiricalAverage S N (execute S N W T) c (fun u => f (μ + B *ᵥ u))
    let ℓ := ∫ v, f v ∂(IV.ivRow μ (B * Σ c * Bᵀ))
    have hC (u : ℕ → C → ℕ) (hu : ∀ a, Tendsto (fun m => (u m a : ℝ) / m) atTop (𝓝 (ρ a))) :=
      netsor_plus_master_vardim_real_feedback_pl S P ρ hρ c _ hg u hu
    refine ⟨cvp_along_relative_widths hρ hw hn (law S) A ℓ (fun u hu => (hC u hu).1.congr_lim hlim),
      fun r hr => ⟨?_, ?_⟩⟩
    · exact eventually_along_relative_widths hρ hw hn
        (fun N => Integrable (fun W => |A N W - ℓ| ^ r) (law S N))
        (fun u hu => by simpa only [hlim] using ((hC u hu).2.2 r hr).1.1)
    · exact tendsto_along_relative_widths hρ hw hn (𝓝 0) (fun N => ∫ W, |A N W - ℓ| ^ r ∂law S N)
        (fun u hu => by simpa only [hlim] using ((hC u hu).2.2 r hr).1.2)
  · intro b hb
    have h0 : Limits.PseudoLipschitz (fun _ : Fin T → ℝ => (0 : ℝ)) 0 0 := fun _ _ => by simp
    have hC (u : ℕ → C → ℕ) (hu : ∀ a, Tendsto (fun m => (u m a : ℝ) / m) atTop (𝓝 (ρ a))) :=
      netsor_plus_master_vardim_real_feedback_pl S P ρ hρ (S.momentClass b) _ h0 u hu
    refine ⟨cvp_along_relative_widths hρ hw hn (law S) (fun N W => outMoment S N W b) (α b)
      (fun u hu => (hC u hu).2.1 b hb), fun r hr => ⟨?_, ?_⟩⟩
    · exact eventually_along_relative_widths hρ hw hn
        (fun N => Integrable (fun W => |outMoment S N W b - α b| ^ r) (law S N))
        (fun u hu => (((hC u hu).2.2 r hr).2 b hb).1)
    · exact tendsto_along_relative_widths hρ hw hn (𝓝 0) (fun N => ∫ W, |outMoment S N W b - α b| ^ r ∂law S N)
        (fun u hu => (((hC u hu).2.2 r hr).2 b hb).2)

end TensorEngine.VardimReal
