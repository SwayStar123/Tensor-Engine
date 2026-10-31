/- Convergence in probability of the k = 2 scales su, ρ_y, r₁ and of κ, m (to 0) under the row law. -/
import TensorEngine.Soundness.K2Signs
import TensorEngine.Soundness.K2Model
import TensorEngine.Soundness.K2Law
import TensorEngine.Soundness.RatesJoint

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP stdPi)
open Programs.Training (LocPoly lln_memLp memLp_of_pow_bound)

section Lln

variable {d : ℕ} (S : Setup 2 d)

/-! ### Odd integrands -/

/-- An integrand that flips sign under a measure-preserving map has integral 0. -/
private lemma integral_eq_zero_of_flip {α : Type*} [MeasurableSpace α] {μ : Measure α} {f : α → α}
    (hf : MeasurePreserving f μ μ) {g : α → ℝ} (hg : AEStronglyMeasurable g μ) (hodd : ∀ x, g (f x) = -g x) :
    ∫ x, g x ∂μ = 0 := by
  have h := integral_map (φ := f) (f := g) hf.measurable.aemeasurable (by rwa [hf.map_eq])
  rw [hf.map_eq] at h
  simp only [hodd, integral_neg] at h
  linarith

private lemma lip_abs {f : ℝ → ℝ} {K : NNReal} (h : LipschitzWith K f) (x y : ℝ) : |f x - f y| ≤ K * |x - y| := by
  simpa [Real.dist_eq] using h.dist_le_mul x y

private lemma abs_phi_hRowK_le (hS : Hyp S) : ∃ C, 0 ≤ C ∧ ∀ r, |S.φ (hRowK S r)| ≤ C * (1 + ‖r‖) := by
  obtain ⟨L, hL, hφ, -⟩ := phi_bounds S hS
  have hc := (hS.consts (0, .sigma)).le
  refine ⟨L * (S.c (0, .sigma) * ∑ a, |S.x a|), by positivity, fun r => ?_⟩
  calc |S.φ (hRowK S r)| ≤ L * |hRowK S r| := hφ _
    _ ≤ L * (S.c (0, .sigma) * (∑ a, |S.x a|) * ‖r‖) := mul_le_mul_of_nonneg_left (abs_hRowK_le S hS r) hL
    _ ≤ _ := by
        have : 0 ≤ L * (S.c (0, .sigma) * ∑ a, |S.x a|) := by positivity
        nlinarith [norm_nonneg r]

/-- η φ(h₀) of a j-row is in L². -/
private lemma memLp_eta_phi (hS : Hyp S) :
    MemLp (fun r : Fin (d + 1) → ℝ => r (Fin.last d) * S.φ (hRowK S r)) 2 (stdPi (d + 1)) := by
  obtain ⟨C, hC, hb⟩ := abs_phi_hRowK_le S hS
  refine memLp_of_pow_bound ((continuous_apply _).mul (hS.smooth.continuous.comp (hRowK_cont S))).aestronglyMeasurable
    hC 2 fun r => ?_
  have hη : |r (Fin.last d)| ≤ 1 + ‖r‖ := by
    rw [← Real.norm_eq_abs]
    linarith [norm_le_pi_norm r (Fin.last d)]
  rw [abs_mul]
  calc |r (Fin.last d)| * |S.φ (hRowK S r)| ≤ (1 + ‖r‖) * (C * (1 + ‖r‖)) :=
        mul_le_mul hη (hb r) (abs_nonneg _) (by positivity)
    _ = C * (1 + ‖r‖) ^ 2 := by ring

private lemma integral_eta_phi (hS : Hyp S) :
    ∫ r : Fin (d + 1) → ℝ, r (Fin.last d) * S.φ (hRowK S r) ∂(stdPi (d + 1)) = 0 :=
  integral_eq_zero_of_flip flipLast_mp (memLp_eta_phi S hS).aestronglyMeasurable fun r => by
    show flipLast r (Fin.last d) * S.φ (hRowK S (flipLast r)) = _
    rw [hRowK_flip]
    simp [flipLast]

private lemma continuous_dphi_h1 (hS : Hyp S) (a : ℝ) : Continuous fun w : Fin 3 → ℝ => deriv S.φ (iH1 S a w) :=
  (hS.smooth.continuous_deriv le_rfl).comp (by unfold iH1; fun_prop)

private lemma integral_Gy (hS : Hyp S) :
    ∫ w : Fin 3 → ℝ, w 0 * (w 1 * deriv S.φ (iH1 S (suS S) w)) ∂(stdPi 3) = 0 :=
  integral_eq_zero_of_flip (flipAt_mp {1})
    ((continuous_apply 0).mul ((continuous_apply 1).mul (continuous_dphi_h1 S hS _))).aestronglyMeasurable fun w => by
      simp [flipAt, iH1]

private lemma integral_ym (hS : Hyp S) :
    ∫ w : Fin 3 → ℝ, w 1 * deriv S.φ (iH1 S (suS S) w) * w 2 ∂(stdPi 3) = 0 :=
  integral_eq_zero_of_flip (flipAt_mp {2})
    (((continuous_apply 1).mul (continuous_dphi_h1 S hS _)).mul (continuous_apply 2)).aestronglyMeasurable fun w => by
      simp [flipAt, iH1]

/-! ### su -/

private lemma cvP_jRows {g : (Fin (d + 1) → ℝ) → ℝ} (hg : MemLp g 2 (stdPi (d + 1))) :
    CvP (rowLaw d) (fun n q => (∑ j, g (q.1 j)) / n) (∫ r, g r ∂(stdPi (d + 1))) :=
  (lln_memLp hg).transport (μ' := rowLaw d) (f := fun _ => Prod.fst) (fun _ => measurable_fst) fun n => by
    rw [rowLaw, Measure.map_fst_prod, measure_univ, one_smul]

lemma cvP_mSu (hS : Hyp S) : CvP (rowLaw d) (fun _ q => mSu S q) (suS S) :=
  (cvP_jRows (memLp_phi_hRowK S hS 2)).sqrt

/-! ### `LocPoly` pieces of an i-row (parameter su) -/

private lemma locPoly_row3 (k : Fin 3) (θs : Fin 1 → ℝ) : LocPolyF 1 (fun _ (w : Fin 3 → ℝ) => w k) θs :=
  LocPoly.of_row (measurable_pi_apply k) zero_le_one 1 fun w => by
    rw [one_mul, pow_one, ← Real.norm_eq_abs]
    linarith [norm_le_pi_norm w k]

/-- g(h₁) = g(c₁ su G) for a Lipschitz g. -/
private lemma locPoly_comp_h1 {g : ℝ → ℝ} (hg : ∃ L : NNReal, LipschitzWith L g) (θs : Fin 1 → ℝ) :
    LocPolyF 1 (fun θ (w : Fin 3 → ℝ) => g (iH1 S (θ 0) w)) θs := by
  obtain ⟨L, hL⟩ := hg
  have h : LocPolyF 1 (fun θ (w : Fin 3 → ℝ) => iH1 S (θ 0) w) θs :=
    (((LocPoly.const (S.c (hidL 0, .sigma))).mul (LocPoly.coord (s := 0) one_pos)).mul (locPoly_row3 0 θs)).congr
      fun _ _ => rfl
  exact (h.comp (lip_abs hL)).congr fun _ _ => rfl

/-- y = Z φ'(h₁) of an i-row. -/
private lemma locPoly_y (hS : Hyp S) (θs : Fin 1 → ℝ) :
    LocPolyF 1 (fun θ (w : Fin 3 → ℝ) => w 1 * deriv S.φ (iH1 S (θ 0) w)) θs :=
  (locPoly_row3 1 θs).mul (locPoly_comp_h1 S hS.lipDeriv θs)

/-- The row average at parameter su of an i-row function converges to its integral at su*. -/
private lemma cvP_iAvg (hS : Hyp S) {Ψ : (Fin 1 → ℝ) → (Fin 3 → ℝ) → ℝ} (hΨ : LocPolyF 1 Ψ fun _ => suS S) :
    CvP (rowLaw d) (fun n q => (∑ i, Ψ (fun _ => mSu S q) (q.2 i)) / n) (∫ w, Ψ (fun _ => suS S) w ∂(stdPi 3)) :=
  lln_locPolyF_snd (fun n => Limits.weightLaw n (d + 1)) hΨ (θ := fun _ p _ => mSu S p) fun _ => cvP_mSu S hS

lemma cvP_mRy (hS : Hyp S) : CvP (rowLaw d) (fun _ q => mRy S q) (ryS S) :=
  (cvP_iAvg S hS (Ψ := fun θ w => (w 1 * deriv S.φ (iH1 S (θ 0) w)) ^ 2)
    ((((locPoly_y S hS _).mul (locPoly_y S hS _))).congr fun _ _ => (sq _).symm)).sqrt

lemma cvP_mR1 (hS : Hyp S) : CvP (rowLaw d) (fun _ q => mR1 S q) (r1S S) :=
  (cvP_iAvg S hS (Ψ := fun θ w => S.φ (iH1 S (θ 0) w) ^ 2)
    ((((locPoly_comp_h1 S hS.lip _).mul (locPoly_comp_h1 S hS.lip _))).congr fun _ _ => (sq _).symm)).sqrt

lemma cvP_mKappa (hS : Hyp S) : CvP (rowLaw d) (fun _ q => mKappa S q) 0 := by
  have hG : CvP (rowLaw d) (fun n q => (∑ i, q.2 i 0 * mY S q i) / n) 0 :=
    (cvP_iAvg S hS (Ψ := fun θ w => w 0 * (w 1 * deriv S.φ (iH1 S (θ 0) w)))
      ((locPoly_row3 0 _).mul (locPoly_y S hS _))).congr_lim (integral_Gy S hS)
  have hη : CvP (rowLaw d) (fun n q => (∑ j, q.1 j (Fin.last d) * S.φ (hRowK S (q.1 j))) / n) 0 :=
    (cvP_jRows (memLp_eta_phi S hS)).congr_lim (integral_eta_phi S hS)
  have h := (hG.div (cvP_mRy S hS) (ryS_pos S hS).ne').sub (hη.div (cvP_mSu S hS) (suS_pos S hS).ne')
  rw [zero_div, zero_div, sub_zero] at h
  exact h.congr fun n q => by simp only [mKappa, div_div]

lemma cvP_mM (hS : Hyp S) : CvP (rowLaw d) (fun _ q => mM S q) 0 := by
  have hm : CvP (rowLaw d) (fun n q => (∑ i, mY S q i * q.2 i 2) / n) 0 :=
    (cvP_iAvg S hS (Ψ := fun θ w => w 1 * deriv S.φ (iH1 S (θ 0) w) * w 2)
      ((locPoly_y S hS _).mul (locPoly_row3 2 _))).congr_lim (integral_ym S hS)
  have h := hm.div (cvP_mRy S hS) (ryS_pos S hS).ne'
  rw [zero_div] at h
  refine h.congr fun n q => ?_
  simp only [mM, div_mul_eq_mul_div, ← Finset.sum_div]
  ring

end Lln

end TensorEngine.Soundness
