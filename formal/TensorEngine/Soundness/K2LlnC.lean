/- Convergence in probability of the k = 2 i-row parameter `thI` and of the coherence and output averages under the
   row law. -/
import TensorEngine.Soundness.K2LlnA
import TensorEngine.Soundness.K2LlnB
import TensorEngine.Soundness.K2Signs
import TensorEngine.Soundness.K2Model
import TensorEngine.Soundness.K2Law
import TensorEngine.Soundness.RatesJoint

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP stdPi)
open Programs.Training (LocPoly memLp_of_pow_bound)

section Lln

variable {d : ℕ} (S : Setup 2 d)
/-! ### T4c: i-row level -/

lemma cvP_thI (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) :
    ∀ c, CvP (rowLaw d) (fun _ q => thI S σ q c) (thIS S σ c) := by
  have hy := ryS_pos S hS
  have h1 := r1S_pos S hS
  intro c
  fin_cases c
  · exact cvP_mSu S hS
  · exact cvP_mAlpha S hS hσ
  · have h := (cvP_mBeta S hS hσ).sub ((cvP_mRv S hS hσ).mul (cvP_mM S hS))
    rw [mul_zero, sub_zero] at h
    exact h
  · exact cvP_mRv S hS hσ
  · exact (CvP.const 1).div (cvP_mRy S hS) hy.ne'
  · exact (CvP.const 1).div (cvP_mR1 S hS) h1.ne'

/-! ### `LocPoly` pieces of an i-row -/

private lemma lip_abs {f : ℝ → ℝ} {K : NNReal} (h : LipschitzWith K f) (x y : ℝ) : |f x - f y| ≤ K * |x - y| := by
  simpa [Real.dist_eq] using h.dist_le_mul x y

private lemma abs_coord_le (w : Fin 3 → ℝ) (i : Fin 3) : |w i| ≤ ‖w‖ := by
  simpa using norm_le_pi_norm w i

private lemma abs_par_le {θ θs : Fin 6 → ℝ} (h : ‖θ - θs‖ ≤ 1) (c : Fin 6) : |θ c| ≤ |θs c| + 1 := by
  have h1 : |θ c - θs c| ≤ 1 := by simpa using (norm_le_pi_norm (θ - θs) c).trans h
  have := abs_sub_abs_le_abs_sub (θ c) (θs c)
  linarith

private lemma lp_coord (c : Fin 6) (θs : Fin 6 → ℝ) : LocPolyF 6 (fun θ (_ : Fin 3 → ℝ) => θ c) θs :=
  LocPoly.coord (s := c) c.2

private lemma lp_const (a : ℝ) (θs : Fin 6 → ℝ) : LocPolyF 6 (fun _ (_ : Fin 3 → ℝ) => a) θs :=
  LocPoly.const a

private lemma lp_w (i : Fin 3) (θs : Fin 6 → ℝ) : LocPolyF 6 (fun _ (w : Fin 3 → ℝ) => w i) θs := by
  refine LocPoly.of_row (continuous_apply i).measurable zero_le_one 1 fun w => ?_
  rw [one_mul, pow_one]
  linarith [abs_coord_le w i]

private lemma lp_iH1 (θs : Fin 6 → ℝ) : LocPolyF 6 (fun θ w => iH1 S (θ 0) w) θs :=
  (((lp_const _ θs).mul (lp_coord 0 θs)).mul (lp_w 0 θs)).congr fun _ _ => rfl

private lemma lp_iT (hS : Hyp S) (θs : Fin 6 → ℝ) : LocPolyF 6 (fun θ w => iT S θ w) θs := by
  obtain ⟨K, hK⟩ := hS.lipDeriv
  exact (((lp_w 1 θs).mul ((lp_iH1 S θs).comp (lip_abs hK))).mul (lp_coord 4 θs)).congr fun θ w => rfl

private lemma lp_iH1' (hS : Hyp S) {σ : ℝ} (θs : Fin 6 → ℝ) :
    LocPolyF 6 (fun θ w => iH1' S θ (FS S σ) w) θs := by
  obtain ⟨K, hK⟩ := FS_lip S hS σ
  have hF := (lp_iT S hS θs).comp (lip_abs hK)
  have hA := ((lp_coord 1 θs).mul (lp_coord 0 θs)).mul (lp_w 0 θs)
  have hB := (lp_coord 2 θs).mul (lp_iT S hS θs)
  have hC := (lp_coord 3 θs).mul (lp_w 2 θs)
  exact (((lp_const _ θs).mul ((hA.add hB).add hC)).sub ((lp_const _ θs).mul hF)).congr fun θ w => rfl

private lemma lp_psiC2 (hS : Hyp S) {σ : ℝ} (θs : Fin 6 → ℝ) :
    LocPolyF 6 (fun θ w => psiC2 S θ (FS S σ) w) θs := by
  obtain ⟨K, hK⟩ := hS.lip
  exact ((lp_w 1 θs).mul (((lp_iH1' S hS θs).comp (lip_abs hK)).sub
    ((lp_iH1 S θs).comp (lip_abs hK)))).congr fun θ w => rfl

private lemma lp_psiO2 (hS : Hyp S) {σ : ℝ} (θs : Fin 6 → ℝ) :
    LocPolyF 6 (fun θ w => psiO2 S θ (FS S σ) w) θs := by
  obtain ⟨K, hK⟩ := hS.lip
  obtain ⟨Kd, hKd⟩ := dnK_lip S hS
  have h := ((lp_iH1 S θs).comp (lip_abs hK)).mul (lp_coord 5 θs)
  exact ((h.comp (lip_abs hKd)).mul ((lp_iH1' S hS θs).comp (lip_abs hK))).congr fun θ w => rfl

/-! ### Lipschitz dependence on the random function -/

private lemma memLp_pow (C : ℝ) (hC : 0 ≤ C) (p : ℕ) : MemLp (fun w : Fin 3 → ℝ => C * (1 + ‖w‖) ^ p) 2 (stdPi 3) :=
  memLp_of_pow_bound (by fun_prop) hC p fun w => by rw [abs_of_nonneg (by positivity)]

private lemma abs_iT_le {L : ℝ} (hL0 : 0 ≤ L) (hL : ∀ t, |deriv S.φ t| ≤ L) {θ θs : Fin 6 → ℝ}
    (h : ‖θ - θs‖ ≤ 1) (w : Fin 3 → ℝ) : |iT S θ w| ≤ L * (|θs 4| + 1) * ‖w‖ := by
  unfold iT
  rw [abs_mul, abs_mul]
  have h4 := abs_par_le h 4
  have h1 := abs_coord_le w 1
  have h2 := hL (iH1 S (θ 0) w)
  calc |w 1| * |deriv S.φ (iH1 S (θ 0) w)| * |θ 4| ≤ ‖w‖ * L * (|θs 4| + 1) := by gcongr
    _ = _ := by ring

private lemma iH1'_diff (hS : Hyp S) (θs : Fin 6 → ℝ) :
    ∃ D, 0 ≤ D ∧ ∀ (θ : Fin 6 → ℝ) (f g : ℝ → ℝ) (w : Fin 3 → ℝ) (δ : ℝ), ‖θ - θs‖ ≤ 1 → 0 ≤ δ →
      (∀ t, |f t - g t| ≤ δ * (1 + |t|)) → |iH1' S θ f w - iH1' S θ g w| ≤ δ * (D * (1 + ‖w‖)) := by
  obtain ⟨L, hL0, -, hL⟩ := phi_bounds S hS
  have hμ := (hS.consts (hidL 0, .mu)).le
  have hA : 0 ≤ L * (|θs 4| + 1) := by positivity
  refine ⟨S.c (hidL 0, .mu) * (1 + L * (|θs 4| + 1)), by positivity, fun θ f g w δ hθ hδ hfg => ?_⟩
  have hsub : iH1' S θ f w - iH1' S θ g w = -S.c (hidL 0, .mu) * (f (iT S θ w) - g (iT S θ w)) := by
    unfold iH1'
    ring
  rw [hsub, abs_mul, abs_neg, abs_of_nonneg hμ]
  have hT := abs_iT_le S hL0 hL hθ w
  have h1 := hfg (iT S θ w)
  have h2 : 1 + |iT S θ w| ≤ (1 + L * (|θs 4| + 1)) * (1 + ‖w‖) := by
    nlinarith [norm_nonneg w]
  calc S.c (hidL 0, .mu) * |f (iT S θ w) - g (iT S θ w)|
      ≤ S.c (hidL 0, .mu) * (δ * ((1 + L * (|θs 4| + 1)) * (1 + ‖w‖))) := by
        gcongr
        exact h1.trans (mul_le_mul_of_nonneg_left h2 hδ)
    _ = _ := by ring

private lemma psiC2_lipF (hS : Hyp S) (θs : Fin 6 → ℝ) :
    ∃ K₂, MemLp K₂ 2 (stdPi 3) ∧ ∀ (θ : Fin 6 → ℝ) (f g : ℝ → ℝ) (w : Fin 3 → ℝ) (δ : ℝ), ‖θ - θs‖ ≤ 1 → 0 ≤ δ →
      (∀ t, |f t - g t| ≤ δ * (1 + |t|)) → |psiC2 S θ f w - psiC2 S θ g w| ≤ δ * K₂ w := by
  obtain ⟨D, hD, hdiff⟩ := iH1'_diff S hS θs
  obtain ⟨K, hK⟩ := hS.lip
  have hC : 0 ≤ (K : ℝ) * D := mul_nonneg K.2 hD
  refine ⟨_, memLp_pow _ hC 2, fun θ f g w δ hθ hδ hfg => ?_⟩
  have hsub : psiC2 S θ f w - psiC2 S θ g w =
      w 1 * (S.φ (iH1' S θ f w) - S.φ (iH1' S θ g w)) := by
    unfold psiC2
    ring
  rw [hsub, abs_mul]
  have h1 := abs_coord_le w 1
  have h2 := (lip_abs hK _ _).trans (mul_le_mul_of_nonneg_left (hdiff θ f g w δ hθ hδ hfg) K.2)
  have hN := norm_nonneg w
  calc |w 1| * |S.φ (iH1' S θ f w) - S.φ (iH1' S θ g w)| ≤ ‖w‖ * ((K : ℝ) * (δ * (D * (1 + ‖w‖)))) := by
        gcongr
    _ ≤ (1 + ‖w‖) * ((K : ℝ) * (δ * (D * (1 + ‖w‖)))) := by
        gcongr
        linarith
    _ = _ := by ring

private lemma psiO2_lipF (hS : Hyp S) (θs : Fin 6 → ℝ) :
    ∃ K₂, MemLp K₂ 2 (stdPi 3) ∧ ∀ (θ : Fin 6 → ℝ) (f g : ℝ → ℝ) (w : Fin 3 → ℝ) (δ : ℝ), ‖θ - θs‖ ≤ 1 → 0 ≤ δ →
      (∀ t, |f t - g t| ≤ δ * (1 + |t|)) → |psiO2 S θ f w - psiO2 S θ g w| ≤ δ * K₂ w := by
  obtain ⟨D, hD, hdiff⟩ := iH1'_diff S hS θs
  obtain ⟨K, hK⟩ := hS.lip
  obtain ⟨Kd, hKd⟩ := dnK_lip S hS
  obtain ⟨L, hL0, hL, -⟩ := phi_bounds S hS
  have hc := (hS.consts (hidL 0, .sigma)).le
  set E : ℝ := Kd * (L * (S.c (hidL 0, .sigma) * (|θs 0| + 1))) * (|θs 5| + 1) with hE
  have hE0 : 0 ≤ E := by positivity
  have hC : 0 ≤ E * ((K : ℝ) * D) := mul_nonneg hE0 (mul_nonneg K.2 hD)
  refine ⟨_, memLp_pow _ hC 2, fun θ f g w δ hθ hδ hfg => ?_⟩
  have hsub : psiO2 S θ f w - psiO2 S θ g w = S.dnK (S.φ (iH1 S (θ 0) w) * θ 5) *
      (S.φ (iH1' S θ f w) - S.φ (iH1' S θ g w)) := by
    unfold psiO2
    ring
  rw [hsub, abs_mul]
  have hN := norm_nonneg w
  have h0 : S.dnK 0 = 0 := by
    have := dnK_odd S 0
    simp only [neg_zero] at this
    linarith
  have hdn : |S.dnK (S.φ (iH1 S (θ 0) w) * θ 5)| ≤ E * ‖w‖ := by
    have h1 := lip_abs hKd (S.φ (iH1 S (θ 0) w) * θ 5) 0
    rw [h0, sub_zero, sub_zero] at h1
    have h2 := hL (iH1 S (θ 0) w)
    have h3 : |iH1 S (θ 0) w| ≤ S.c (hidL 0, .sigma) * (|θs 0| + 1) * ‖w‖ := by
      unfold iH1
      rw [abs_mul, abs_mul, abs_of_nonneg hc]
      have := abs_par_le hθ 0
      have := abs_coord_le w 0
      gcongr
    have h4 := abs_par_le hθ 5
    rw [abs_mul] at h1
    refine h1.trans ?_
    rw [hE]
    calc (Kd : ℝ) * (|S.φ (iH1 S (θ 0) w)| * |θ 5|)
        ≤ Kd * ((L * (S.c (hidL 0, .sigma) * (|θs 0| + 1) * ‖w‖)) * (|θs 5| + 1)) := by
          gcongr
          exact h2.trans (mul_le_mul_of_nonneg_left h3 hL0)
      _ = _ := by ring
  have h2 := (lip_abs hK _ _).trans (mul_le_mul_of_nonneg_left (hdiff θ f g w δ hθ hδ hfg) K.2)
  calc |S.dnK (S.φ (iH1 S (θ 0) w) * θ 5)| * |S.φ (iH1' S θ f w) - S.φ (iH1' S θ g w)|
      ≤ (E * ‖w‖) * ((K : ℝ) * (δ * (D * (1 + ‖w‖)))) := by gcongr
    _ ≤ (E * (1 + ‖w‖)) * ((K : ℝ) * (δ * (D * (1 + ‖w‖)))) := by
        gcongr
        linarith
    _ = _ := by ring

/-! ### The averages -/

private lemma cvP_avg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1)
    {Ψ : (Fin 6 → ℝ) → (ℝ → ℝ) → (Fin 3 → ℝ) → ℝ} (hΨ : LocPolyF 6 (fun θ x => Ψ θ (FS S σ) x) (thIS S σ))
    {K₂ : (Fin 3 → ℝ) → ℝ} (hK₂ : MemLp K₂ 2 (stdPi 3))
    (hlipF : ∀ θ f g x δ, ‖θ - thIS S σ‖ ≤ 1 → 0 ≤ δ → (∀ t, |f t - g t| ≤ δ * (1 + |t|)) →
      |Ψ θ f x - Ψ θ g x| ≤ δ * K₂ x) :
    CvP (rowLaw d) (fun n q => (∑ i, Ψ (thI S σ q) (mF S σ q) (q.2 i)) / n)
      (∫ x, Ψ (thIS S σ) (FS S σ) x ∂(stdPi 3)) :=
  lln_randFun_snd (fun n => Limits.weightLaw n (d + 1)) hΨ hK₂ hlipF (θ := fun _ p => thI S σ p)
    (F := fun _ p => mF S σ p) (cvP_thI S hS hσ) (supCvP_mF S hS hσ)

lemma cvP_mCoh (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) : CvP (rowLaw d) (fun _ q => mCoh S σ q) (cohS S σ) := by
  obtain ⟨K₂, hK₂, hlip⟩ := psiC2_lipF S hS (thIS S σ)
  exact cvP_avg S hS hσ (lp_psiC2 S hS _) hK₂ hlip

lemma cvP_mOut (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) :
    CvP (rowLaw d) (fun _ q => mOut S σ q)
      (S.c (Fin.last 2, .sigma) * cohS S σ - S.c (Fin.last 2, .mu) * σ * outTS S σ) := by
  obtain ⟨K₂, hK₂, hlip⟩ := psiO2_lipF S hS (thIS S σ)
  have h := cvP_avg S hS hσ (lp_psiO2 S hS _) hK₂ hlip
  exact ((CvP.const _).mul (cvP_mCoh S hS hσ)).sub ((CvP.const _).mul h)

end Lln

end TensorEngine.Soundness
