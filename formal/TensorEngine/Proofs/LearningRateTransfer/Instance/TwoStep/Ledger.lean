import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Tilt
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Mixture

/-! The analytic replacement-error ledger of the two-step certificate (P5e (42)–(44)): from the uniform approximation
(11), every true moment of `TwoStep` is within a stated allowance of the integral of its erf-mixture integrand at the
true upstream moments. The first row (`row_ledger`) rests on the tilt identities of `Tilt` and Cauchy–Schwarz with
n = √(E a₁²) = √(1 + s²χ); the second column (`column_ledger`) and the output (`final_ledger`) on the exact
reductions of `Reduce` and the convolution identities (13). -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

open Window

attribute [local fun_prop] Instance.continuous_tanh continuous_H continuous_d continuous_Hplus continuous_dT

/-! ### Integration helpers -/

/-- Replacing an integrable f by a measurable g pointwise within h costs ∫ h. -/
lemma integral_gap {α : Type*} [MeasurableSpace α] {μ : Measure α} {f g h : α → ℝ} (hf : Integrable f μ)
    (hg : AEStronglyMeasurable g μ) (hh : Integrable h μ) (hb : ∀ w, |f w - g w| ≤ h w) :
    |∫ w, f w ∂μ - ∫ w, g w ∂μ| ≤ ∫ w, h w ∂μ := by
  have hd : Integrable (fun w => f w - g w) μ :=
    hh.mono' (hf.aestronglyMeasurable.sub hg) (ae_of_all _ fun w => by simpa only [Real.norm_eq_abs] using hb w)
  have hgi : Integrable g μ := (hf.sub hd).congr (ae_of_all _ fun w => by simp)
  rw [← integral_sub hf hgi]
  exact abs_integral_le_integral_abs.trans (integral_mono hd.abs hh hb)

/-- Cauchy–Schwarz: E|fg| ≤ √(Ef²) √(Eg²). -/
lemma integral_abs_mul_le {α : Type*} [MeasurableSpace α] {μ : Measure α} {f g : α → ℝ}
    (hf : AEStronglyMeasurable f μ) (hf2 : Integrable (fun w => f w ^ 2) μ) (hg : AEStronglyMeasurable g μ)
    (hg2 : Integrable (fun w => g w ^ 2) μ) :
    ∫ w, |f w * g w| ∂μ ≤ Real.sqrt (∫ w, f w ^ 2 ∂μ) * Real.sqrt (∫ w, g w ^ 2 ∂μ) := by
  have mem {k : α → ℝ} (hk : AEStronglyMeasurable k μ) (hk2 : Integrable (fun w => k w ^ 2) μ) :
      MemLp (fun w => |k w|) (ENNReal.ofReal 2) μ := by
    rw [ENNReal.ofReal_ofNat]
    exact ((memLp_two_iff_integrable_sq hk).2 hk2).abs
  have h := integral_mul_le_Lp_mul_Lq_of_nonneg Real.HolderConjugate.two_two
    (ae_of_all μ fun w => abs_nonneg (f w)) (ae_of_all μ fun w => abs_nonneg (g w)) (mem hf hf2) (mem hg hg2)
  simp only [Real.rpow_two, sq_abs, ← Real.sqrt_eq_rpow] at h
  simpa only [abs_mul] using h

/-- f, g ∈ L² give fg ∈ L¹. -/
lemma integrable_mul_of_sq {α : Type*} [MeasurableSpace α] {μ : Measure α} {f g : α → ℝ}
    (hf : AEStronglyMeasurable f μ) (hf2 : Integrable (fun w => f w ^ 2) μ) (hg : AEStronglyMeasurable g μ)
    (hg2 : Integrable (fun w => g w ^ 2) μ) : Integrable (fun w => f w * g w) μ :=
  (hf2.add hg2).mono' (hf.mul hg) (ae_of_all _ fun w => by
    change |f w * g w| ≤ f w ^ 2 + g w ^ 2
    rw [abs_mul]
    nlinarith [sq_abs (f w), sq_abs (g w), sq_nonneg (|f w| - |g w|)])

/-! ### Row-law moments -/

lemma row_fst (f : ℝ → ℝ) : ∫ w, f w.1.1 ∂rowLaw = ∫ x, f x ∂γ := by
  rw [integral_fun_fst (μ := γ.prod γ) (ν := γ) (fun p => f p.1), integral_fun_fst (μ := γ) (ν := γ) f]
  simp only [probReal_univ, one_smul]

lemma row_mid (f : ℝ → ℝ) : ∫ w, f w.1.2 ∂rowLaw = ∫ x, f x ∂γ := by
  rw [integral_fun_fst (μ := γ.prod γ) (ν := γ) (fun p => f p.2), integral_fun_snd (μ := γ) (ν := γ) f]
  simp only [probReal_univ, one_smul]

lemma row_snd (f : ℝ → ℝ) : ∫ w, f w.2 ∂rowLaw = ∫ x, f x ∂γ := by
  rw [integral_fun_snd (μ := γ.prod γ) (ν := γ) f]
  simp only [probReal_univ, one_smul]

lemma integrable_V2 : Integrable (fun w : (ℝ × ℝ) × ℝ => w.2 ^ 2) rowLaw := integrable_sq_gaussian.comp_snd _

lemma integrable_E2 : Integrable (fun w : (ℝ × ℝ) × ℝ => w.1.2 ^ 2) rowLaw :=
  (integrable_sq_gaussian.comp_snd γ).comp_fst γ

lemma integrable_H2 : Integrable (fun w : (ℝ × ℝ) × ℝ => H w.1.1 ^ 2) rowLaw :=
  ((integrable_sq_gaussian.const_mul q).comp_fst γ).comp_fst γ |>.congr (ae_of_all _ fun w => by
    simp only [H, mul_pow, Real.sq_sqrt q_pos.le])

lemma integrable_VdH2 : Integrable (fun w : (ℝ × ℝ) × ℝ => (w.2 * d (H w.1.1)) ^ 2) rowLaw :=
  integrable_V2.mono' (Continuous.aestronglyMeasurable (by fun_prop)) (ae_of_all _ fun w => by
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), mul_pow]
    exact mul_le_of_le_one_right (sq_nonneg _) (by nlinarith [d_bounds (H w.1.1)]))

lemma integrable_a1_sq (s : ℝ) : Integrable (fun w => a1 s w ^ 2) rowLaw :=
  ((integrable_V2.const_mul 2).add (integrable_const (2 * s ^ 2))).mono'
    (Continuous.aestronglyMeasurable (by unfold a1; fun_prop)) (ae_of_all _ fun w => by
      change |a1 s w ^ 2| ≤ 2 * w.2 ^ 2 + 2 * s ^ 2
      rw [abs_of_nonneg (sq_nonneg _), a1]
      have h := abs_rowA_le s w.1.1
      rw [← sq_le_sq₀ (abs_nonneg _) (abs_nonneg _), sq_abs, sq_abs] at h
      nlinarith [sq_nonneg (w.2 - s * Real.tanh (H w.1.1))])

lemma integral_VdH2 : ∫ w, (w.2 * d (H w.1.1)) ^ 2 ∂rowLaw = beta := by
  have h := integral_prod_mul (μ := γ.prod γ) (ν := γ) (fun p => d (H p.1) ^ 2) fun v => v ^ 2
  rw [gaussian_sq, mul_one, integral_fun_fst (μ := γ) (ν := γ) (fun x => d (H x) ^ 2)] at h
  simp only [probReal_univ, one_smul] at h
  exact (integral_congr_ae (ae_of_all _ fun w => by ring)).trans h

lemma integral_H2 : ∫ w, H w.1.1 ^ 2 ∂rowLaw = q := by
  rw [row_fst (fun x => H x ^ 2)]
  simp only [H, mul_pow, Real.sq_sqrt q_pos.le]
  rw [integral_const_mul, gaussian_sq, mul_one]

lemma integral_E2 : ∫ w, w.1.2 ^ 2 ∂rowLaw = 1 := by
  rw [row_mid (fun x => x ^ 2), gaussian_sq]

/-- E a₁² = 1 + s²χ. -/
lemma integral_a1_sq (s : ℝ) : ∫ w, a1 s w ^ 2 ∂rowLaw = 1 + s ^ 2 * chi := by
  have ht : Integrable (fun w : (ℝ × ℝ) × ℝ => s ^ 2 * Real.tanh (H w.1.1) ^ 2) rowLaw :=
    ((integrable_tanh_sq continuous_H.measurable).comp_fst γ |>.comp_fst γ).const_mul _
  have hc : Integrable (fun p : ℝ × ℝ => 2 * s * Real.tanh (H p.1)) (γ.prod γ) :=
    integrable_bounded (B := |2 * s|) (Continuous.aestronglyMeasurable (by fun_prop)) fun p => by
      rw [abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg _) (abs_tanh_le_one _)
  have hm : Integrable (fun w : (ℝ × ℝ) × ℝ => 2 * s * Real.tanh (H w.1.1) * w.2) rowLaw :=
    hc.mul_prod integrable_id_gaussian
  have h0 : ∫ w : (ℝ × ℝ) × ℝ, 2 * s * Real.tanh (H w.1.1) * w.2 ∂rowLaw = 0 :=
    (integral_prod_mul (μ := γ.prod γ) (ν := γ) (fun p => 2 * s * Real.tanh (H p.1)) fun v => v).trans
      (by rw [integral_id_gaussianReal, mul_zero])
  rw [integral_congr_ae (ae_of_all _ fun w => show a1 s w ^ 2 =
      w.2 ^ 2 + 2 * s * Real.tanh (H w.1.1) * w.2 + s ^ 2 * Real.tanh (H w.1.1) ^ 2 by rw [a1]; ring),
    integral_add (f := fun w : (ℝ × ℝ) × ℝ => w.2 ^ 2 + 2 * s * Real.tanh (H w.1.1) * w.2) (integrable_V2.add hm) ht,
    integral_add integrable_V2 hm, h0, integral_const_mul,
    row_snd (fun v => v ^ 2), gaussian_sq, row_fst (fun x => Real.tanh (H x) ^ 2)]
  simp only [chi, add_zero]

/-! ### The first row (P5e (42)) -/

/-- n = √(E a₁²) = √(1 + s²χ). -/
def rowN (s : ℝ) : ℝ := Real.sqrt (1 + s ^ 2 * chi)

/-- Replacing φ by ψ (|φ − ψ| ≤ ε) at H₁ under an integrable weight ω costs ε E|ω|. -/
lemma row_gap {ω : (ℝ × ℝ) × ℝ → ℝ} (hω : Integrable ω rowLaw) (hωc : Continuous ω) {φ ψ : ℝ → ℝ}
    (hφ : Continuous φ) (hψ : Continuous ψ) {B ε : ℝ} (hB : ∀ y, |φ y| ≤ B) (hε : ∀ y, |φ y - ψ y| ≤ ε)
    (s : ℝ) :
    |∫ w, ω w * φ (Hplus s w) ∂rowLaw - ∫ w, ω w * ψ (Hplus s w) ∂rowLaw| ≤ ε * ∫ w, |ω w| ∂rowLaw := by
  rw [← integral_const_mul]
  refine integral_gap (hω.mul_bdd (Continuous.aestronglyMeasurable (by fun_prop))
    (ae_of_all _ fun w => by simpa only [Real.norm_eq_abs] using hB _))
    (Continuous.aestronglyMeasurable (by fun_prop)) (hω.abs.const_mul ε) fun w => ?_
  rw [← mul_sub, abs_mul, mul_comm]
  exact mul_le_mul_of_nonneg_right (hε _) (abs_nonneg _)

/-- E|f a₁| ≤ √(Ef²) n. -/
lemma row_cs {f : (ℝ × ℝ) × ℝ → ℝ} (hf : Continuous f) (hf2 : Integrable (fun w => f w ^ 2) rowLaw) (s : ℝ) :
    ∫ w, |f w * a1 s w| ∂rowLaw ≤ Real.sqrt (∫ w, f w ^ 2 ∂rowLaw) * rowN s := by
  have h := integral_abs_mul_le hf.aestronglyMeasurable hf2
    (Continuous.aestronglyMeasurable (by unfold a1; fun_prop)) (integrable_a1_sq s)
  rwa [integral_a1_sq] at h

lemma integrable_row_mul {f : (ℝ × ℝ) × ℝ → ℝ} (hf : Continuous f) (hf2 : Integrable (fun w => f w ^ 2) rowLaw)
    (s : ℝ) : Integrable (fun w => f w * a1 s w) rowLaw :=
  integrable_mul_of_sq hf.aestronglyMeasurable hf2 (Continuous.aestronglyMeasurable (by unfold a1; fun_prop))
    (integrable_a1_sq s)

lemma abs_dT_le' (hA : ApproxBound) (y : ℝ) : |dT y| ≤ 1 + tol := abs_le_of_close (abs_d_le y) (hA y).2

/-- **The first-row ledger (P5e (42))**: F against #90's outer integrand, and ϱ, S₁₁, τ, ε against `rhoInt`,
    `s11Int`, `tauInt`, `epsInt`, with n = √(1 + s²χ) (the allowances of `two_step.first_row_vals`). -/
theorem row_ledger (hA : ApproxBound) {s : ℝ} (hs : s ≠ 0) :
    |F s - ∫ x, outerInt s q (C s) (D s) (rawV0 q (C s) (Q s)) x ∂γ| ≤ tol * (|J s| + |s| * Real.sqrt q) ∧
      |rho s - ∫ x, rhoInt s q (C s) (Q s) (D s) x ∂γ| ≤ tol * Real.sqrt beta * rowN s ∧
      |S11 s - ∫ x, s11Int s q (C s) (Q s) (D s) x ∂γ| ≤ tol * (2 + tol) * (1 + s ^ 2 * chi) ∧
      |tau s - ∫ x, tauInt s q (C s) (Q s) (D s) x ∂γ| ≤ tol * Real.sqrt q * rowN s ∧
      |epsE s - ∫ x, epsInt s q (C s) (Q s) (D s) x ∂γ| ≤ tol * rowN s := by
  have ht := tol_nonneg
  have gap {f : (ℝ × ℝ) × ℝ → ℝ} (hf : Continuous f) (hf2 : Integrable (fun w => f w ^ 2) rowLaw) :
      |∫ w, f w * a1 s w * d (Hplus s w) ∂rowLaw - ∫ w, f w * a1 s w * dT (Hplus s w) ∂rowLaw| ≤
        tol * (Real.sqrt (∫ w, f w ^ 2 ∂rowLaw) * rowN s) :=
    (row_gap (integrable_row_mul hf hf2 s) (by unfold a1; fun_prop) continuous_d continuous_dT abs_d_le
      (fun y => (hA y).2) s).trans (mul_le_mul_of_nonneg_left (row_cs hf hf2 s) ht)
  refine ⟨outer_bound hA conv_identities s, ?_, ?_, ?_, ?_⟩
  · have h := gap (f := fun w => w.2 * d (H w.1.1)) (by fun_prop) integrable_VdH2
    rw [integral_VdH2, ← rho_mix hs] at h
    rw [rho]
    simp only [p1, ← mul_assoc]
    linarith
  · have h := row_gap (integrable_a1_sq s) (by unfold a1; fun_prop) (φ := fun y => d y ^ 2)
      (ψ := fun y => dT y ^ 2) (by fun_prop) (by fun_prop) (B := 1) (ε := tol * (2 + tol))
      (fun y => by
        rw [abs_of_nonneg (sq_nonneg _)]
        nlinarith [d_bounds y])
      (fun y => by
        rw [sq_sub_sq, abs_mul, mul_comm tol]
        exact mul_le_mul ((abs_add_le _ _).trans (by linarith [abs_d_le y, abs_dT_le' hA y])) (hA y).2
          (abs_nonneg _) (by positivity)) s
    simp only [abs_sq, integral_a1_sq] at h
    rw [s11_mix hs, S11]
    simpa only [p1, mul_pow] using h
  · have h := gap (f := fun w => H w.1.1) (by fun_prop) integrable_H2
    rw [integral_H2, ← tau_mix hs] at h
    rw [tau]
    simp only [p1, ← mul_assoc]
    linarith
  · have h := gap (f := fun w => w.1.2) (by fun_prop) integrable_E2
    rw [integral_E2, Real.sqrt_one, one_mul, ← eps_mix hs] at h
    rw [epsE]
    simp only [p1, ← mul_assoc]
    linarith

end TensorEngine.LearningRateTransfer.Instance
