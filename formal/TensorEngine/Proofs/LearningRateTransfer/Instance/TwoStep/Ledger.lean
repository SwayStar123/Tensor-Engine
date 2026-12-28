import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Tilt
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Mixture

/-! The analytic replacement-error ledger of the two-step certificate: from the uniform approximation
(`Window.approx_bound`), every true moment of `TwoStep` is within a stated allowance (the error-propagation bounds
with n in place of the cruder √(1 + s²/4)) of the integral of its erf-mixture integrand at the true upstream moments.
The first row (`row_ledger`) rests on the tilt identities of `Tilt` and Cauchy–Schwarz with n = √(E a₁²) = √(1 + s²χ);
the second column (`column_ledger`) and the output (`final_ledger`) on the exact reductions of `Reduce` and the
convolution identities (`Window.conv_identities`). -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

open Window

attribute [local fun_prop] continuous_tanh' continuous_H continuous_d continuous_Hplus continuous_dT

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

lemma continuous_a1 (s : ℝ) : Continuous (a1 s) := by
  unfold a1
  fun_prop

attribute [local fun_prop] continuous_a1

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
    (Continuous.aestronglyMeasurable (by fun_prop)) (ae_of_all _ fun w => by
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
      exact mul_le_of_le_one_right (abs_nonneg _) (Real.abs_tanh_lt_one _).le
  have hm : Integrable (fun w : (ℝ × ℝ) × ℝ => 2 * s * Real.tanh (H w.1.1) * w.2) rowLaw :=
    hc.mul_prod integrable_id_gaussian
  have h0 : ∫ w : (ℝ × ℝ) × ℝ, 2 * s * Real.tanh (H w.1.1) * w.2 ∂rowLaw = 0 :=
    (integral_prod_mul (μ := γ.prod γ) (ν := γ) (fun p => 2 * s * Real.tanh (H p.1)) fun v => v).trans
      (by rw [integral_id_gaussianReal, mul_zero])
  rw [integral_congr_ae (ae_of_all _ fun w => show a1 s w ^ 2 =
      w.2 ^ 2 + 2 * s * Real.tanh (H w.1.1) * w.2 + s ^ 2 * Real.tanh (H w.1.1) ^ 2 by
        rw [a1]
        ring),
    integral_add (f := fun w : (ℝ × ℝ) × ℝ => w.2 ^ 2 + 2 * s * Real.tanh (H w.1.1) * w.2) (integrable_V2.add hm) ht,
    integral_add integrable_V2 hm, h0, integral_const_mul,
    row_snd (fun v => v ^ 2), gaussian_sq, row_fst (fun x => Real.tanh (H x) ^ 2)]
  simp only [chi, add_zero]

/-! ### The first row -/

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
    (Continuous.aestronglyMeasurable (by fun_prop)) (integrable_a1_sq s)
  rwa [integral_a1_sq] at h

lemma integrable_row_mul {f : (ℝ × ℝ) × ℝ → ℝ} (hf : Continuous f) (hf2 : Integrable (fun w => f w ^ 2) rowLaw)
    (s : ℝ) : Integrable (fun w => f w * a1 s w) rowLaw :=
  integrable_mul_of_sq hf.aestronglyMeasurable hf2 (Continuous.aestronglyMeasurable (by fun_prop))
    (integrable_a1_sq s)

lemma abs_dT_le' {δ₀ δ₁ : ℝ} (hA : ApproxWithin δ₀ δ₁) (y : ℝ) : |dT y| ≤ 1 + δ₁ :=
  abs_le_of_close (abs_d_le y) (hA y).2

/-- **The first-row ledger**: F against the window certificate's outer integrand `outerInt`, and ϱ, S₁₁, τ, ε against
    `rhoInt`, `s11Int`, `tauInt`, `epsInt`, with n = √(1 + s²χ) (the allowances of `two_step.first_row_vals`); δ₀ bounds
    the tanh replacement, δ₁ the d one. -/
theorem row_ledger {δ₀ δ₁ : ℝ} (hA : ApproxWithin δ₀ δ₁) {s : ℝ} (hs : s ≠ 0) :
    |F s - ∫ x, outerInt s q (C s) (D s) (rawV0 q (C s) (Q s)) x ∂γ| ≤ δ₁ * |J s| + δ₀ * (|s| * Real.sqrt q) ∧
      |rho s - ∫ x, rhoInt s q (C s) (Q s) (D s) x ∂γ| ≤ δ₁ * Real.sqrt beta * rowN s ∧
      |S11 s - ∫ x, s11Int s q (C s) (Q s) (D s) x ∂γ| ≤ δ₁ * (2 + δ₁) * (1 + s ^ 2 * chi) ∧
      |tau s - ∫ x, tauInt s q (C s) (Q s) (D s) x ∂γ| ≤ δ₁ * Real.sqrt q * rowN s ∧
      |epsE s - ∫ x, epsInt s q (C s) (Q s) (D s) x ∂γ| ≤ δ₁ * rowN s := by
  have ht := hA.nonneg.2
  have gap {f : (ℝ × ℝ) × ℝ → ℝ} (hf : Continuous f) (hf2 : Integrable (fun w => f w ^ 2) rowLaw) :
      |∫ w, f w * a1 s w * d (Hplus s w) ∂rowLaw - ∫ w, f w * a1 s w * dT (Hplus s w) ∂rowLaw| ≤
        δ₁ * (Real.sqrt (∫ w, f w ^ 2 ∂rowLaw) * rowN s) :=
    (row_gap (integrable_row_mul hf hf2 s) (by fun_prop) continuous_d continuous_dT abs_d_le
      (fun y => (hA y).2) s).trans (mul_le_mul_of_nonneg_left (row_cs hf hf2 s) ht)
  refine ⟨outer_bound_at hA conv_identities s, ?_, ?_, ?_, ?_⟩
  · have h := gap (f := fun w => w.2 * d (H w.1.1)) (by fun_prop) integrable_VdH2
    rw [integral_VdH2, ← rho_mix hs] at h
    rw [rho]
    simp only [p1, ← mul_assoc]
    linarith
  · have h := row_gap (integrable_a1_sq s) (by fun_prop) (φ := fun y => d y ^ 2)
      (ψ := fun y => dT y ^ 2) (by fun_prop) (by fun_prop) (B := 1) (ε := δ₁ * (2 + δ₁))
      (fun y => by
        rw [abs_of_nonneg (sq_nonneg _)]
        nlinarith [d_bounds y])
      (fun y => by
        rw [sq_sub_sq, abs_mul, mul_comm δ₁]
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

/-! ### The smoothings against their mixture forms -/

/-- |E g(μ + √v Z) − E φ(μ + √v Z)| ≤ δ for bounded continuous g, φ within δ. -/
lemma smooth_gap {g φ : ℝ → ℝ} (hg : Continuous g) (hφ : Continuous φ) {B δ : ℝ} (hgB : ∀ x, |g x| ≤ B)
    (hφB : ∀ x, |φ x| ≤ B) (hb : ∀ x, |g x - φ x| ≤ δ) (μ v : ℝ) :
    |∫ z, g (μ + Real.sqrt v * z) ∂γ - ∫ z, φ (μ + Real.sqrt v * z) ∂γ| ≤ δ := by
  rw [← integral_sub (integrable_bounded (Continuous.aestronglyMeasurable (by fun_prop)) fun z => hgB _)
    (integrable_bounded (Continuous.aestronglyMeasurable (by fun_prop)) fun z => hφB _)]
  have h := norm_integral_le_of_norm_le_const (μ := γ) (f := fun z => g (μ + Real.sqrt v * z) -
    φ (μ + Real.sqrt v * z)) (C := δ) (ae_of_all _ fun z => by simpa only [Real.norm_eq_abs] using hb _)
  simpa only [Real.norm_eq_abs, probReal_univ, mul_one] using h

lemma abs_phiT_le {δ₀ δ₁ : ℝ} (hA : ApproxWithin δ₀ δ₁) (x : ℝ) : |phiT x| ≤ 1 + δ₀ :=
  abs_le_of_close (Real.abs_tanh_lt_one x).le (hA x).1

lemma mS_gap {δ₀ δ₁ : ℝ} (hA : ApproxWithin δ₀ δ₁) (μ : ℝ) {v : ℝ} (hv : 0 ≤ v) : |mS μ v - mixM μ v| ≤ δ₀ := by
  rw [← (conv_identities μ v hv).1]
  exact smooth_gap continuous_tanh' continuous_phiT (fun x => by linarith [(Real.abs_tanh_lt_one x).le, hA.nonneg.1])
    (abs_phiT_le hA) (fun x => (hA x).1) μ v

lemma kS_gap {δ₀ δ₁ : ℝ} (hA : ApproxWithin δ₀ δ₁) (μ : ℝ) {v : ℝ} (hv : 0 ≤ v) : |kS μ v - mixG μ v| ≤ δ₁ := by
  rw [← (conv_identities μ v hv).2]
  exact smooth_gap continuous_d continuous_dT (fun x => by linarith [abs_d_le x, hA.nonneg.2])
    (abs_dT_le' hA) (fun x => (hA x).2) μ v

attribute [local fun_prop] Core.Interval.continuous_erf

/-! ### The erf-mixture second column (`colXProg`; params s, p, bb, c, qq, f, rho, s11, tau, eps; D is unused) -/

/-- ω = S₁₁ − ϱ²/β at raw parameters. -/
def rawOmega (bb rho s11 : ℝ) : ℝ := s11 - rho ^ 2 / bb

/-- u₁ = u + s d(u) √β y. -/
def colU1 (s bb u y : ℝ) : ℝ := u + s * d u * (Real.sqrt bb * y)

/-- The conditional mean u₁ + α d(u₁)((κ₀ + sϱ) tanh u + κ₁ tanh u₁ + (ϱ/β)√β y) of u₂ given (u, y). -/
def colMean (s p bb c qq f rho tau eps u y : ℝ) : ℝ :=
  colU1 s bb u y + s * (1 - f) * d (colU1 s bb u y) *
    (((tau - c * (eps / Real.sqrt (rawV0 p c qq))) / p + s * rho) * Real.tanh u +
      eps / Real.sqrt (rawV0 p c qq) * Real.tanh (colU1 s bb u y) + rho / bb * (Real.sqrt bb * y))

/-- Its scale α d(u₁) √ω in N. -/
def colScale (s bb f rho s11 u y : ℝ) : ℝ := s * (1 - f) * d (colU1 s bb u y) * Real.sqrt (rawOmega bb rho s11)

/-- The integrand of k̃₀: tanh u · M(m_c, j_c²). -/
def colK0Int (s p bb c qq f rho s11 tau eps u y : ℝ) : ℝ :=
  Real.tanh u * mixM (colMean s p bb c qq f rho tau eps u y) (colScale s bb f rho s11 u y ^ 2)

/-- The integrand of k̃_h: tanh u₁ · M. -/
def colKhInt (s p bb c qq f rho s11 tau eps u y : ℝ) : ℝ :=
  Real.tanh (colU1 s bb u y) * mixM (colMean s p bb c qq f rho tau eps u y) (colScale s bb f rho s11 u y ^ 2)

/-- The integrand of m̃_B: √β y · M. -/
def colMBInt (s p bb c qq f rho s11 tau eps u y : ℝ) : ℝ :=
  Real.sqrt bb * y * mixM (colMean s p bb c qq f rho tau eps u y) (colScale s bb f rho s11 u y ^ 2)

/-- The integrand of m̃_N: j_c · G(m_c, j_c²). -/
def colMNInt (s p bb c qq f rho s11 tau eps u y : ℝ) : ℝ :=
  colScale s bb f rho s11 u y * mixG (colMean s p bb c qq f rho tau eps u y) (colScale s bb f rho s11 u y ^ 2)

/-- The integrand of 1 − Q̃₂: G. -/
def colGInt (s p bb c qq f rho s11 tau eps u y : ℝ) : ℝ :=
  mixG (colMean s p bb c qq f rho tau eps u y) (colScale s bb f rho s11 u y ^ 2)

lemma colU1_eq (s : ℝ) (w : ℝ × ℝ) : colU1 s beta w.1 w.2 = u s w := rfl

lemma colMean_eq (s : ℝ) (w : ℝ × ℝ) :
    colMean s q beta (C s) (Q s) (F s) (rho s) (tau s) (epsE s) w.1 w.2 = mc s w := by
  simp only [colMean, colU1_eq, rawV0, mc, Mc, X, kappa0, kappa1, disp2, sigmaSq]

lemma colScale_eq (s : ℝ) (w : ℝ × ℝ) : colScale s beta (F s) (rho s) (S11 s) w.1 w.2 = jc s w := by
  simp only [colScale, colU1_eq, rawOmega, jc, disp2, omega]

attribute [local fun_prop] continuous_u continuous_X

lemma continuous_mc (s : ℝ) : Continuous (mc s) := by
  unfold mc Mc
  fun_prop

lemma continuous_jc (s : ℝ) : Continuous (jc s) := by
  unfold jc
  fun_prop

attribute [local fun_prop] continuous_mc continuous_jc

lemma measurable_mixM_c (s : ℝ) : Measurable fun w => mixM (mc s w) (jc s w ^ 2) := by
  unfold mixM mixR
  fun_prop

lemma measurable_mixG_c (s : ℝ) : Measurable fun w => mixG (mc s w) (jc s w ^ 2) := by
  unfold mixG mixGj mixR
  fun_prop

/-- A weighted column gap: |∫ ω (m − M)| ≤ δ E|ω| for m = mS or kS against its mixture form at (m_c, j_c²). -/
lemma column_gap {ω : ℝ × ℝ → ℝ} (hωc : Continuous ω) (hω : Integrable ω columnLaw) {m M : ℝ → ℝ → ℝ} {δ : ℝ}
    (hf : Integrable (fun w => ω w * m (mc s w) (jc s w ^ 2)) columnLaw)
    (hM : Measurable fun w => M (mc s w) (jc s w ^ 2)) (hb : ∀ μ v, 0 ≤ v → |m μ v - M μ v| ≤ δ) :
    |∫ w, ω w * m (mc s w) (jc s w ^ 2) ∂columnLaw - ∫ w, ω w * M (mc s w) (jc s w ^ 2) ∂columnLaw| ≤
      δ * ∫ w, |ω w| ∂columnLaw := by
  rw [← integral_const_mul]
  refine integral_gap hf (hωc.measurable.mul hM).aestronglyMeasurable (hω.abs.const_mul δ) fun w => ?_
  rw [← mul_sub, abs_mul, mul_comm]
  exact mul_le_mul_of_nonneg_right (hb _ _ (sq_nonneg _)) (abs_nonneg _)

lemma integral_abs_tanh_fst : ∫ w : ℝ × ℝ, |Real.tanh w.1| ∂columnLaw ≤ Real.sqrt q := by
  rw [integral_fun_fst (μ := γ) (ν := γ) (fun x => |Real.tanh x|)]
  simpa only [probReal_univ, one_smul] using mean_abs_tanh_le

lemma integral_abs_X (s : ℝ) : ∫ w, |X s w| ∂columnLaw ≤ Real.sqrt (Q s) := by
  have hm : MemLp (X s) 2 columnLaw :=
    MemLp.of_bound (continuous_X s).aestronglyMeasurable 1 (ae_of_all _ fun w => (Real.abs_tanh_lt_one _).le)
  exact Real.le_sqrt_of_sq_le (mean_abs_sq_le hm)

lemma integral_abs_B : ∫ w : ℝ × ℝ, |Real.sqrt beta * w.2| ∂columnLaw ≤ Real.sqrt beta := by
  rw [integral_fun_snd (μ := γ) (ν := γ) (fun z => |Real.sqrt beta * z|)]
  simp only [probReal_univ, one_smul, abs_mul, abs_of_nonneg sqrt_beta_bounds.1]
  rw [integral_const_mul]
  exact mul_le_of_le_one_right sqrt_beta_bounds.1 gaussian_abs_le_one

lemma integral_d_u (s : ℝ) : ∫ w, d (u s w) ∂columnLaw = 1 - Q s := by
  have hi : Integrable (fun w => X s w ^ 2) columnLaw := integrable_tanh_sq (continuous_u s).measurable
  rw [integral_congr_ae (ae_of_all _ fun w => show d (u s w) = 1 - X s w ^ 2 from rfl),
    integral_sub (integrable_const 1) hi]
  simp [Q]

lemma integral_abs_jc (s : ℝ) : ∫ w, |jc s w| ∂columnLaw = |disp2 s| * Real.sqrt (omega s) * (1 - Q s) := by
  rw [integral_congr_ae (ae_of_all _ fun w => show |jc s w| = |disp2 s| * Real.sqrt (omega s) * d (u s w) by
      rw [jc, abs_mul, abs_mul, abs_of_nonneg (d_bounds _).1, abs_of_nonneg (Real.sqrt_nonneg _)]
      ring),
    integral_const_mul, integral_d_u]

lemma abs_jc_le (s : ℝ) (w : ℝ × ℝ) : |jc s w| ≤ |disp2 s| * Real.sqrt (omega s) := by
  rw [jc, abs_mul, abs_mul, abs_of_nonneg (d_bounds _).1, abs_of_nonneg (Real.sqrt_nonneg _)]
  exact mul_le_mul_of_nonneg_right (mul_le_of_le_one_right (abs_nonneg _) (d_bounds _).2) (Real.sqrt_nonneg _)

/-- **The second-column ledger**: k₀, k_h, m_B, m_N, Q₂ against the mixture integrands at the true upstream
    moments, with the allowances of `two_step.second_col_vals`. -/
theorem column_ledger {δ₀ δ₁ : ℝ} (hA : ApproxWithin δ₀ δ₁) (s : ℝ) :
    |k0 s - ∫ w, colK0Int s q beta (C s) (Q s) (F s) (rho s) (S11 s) (tau s) (epsE s) w.1 w.2 ∂columnLaw| ≤
        δ₀ * Real.sqrt q ∧
      |kh s - ∫ w, colKhInt s q beta (C s) (Q s) (F s) (rho s) (S11 s) (tau s) (epsE s) w.1 w.2 ∂columnLaw| ≤
        δ₀ * Real.sqrt (Q s) ∧
      |mB s - ∫ w, colMBInt s q beta (C s) (Q s) (F s) (rho s) (S11 s) (tau s) (epsE s) w.1 w.2 ∂columnLaw| ≤
        δ₀ * Real.sqrt beta ∧
      |mN s - ∫ w, colMNInt s q beta (C s) (Q s) (F s) (rho s) (S11 s) (tau s) (epsE s) w.1 w.2 ∂columnLaw| ≤
        δ₁ * |disp2 s| * Real.sqrt (omega s) * (1 - Q s) ∧
      |Q2 s - (1 - ∫ w, colGInt s q beta (C s) (Q s) (F s) (rho s) (S11 s) (tau s) (epsE s) w.1 w.2 ∂columnLaw)| ≤
        δ₁ := by
  have ht := hA.nonneg.1
  have hmS := mS_gap hA
  have hkS := kS_gap hA
  simp only [colK0Int, colKhInt, colMBInt, colMNInt, colGInt, colMean_eq, colScale_eq, colU1_eq]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [k0_eq]
    exact (column_gap (by fun_prop) integrable_tanh_fst
      (integrable_column3_reduce integrable_tanh_fst continuous_tanh' (fun x => (Real.abs_tanh_lt_one x).le) s)
      (measurable_mixM_c s) hmS).trans (mul_le_mul_of_nonneg_left integral_abs_tanh_fst ht)
  · rw [kh_eq]
    exact (column_gap (continuous_X s) (integrable_X s)
      (integrable_column3_reduce (integrable_X s) continuous_tanh' (fun x => (Real.abs_tanh_lt_one x).le) s)
      (measurable_mixM_c s) hmS).trans (mul_le_mul_of_nonneg_left (integral_abs_X s) ht)
  · rw [mB_eq]
    exact (column_gap (by fun_prop) integrable_B
      (integrable_column3_reduce integrable_B continuous_tanh' (fun x => (Real.abs_tanh_lt_one x).le) s)
      (measurable_mixM_c s) hmS).trans (mul_le_mul_of_nonneg_left integral_abs_B ht)
  · rw [mN_eq]
    have hjc : Integrable (jc s) columnLaw :=
      integrable_bounded (continuous_jc s).aestronglyMeasurable fun w => abs_jc_le s w
    have h := column_gap (continuous_jc s) hjc (integrable_mN_reduce s) (measurable_mixG_c s) hkS
    rw [integral_abs_jc] at h
    simpa only [mul_assoc] using h
  · have h := column_gap (ω := fun _ => 1) continuous_const (integrable_const 1)
      (integrable_column3_reduce (integrable_const (1 : ℝ)) continuous_d abs_d_le s) (measurable_mixG_c s) hkS
    simp only [one_mul, abs_one, integral_const, probReal_univ, one_smul, mul_one] at h
    rw [Q2_eq, show ∀ a b : ℝ, 1 - a - (1 - b) = -(a - b) from fun a b => by ring, abs_neg]
    exact h

/-! ### The erf-mixture output (`finXProg`; params s, p, bb, c, qq, dd, f, rho, s11, k0, kh, q2, mb, mn) -/

/-- The integrand of f̃₂: `f2Int` with M, G in place of the smoothings, at raw parameters (k_⊥, v₂ by (23), ℓ₀, ℓ₁
    by (28), and σ, t, ν, Y, A_r, μ, λ as in `Reduce`). -/
def finInt (s p bb c qq dd f rho s11 k0 kh q2 mb mn x z : ℝ) : ℝ :=
  let v0 := rawV0 p c qq
  let om := rawOmega bb rho s11
  let al := s * (1 - f)
  let kp := kh - c / p * k0
  let v2 := q2 - k0 ^ 2 / p - kp ^ 2 / v0
  let l0 := mb / bb + s * k0 - rho * mn / (bb * Real.sqrt om)
  let l1 := mn / Real.sqrt om + al * kh
  let h := Real.sqrt p * x
  let jj := s * (c + dd)
  let σ := Real.sqrt (v0 + jj ^ 2 * d h ^ 2)
  let t := jj * d h / σ
  let ν := Real.sqrt v0 / σ
  let y := c / p * h + σ * z
  let a := t * z + s * Real.tanh h
  let μ := k0 / p * h + kp / Real.sqrt v0 * ν * z + l0 * d h * t * z + l1 * a * d y
  let lam := -(kp / Real.sqrt v0) * t + l0 * d h * ν + l1 * ν * d y
  (a + al * Real.tanh y) * mixM μ (v2 + lam ^ 2) + ν * lam * mixG μ (v2 + lam ^ 2)

lemma finInt_eq (s : ℝ) (w : ℝ × ℝ) :
    finInt s q beta (C s) (Q s) (D s) (F s) (rho s) (S11 s) (k0 s) (kh s) (Q2 s) (mB s) (mN s) w.1 w.2 =
      (Ar s w + disp2 s * Real.tanh (Y s w)) * mixM (mu2 s w) (v2 s + lam2 s w ^ 2) +
        rotN s w.1 * lam2 s w * mixG (mu2 s w) (v2 s + lam2 s w ^ 2) := by
  simp only [finInt, rawV0, rawOmega, Ar, Y, R, mu2, lam2, rotT, rotN, J, H, v2, kperp, ell0, ell1, disp2, omega,
    sigmaSq]

attribute [local fun_prop] measurable_rotT measurable_rotN continuous_Y

lemma measurable_finInt (s : ℝ) :
    Measurable fun w => (Ar s w + disp2 s * Real.tanh (Y s w)) * mixM (mu2 s w) (v2 s + lam2 s w ^ 2) +
      rotN s w.1 * lam2 s w * mixG (mu2 s w) (v2 s + lam2 s w ^ 2) := by
  unfold mixM mixG mixGj mixR mu2 lam2 Ar
  fun_prop

lemma abs_rot_le {s : ℝ} (hs : 0 < sigmaSq s) (x : ℝ) :
    |rotT s x| ≤ 1 ∧ |rotN s x| ≤ 1 ∧ |rotT s x * rotN s x| ≤ 1 / 2 := by
  have hu := rot_unit hs x
  refine ⟨(sq_le_one_iff_abs_le_one _).1 (by nlinarith [sq_nonneg (rotN s x)]),
    (sq_le_one_iff_abs_le_one _).1 (by nlinarith [sq_nonneg (rotT s x)]), ?_⟩
  rw [abs_mul]
  nlinarith [sq_abs (rotT s x), sq_abs (rotN s x), sq_nonneg (|rotT s x| - |rotN s x|)]

/-- |ν λ| ≤ |k_⊥|/(2√v₀) + |ℓ₀| + |ℓ₁|, from t² + ν² = 1. -/
lemma abs_rotN_lam2_le {s : ℝ} (hs : 0 < sigmaSq s) (w : ℝ × ℝ) :
    |rotN s w.1 * lam2 s w| ≤ |kperp s| / (2 * Real.sqrt (sigmaSq s)) + |ell0 s| + |ell1 s| := by
  obtain ⟨-, hn, htn⟩ := abs_rot_le hs w.1
  have hσ := Real.sqrt_pos.2 hs
  have hn2 : |rotN s w.1 * rotN s w.1| ≤ 1 := by
    rw [abs_mul]
    nlinarith [abs_nonneg (rotN s w.1)]
  have e : rotN s w.1 * lam2 s w = -(kperp s / Real.sqrt (sigmaSq s)) * (rotT s w.1 * rotN s w.1) +
      ell0 s * d (H w.1) * (rotN s w.1 * rotN s w.1) + ell1 s * (rotN s w.1 * rotN s w.1) * d (Y s w) := by
    simp only [lam2]
    ring
  have h1 : |-(kperp s / Real.sqrt (sigmaSq s)) * (rotT s w.1 * rotN s w.1)| ≤
      |kperp s| / (2 * Real.sqrt (sigmaSq s)) := by
    rw [abs_mul, abs_neg, abs_div, abs_of_pos hσ, div_mul_eq_mul_div, div_le_div_iff₀ hσ (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_left htn (abs_nonneg (kperp s))]
  have h2 := abs_mul_mul_le (c := ell0 s) (abs_d_le (H w.1)) hn2
  have h3 := abs_mul_mul_le (c := ell1 s) hn2 (abs_d_le (Y s w))
  rw [mul_one] at h2 h3
  rw [e]
  exact (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add h1 h2)) h3)

lemma measurable_Ar (s : ℝ) : Measurable (Ar s) := by
  unfold Ar
  fun_prop

/-- E A_r² ≤ 1 + s²χ (t² ≤ 1), so E|A_r| ≤ n. -/
lemma integral_abs_Ar_le {s : ℝ} (hs : 0 < sigmaSq s) : ∫ w, |Ar s w| ∂columnLaw ≤ rowN s := by
  have ht : ∀ x, rotT s x ^ 2 ≤ 1 := fun x => by nlinarith [rot_unit hs x, sq_nonneg (rotN s x)]
  have hT2 : Integrable (fun x => rotT s x ^ 2) γ :=
    integrable_bounded ((measurable_rotT s).pow_const 2).aestronglyMeasurable fun x => by
      rw [abs_of_nonneg (sq_nonneg _)]
      exact ht x
  have hc : Integrable (fun x => 2 * s * rotT s x * Real.tanh (H x)) γ :=
    integrable_bounded (B := |2 * s|) (by fun_prop) fun x => by
      have h1 := mul_le_mul (abs_rot_le hs x).1 (Real.abs_tanh_lt_one (H x)).le (abs_nonneg _) zero_le_one
      rw [abs_mul, abs_mul]
      nlinarith [abs_nonneg (2 * s), abs_nonneg (rotT s x), abs_nonneg (Real.tanh (H x))]
  have i₁ : Integrable (fun w : ℝ × ℝ => rotT s w.1 ^ 2 * w.2 ^ 2) columnLaw := hT2.mul_prod integrable_sq_gaussian
  have i₂ : Integrable (fun w : ℝ × ℝ => 2 * s * rotT s w.1 * Real.tanh (H w.1) * w.2) columnLaw :=
    hc.mul_prod integrable_id_gaussian
  have i₃ : Integrable (fun w : ℝ × ℝ => s ^ 2 * Real.tanh (H w.1) ^ 2) columnLaw :=
    ((integrable_tanh_sq continuous_H.measurable).const_mul _).comp_fst γ
  have hsq : Integrable (fun w => Ar s w ^ 2) columnLaw :=
    ((i₁.add i₂).add i₃).congr (ae_of_all _ fun w => by
      simp only [Ar, Pi.add_apply]
      ring)
  have hE : ∫ w, Ar s w ^ 2 ∂columnLaw ≤ 1 + s ^ 2 * chi := by
    rw [integral_congr_ae (ae_of_all _ fun w => show Ar s w ^ 2 = rotT s w.1 ^ 2 * w.2 ^ 2 +
        2 * s * rotT s w.1 * Real.tanh (H w.1) * w.2 + s ^ 2 * Real.tanh (H w.1) ^ 2 by
          simp only [Ar]
          ring),
      integral_add (f := fun w : ℝ × ℝ => rotT s w.1 ^ 2 * w.2 ^ 2 + 2 * s * rotT s w.1 * Real.tanh (H w.1) * w.2)
        (i₁.add i₂) i₃, integral_add i₁ i₂,
      integral_prod_mul (μ := γ) (ν := γ) (fun x => rotT s x ^ 2) fun z => z ^ 2,
      integral_prod_mul (μ := γ) (ν := γ) (fun x => 2 * s * rotT s x * Real.tanh (H x)) fun z => z,
      integral_fun_fst (μ := γ) (ν := γ) (fun x => s ^ 2 * Real.tanh (H x) ^ 2), gaussian_sq,
      integral_id_gaussianReal, integral_const_mul]
    simp only [probReal_univ, one_smul, mul_one, mul_zero, add_zero, chi]
    have h1 : ∫ x, rotT s x ^ 2 ∂γ ≤ 1 :=
      (integral_mono hT2 (integrable_const 1) ht).trans_eq (by simp)
    linarith
  have hm : MemLp (Ar s) 2 columnLaw :=
    (memLp_two_iff_integrable_sq (measurable_Ar s).aestronglyMeasurable).2 hsq
  exact Real.le_sqrt_of_sq_le ((mean_abs_sq_le hm).trans hE)

/-- **The output ledger**: f₂ against `finInt` at the true upstream moments, with the allowance
    δ₀(n + |α|) + δ₁(|k_⊥|/(2√v₀) + |ℓ₀| + |ℓ₁|) of `two_step.f2_err`. -/
theorem final_ledger {δ₀ δ₁ : ℝ} (hA : ApproxWithin δ₀ δ₁) {s : ℝ} (hs : s ≠ 0) :
    |f2 s - ∫ w, finInt s q beta (C s) (Q s) (D s) (F s) (rho s) (S11 s) (k0 s) (kh s) (Q2 s) (mB s) (mN s)
        w.1 w.2 ∂columnLaw| ≤
      δ₀ * (rowN s + |disp2 s|) + δ₁ * (|kperp s| / (2 * Real.sqrt (sigmaSq s)) + |ell0 s| + |ell1 s|) := by
  have hv := residual_variance_pos hs
  obtain ⟨h0, h1⟩ := hA.nonneg
  set c₀ := δ₀ * |disp2 s| + δ₁ * (|kperp s| / (2 * Real.sqrt (sigmaSq s)) + |ell0 s| + |ell1 s|)
  have hAr : Integrable (fun w => |Ar s w|) columnLaw :=
    ((integrable_id_gaussian.abs.comp_snd γ).add (integrable_const |s|)).mono'
      (measurable_Ar s).abs.aestronglyMeasurable (ae_of_all _ fun w => by
        rw [Real.norm_eq_abs, abs_abs]
        refine (abs_add_le _ _).trans (add_le_add ?_ (abs_rowA_le s w.1))
        rw [abs_mul]
        exact mul_le_of_le_one_left (abs_nonneg _) (abs_rot_le hv w.1).1)
  have hh : Integrable (fun w => δ₀ * |Ar s w| + c₀) columnLaw := (hAr.const_mul δ₀).add (integrable_const c₀)
  have hpt : ∀ w, |f2Int s w - ((Ar s w + disp2 s * Real.tanh (Y s w)) * mixM (mu2 s w) (v2 s + lam2 s w ^ 2) +
      rotN s w.1 * lam2 s w * mixG (mu2 s w) (v2 s + lam2 s w ^ 2))| ≤ δ₀ * |Ar s w| + c₀ := fun w => by
      have hv2 := v2_nonneg s
      have h1 := mS_gap hA (mu2 s w) (add_nonneg hv2 (sq_nonneg (lam2 s w)))
      have h2 := kS_gap hA (mu2 s w) (add_nonneg hv2 (sq_nonneg (lam2 s w)))
      have hα : |disp2 s * Real.tanh (Y s w)| ≤ |disp2 s| := by
        rw [abs_mul]
        exact mul_le_of_le_one_right (abs_nonneg _) (Real.abs_tanh_lt_one _).le
      have hY : |Ar s w + disp2 s * Real.tanh (Y s w)| ≤ |Ar s w| + |disp2 s| :=
        (abs_add_le _ _).trans (add_le_add le_rfl hα)
      have hN := abs_rotN_lam2_le hv w
      rw [f2Int, show ∀ a b m k M G : ℝ, a * m + b * k - (a * M + b * G) = a * (m - M) + b * (k - G) from
        fun _ _ _ _ _ _ => by ring]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_mul]
      nlinarith [mul_le_mul hY h1 (abs_nonneg _) (by positivity), mul_le_mul hN h2 (abs_nonneg _) (by positivity),
        abs_nonneg (Ar s w + disp2 s * Real.tanh (Y s w)), abs_nonneg (rotN s w.1 * lam2 s w)]
  have hgap := integral_gap (integrable_f2Int hs) (measurable_finInt s).aestronglyMeasurable hh hpt
  rw [integral_add (hAr.const_mul δ₀) (integrable_const c₀), integral_const_mul, integral_const, probReal_univ,
    one_smul] at hgap
  rw [f2_eq hs]
  simp only [finInt_eq]
  have hn := mul_le_mul_of_nonneg_left (integral_abs_Ar_le hv) h0
  calc _ ≤ _ := hgap
    _ ≤ δ₀ * rowN s + c₀ := by linarith
    _ = _ := by ring

#print axioms row_ledger
#print axioms column_ledger
#print axioms final_ledger

end TensorEngine.LearningRateTransfer.Instance
