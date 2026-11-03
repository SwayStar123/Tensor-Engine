import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Approx
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Ledger
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Quadrature

/-! Regularity of the two-step integrands where the checker integrates them, at the true parameters (the channels'
tails are taken there): continuous, even (w ↦ −w on the plane) and within 32(1 + x²) (32(1 + x² + y²)), the
hypotheses of `Check.ChannelSound` and `Check.Channel2Sound`. The first-row envelopes come from the tilt (41) as
conditional expectations, the plane ones from |M| ≤ 1 + δ₀, |G| ≤ 1 + δ₁ (`Ledger`) and the generator's gates
|α| ≤ 1, ω ≤ 1, |k⊥|/√v₀ + |ℓ₀| + |ℓ₁| < 8, s ≤ 7/4. -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

open Window

/-- What the one-dimensional channels accept. -/
def Reg1 (g : ℝ → ℝ) : Prop := Continuous g ∧ (∀ x, g (-x) = g x) ∧ ∀ x, |g x| ≤ 32 * (1 + x ^ 2)

/-- What the plane channels accept. -/
def Reg2 (g : ℝ × ℝ → ℝ) : Prop :=
  Continuous g ∧ (∀ w, g (-w) = g w) ∧ ∀ w, |g w| ≤ 32 * (1 + w.1 ^ 2 + w.2 ^ 2)

attribute [local fun_prop] Instance.continuous_tanh continuous_d continuous_erf continuous_H

lemma Regular.reg1 {g : ℝ → ℝ} (h : Regular g) : Reg1 g :=
  ⟨h.1, h.2.1, fun x => (h.2.2 x).trans (le_mul_of_one_le_right (by norm_num) (by nlinarith [sq_nonneg x]))⟩

lemma reg1_of_le {g : ℝ → ℝ} (hc : Continuous g) (he : ∀ x, g (-x) = g x) {B : ℝ} (hB : B ≤ 32)
    (hb : ∀ x, |g x| ≤ B * (1 + x ^ 2)) : Reg1 g :=
  ⟨hc, he, fun x => (hb x).trans (mul_le_mul_of_nonneg_right hB (by positivity))⟩

lemma reg2_of_le {g : ℝ × ℝ → ℝ} (hc : Continuous g) (he : ∀ w, g (-w) = g w) {B : ℝ} (hB : B ≤ 32)
    (hb : ∀ w, |g w| ≤ B * (1 + w.1 ^ 2 + w.2 ^ 2)) : Reg2 g :=
  ⟨hc, he, fun w => (hb w).trans (mul_le_mul_of_nonneg_right hB (by positivity))⟩

lemma le_one_add_sq (x : ℝ) : |x| ≤ 1 + x ^ 2 := by
  nlinarith [sq_abs x, sq_nonneg (|x| - 1)]

/-! ### The mixture smoothings -/

lemma tol0_le : tol0 ≤ 1 / 1000 := by norm_num [tol0]

lemma tol1_le : tol1 ≤ 1 / 1000 := by norm_num [tol1]

lemma abs_mixM_le' (μ : ℝ) {v : ℝ} (hv : 0 ≤ v) : |mixM μ v| ≤ 1 + tol0 := by
  linarith [abs_sub_abs_le_abs_sub (mixM μ v) (mS μ v), abs_sub_comm (mixM μ v) (mS μ v),
    mS_gap approx_two_step μ hv, abs_mS_le μ v]

lemma abs_mixG_le' (μ : ℝ) {v : ℝ} (hv : 0 ≤ v) : |mixG μ v| ≤ 1 + tol1 := by
  linarith [abs_sub_abs_le_abs_sub (mixG μ v) (kS μ v), abs_sub_comm (mixG μ v) (kS μ v),
    kS_gap approx_two_step μ hv, abs_kS_le μ v]

lemma mixM_neg' (μ v : ℝ) : mixM (-μ) v = -mixM μ v := by
  simp [mixM, ErfBridge.erf_neg, neg_div, Finset.sum_neg_distrib]

lemma mixG_neg' (μ v : ℝ) : mixG (-μ) v = mixG μ v := by
  simp [mixG, mixGj]

section Continuity

variable {α : Type*} [TopologicalSpace α] {μ v : α → ℝ} (hμ : Continuous μ) (hv : Continuous v)
  (h0 : ∀ x, 0 ≤ v x)
include hμ hv h0

omit hμ h0 in
lemma continuous_mixR (j : Fin 3) : Continuous fun x => mixR j (v x) := by
  unfold mixR
  fun_prop

omit hμ h0 in
lemma continuous_sqrt_mixR' (j : Fin 3) : Continuous fun x => Real.sqrt (mixR j (v x)) :=
  Real.continuous_sqrt.comp (continuous_mixR hv j)

lemma continuous_mixM' : Continuous fun x => mixM (μ x) (v x) :=
  continuous_finsetSum _ fun j _ => continuous_const.mul (continuous_erf.comp
    ((continuous_const.mul hμ).div (continuous_sqrt_mixR' hv j) fun x =>
      (Real.sqrt_pos.mpr (by linarith [mixR_ge_one (h0 x) j])).ne'))

lemma continuous_mixG' : Continuous fun x => mixG (μ x) (v x) :=
  continuous_finsetSum _ fun j _ => (continuous_const.div (continuous_sqrt_mixR' hv j)
    fun x => (Real.sqrt_pos.mpr (by linarith [mixR_ge_one (h0 x) j])).ne').mul
    (Real.continuous_exp.comp ((continuous_const.mul (hμ.pow 2)).div (continuous_mixR hv j) fun x =>
      (mixR_pos j (h0 x)).ne').neg)

end Continuity

/-! ### The base and inner integrands -/

lemma reg1_tanh_sq : Reg1 fun x => Real.tanh x ^ 2 := Regular.reg1 integrand_regular.1

lemma reg1_d_sq (p : ℝ) : Reg1 fun x => d (Real.sqrt p * x) ^ 2 := Regular.reg1 (integrand_regular.2.1 p)

lemma reg1_tanh_sq_mul (p : ℝ) : Reg1 fun x => Real.tanh (Real.sqrt p * x) ^ 2 :=
  reg1_of_le (by fun_prop) (fun x => by simp [Real.tanh_neg]) (le_refl 32) fun x => by
    rw [abs_of_nonneg (sq_nonneg _)]
    nlinarith [(tanh_sq_bounds (Real.sqrt p * x)).2, sq_nonneg x]

lemma reg1_inner {b s : ℝ} (hb0 : 0 ≤ b) (hb1 : b ≤ 1) (hs : |s| ≤ 5) :
    Reg1 (cInt b s) ∧ Reg1 (qInt b s) ∧ Reg1 (dInt b s) := by
  obtain ⟨h1, h2, h3, -⟩ := integrand_regular.2.2.1 b s hb0 hb1 hs
  exact ⟨Regular.reg1 h1, Regular.reg1 h2, Regular.reg1 h3⟩

/-! ### The first row (P5e (41): the closed forms are conditional expectations) -/

lemma integral_env2 : ∫ w : ℝ × ℝ, 1 + w.1 ^ 2 + w.2 ^ 2 ∂columnLaw = 3 := by
  have h1 : Integrable (fun w : ℝ × ℝ => w.1 ^ 2) columnLaw := integrable_sq_gaussian.comp_fst γ
  have h2 : Integrable (fun w : ℝ × ℝ => w.2 ^ 2) columnLaw := integrable_sq_gaussian.comp_snd γ
  have h0 : Integrable (fun w : ℝ × ℝ => 1 + w.1 ^ 2) columnLaw := (integrable_const 1).add h1
  rw [integral_add h0 h2, integral_add (integrable_const 1) h1,
    integral_fun_fst (μ := γ) (ν := γ) (fun x => x ^ 2), integral_fun_snd (μ := γ) (ν := γ) (fun x => x ^ 2)]
  simp only [integral_const, probReal_univ, one_smul, gaussian_sq]
  norm_num

/-- A sum of tilts against a kernel bounded by B is at most 3B Σ|pᵢ|. -/
lemma abs_tilt_sum_le {ι : Type*} [Fintype ι] (c A : ι → ℝ) (hA : ∀ k, 0 ≤ A k) (m j : ℝ) {v₀ : ℝ}
    (hv : 0 < v₀) {B : ℝ} (hB : ∀ y, |∑ k, c k * Real.exp (-(A k * y ^ 2))| ≤ B) (p₀ p₁ p₂ p₃ p₄ : ℝ) :
    |∑ k, tiltQuad (c k) (A k) m j v₀ p₀ p₁ p₂ p₃ p₄| ≤ 3 * B * (|p₀| + |p₁| + |p₂| + |p₃| + |p₄|) := by
  have hint (k : ι) : Integrable (fun w : ℝ × ℝ => quad p₀ p₁ p₂ p₃ p₄ w *
      (c k * Real.exp (-(A k * (m + Real.sqrt v₀ * w.1 + j * w.2) ^ 2)))) columnLaw :=
    (integrable_quad _ _ _ _ _).mul_bdd (Continuous.aestronglyMeasurable (by fun_prop))
      (ae_of_all _ fun w => by simpa only [Real.norm_eq_abs] using abs_gauss_le (hA k) (c k) _)
  have he : ∑ k, tiltQuad (c k) (A k) m j v₀ p₀ p₁ p₂ p₃ p₄ = ∫ w, quad p₀ p₁ p₂ p₃ p₄ w *
      ∑ k, c k * Real.exp (-(A k * (m + Real.sqrt v₀ * w.1 + j * w.2) ^ 2)) ∂columnLaw := by
    simp only [Finset.mul_sum]
    rw [integral_finsetSum _ fun k _ => hint k]
    exact Finset.sum_congr rfl fun k _ => (tilt (hA k) m j hv _ _ _ _ _ _).symm
  have hb (w : ℝ × ℝ) : |quad p₀ p₁ p₂ p₃ p₄ w *
      ∑ k, c k * Real.exp (-(A k * (m + Real.sqrt v₀ * w.1 + j * w.2) ^ 2))| ≤
      B * (|p₀| + |p₁| + |p₂| + |p₃| + |p₄|) * (1 + w.1 ^ 2 + w.2 ^ 2) := by
    rw [abs_mul]
    calc _ ≤ (|p₀| + |p₁| + |p₂| + |p₃| + |p₄|) * (1 + w.1 ^ 2 + w.2 ^ 2) * B :=
          mul_le_mul (abs_quad_le _ _ _ _ _ w) (hB _) (abs_nonneg _) (by positivity)
      _ = _ := by ring
  have hi := integrable_env2.const_mul (B * (|p₀| + |p₁| + |p₂| + |p₃| + |p₄|))
  rw [he]
  have hc : Continuous fun w => quad p₀ p₁ p₂ p₃ p₄ w *
      ∑ k, c k * Real.exp (-(A k * (m + Real.sqrt v₀ * w.1 + j * w.2) ^ 2)) := by
    unfold quad
    fun_prop
  refine (abs_integral_le_integral_abs.trans (integral_mono (hi.mono' hc.aestronglyMeasurable
    (ae_of_all _ fun w => by simpa only [Real.norm_eq_abs] using hb w)).abs hi hb)).trans_eq ?_
  rw [integral_const_mul, integral_env2]
  ring

/-- 3BP ≤ M(1 + x²) from B ≤ b, P ≤ p and 3bp ≤ M. -/
lemma tilt_env {B P b p M : ℝ} (hB : B ≤ b) (hP : P ≤ p) (hP0 : 0 ≤ P) (hb : 0 ≤ b) (h : 3 * b * p ≤ M)
    (x : ℝ) : 3 * B * P ≤ M * (1 + x ^ 2) := by
  have hM : 0 ≤ M := by nlinarith [mul_nonneg hb (hP0.trans hP)]
  nlinarith [mul_le_mul hB hP hP0 hb, mul_nonneg hM (sq_nonneg x)]

/-- The kernel d̃ is within 1 + δ₁. -/
lemma abs_dT_kernel (y : ℝ) : |∑ j, mixC j * Real.exp (-((mixK j : ℝ) ^ 2 * y ^ 2))| ≤ 1 + tol1 := by
  rw [← dT_eq]
  exact abs_dT_le' approx_two_step y

/-- The kernel d̃² is within (1 + δ₁)². -/
lemma abs_dT_sq_kernel (y : ℝ) :
    |∑ ik : Fin 3 × Fin 3, mixC2 ik.1 ik.2 *
      Real.exp (-(((mixK ik.1 : ℝ) ^ 2 + (mixK ik.2 : ℝ) ^ 2) * y ^ 2))| ≤ (1 + tol1) ^ 2 := by
  rw [← dT_sq, abs_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) (abs_dT_le' approx_two_step y) 2

lemma tiltD_ge_one {A v : ℝ} (hA : 0 ≤ A) (hv : 0 ≤ v) : 1 ≤ tiltD A v := by
  unfold tiltD
  nlinarith [mul_nonneg hA hv]

lemma rowMu_odd (p c x : ℝ) : rowMu p c (-x) = -rowMu p c x := by
  unfold rowMu
  ring

lemma d_sqrt_neg (p x : ℝ) : d (Real.sqrt p * -x) = d (Real.sqrt p * x) := by
  rw [mul_neg, d_neg]

lemma rowJ_even (s p c dd x : ℝ) : rowJ s p c dd (-x) = rowJ s p c dd x := by
  rw [rowJ, rowJ, d_sqrt_neg]

lemma rowV_even (s p c qq dd x : ℝ) : rowV s p c qq dd (-x) = rowV s p c qq dd x := by
  rw [rowV, rowV, rowJ_even]

lemma rowA_odd (s p x : ℝ) : rowA s p (-x) = -rowA s p x := by
  rw [rowA, rowA, mul_neg, Real.tanh_neg, mul_neg]

lemma tiltW_neg (c A μ v : ℝ) : tiltW c A (-μ) v = tiltW c A μ v := by
  rw [tiltW, tiltW, neg_sq]

lemma tiltXi_neg (A μ j v : ℝ) : tiltXi A (-μ) j v = -tiltXi A μ j v := by
  unfold tiltXi
  ring

lemma abs_rowA_le' (s p x : ℝ) : |rowA s p x| ≤ |s| := by
  rw [rowA, abs_mul]
  exact mul_le_of_le_one_right (abs_nonneg _) (abs_tanh_le_one _)

lemma rhoInt_eq (s p c qq dd x : ℝ) : rhoInt s p c qq dd x = ∑ j, tiltQuad (mixC j) ((mixK j : ℝ) ^ 2)
    (rowMu p c x) (rowJ s p c dd x) (rawV0 p c qq) 0 (d (Real.sqrt p * x) * rowA s p x)
    (d (Real.sqrt p * x)) 0 0 := by
  simp only [rhoInt, tiltQuad, rowV, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

lemma s11Int_eq (s p c qq dd x : ℝ) : s11Int s p c qq dd x = ∑ ik : Fin 3 × Fin 3, tiltQuad (mixC2 ik.1 ik.2)
    ((mixK ik.1 : ℝ) ^ 2 + (mixK ik.2 : ℝ) ^ 2) (rowMu p c x) (rowJ s p c dd x) (rawV0 p c qq)
    (rowA s p x ^ 2) (2 * rowA s p x) 1 0 0 := by
  rw [s11Int, ← Fintype.sum_prod_type']
  simp only [tiltQuad, rowV]
  exact Finset.sum_congr rfl fun ik _ => by ring

lemma tauInt_eq (s p c qq dd x : ℝ) : tauInt s p c qq dd x = ∑ j, tiltQuad (mixC j) ((mixK j : ℝ) ^ 2)
    (rowMu p c x) (rowJ s p c dd x) (rawV0 p c qq) (Real.sqrt p * x * rowA s p x) (Real.sqrt p * x) 0 0 0 := by
  simp only [tauInt, tiltQuad, rowV, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

lemma epsInt_eq (s p c qq dd x : ℝ) : epsInt s p c qq dd x = ∑ j, tiltQuad (mixC j) ((mixK j : ℝ) ^ 2)
    (rowMu p c x) (rowJ s p c dd x) (rawV0 p c qq) 0 0 0 (rowA s p x) 1 := by
  simp only [epsInt, tiltQuad, rowV, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

section Row

variable {s p c qq dd : ℝ} (hv : 0 < rawV0 p c qq)
include hv

lemma rowV_nonneg (x : ℝ) : 0 ≤ rowV s p c qq dd x := by
  unfold rowV
  nlinarith [sq_nonneg (rowJ s p c dd x)]

lemma continuous_tilts {A : ℝ} (hA : 0 ≤ A) (cc : ℝ) :
    Continuous (fun x => tiltW cc A (rowMu p c x) (rowV s p c qq dd x)) ∧
      Continuous (fun x => tiltB A (rowV s p c qq dd x)) := by
  have hD : Continuous fun x => tiltD A (rowV s p c qq dd x) := by
    unfold tiltD rowV rowJ
    fun_prop
  have hD0 (x : ℝ) : 0 < tiltD A (rowV s p c qq dd x) :=
    zero_lt_one.trans_le (tiltD_ge_one hA (rowV_nonneg (s := s) (dd := dd) hv x))
  have hμ : Continuous fun x => rowMu p c x := by
    unfold rowMu
    fun_prop
  exact ⟨(continuous_const.div (Real.continuous_sqrt.comp hD) fun x => (Real.sqrt_pos.2 (hD0 x)).ne').mul
    (Real.continuous_exp.comp ((continuous_const.mul (hμ.pow 2)).div hD fun x => (hD0 x).ne').neg),
    continuous_const.div hD fun x => (hD0 x).ne'⟩

variable (hs : |s| ≤ 7 / 4) (hp : p ≤ 1)
include hs hp

/-- The first-row integrands are regular at a parameter with v₀ > 0, |s| ≤ 7/4 and p ≤ 1. -/
theorem reg1_row :
    Reg1 (rhoInt s p c qq dd) ∧ Reg1 (s11Int s p c qq dd) ∧ Reg1 (tauInt s p c qq dd) ∧
      Reg1 (epsInt s p c qq dd) := by
  have hA (j : Fin 3) : (0 : ℝ) ≤ (mixK j : ℝ) ^ 2 := sq_nonneg _
  have hA2 (ik : Fin 3 × Fin 3) : (0 : ℝ) ≤ (mixK ik.1 : ℝ) ^ 2 + (mixK ik.2 : ℝ) ^ 2 := by positivity
  have hcμ : Continuous fun x => rowMu p c x := by
    unfold rowMu
    fun_prop
  have ht := tol1_le
  have ha (x : ℝ) := abs_rowA_le' s p x
  have hd (x : ℝ) := abs_d_le (Real.sqrt p * x)
  have hdh (x : ℝ) : |d (Real.sqrt p * x) * rowA s p x| ≤ 7 / 4 := by
    rw [abs_mul]
    nlinarith [mul_le_mul (hd x) ((ha x).trans hs) (abs_nonneg _) zero_le_one]
  have hh (x : ℝ) : |Real.sqrt p * x| ≤ |x| := by
    rw [abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
    exact mul_le_of_le_one_left (abs_nonneg _) (Real.sqrt_le_one.2 hp)
  have hx (x : ℝ) := le_one_add_sq x
  refine ⟨reg1_of_le ?_ (fun x => ?_) (B := 9) (by norm_num) fun x => ?_,
    reg1_of_le ?_ (fun x => ?_) (B := 23) (by norm_num) fun x => ?_,
    reg1_of_le ?_ (fun x => ?_) (B := 9) (by norm_num) fun x => ?_,
    reg1_of_le ?_ (fun x => ?_) (B := 9) (by norm_num) fun x => ?_⟩
  · unfold rhoInt tiltZeta tiltXi rowA rowJ
    refine (by fun_prop : Continuous fun x => d (Real.sqrt p * x)).mul (continuous_finsetSum _ fun j _ => ?_)
    obtain ⟨h1, h2⟩ := continuous_tilts hv (s := s) (dd := dd) (hA j) (mixC j)
    fun_prop
  · simp only [rhoInt, rowMu_odd, rowJ_even, rowV_even, rowA_odd, d_sqrt_neg, tiltW_neg, tiltXi_neg]
    exact congrArg _ (Finset.sum_congr rfl fun j _ => by ring)
  · rw [rhoInt_eq]
    refine (abs_tilt_sum_le _ _ hA _ _ hv abs_dT_kernel _ _ _ _ _).trans (tilt_env (b := 1 + 1 / 1000)
      (p := 11 / 4) (by linarith) ?_ (by positivity) (by norm_num) (by norm_num) x)
    linarith [hdh x, hd x, abs_zero (α := ℝ)]
  · unfold s11Int tiltZeta tiltXi rowA rowJ
    refine continuous_finsetSum _ fun i _ => continuous_finsetSum _ fun k _ => ?_
    obtain ⟨h1, h2⟩ := continuous_tilts hv (s := s) (dd := dd) (hA2 (i, k)) (mixC2 i k)
    fun_prop
  · simp only [s11Int, rowMu_odd, rowJ_even, rowV_even, rowA_odd, tiltW_neg, tiltXi_neg]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => by ring
  · rw [s11Int_eq]
    have ht0 : 0 ≤ tol1 := by norm_num [tol1]
    refine (abs_tilt_sum_le _ _ hA2 _ _ hv abs_dT_sq_kernel _ _ _ _ _).trans (tilt_env (b := 1 + 1 / 400)
      (p := 121 / 16) (by nlinarith) ?_ (by positivity) (by norm_num) (by norm_num) x)
    simp only [abs_zero, add_zero, abs_one, abs_pow, abs_mul, abs_two]
    nlinarith [ha x, abs_nonneg (rowA s p x)]
  · unfold tauInt tiltXi rowA rowJ
    refine (by fun_prop : Continuous fun x => Real.sqrt p * x).mul (continuous_finsetSum _ fun j _ => ?_)
    obtain ⟨h1, h2⟩ := continuous_tilts hv (s := s) (dd := dd) (hA j) (mixC j)
    fun_prop
  · simp only [tauInt, rowMu_odd, rowJ_even, rowV_even, rowA_odd, tiltW_neg, tiltXi_neg, Fin.sum_univ_three]
    ring
  · rw [tauInt_eq]
    refine (abs_tilt_sum_le _ _ hA _ _ hv abs_dT_kernel _ _ _ _ _).trans ?_
    have hP : |Real.sqrt p * x * rowA s p x| + |Real.sqrt p * x| + |0| + |0| + |0| ≤ 11 / 4 * |x| := by
      rw [abs_mul (Real.sqrt p * x), abs_zero, add_zero, add_zero, add_zero]
      nlinarith [hh x, ha x, abs_nonneg (Real.sqrt p * x), abs_nonneg (rowA s p x)]
    calc 3 * (1 + tol1) * (|Real.sqrt p * x * rowA s p x| + |Real.sqrt p * x| + |0| + |0| + |0|)
        ≤ 3 * ((1 + 1 / 1000) * (11 / 4 * |x|)) := by
          rw [mul_assoc]
          exact mul_le_mul_of_nonneg_left (mul_le_mul (by linarith) hP (by positivity) (by norm_num))
            (by norm_num)
      _ ≤ 9 * (1 + x ^ 2) := by nlinarith [hx x, abs_nonneg x, sq_nonneg x]
  · unfold epsInt rowA rowJ
    refine continuous_const.mul (continuous_finsetSum _ fun j _ => ?_)
    obtain ⟨h1, h2⟩ := continuous_tilts hv (s := s) (dd := dd) (hA j) (mixC j)
    fun_prop
  · simp only [epsInt, rowMu_odd, rowJ_even, rowV_even, rowA_odd, tiltW_neg, Fin.sum_univ_three]
    ring
  · rw [epsInt_eq]
    refine (abs_tilt_sum_le _ _ hA _ _ hv abs_dT_kernel _ _ _ _ _).trans (tilt_env (b := 1 + 1 / 1000)
      (p := 11 / 4) (by linarith) ?_ (by positivity) (by norm_num) (by norm_num) x)
    simp only [abs_zero, zero_add, abs_one]
    linarith [ha x]

end Row

/-! ### The plane, at the true moments -/

lemma u_odd (s : ℝ) (w : ℝ × ℝ) : u s (-w) = -u s w := by
  simp only [u, Prod.fst_neg, Prod.snd_neg, d_neg]
  ring

lemma X_odd (s : ℝ) (w : ℝ × ℝ) : X s (-w) = -X s w := by
  rw [X, X, u_odd, Real.tanh_neg]

lemma mc_odd (s : ℝ) (w : ℝ × ℝ) : mc s (-w) = -mc s w := by
  simp only [mc, Mc, u_odd, X_odd, d_neg, Prod.fst_neg, Prod.snd_neg, Real.tanh_neg]
  ring

lemma jc_even (s : ℝ) (w : ℝ × ℝ) : jc s (-w) = jc s w := by
  rw [jc, jc, u_odd, d_neg]

/-- The second-column integrands at the true moments, at s with |α| ≤ 1 and ω ≤ 1. -/
theorem reg2_col (s : ℝ) (hα : |disp2 s| ≤ 1) (hω : omega s ≤ 1) :
    let g := fun f : ℝ → ℝ → ℝ → ℝ → ℝ → ℝ → ℝ → ℝ → ℝ → ℝ → ℝ → ℝ → ℝ => fun w : ℝ × ℝ =>
      f s q beta (C s) (Q s) (F s) (rho s) (S11 s) (tau s) (epsE s) w.1 w.2
    Reg2 (g colK0Int) ∧ Reg2 (g colKhInt) ∧ Reg2 (g colMBInt) ∧ Reg2 (g colMNInt) ∧ Reg2 (g colGInt) := by
  intro g
  simp only [g, colK0Int, colKhInt, colMBInt, colMNInt, colGInt, colMean_eq, colScale_eq, colU1_eq]
  have hj (w : ℝ × ℝ) : 0 ≤ jc s w ^ 2 := sq_nonneg _
  have hM := continuous_mixM' (continuous_mc s) ((continuous_jc s).pow 2) hj
  have hG := continuous_mixG' (continuous_mc s) ((continuous_jc s).pow 2) hj
  have hm (w : ℝ × ℝ) := abs_mixM_le' (mc s w) (hj w)
  have hg (w : ℝ × ℝ) := abs_mixG_le' (mc s w) (hj w)
  have h0 := tol0_le
  have h1 := tol1_le
  have hsq (w : ℝ × ℝ) : 1 ≤ 1 + w.1 ^ 2 + w.2 ^ 2 := by nlinarith [sq_nonneg w.1, sq_nonneg w.2]
  have hy (w : ℝ × ℝ) : |w.2| ≤ 1 + w.1 ^ 2 + w.2 ^ 2 := by nlinarith [le_one_add_sq w.2, sq_nonneg w.1]
  have hjc (w : ℝ × ℝ) : |jc s w| ≤ 1 :=
    (abs_jc_le s w).trans (by nlinarith [mul_le_mul hα (Real.sqrt_le_one.2 hω) (Real.sqrt_nonneg _) zero_le_one])
  have hB : |Real.sqrt beta| ≤ 1 := by
    rw [abs_of_nonneg sqrt_beta_bounds.1]
    exact sqrt_beta_bounds.2
  refine ⟨reg2_of_le (by fun_prop) (fun w => ?_) (B := 2) (by norm_num) fun w => ?_,
    reg2_of_le ((Instance.continuous_tanh.comp (continuous_u s)).mul hM) (fun w => ?_) (B := 2) (by norm_num)
      fun w => ?_,
    reg2_of_le (by fun_prop) (fun w => ?_) (B := 2) (by norm_num) fun w => ?_,
    reg2_of_le ((continuous_jc s).mul hG) (fun w => ?_) (B := 2) (by norm_num) fun w => ?_,
    reg2_of_le hG (fun w => ?_) (B := 2) (by norm_num) fun w => ?_⟩
  · rw [Prod.fst_neg, Real.tanh_neg, mc_odd, jc_even, mixM_neg']
    ring
  · rw [abs_mul]
    nlinarith [abs_tanh_le_one w.1, abs_nonneg (Real.tanh w.1), hm w, hsq w]
  · rw [u_odd, Real.tanh_neg, mc_odd, jc_even, mixM_neg']
    ring
  · rw [abs_mul]
    nlinarith [abs_tanh_le_one (u s w), abs_nonneg (Real.tanh (u s w)), hm w, hsq w]
  · rw [Prod.snd_neg, mc_odd, jc_even, mixM_neg']
    ring
  · have h2 : |Real.sqrt beta * w.2| ≤ |w.2| := by
      rw [abs_mul]
      exact mul_le_of_le_one_left (abs_nonneg _) hB
    rw [abs_mul]
    nlinarith [mul_le_mul h2 (hm w) (abs_nonneg _) (abs_nonneg _), hy w, abs_nonneg w.2]
  · rw [mc_odd, jc_even, mixG_neg']
  · rw [abs_mul]
    nlinarith [mul_le_mul (hjc w) (hg w) (abs_nonneg _) zero_le_one, hsq w]
  · rw [mc_odd, jc_even, mixG_neg']
  · nlinarith [hg w, hsq w]

lemma H_odd (x : ℝ) : H (-x) = -H x := by
  rw [H, H, mul_neg]

lemma rotT_even (s x : ℝ) : rotT s (-x) = rotT s x := by
  rw [rotT, rotT, H_odd, d_neg]
  simp only [R, d_neg]

lemma rotN_even (s x : ℝ) : rotN s (-x) = rotN s x := by
  simp only [rotN, R, H_odd, d_neg]

lemma Y_odd (s : ℝ) (w : ℝ × ℝ) : Y s (-w) = -Y s w := by
  simp only [Y, R, Prod.fst_neg, Prod.snd_neg, H_odd, d_neg]
  ring

lemma Ar_odd (s : ℝ) (w : ℝ × ℝ) : Ar s (-w) = -Ar s w := by
  simp only [Ar, Prod.fst_neg, Prod.snd_neg, rotT_even, H_odd, Real.tanh_neg]
  ring

lemma mu2_odd (s : ℝ) (w : ℝ × ℝ) : mu2 s (-w) = -mu2 s w := by
  simp only [mu2, Prod.fst_neg, Prod.snd_neg, rotT_even, rotN_even, H_odd, d_neg, Ar_odd, Y_odd]
  ring

lemma lam2_even (s : ℝ) (w : ℝ × ℝ) : lam2 s (-w) = lam2 s w := by
  simp only [lam2, Prod.fst_neg, rotT_even, rotN_even, H_odd, d_neg, Y_odd]

attribute [local fun_prop] continuous_Y

/-- The output integrand at the true moments, at s ≠ 0 with |s| ≤ 7/4, |α| ≤ 1 and |k⊥|/√v₀ + |ℓ₀| + |ℓ₁| < 8. -/
theorem reg2_fin {s : ℝ} (hs : s ≠ 0) (hs4 : |s| ≤ 7 / 4) (hα : |disp2 s| ≤ 1)
    (henv : |kperp s| / Real.sqrt (sigmaSq s) + |ell0 s| + |ell1 s| < 8) :
    Reg2 fun w => finInt s q beta (C s) (Q s) (D s) (F s) (rho s) (S11 s) (k0 s) (kh s) (Q2 s) (mB s) (mN s)
      w.1 w.2 := by
  have hv := residual_variance_pos hs
  simp only [finInt_eq]
  have hR (x : ℝ) : Real.sqrt (R s (H x)) ≠ 0 := (Real.sqrt_pos.2 (R_pos hv (H x))).ne'
  have hRc : Continuous fun x => Real.sqrt (R s (H x)) := by
    unfold R
    fun_prop
  have hT : Continuous (rotT s) := by
    unfold rotT
    exact Continuous.div (by fun_prop) hRc hR
  have hN : Continuous (rotN s) := by
    unfold rotN
    exact Continuous.div (by fun_prop) hRc hR
  have hAr : Continuous (Ar s) := by
    unfold Ar
    fun_prop
  have hmu : Continuous (mu2 s) := by
    unfold mu2
    fun_prop
  have hlam : Continuous (lam2 s) := by
    unfold lam2
    fun_prop
  have hv2 (w : ℝ × ℝ) : 0 ≤ v2 s + lam2 s w ^ 2 := add_nonneg (v2_nonneg s) (sq_nonneg _)
  have hM := continuous_mixM' hmu (continuous_const.add (hlam.pow 2)) hv2
  have hG := continuous_mixG' hmu (continuous_const.add (hlam.pow 2)) hv2
  have hm (w : ℝ × ℝ) := abs_mixM_le' (mu2 s w) (hv2 w)
  have hg (w : ℝ × ℝ) := abs_mixG_le' (mu2 s w) (hv2 w)
  have h0 := tol0_le
  have h1 := tol1_le
  have hσ := Real.sqrt_pos.2 hv
  have hk : |kperp s| / (2 * Real.sqrt (sigmaSq s)) ≤ |kperp s| / Real.sqrt (sigmaSq s) :=
    div_le_div_of_nonneg_left (abs_nonneg _) hσ (by linarith)
  refine reg2_of_le (by fun_prop) (fun w => ?_) (B := 12) (by norm_num) fun w => ?_
  · rw [Ar_odd, Y_odd, mu2_odd, lam2_even, Prod.fst_neg, rotN_even, mixM_neg', mixG_neg', Real.tanh_neg]
    ring
  · have hA : |Ar s w + disp2 s * Real.tanh (Y s w)| ≤ |w.2| + 11 / 4 := by
      have h1 : |rotT s w.1 * w.2| ≤ |w.2| := by
        rw [abs_mul]
        exact mul_le_of_le_one_left (abs_nonneg _) (abs_rot_le hv w.1).1
      have h3 : |disp2 s * Real.tanh (Y s w)| ≤ 1 := by
        rw [abs_mul]
        nlinarith [abs_tanh_le_one (Y s w), abs_nonneg (disp2 s), abs_nonneg (Real.tanh (Y s w))]
      have h2 := abs_rowA_le s w.1
      rw [Ar]
      linarith [abs_add_le (rotT s w.1 * w.2 + s * Real.tanh (H w.1)) (disp2 s * Real.tanh (Y s w)),
        abs_add_le (rotT s w.1 * w.2) (s * Real.tanh (H w.1))]
    have hL := abs_rotN_lam2_le hv w
    have hy : |w.2| ≤ 1 + w.1 ^ 2 + w.2 ^ 2 := by nlinarith [le_one_add_sq w.2, sq_nonneg w.1]
    have h1' : 1 ≤ 1 + w.1 ^ 2 + w.2 ^ 2 := by nlinarith [sq_nonneg w.1, sq_nonneg w.2]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul (rotN s w.1 * lam2 s w)]
    have hm' : |mixM (mu2 s w) (v2 s + lam2 s w ^ 2)| ≤ 1 + 1 / 1000 := by linarith [hm w]
    have hg' : |mixG (mu2 s w) (v2 s + lam2 s w ^ 2)| ≤ 1 + 1 / 1000 := by linarith [hg w]
    nlinarith [mul_le_mul hA hm' (abs_nonneg _) (by positivity), mul_le_mul hL hg' (abs_nonneg _) (by positivity)]

end TensorEngine.LearningRateTransfer.Instance
