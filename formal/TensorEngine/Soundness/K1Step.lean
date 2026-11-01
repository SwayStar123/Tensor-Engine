/- The k = 1 network after one step at x*: the readout's coherence (`coherence_one`) and the output change
   (`outChange_one`) are bounded away from 0. Both are row averages with random parameters (1/ρ, 1/r) of the exact
   step (`K1StepBasic`, `lln_paramN`), with limits of sign -s, s = sign ℓ'(f₀). -/
import TensorEngine.Soundness.K1StepBasic
import TensorEngine.Soundness.NonDegK
import TensorEngine.Soundness.PairSign

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP stdPi)
open Programs.Training (lln_memLp memLp_of_sq_bound)

/-! ### Row functions of linear growth and pairing -/

section Lin

variable {m : ℕ}

/-- A continuous function growing at most linearly. -/
def Lin (f : (Fin m → ℝ) → ℝ) : Prop := Continuous f ∧ ∃ C : ℝ, 0 ≤ C ∧ ∀ r, |f r| ≤ C * ‖r‖

lemma Lin.comp {f : (Fin m → ℝ) → ℝ} {g : ℝ → ℝ} (hg : Continuous g) {C : ℝ} (hC : 0 ≤ C)
    (hgC : ∀ x, |g x| ≤ C * |x|) (hf : Lin f) : Lin fun r => g (f r) := by
  obtain ⟨hfc, D, hD, hfD⟩ := hf
  refine ⟨hg.comp hfc, C * D, mul_nonneg hC hD, fun r => ?_⟩
  calc |g (f r)| ≤ C * |f r| := hgC _
    _ ≤ C * (D * ‖r‖) := mul_le_mul_of_nonneg_left (hfD r) hC
    _ = _ := by ring

lemma Lin.sub {f g : (Fin m → ℝ) → ℝ} (hf : Lin f) (hg : Lin g) : Lin fun r => f r - g r := by
  obtain ⟨hfc, C, hC, hfC⟩ := hf
  obtain ⟨hgc, D, hD, hgD⟩ := hg
  refine ⟨hfc.sub hgc, C + D, add_nonneg hC hD, fun r => ?_⟩
  calc |f r - g r| ≤ |f r| + |g r| := abs_sub _ _
    _ ≤ C * ‖r‖ + D * ‖r‖ := add_le_add (hfC r) (hgD r)
    _ = _ := by ring

lemma Lin.const_mul {f : (Fin m → ℝ) → ℝ} (c : ℝ) (hf : Lin f) : Lin fun r => c * f r := by
  obtain ⟨hfc, C, hC, hfC⟩ := hf
  refine ⟨continuous_const.mul hfc, |c| * C, mul_nonneg (abs_nonneg _) hC, fun r => ?_⟩
  rw [abs_mul, mul_assoc]
  exact mul_le_mul_of_nonneg_left (hfC r) (abs_nonneg _)

lemma Lin.coord (i : Fin m) : Lin fun r : Fin m → ℝ => r i :=
  ⟨continuous_apply i, 1, zero_le_one, fun r => by simpa using norm_le_pi_norm r i⟩

lemma Lin.add {f g : (Fin m → ℝ) → ℝ} (hf : Lin f) (hg : Lin g) : Lin fun r => f r + g r := by
  obtain ⟨hfc, C, hC, hfC⟩ := hf
  obtain ⟨hgc, D, hD, hgD⟩ := hg
  refine ⟨hfc.add hgc, C + D, add_nonneg hC hD, fun r => ?_⟩
  calc |f r + g r| ≤ |f r| + |g r| := abs_add_le _ _
    _ ≤ C * ‖r‖ + D * ‖r‖ := add_le_add (hfC r) (hgD r)
    _ = _ := by ring

/-- A bounded continuous factor keeps linear growth. -/
lemma Lin.mul_bdd {f g : (Fin m → ℝ) → ℝ} (hf : Lin f) (hg : Continuous g) {L : ℝ} (hL : 0 ≤ L)
    (hgb : ∀ r, |g r| ≤ L) : Lin fun r => g r * f r := by
  obtain ⟨hfc, C, hC, hfC⟩ := hf
  refine ⟨hg.mul hfc, L * C, mul_nonneg hL hC, fun r => ?_⟩
  rw [abs_mul, mul_assoc]
  exact mul_le_mul (hgb r) (hfC r) (abs_nonneg _) hL

lemma Lin.mul_const {f : (Fin m → ℝ) → ℝ} (hf : Lin f) (c : ℝ) : Lin fun r => f r * c := by
  simpa [mul_comm] using hf.const_mul c

lemma Lin.abs {f : (Fin m → ℝ) → ℝ} (hf : Lin f) : Lin fun r => |f r| := by
  obtain ⟨hfc, C, hC, hfC⟩ := hf
  exact ⟨hfc.abs, C, hC, fun r => by simpa using hfC r⟩

/-- A product of two functions of linear growth is in L². -/
lemma Lin.memLp_mul {f g : (Fin m → ℝ) → ℝ} (hf : Lin f) (hg : Lin g) :
    MemLp (fun r => f r * g r) 2 (stdPi m) := by
  obtain ⟨hfc, C, hC, hfC⟩ := hf
  obtain ⟨hgc, D, hD, hgD⟩ := hg
  refine memLp_of_sq_bound (hfc.mul hgc).aestronglyMeasurable (C * D) fun r => ?_
  rw [abs_mul]
  calc |f r| * |g r| ≤ (C * ‖r‖) * (D * ‖r‖) :=
        mul_le_mul (hfC r) (hgD r) (abs_nonneg _) (mul_nonneg hC (norm_nonneg _))
    _ = C * D * ‖r‖ ^ 2 := by ring
    _ ≤ C * D * (1 + ‖r‖) ^ 2 := by
        gcongr
        linarith [norm_nonneg r]

lemma lin_last {d : ℕ} : Lin fun r : Fin (d + 1) → ℝ => r (Fin.last d) :=
  ⟨continuous_apply _, 1, zero_le_one, fun r => by simpa using norm_le_pi_norm r (Fin.last d)⟩

/-- A Lipschitz function moves a pair of points by at most K times their distance. -/
lemma lip_abs {f : ℝ → ℝ} {K : NNReal} (h : LipschitzWith K f) (x y : ℝ) : |f x - f y| ≤ K * |x - y| := by
  simpa [Real.dist_eq] using h.dist_le_mul x y

/-- A function with `g 0 = 0` that is Lipschitz is bounded by a multiple of `|x|`. -/
lemma abs_le_of_lip {g : ℝ → ℝ} {K : NNReal} (hg : LipschitzWith K g) (h0 : g 0 = 0) (x : ℝ) :
    |g x| ≤ K * |x| := by
  simpa [h0] using lip_abs hg x 0

/-- A Lipschitz function vanishing at 0 preserves linear growth. -/
lemma Lin.lip {f : (Fin m → ℝ) → ℝ} {g : ℝ → ℝ} {K : NNReal} (hg : LipschitzWith K g) (h0 : g 0 = 0)
    (hf : Lin f) : Lin fun r => g (f r) :=
  hf.comp hg.continuous K.2 (abs_le_of_lip hg h0)

lemma Lin.integrable_mul {f g : (Fin m → ℝ) → ℝ} (hf : Lin f) (hg : Lin g) :
    Integrable (fun r => f r * g r) (stdPi m) :=
  (hf.memLp_mul hg).integrable one_le_two

lemma Lin.integrable_sq {f : (Fin m → ℝ) → ℝ} (hf : Lin f) : Integrable (fun r => f r ^ 2) (stdPi m) := by
  simpa [sq] using hf.integrable_mul hf

/-- A nonnegative integrable function that is almost surely nonzero has a positive integral. -/
lemma integral_pos_of_ae {f : (Fin m → ℝ) → ℝ} (hf : ∀ r, 0 ≤ f r) (hi : Integrable f (stdPi m))
    (hne : ∀ᵐ r ∂(stdPi m), f r ≠ 0) : 0 < ∫ r, f r ∂(stdPi m) := by
  rw [integral_pos_iff_support_of_nonneg hf hi, pos_iff_ne_zero]
  intro h0
  obtain ⟨r, h1, h3⟩ := (hne.and (measure_eq_zero_iff_ae_notMem.1 h0)).exists
  exact h3 (by simpa using h1)

lemma integral_comp_mp {T : (Fin m → ℝ) → Fin m → ℝ} (hT : MeasurePreserving T (stdPi m) (stdPi m))
    {F : (Fin m → ℝ) → ℝ} (hF : AEStronglyMeasurable F (stdPi m)) :
    ∫ r, F (T r) ∂(stdPi m) = ∫ r, F r ∂(stdPi m) := by
  calc ∫ r, F (T r) ∂(stdPi m) = ∫ x, F x ∂((stdPi m).map T) :=
        (integral_map hT.measurable.aemeasurable (by rwa [hT.map_eq])).symm
    _ = _ := by rw [hT.map_eq]

/-- Pairing r with T r: the integral is half the integral of the pair sum. -/
lemma two_mul_integral_pair {T : (Fin m → ℝ) → Fin m → ℝ} (hT : MeasurePreserving T (stdPi m) (stdPi m))
    {F : (Fin m → ℝ) → ℝ} (hF : Integrable F (stdPi m)) :
    2 * ∫ r, F r ∂(stdPi m) = ∫ r, (F r + F (T r)) ∂(stdPi m) := by
  have h := integral_add hF (hT.integrable_comp_of_integrable hF)
  simp only [Function.comp_apply] at h
  rw [h, integral_comp_mp hT hF.aestronglyMeasurable]
  ring

lemma integral_nonneg_of_pair {T : (Fin m → ℝ) → Fin m → ℝ} (hT : MeasurePreserving T (stdPi m) (stdPi m))
    {F : (Fin m → ℝ) → ℝ} (hF : Integrable F (stdPi m)) (h : ∀ r, 0 ≤ F r + F (T r)) :
    0 ≤ ∫ r, F r ∂(stdPi m) := by
  have := two_mul_integral_pair hT hF
  have : 0 ≤ ∫ r, (F r + F (T r)) ∂(stdPi m) := integral_nonneg h
  linarith

lemma integral_pos_of_pair {T : (Fin m → ℝ) → Fin m → ℝ} (hT : MeasurePreserving T (stdPi m) (stdPi m))
    {F : (Fin m → ℝ) → ℝ} (hF : Integrable F (stdPi m)) (h : ∀ r, 0 ≤ F r + F (T r))
    (hne : ∀ᵐ r ∂(stdPi m), F r + F (T r) ≠ 0) : 0 < ∫ r, F r ∂(stdPi m) := by
  have := two_mul_integral_pair hT hF
  have := integral_pos_of_ae h (hF.add (hT.integrable_comp_of_integrable hF)) hne
  linarith

end Lin

/-! ### The row functions of the step -/

section Rows

variable {d : ℕ} (S : Setup 1 d)

/-- One constant bounding every Lipschitz constant and linear-growth constant of φ, Λ and the step direction. -/
lemma lip_const (hS : Hyp S) : ∃ M : ℝ, 0 ≤ M ∧
    (∀ x y, |S.φ x - S.φ y| ≤ M * |x - y|) ∧ (∀ x, |S.φ x| ≤ M * |x|) ∧
    (∀ x y, |S.lamK x - S.lamK y| ≤ M * |x - y|) ∧ (∀ x, |S.lamK x| ≤ M * |x|) ∧
    (∀ x y, |S.dnK x - S.dnK y| ≤ M * |x - y|) ∧ (∀ x, |S.dnK x| ≤ M * |x|) := by
  obtain ⟨K₁, h₁⟩ := hS.lip
  obtain ⟨K₂, h₂⟩ := lamK_lip S hS
  obtain ⟨K₃, h₃⟩ := dnK_lip S hS
  have hd : ∀ {g : ℝ → ℝ} {K : NNReal}, LipschitzWith K g → ∀ x y, |g x - g y| ≤ K * |x - y| := fun hg x y => by
    simpa [Real.dist_eq] using hg.dist_le_mul x y
  have e₁ : (K₁ : ℝ) ≤ K₁ + K₂ + K₃ := by linarith [K₂.coe_nonneg, K₃.coe_nonneg]
  have e₂ : (K₂ : ℝ) ≤ K₁ + K₂ + K₃ := by linarith [K₁.coe_nonneg, K₃.coe_nonneg]
  have e₃ : (K₃ : ℝ) ≤ K₁ + K₂ + K₃ := by linarith [K₁.coe_nonneg, K₂.coe_nonneg]
  have up : ∀ {K : NNReal}, (K : ℝ) ≤ K₁ + K₂ + K₃ → ∀ t : ℝ, 0 ≤ t → (K : ℝ) * t ≤ (K₁ + K₂ + K₃ : ℝ) * t :=
    fun hK t ht => mul_le_mul_of_nonneg_right hK ht
  refine ⟨K₁ + K₂ + K₃, by positivity, fun x y => (hd h₁ x y).trans (up e₁ _ (abs_nonneg _)),
    fun x => (abs_le_of_lip h₁ hS.odd.map_zero x).trans (up e₁ _ (abs_nonneg _)),
    fun x y => (hd h₂ x y).trans (up e₂ _ (abs_nonneg _)),
    fun x => (abs_le_of_lip h₂ (lamK_odd S hS).map_zero x).trans (up e₂ _ (abs_nonneg _)),
    fun x y => (hd h₃ x y).trans (up e₃ _ (abs_nonneg _)),
    fun x => (abs_le_of_lip h₃ (dnK_odd S).map_zero x).trans (up e₃ _ (abs_nonneg _))⟩

lemma lin_hRow (hS : Hyp S) : Lin (hRowK S) :=
  ⟨hRowK_cont S, S.c (0, .sigma) * ∑ a, |S.x a|,
    mul_nonneg (hS.consts (0, .sigma)).le (Finset.sum_nonneg fun _ _ => abs_nonneg _), abs_hRowK_le S hS⟩

lemma lin_bRow (hS : Hyp S) : Lin (bRow S) := by
  obtain ⟨L, hL, -, hφ'⟩ := phi_bounds S hS
  refine ⟨bRow_cont S hS, L, hL, fun r => ?_⟩
  rw [bRow, abs_mul]
  calc |r (Fin.last d)| * |deriv S.φ (hRowK S r)| ≤ ‖r‖ * L :=
        mul_le_mul (by simpa using norm_le_pi_norm r (Fin.last d)) (hφ' _) (abs_nonneg _) (norm_nonneg _)
    _ = _ := by ring

lemma lin_phiRow (hS : Hyp S) : Lin fun r => S.φ (hRowK S r) := by
  obtain ⟨L, hL, hφ, -⟩ := phi_bounds S hS
  exact (lin_hRow S hS).comp hS.smooth.continuous hL hφ

/-- The shifted first pre-activation of a row: the row's step is `h - σ Λ(τ b)` for σ = sign ℓ'(f₀). -/
def hShift (σ τ : ℝ) (r : Fin (d + 1) → ℝ) : ℝ := hRowK S r - σ * S.lamK (τ * bRow S r)

lemma lin_hShift (hS : Hyp S) (σ τ : ℝ) : Lin (hShift S σ τ) := by
  obtain ⟨M, hM, -, -, -, hΛ, -, -⟩ := lip_const S hS
  obtain ⟨K, hK⟩ := lamK_lip S hS
  have := ((lin_bRow S hS).const_mul τ).comp hK.continuous hM hΛ
  exact (lin_hRow S hS).sub (this.const_mul σ)

lemma lin_phiShift (hS : Hyp S) (σ τ : ℝ) : Lin fun r => S.φ (hShift S σ τ r) := by
  obtain ⟨M, hM, -, hφ, -⟩ := lip_const S hS
  exact (lin_hShift S hS σ τ).comp hS.smooth.continuous hM hφ

/-- The coherence summand Z_out (φ(h') - φ(h)) at the parameter θ = (1/ρ, ·). -/
def psiC (σ : ℝ) (θ : Fin 2 → ℝ) (r : Fin (d + 1) → ℝ) : ℝ :=
  r (Fin.last d) * (S.φ (hShift S σ (θ 0) r) - S.φ (hRowK S r))

/-- The readout-update summand dn(φ(h)/r) φ(h') at the parameter θ = (1/ρ, 1/r). -/
def psiT (σ : ℝ) (θ : Fin 2 → ℝ) (r : Fin (d + 1) → ℝ) : ℝ :=
  S.dnK (θ 1 * S.φ (hRowK S r)) * S.φ (hShift S σ (θ 0) r)

lemma hShift_diff {M : ℝ} (hΛ : ∀ x y, |S.lamK x - S.lamK y| ≤ M * |x - y|) {σ : ℝ} (hσ : |σ| ≤ 1)
    (τ τ' : ℝ) (r : Fin (d + 1) → ℝ) : |hShift S σ τ r - hShift S σ τ' r| ≤ M * |τ - τ'| * |bRow S r| := by
  have h := hΛ (τ * bRow S r) (τ' * bRow S r)
  rw [← sub_mul, abs_mul, ← mul_assoc] at h
  have e : hShift S σ τ r - hShift S σ τ' r = -(σ * (S.lamK (τ * bRow S r) - S.lamK (τ' * bRow S r))) := by
    simp only [hShift]
    ring
  rw [e, abs_neg, abs_mul]
  calc |σ| * |S.lamK (τ * bRow S r) - S.lamK (τ' * bRow S r)| ≤ 1 * (M * |τ - τ'| * |bRow S r|) :=
        mul_le_mul hσ h (abs_nonneg _) zero_le_one
    _ = _ := one_mul _

/-- The pointwise Lipschitz bound of the coherence summand in the parameter, with an L² constant. -/
lemma psiC_lip (hS : Hyp S) {σ : ℝ} (hσ : |σ| ≤ 1) :
    ∃ K : (Fin (d + 1) → ℝ) → ℝ, MemLp K 2 (stdPi (d + 1)) ∧ ∀ (θ θs : Fin 2 → ℝ) (r : Fin (d + 1) → ℝ),
      |psiC S σ θ r - psiC S σ θs r| ≤ ‖θ - θs‖ * K r := by
  obtain ⟨M, hM, hφ, -, hΛ, -, -, -⟩ := lip_const S hS
  refine ⟨fun r => M * M * (|r (Fin.last d)| * |bRow S r|),
    (lin_last.abs.memLp_mul (lin_bRow S hS).abs).const_mul (M * M), fun θ θs r => ?_⟩
  have h0 : |θ 0 - θs 0| ≤ ‖θ - θs‖ := by simpa using norm_le_pi_norm (θ - θs) 0
  have h1 := hφ (hShift S σ (θ 0) r) (hShift S σ (θs 0) r)
  have h2 := hShift_diff S hΛ hσ (θ 0) (θs 0) r
  calc |psiC S σ θ r - psiC S σ θs r|
      = |r (Fin.last d)| * |S.φ (hShift S σ (θ 0) r) - S.φ (hShift S σ (θs 0) r)| := by
        rw [← abs_mul]
        congr 1
        simp only [psiC]
        ring
    _ ≤ |r (Fin.last d)| * (M * (M * |θ 0 - θs 0| * |bRow S r|)) :=
        mul_le_mul_of_nonneg_left (h1.trans (mul_le_mul_of_nonneg_left h2 hM)) (abs_nonneg _)
    _ ≤ |r (Fin.last d)| * (M * (M * ‖θ - θs‖ * |bRow S r|)) := by gcongr
    _ = _ := by ring

/-- The same for the readout-update summand, at any limit parameter θs. -/
lemma psiT_lip (hS : Hyp S) {σ : ℝ} (hσ : |σ| ≤ 1) (θs : Fin 2 → ℝ) :
    ∃ K : (Fin (d + 1) → ℝ) → ℝ, MemLp K 2 (stdPi (d + 1)) ∧ ∀ (θ : Fin 2 → ℝ) (r : Fin (d + 1) → ℝ),
      ‖θ - θs‖ ≤ 1 → |psiT S σ θ r - psiT S σ θs r| ≤ ‖θ - θs‖ * K r := by
  obtain ⟨M, hM, hφ, hφ0, hΛ, hΛ0, hd, hd0⟩ := lip_const S hS
  set c : ℝ := |θs 0| + |θs 1| + 1 with hc
  refine ⟨fun r => M ^ 2 * (|S.φ (hRowK S r)| * |hRowK S r|) + M ^ 3 * c * (|S.φ (hRowK S r)| * |bRow S r|),
    ((lin_phiRow S hS).abs.memLp_mul (lin_hRow S hS).abs).const_mul (M ^ 2) |>.add
      (((lin_phiRow S hS).abs.memLp_mul (lin_bRow S hS).abs).const_mul (M ^ 3 * c)), fun θ r hδ => ?_⟩
  set δ := ‖θ - θs‖ with hδdef
  have h0 : |θ 0 - θs 0| ≤ δ := by simpa using norm_le_pi_norm (θ - θs) 0
  have h1 : |θ 1 - θs 1| ≤ δ := by simpa using norm_le_pi_norm (θ - θs) 1
  set a := S.φ (hRowK S r) with ha
  set P := hShift S σ (θ 0) r
  set Ps := hShift S σ (θs 0) r
  have hθ0 : |θ 0| ≤ |θs 0| + 1 := by
    have := abs_sub_abs_le_abs_sub (θ 0) (θs 0)
    linarith
  have hP : |P| ≤ |hRowK S r| + M * (|θs 0| + 1) * |bRow S r| := by
    have e : P = hRowK S r - σ * S.lamK (θ 0 * bRow S r) := rfl
    have hl : |σ * S.lamK (θ 0 * bRow S r)| ≤ M * (|θs 0| + 1) * |bRow S r| := by
      rw [abs_mul]
      calc |σ| * |S.lamK (θ 0 * bRow S r)| ≤ 1 * (M * |θ 0 * bRow S r|) :=
            mul_le_mul hσ (hΛ0 _) (abs_nonneg _) zero_le_one
        _ = M * (|θ 0| * |bRow S r|) := by rw [one_mul, abs_mul]
        _ ≤ M * ((|θs 0| + 1) * |bRow S r|) := by gcongr
        _ = _ := by ring
    calc |P| = |hRowK S r - σ * S.lamK (θ 0 * bRow S r)| := by rw [e]
      _ ≤ |hRowK S r| + |σ * S.lamK (θ 0 * bRow S r)| := abs_sub _ _
      _ ≤ _ := by linarith
  have hA : |S.dnK (θ 1 * a) - S.dnK (θs 1 * a)| ≤ M * δ * |a| := by
    refine (hd _ _).trans ?_
    rw [← sub_mul, abs_mul]
    calc M * (|θ 1 - θs 1| * |a|) ≤ M * (δ * |a|) := by gcongr
      _ = _ := by ring
  have hB : |S.φ P| ≤ M * (|hRowK S r| + M * (|θs 0| + 1) * |bRow S r|) :=
    (hφ0 P).trans (mul_le_mul_of_nonneg_left hP hM)
  have hC : |S.dnK (θs 1 * a)| ≤ M * (|θs 1| * |a|) := by
    refine (hd0 _).trans ?_
    rw [abs_mul]
  have hD : |S.φ P - S.φ Ps| ≤ M * (M * δ * |bRow S r|) := by
    refine (hφ _ _).trans (mul_le_mul_of_nonneg_left ?_ hM)
    refine (hShift_diff S hΛ hσ _ _ r).trans ?_
    gcongr
  have key : psiT S σ θ r - psiT S σ θs r =
      (S.dnK (θ 1 * a) - S.dnK (θs 1 * a)) * S.φ P + S.dnK (θs 1 * a) * (S.φ P - S.φ Ps) := by
    simp only [psiT, ha]
    ring
  rw [key]
  calc |(S.dnK (θ 1 * a) - S.dnK (θs 1 * a)) * S.φ P + S.dnK (θs 1 * a) * (S.φ P - S.φ Ps)|
      ≤ |S.dnK (θ 1 * a) - S.dnK (θs 1 * a)| * |S.φ P| + |S.dnK (θs 1 * a)| * |S.φ P - S.φ Ps| := by
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul]
    _ ≤ M * δ * |a| * (M * (|hRowK S r| + M * (|θs 0| + 1) * |bRow S r|)) +
          M * (|θs 1| * |a|) * (M * (M * δ * |bRow S r|)) := by
        gcongr
    _ = δ * (M ^ 2 * (|a| * |hRowK S r|) + M ^ 3 * c * (|a| * |bRow S r|)) := by
        rw [hc]
        ring

lemma memLp_psiC (hS : Hyp S) (σ : ℝ) (θ : Fin 2 → ℝ) : MemLp (psiC S σ θ) 2 (stdPi (d + 1)) :=
  lin_last.memLp_mul ((lin_phiShift S hS σ (θ 0)).sub (lin_phiRow S hS))

lemma memLp_psiT (hS : Hyp S) (σ : ℝ) (θ : Fin 2 → ℝ) : MemLp (psiT S σ θ) 2 (stdPi (d + 1)) := by
  obtain ⟨M, hM, -, -, -, -, -, hd0⟩ := lip_const S hS
  obtain ⟨K, hK⟩ := dnK_lip S hS
  exact (((lin_phiRow S hS).const_mul (θ 1)).comp hK.continuous hM hd0).memLp_mul
    (lin_phiShift S hS σ (θ 0))

end Rows

/-! ### The row law of large numbers with the random scales -/

section Lln

variable {d : ℕ} (S : Setup 1 d)

/-- The scales (1/ρ, 1/r) of a sample of rows: ρ = rms of the backprop entries, r = rms φ(h). -/
def parOf {n : ℕ} (E : Fin n → Fin (d + 1) → ℝ) : Fin 2 → ℝ :=
  ![1 / rms fun i => bRow S (E i), 1 / rms fun i => S.φ (hRowK S (E i))]

/-- The limits of the scales. -/
def parStar : Fin 2 → ℝ :=
  ![1 / Real.sqrt (∫ r, bRow S r ^ 2 ∂(stdPi (d + 1))), 1 / Real.sqrt (∫ r, S.φ (hRowK S r) ^ 2 ∂(stdPi (d + 1)))]

lemma cvP_par (hS : Hyp S) :
    ∀ a, CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => parOf S E a) (parStar S a) := by
  intro a
  fin_cases a
  · exact ((lln_memLp (memLp_b S hS 2)).sqrt).comp (fun x => 1 / x)
      (continuousAt_const.div continuousAt_id (Real.sqrt_pos.2 (b_pos S hS)).ne')
  · exact ((lln_memLp (memLp_phi_hRowK S hS 2)).sqrt).comp (fun x => 1 / x)
      (continuousAt_const.div continuousAt_id (Real.sqrt_pos.2 (phi_hRowK_pos S hS)).ne')

/-- The row average with the random scales converges to its limit at the limit scales. -/
lemma cvP_rowParam (hS : Hyp S) {G : (Fin 2 → ℝ) → (Fin (d + 1) → ℝ) → ℝ} {K : (Fin (d + 1) → ℝ) → ℝ}
    (hG : MemLp (G (parStar S)) 2 (stdPi (d + 1))) (hK : MemLp K 2 (stdPi (d + 1)))
    (hlip : ∀ (θ : Fin 2 → ℝ) (r : Fin (d + 1) → ℝ), ‖θ - parStar S‖ ≤ 1 →
      |G θ r - G (parStar S) r| ≤ ‖θ - parStar S‖ * K r) :
    CvP (law 1 d) (fun n z => (∑ i, G (parOf S (rowsOf z)) (rowsOf z i)) / n)
      (∫ r, G (parStar S) r ∂(stdPi (d + 1))) :=
  CvP.transport (μ := fun n => Limits.weightLaw n (d + 1)) (μ' := law 1 d)
    (f := fun n => rowsOf (d := d) (n := n)) (fun n => (rows_mp n).measurable) (fun n => (rows_mp n).map_eq)
    (X := fun n E => (∑ i, G (parOf S E) (E i)) / n)
    (lln_paramN G (parStar S) K hG hK hlip (θ := fun _ E => parOf S E) (cvP_par S hS))

/-- The coherence average converges. -/
lemma cvP_psiC (hS : Hyp S) {σ : ℝ} (hσ : |σ| ≤ 1) :
    CvP (law 1 d) (fun n z => (∑ i, psiC S σ (parOf S (rowsOf z)) (rowsOf z i)) / n)
      (∫ r, psiC S σ (parStar S) r ∂(stdPi (d + 1))) := by
  obtain ⟨K, hK, hlip⟩ := psiC_lip S hS hσ
  exact cvP_rowParam S hS (memLp_psiC S hS σ _) hK fun θ r _ => hlip θ _ r

/-- The readout-update average converges. -/
lemma cvP_psiT (hS : Hyp S) {σ : ℝ} (hσ : |σ| ≤ 1) :
    CvP (law 1 d) (fun n z => (∑ i, psiT S σ (parOf S (rowsOf z)) (rowsOf z i)) / n)
      (∫ r, psiT S σ (parStar S) r ∂(stdPi (d + 1))) := by
  obtain ⟨K, hK, hlip⟩ := psiT_lip S hS hσ (parStar S)
  exact cvP_rowParam S hS (memLp_psiT S hS σ _) hK hlip

end Lln

/-! ### The signs of the limits -/

section Sign

variable {d : ℕ} (S : Setup 1 d)

/-- Termwise sign of the coherence summand: it has the sign -σ, strictly when v ≠ 0 and φ'(h) ≠ 0. -/
lemma sigma_psiC_neg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {θ : Fin 2 → ℝ} (hθ : 0 < θ 0)
    (r : Fin (d + 1) → ℝ) :
    σ * psiC S σ θ r ≤ 0 ∧ (r (Fin.last d) ≠ 0 → deriv S.φ (hRowK S r) ≠ 0 → σ * psiC S σ θ r < 0) := by
  set v := r (Fin.last d) with hv
  set h := hRowK S r with hh
  set q := deriv S.φ h with hq
  have hq0 : 0 ≤ q := hS.mono.monotone.deriv_nonneg
  have hΛ0 : S.lamK 0 = 0 := (lamK_odd S hS).map_zero
  have hΛm := (lamK_strictMono S hS)
  have hb : bRow S r = v * q := rfl
  have strict : v ≠ 0 → q ≠ 0 → σ * psiC S σ θ r < 0 := by
    intro hv0 hq1
    have hq2 : 0 < q := lt_of_le_of_ne hq0 (Ne.symm hq1)
    have e : σ * psiC S σ θ r = σ * (v * (S.φ (h - σ * S.lamK (θ 0 * (v * q))) - S.φ h)) := by
      simp only [psiC, hShift, hb, ← hv, ← hh]
    rw [e]
    rcases lt_or_gt_of_ne hv0 with hvn | hvp
    · have hX : S.lamK (θ 0 * (v * q)) < 0 :=
        hΛ0 ▸ hΛm (mul_neg_of_pos_of_neg hθ (mul_neg_of_neg_of_pos hvn hq2))
      rcases hσ with rfl | rfl
      · have := hS.mono (show h < h - 1 * S.lamK (θ 0 * (v * q)) by linarith)
        nlinarith
      · have := hS.mono (show h - -1 * S.lamK (θ 0 * (v * q)) < h by linarith)
        nlinarith
    · have hX : 0 < S.lamK (θ 0 * (v * q)) :=
        hΛ0 ▸ hΛm (mul_pos hθ (mul_pos hvp hq2))
      rcases hσ with rfl | rfl
      · have := hS.mono (show h - 1 * S.lamK (θ 0 * (v * q)) < h by linarith)
        nlinarith
      · have := hS.mono (show h < h - -1 * S.lamK (θ 0 * (v * q)) by linarith)
        nlinarith
  refine ⟨?_, strict⟩
  by_cases h0 : v ≠ 0 ∧ q ≠ 0
  · exact (strict h0.1 h0.2).le
  · have : psiC S σ θ r = 0 := by
      rcases not_and_or.1 h0 with h1 | h1
      · simp [psiC, ← hv, not_not.1 h1]
      · have hb0 : bRow S r = 0 := by rw [hb, not_not.1 h1, mul_zero]
        simp [psiC, hShift, hb0, hΛ0]
    simp [this]

lemma parStar_pos (hS : Hyp S) : 0 < parStar S 0 ∧ 0 < parStar S 1 :=
  ⟨one_div_pos.2 (Real.sqrt_pos.2 (b_pos S hS)), one_div_pos.2 (Real.sqrt_pos.2 (phi_hRowK_pos S hS))⟩

/-- The coherence's limit has the sign -σ. -/
lemma sigma_integral_psiC_neg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) :
    σ * ∫ r, psiC S σ (parStar S) r ∂(stdPi (d + 1)) < 0 := by
  have hθ := (parStar_pos S hS).1
  have hint : Integrable (psiC S σ (parStar S)) (stdPi (d + 1)) := (memLp_psiC S hS σ _).integrable one_le_two
  have hpos : 0 < ∫ r, -(σ * psiC S σ (parStar S) r) ∂(stdPi (d + 1)) := by
    refine integral_pos_of_ae (fun r => by linarith [(sigma_psiC_neg S hS hσ hθ r).1])
      (hint.const_mul σ).neg ?_
    refine ae_iff.2 <| measure_mono_null (t := {r | r (Fin.last d) = 0} ∪ {r | hRowK S r ∈ {y | deriv S.φ y = 0}})
      (fun r hr => ?_) (measure_union_null vRow_null (hRowK_null S hS hS.derivNull))
    by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or] at hc
    exact hr (neg_ne_zero.2 ((sigma_psiC_neg S hS hσ hθ r).2 hc.1 hc.2).ne)
  rw [integral_neg, integral_const_mul] at hpos
  linarith

lemma bRow_flip (r : Fin (d + 1) → ℝ) : bRow S (flipLast r) = -bRow S r := by
  unfold bRow
  rw [hRowK_flip]
  simp [flipLast]

/-- The readout's update direction against a symmetric pair of new activations. -/
lemma dn_mul_pair_nonneg (hS : Hyp S) {τ : ℝ} (hτ : 0 < τ) (h u : ℝ) :
    0 ≤ S.dnK (τ * S.φ h) * (S.φ (h - u) + S.φ (h + u)) :=
  (mul_nonneg_iff_of_pos_left hτ).1 (by simpa [mul_assoc] using a_dn_pair S hS τ h u)

/-- The readout update's limit is nonnegative: symmetrising the readout entry, `Δ` and `φ(h)` agree in sign. -/
lemma integral_psiT_nonneg (hS : Hyp S) {σ : ℝ} (hθ : 0 < parStar S 1) :
    0 ≤ ∫ r, psiT S σ (parStar S) r ∂(stdPi (d + 1)) := by
  set F := psiT S σ (parStar S) with hF
  have hint : Integrable F (stdPi (d + 1)) := (memLp_psiT S hS σ _).integrable one_le_two
  refine integral_nonneg_of_pair flipLast_mp hint fun r => ?_
  have e : F r + F (flipLast r) = S.dnK (parStar S 1 * S.φ (hRowK S r)) *
      (S.φ (hRowK S r - σ * S.lamK (parStar S 0 * bRow S r)) +
        S.φ (hRowK S r + σ * S.lamK (parStar S 0 * bRow S r))) := by
    have hl : S.lamK (parStar S 0 * -bRow S r) = -S.lamK (parStar S 0 * bRow S r) := by
      rw [mul_neg]
      exact lamK_odd S hS _
    simp only [hF, psiT, hShift, hRowK_flip, bRow_flip, hl]
    ring_nf
  rw [e]
  exact dn_mul_pair_nonneg S hS hθ _ _

end Sign

/-! ### The step and the output change as row averages -/

section Average

variable {d : ℕ} (S : Setup 1 d)

lemma rowsOf_last {n : ℕ} (z : Par 1 d n → ℝ) (i : Fin n) : rowsOf z i (Fin.last d) = z (.inr (.inr i)) := by
  simp [rowsOf]

lemma bRow_rowsOf {n : ℕ} (z : Par 1 d n → ℝ) (i : Fin n) :
    bRow S (rowsOf z i) = z (.inr (.inr i)) * deriv S.φ (S.hInit (xstar 1) z 0 i) := by
  rw [bRow, rowsOf_last, hInit_row S _ (xstar_zero_sigma 1)]

lemma rms_bRow {n : ℕ} (z : Par 1 d n → ℝ) :
    (rms fun j => z (.inr (.inr j)) * deriv S.φ (S.hInit (xstar 1) z 0 j)) = rms fun i => bRow S (rowsOf z i) := by
  simp only [bRow_rowsOf]

lemma rms_phiRow {n : ℕ} (z : Par 1 d n → ℝ) :
    rms (S.φ ∘ S.hInit (xstar 1) z 0) = rms fun i => S.φ (hRowK S (rowsOf z i)) := by
  simp only [Function.comp_def, hInit_row S _ (xstar_zero_sigma 1)]

lemma hShift_rowsOf {n : ℕ} (z : Par 1 d n → ℝ) (σ : ℝ) (i : Fin n) :
    hShift S σ (parOf S (rowsOf z) 0) (rowsOf z i) = S.hInit (xstar 1) z 0 i -
      σ * S.lamK (z (.inr (.inr i)) * deriv S.φ (S.hInit (xstar 1) z 0 i) /
        rms fun j => z (.inr (.inr j)) * deriv S.φ (S.hInit (xstar 1) z 0 j)) := by
  rw [hShift, rms_bRow, ← bRow_rowsOf, hInit_row S _ (xstar_zero_sigma 1)]
  simp [parOf, div_eq_inv_mul]

/-- The readout's coherence is the row average of the coherence summand, at the sign of ℓ'(f₀). -/
lemma coh_eq (hS : Hyp S) {n : ℕ} (hn : 0 < n) (z : Par 1 d n → ℝ)
    (hr : layerRms (S.grad (S.init (xstar 1) z)) 0 ≠ 0) :
    S.coh (xstar 1) z = (∑ i, psiC S (Real.sign (deriv S.ℓ (S.f0 (xstar 1) z))) (parOf S (rowsOf z))
      (rowsOf z i)) / n := by
  unfold Setup.coh
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Nat.sub_self, psiC, rowsOf_last, hShift_rowsOf, hInit_row S _ (xstar_zero_sigma 1)]
  rw [hStep_one S hS hn z hr j]
  simp only [hInit_row S _ (xstar_zero_sigma 1)]

lemma deriv_ne_of_layerRms (hS : Hyp S) {n : ℕ} (θ : Par 1 d n → ℝ) (hr : layerRms (S.grad θ) 0 ≠ 0) :
    deriv S.ℓ (S.out θ θ 0) ≠ 0 := by
  rw [S.layerRms_grad_in hS] at hr
  exact abs_ne_zero.1 (left_ne_zero_of_mul (left_ne_zero_of_mul hr))

/-- The output change is the coherence average minus the readout-update average, at the sign of ℓ'(f₀). -/
lemma f1_sub_f0_eq (hS : Hyp S) {n : ℕ} (hn : 0 < n) (z : Par 1 d n → ℝ)
    (hr : layerRms (S.grad (S.init (xstar 1) z)) 0 ≠ 0) (hφ : rms (S.φ ∘ S.hInit (xstar 1) z 0) ≠ 0) :
    S.f1 (xstar 1) z - S.f0 (xstar 1) z =
      S.c (Fin.last 1, .sigma) * ((∑ i, psiC S (Real.sign (deriv S.ℓ (S.f0 (xstar 1) z))) (parOf S (rowsOf z))
        (rowsOf z i)) / n) -
      S.c (Fin.last 1, .mu) * Real.sign (deriv S.ℓ (S.f0 (xstar 1) z)) *
        ((∑ i, psiT S (Real.sign (deriv S.ℓ (S.f0 (xstar 1) z))) (parOf S (rowsOf z)) (rowsOf z i)) / n) := by
  rw [f1_sub_f0_gen S hS (m := 0) le_rfl rfl hn z (deriv_ne_of_layerRms S hS _ hr) hφ, coh_eq S hS hn z hr]
  congr 3
  refine Finset.sum_congr rfl fun j _ => ?_
  have e : S.hStep (xstar 1) z 0 j = hShift S (Real.sign (deriv S.ℓ (S.f0 (xstar 1) z))) (parOf S (rowsOf z) 0)
      (rowsOf z j) := by
    rw [hShift_rowsOf, hStep_one S hS hn z hr j]
  rw [e, psiT, hInit_row S _ (xstar_zero_sigma 1), rms_phiRow]
  simp [parOf, div_eq_inv_mul]

end Average

/-! ### Bounded away from 0 -/

section Combine

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- `|X| ≳ 1` when X is, off a vanishing set, one of two variables with nonzero limits in probability. -/
lemma aboveP_abs_of_two {X Y₁ Y₂ : ∀ n, Ω n → ℝ} {c₁ c₂ : ℝ} {B : ∀ n, Set (Ω n)}
    (hB : Tendsto (fun n => μ n (B n)) atTop (𝓝 0)) (h₁ : CvP μ Y₁ c₁) (h₂ : CvP μ Y₂ c₂)
    (hc₁ : c₁ ≠ 0) (hc₂ : c₂ ≠ 0)
    (hX : ∀ᶠ n in atTop, ∀ ω, ω ∉ B n → X n ω = Y₁ n ω ∨ X n ω = Y₂ n ω) :
    AboveP μ (fun n ω => |X n ω|) fun _ _ => 1 := by
  set b := min |c₁| |c₂| / 2 with hb
  have hb0 : 0 < b := by
    have := abs_pos.2 hc₁
    have := abs_pos.2 hc₂
    positivity
  have hb1 : b ≤ |c₁| / 2 := by
    have := min_le_left |c₁| |c₂|
    linarith
  have hb2 : b ≤ |c₂| / 2 := by
    have := min_le_right |c₁| |c₂|
    linarith
  have hlim : Tendsto (fun n => μ n {ω | |X n ω| < b * 1}) atTop (𝓝 0) := by
    have hs : Tendsto (fun n => μ n (B n) + μ n {ω | |c₁| / 2 ≤ |Y₁ n ω - c₁|} +
        μ n {ω | |c₂| / 2 ≤ |Y₂ n ω - c₂|}) atTop (𝓝 0) := by
      simpa using ((hB.add (h₁ (|c₁| / 2) (half_pos (abs_pos.2 hc₁)))).add
        (h₂ (|c₂| / 2) (half_pos (abs_pos.2 hc₂))))
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hs
      (Eventually.of_forall fun n => zero_le) ?_
    filter_upwards [hX] with n hn
    refine (measure_mono fun ω (hω : |X n ω| < b * 1) => ?_).trans
      ((measure_union_le _ _).trans (add_le_add_left (measure_union_le _ _) _))
    by_cases hωB : ω ∈ B n
    · exact Or.inl (Or.inl hωB)
    · rcases hn ω hωB with h | h
      · refine Or.inl (Or.inr ?_)
        rw [h, mul_one] at hω
        show |c₁| / 2 ≤ |Y₁ n ω - c₁|
        have := abs_sub_abs_le_abs_sub c₁ (Y₁ n ω)
        rw [abs_sub_comm] at this
        linarith
      · refine Or.inr ?_
        rw [h, mul_one] at hω
        show |c₂| / 2 ≤ |Y₂ n ω - c₂|
        have := abs_sub_abs_le_abs_sub c₂ (Y₂ n ω)
        rw [abs_sub_comm] at this
        linarith
  intro δ hδ
  exact ⟨b, hb0, ((tendsto_order.1 hlim).2 δ hδ).mono fun n hn => hn.le⟩

end Combine

section Targets

variable {d : ℕ} (S : Setup 1 d)

private lemma integral_psiC_ne (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) :
    ∫ r, psiC S σ (parStar S) r ∂(stdPi (d + 1)) ≠ 0 := fun h => by
  have := sigma_integral_psiC_neg S hS hσ
  rw [h, mul_zero] at this
  exact lt_irrefl _ this

/-- The limit of the output change at the sign σ is nonzero: both of its terms have the sign -σ. -/
private lemma outLimit_ne (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) :
    S.c (Fin.last 1, .sigma) * ∫ r, psiC S σ (parStar S) r ∂(stdPi (d + 1)) -
      S.c (Fin.last 1, .mu) * σ * ∫ r, psiT S σ (parStar S) r ∂(stdPi (d + 1)) ≠ 0 := by
  have h1 := sigma_integral_psiC_neg S hS hσ
  have h2 := integral_psiT_nonneg S hS (parStar_pos S hS).2 (σ := σ)
  have hc1 := hS.consts (Fin.last 1, .sigma)
  have hc2 := hS.consts (Fin.last 1, .mu)
  intro h
  rcases hσ with rfl | rfl
  · nlinarith [mul_nonneg hc2.le h2]
  · nlinarith [mul_nonneg hc2.le h2]

theorem coherence_one : Coherence 1 := by
  intro d S hS
  have hB := (nonDeg_all 1).layer_tendsto hS (xstar 1) 0
  refine aboveP_abs_of_two (X := fun _ z => S.coh (xstar 1) z)
    (Y₁ := fun n z => (∑ i, psiC S 1 (parOf S (rowsOf z)) (rowsOf z i)) / n)
    (Y₂ := fun n z => (∑ i, psiC S (-1) (parOf S (rowsOf z)) (rowsOf z i)) / n) hB
    (cvP_psiC S hS (by norm_num)) (cvP_psiC S hS (by norm_num))
    (integral_psiC_ne S hS (Or.inl rfl)) (integral_psiC_ne S hS (Or.inr rfl)) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn z hz
  have hr : layerRms (S.grad (S.init (xstar 1) z)) 0 ≠ 0 := hz
  rw [coh_eq S hS hn z hr]
  have hne : deriv S.ℓ (S.f0 (xstar 1) z) ≠ 0 := deriv_ne_of_layerRms S hS _ hr
  rcases Real.sign_apply_eq_of_ne_zero _ hne with h | h
  · exact Or.inr (by rw [h])
  · exact Or.inl (by rw [h])

theorem outChange_one : OutChange 1 := by
  intro d S hS
  have hB : Tendsto (fun n => law 1 d n ({z | layerRms (S.grad (S.init (xstar 1) z)) 0 = 0} ∪
      {z | rms (S.φ ∘ S.hInit (xstar 1) z 0) = 0})) atTop (𝓝 0) :=
    tendsto_of_null (by
      filter_upwards [eventually_gt_atTop 0] with n hn
      exact measure_union_null ((nonDeg_all 1 d S hS n hn _).1 0) (rms_phi_null S _ hS hn (j := 0) Nat.one_pos))
  have hlim : ∀ σ : ℝ, (σ = 1 ∨ σ = -1) → CvP (law 1 d)
      (fun n z => S.c (Fin.last 1, .sigma) * ((∑ i, psiC S σ (parOf S (rowsOf z)) (rowsOf z i)) / n) -
        S.c (Fin.last 1, .mu) * σ * ((∑ i, psiT S σ (parOf S (rowsOf z)) (rowsOf z i)) / n))
      (S.c (Fin.last 1, .sigma) * ∫ r, psiC S σ (parStar S) r ∂(stdPi (d + 1)) -
        S.c (Fin.last 1, .mu) * σ * ∫ r, psiT S σ (parStar S) r ∂(stdPi (d + 1))) := fun σ hσ =>
    ((CvP.const _).mul (cvP_psiC S hS (by rcases hσ with rfl | rfl <;> norm_num))).sub
      ((CvP.const _).mul (cvP_psiT S hS (by rcases hσ with rfl | rfl <;> norm_num)))
  refine aboveP_abs_of_two (X := fun _ z => S.f1 (xstar 1) z - S.f0 (xstar 1) z) hB (hlim 1 (Or.inl rfl))
    (hlim (-1) (Or.inr rfl)) (outLimit_ne S hS (Or.inl rfl)) (outLimit_ne S hS (Or.inr rfl)) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn z hz
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or] at hz
  rw [f1_sub_f0_eq S hS hn z hz.1 hz.2]
  have hne : deriv S.ℓ (S.f0 (xstar 1) z) ≠ 0 := deriv_ne_of_layerRms S hS _ hz.1
  rcases Real.sign_apply_eq_of_ne_zero _ hne with h | h
  · exact Or.inr (by rw [h])
  · exact Or.inl (by rw [h])

end Targets

end TensorEngine.Soundness
