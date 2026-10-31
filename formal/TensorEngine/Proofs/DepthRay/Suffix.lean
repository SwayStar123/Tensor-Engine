import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Independence.Integration
import Mathlib.Probability.Independence.InfinitePi
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.MeasureTheory.Constructions.BorelSpace.ContinuousLinearMap
import TensorEngine.Proofs.Programs.Defs
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.Programs.Stability.Net
import TensorEngine.Proofs.HDepth.ForcedResponse
import TensorEngine.Proofs.PreNormLimit.OneStepScaled

/-! Init suffix operator-norm bound (joint width-depth limit, blocker (a)) and its tie to the executed network.

`init_suffix_bound`: for a causal measurable Q with ‖Q_k‖ ≤ q and iid Gaussian blocks, the products
Π_[l,j) (1 + c₀/√L · Z_k/√n · Q_k) have operator norm ≤ 2 exp(c₀²q² + s/2) simultaneously for all l ≤ j ≤ L,
except with probability (L+1)² 5^n exp(-n min(s²/16, Ls/8)/(c₀²q²)): a per-direction MGF bound
(`step_bound`), block-k Fubini by independence (`fubini_step`), Markov and an ε-net union.
`netDk_init_bound` verifies that the executed backward signal `PreNorm.netDk` of the single-matrix pre-norm
network at α = ½ is this product (transposed): O(1) uniformly in L with high probability. -/

open MeasureTheory ProbabilityTheory
open scoped NNReal ENNReal

noncomputable section

namespace TensorEngine.DepthRay

open TensorEngine.Programs

section Gauss1d

/-- ∫ exp(α x) dN(0, w) = exp(w α² / 2) as a lower integral. -/
lemma lintegral_exp_lin (w : ℝ≥0) (α : ℝ) :
    ∫⁻ x, ENNReal.ofReal (Real.exp (α * x)) ∂gaussianReal 0 w
      = ENNReal.ofReal (Real.exp (w * α ^ 2 / 2)) := by
  rw [← ofReal_integral_eq_lintegral_ofReal (integrable_exp_mul_gaussianReal α)
    (ae_of_all _ fun x => (Real.exp_pos _).le)]
  congr 1
  have := congrFun (mgf_id_gaussianReal (μ := 0) (v := w)) α
  simp only [mgf, id] at this
  rw [this]
  simp

/-- (1 - x)^(-1/2) ≤ exp x on [0, 1/2], in the squared form 1 ≤ (1 - x) exp (2x). -/
lemma one_le_mul_exp {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1 / 2) : 1 ≤ (1 - x) * Real.exp (2 * x) := by
  have h := Real.quadratic_le_exp_of_nonneg (x := 2 * x) (by linarith)
  have h2 : 1 + 2 * x + 2 * x ^ 2 ≤ Real.exp (2 * x) := by nlinarith
  calc (1 : ℝ) ≤ (1 - x) * (1 + 2 * x + 2 * x ^ 2) := by nlinarith [mul_nonneg h0 h0, mul_nonneg h0 (mul_nonneg h0 h0)]
    _ ≤ (1 - x) * Real.exp (2 * x) := mul_le_mul_of_nonneg_left h2 (by linarith)

/-- MGF of a centred Gaussian against a quadratic exponent: E exp(a g + b g²) ≤ exp(a² v + 2 b v)
for g ~ N(0, v), b ≥ 0, 2 b v ≤ 1/2 (exact value (1 - 2bv)^(-1/2) exp(a² v / (2 (1 - 2bv)))). -/
lemma lintegral_exp_quad_le {v : ℝ≥0} (α β : ℝ) (hβ : 0 ≤ β) (hv : 2 * β * v ≤ 1 / 2) :
    ∫⁻ x, ENNReal.ofReal (Real.exp (α * x + β * x ^ 2)) ∂gaussianReal 0 v
      ≤ ENNReal.ofReal (Real.exp (α ^ 2 * v + 2 * β * v)) := by
  rcases eq_or_ne v 0 with rfl | hv0
  · simp
  set x0 : ℝ := 2 * β * v with hx0
  have hvpos : 0 < (v : ℝ) := by positivity
  have hx0n : 0 ≤ x0 := by positivity
  have h1 : 0 < 1 - x0 := by linarith
  set w : ℝ≥0 := ⟨v / (1 - x0), div_nonneg v.2 h1.le⟩ with hw
  have hwr : (w : ℝ) = v / (1 - x0) := rfl
  have hwpos : 0 < (w : ℝ) := by rw [hwr]; positivity
  have hw0 : w ≠ 0 := by
    intro h
    rw [h] at hwpos
    simp at hwpos
  set r : ℝ := Real.sqrt (2 * Real.pi * w) / Real.sqrt (2 * Real.pi * v) with hr
  have hRv : 0 < Real.sqrt (2 * Real.pi * v) := Real.sqrt_pos.2 (by positivity)
  have hRw : 0 < Real.sqrt (2 * Real.pi * w) := Real.sqrt_pos.2 (by positivity)
  have hpdf : ∀ x : ℝ, gaussianPDFReal 0 v x * Real.exp (β * x ^ 2) = r * gaussianPDFReal 0 w x := by
    intro x
    simp only [gaussianPDFReal_def]
    have e : -(x - 0) ^ 2 / (2 * (v : ℝ)) + β * x ^ 2 = -(x - 0) ^ 2 / (2 * (w : ℝ)) := by
      rw [hwr, hx0]
      field_simp
      ring
    rw [mul_assoc, ← Real.exp_add, e, hr]
    field_simp
  have hr0 : 0 ≤ r := by positivity
  have hr2 : r ^ 2 = 1 / (1 - x0) := by
    rw [hr, div_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity), hwr]
    field_simp
  have hrle : r ≤ Real.exp x0 := by
    by_contra hcon
    push Not at hcon
    have h2 := pow_lt_pow_left₀ hcon (Real.exp_pos _).le two_ne_zero
    rw [hr2, ← Real.exp_nat_mul] at h2
    have h3 := one_le_mul_exp hx0n (by linarith)
    push_cast at h2
    rw [lt_div_iff₀ h1] at h2
    linarith
  have hlin : ∀ x : ℝ, ENNReal.ofReal (gaussianPDFReal 0 v x) * ENNReal.ofReal (Real.exp (α * x + β * x ^ 2))
      = ENNReal.ofReal r * (ENNReal.ofReal (gaussianPDFReal 0 w x) * ENNReal.ofReal (Real.exp (α * x))) := by
    intro x
    rw [← ENNReal.ofReal_mul (gaussianPDFReal_nonneg _ _ _), ← ENNReal.ofReal_mul (gaussianPDFReal_nonneg _ _ _),
      ← ENNReal.ofReal_mul (by positivity)]
    congr 1
    have := hpdf x
    rw [Real.exp_add]
    calc _ = (gaussianPDFReal 0 v x * Real.exp (β * x ^ 2)) * Real.exp (α * x) := by ring
      _ = _ := by rw [this]; ring
  calc ∫⁻ x, ENNReal.ofReal (Real.exp (α * x + β * x ^ 2)) ∂gaussianReal 0 v
      = ∫⁻ x, ENNReal.ofReal (gaussianPDFReal 0 v x) * ENNReal.ofReal (Real.exp (α * x + β * x ^ 2)) := by
        rw [gaussianReal_of_var_ne_zero _ hv0,
          lintegral_withDensity_eq_lintegral_mul _ (measurable_gaussianPDF 0 v) (by fun_prop)]
        rfl
    _ = ENNReal.ofReal r * ∫⁻ x, ENNReal.ofReal (Real.exp (α * x)) ∂gaussianReal 0 w := by
        simp_rw [hlin]
        rw [lintegral_const_mul _ (by fun_prop), gaussianReal_of_var_ne_zero _ hw0,
          lintegral_withDensity_eq_lintegral_mul _ (measurable_gaussianPDF 0 w) (by fun_prop)]
        rfl
    _ = ENNReal.ofReal (r * Real.exp (w * α ^ 2 / 2)) := by
        rw [lintegral_exp_lin, ← ENNReal.ofReal_mul (by positivity)]
    _ ≤ ENNReal.ofReal (Real.exp (α ^ 2 * v + 2 * β * v)) := by
        refine ENNReal.ofReal_le_ofReal ?_
        rw [Real.exp_add]
        have : Real.exp (w * α ^ 2 / 2) ≤ Real.exp (α ^ 2 * v) := by
          refine Real.exp_le_exp.2 ?_
          rw [hwr, div_mul_eq_mul_div, div_div, div_le_iff₀ (by positivity)]
          have : (1 / 2 : ℝ) ≤ 1 - x0 := by linarith
          nlinarith [mul_nonneg (sq_nonneg α) hvpos.le, mul_nonneg (mul_nonneg (sq_nonneg α) hvpos.le) (sub_nonneg.2 this)]
        calc r * Real.exp (w * α ^ 2 / 2) ≤ Real.exp x0 * Real.exp (α ^ 2 * v) :=
              mul_le_mul hrle this (Real.exp_pos _).le (Real.exp_pos _).le
          _ = Real.exp (α ^ 2 * v) * Real.exp (2 * β * v) := by rw [mul_comm]

end Gauss1d

section Step

abbrev E (n : ℕ) := EuclideanSpace ℝ (Fin n)

/-- A square n × n matrix as its rows. -/
abbrev Blk (n : ℕ) := Fin n → Fin n → ℝ

/-- The law of one block of `matsLaw`: iid N(0, 1) rows. -/
def νb (n : ℕ) : Measure (Blk n) :=
  Measure.pi fun _ : Fin n => Measure.pi fun _ : Fin n => gaussianReal 0 1

/-- The weight block W/√n. -/
def wmat {n : ℕ} (W : Fin n → Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => W i j / Real.sqrt n

/-- The block b/√n as an operator on ℓ²(Fin n). -/
def mop {n : ℕ} (b : Blk n) : E n →L[ℝ] E n :=
  Matrix.toEuclideanCLM (𝕜 := ℝ) (wmat b)

lemma mop_apply {n : ℕ} (b : Blk n) (w : E n) (i : Fin n) :
    mop b w i = ∑ j, b i j * (w j / Real.sqrt n) := by
  show (Matrix.mulVec (wmat b) (WithLp.ofLp w)) i = _
  simp only [Matrix.mulVec, dotProduct, wmat, Matrix.of_apply]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- The squared norm of y + c (b/√n) w in coordinates. -/
lemma norm_sq_add_mop {n : ℕ} (c : ℝ) (y w : E n) (b : Blk n) :
    ‖y + c • mop b w‖ ^ 2 = ∑ i, (y i + c * ∑ j, b i j * (w j / Real.sqrt n)) ^ 2 := by
  rw [EuclideanSpace.real_norm_sq_eq]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul, mop_apply]

/-- Rows of a block are independent: the integral of a product of row functions factorises. -/
lemma lintegral_prod_rows {n : ℕ} (F : Fin n → (Fin n → ℝ) → ℝ≥0∞) (hF : ∀ i, Measurable (F i)) :
    ∫⁻ b, ∏ i, F i (b i) ∂νb n
      = ∏ i, ∫⁻ r, F i r ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1) := by
  have hind := iIndepFun_pi (μ := fun _ : Fin n => Measure.pi fun _ : Fin n => gaussianReal 0 1)
    (X := F) fun i => (hF i).aemeasurable
  refine (lintegral_prod_eq_prod_lintegral_of_indepFun Finset.univ (fun i (b : Blk n) => F i (b i)) hind
    fun i => (hF i).comp (measurable_pi_apply i)).trans ?_
  refine Finset.prod_congr rfl fun i _ => ?_
  exact (measurePreserving_eval (fun _ : Fin n => Measure.pi fun _ : Fin n => gaussianReal 0 1) i).lintegral_comp
    (hF i)

/-- A fixed linear functional of a Gaussian row is Gaussian. -/
lemma lintegral_row {n : ℕ} (cw : Fin n → ℝ) {f : ℝ → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ r, f (∑ j, r j * cw j) ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1)
      = ∫⁻ x, f x ∂gaussianReal 0 (∑ j, cw j ^ 2).toNNReal := by
  rw [← Programs.Stab.map_sum_gaussian cw, lintegral_map hf (by fun_prop)]

/-- One block step for a fixed state y and input w = Q y: the 2λ-th moment of ‖y + c · (b/√n) w‖
over the Gaussian block b grows by at most exp(2λc²q² + 4λ²c²q²/n) when ‖w‖ ≤ q ‖y‖. -/
lemma step_bound {n : ℕ} (hn : 0 < n) {c q lam : ℝ} (hlam : 0 < lam)
    (hdom : 4 * lam * c ^ 2 * q ^ 2 ≤ n) (y w : E n) (hw : ‖w‖ ≤ q * ‖y‖) :
    ∫⁻ b, ENNReal.ofReal ((‖y + c • mop b w‖ ^ 2) ^ lam) ∂νb n
      ≤ ENNReal.ofReal ((‖y‖ ^ 2) ^ lam
          * Real.exp (2 * lam * c ^ 2 * q ^ 2 + 4 * lam ^ 2 * c ^ 2 * q ^ 2 / n)) := by
  rcases eq_or_ne y 0 with rfl | hy
  · have hw0 : w = 0 := by simpa using hw
    subst hw0
    simp [Real.zero_rpow hlam.ne']
  have hnr : (0 : ℝ) < n := by exact_mod_cast hn
  have hsn : 0 < Real.sqrt n := Real.sqrt_pos.2 hnr
  set a : ℝ := ‖y‖ ^ 2 with ha_def
  have ha : 0 < a := by have := norm_pos_iff.2 hy; positivity
  have hya : ∑ i, y i ^ 2 = a := (EuclideanSpace.real_norm_sq_eq y).symm
  set cw : Fin n → ℝ := fun j => w j / Real.sqrt n with hcw
  set α : Fin n → ℝ := fun i => 2 * lam * c * y i / a with hα
  set β : ℝ := lam * c ^ 2 / a with hβ
  have hβ0 : 0 ≤ β := by positivity
  set F : Fin n → (Fin n → ℝ) → ℝ≥0∞ := fun i r =>
    ENNReal.ofReal (Real.exp (α i * (∑ j, r j * cw j) + β * (∑ j, r j * cw j) ^ 2)) with hF
  have hFm : ∀ i, Measurable (F i) := fun i => by simp only [hF]; fun_prop
  -- pointwise bound by a product over the rows
  have hpt : ∀ b : Blk n, ENNReal.ofReal ((‖y + c • mop b w‖ ^ 2) ^ lam)
      ≤ ENNReal.ofReal (a ^ lam) * ∏ i, F i (b i) := by
    intro b
    set z : Fin n → ℝ := fun i => ∑ j, b i j * cw j with hz
    have hnorm : ‖y + c • mop b w‖ ^ 2 = a + ∑ i, (2 * c * y i * z i + c ^ 2 * z i ^ 2) := by
      rw [norm_sq_add_mop, ← hya, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    set T : ℝ := ∑ i, (2 * c * y i * z i + c ^ 2 * z i ^ 2) with hT
    have hnn : 0 ≤ a + T := by rw [← hnorm]; positivity
    have h1 : 0 ≤ 1 + T / a := by
      have : 1 + T / a = (a + T) / a := by field_simp
      rw [this]; positivity
    have hprod : ∏ i, Real.exp (α i * z i + β * z i ^ 2) = Real.exp (lam * (T / a)) := by
      rw [← Real.exp_sum]
      congr 1
      rw [hT, Finset.sum_div, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [hα, hβ]
      field_simp
    rw [hnorm, show a + T = a * (1 + T / a) by field_simp, Real.mul_rpow ha.le h1]
    simp only [hF]
    rw [← ENNReal.ofReal_prod_of_nonneg (fun i _ => (Real.exp_pos _).le),
      ← ENNReal.ofReal_mul (Real.rpow_nonneg ha.le _)]
    refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left ?_ (Real.rpow_nonneg ha.le _))
    calc (1 + T / a) ^ lam ≤ Real.exp (T / a) ^ lam :=
          Real.rpow_le_rpow h1 (by linarith [Real.add_one_le_exp (T / a)]) hlam.le
      _ = Real.exp (lam * (T / a)) := by rw [← Real.exp_mul, mul_comm]
      _ = _ := hprod.symm
  set v : ℝ≥0 := (∑ j, cw j ^ 2).toNNReal with hv
  have hvr : (v : ℝ) = ∑ j, cw j ^ 2 := Real.coe_toNNReal _ (by positivity)
  have hvq : (v : ℝ) ≤ q ^ 2 * a / n := by
    have h1 : ∑ j, cw j ^ 2 = ‖w‖ ^ 2 / n := by
      simp only [hcw, div_pow, Real.sq_sqrt hnr.le, ← Finset.sum_div]
      rw [EuclideanSpace.real_norm_sq_eq]
    rw [hvr, h1]
    gcongr
    calc ‖w‖ ^ 2 ≤ (q * ‖y‖) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hw 2
      _ = q ^ 2 * a := by rw [mul_pow]
  have hv0 : (0 : ℝ) ≤ v := v.2
  have hdom' : 2 * β * v ≤ 1 / 2 := by
    have h1 : β * v ≤ lam * c ^ 2 * q ^ 2 / n := by
      calc β * v ≤ β * (q ^ 2 * a / n) := mul_le_mul_of_nonneg_left hvq hβ0
        _ = lam * c ^ 2 * q ^ 2 / n := by simp only [hβ]; field_simp
    have h2 : lam * c ^ 2 * q ^ 2 / n ≤ 1 / 4 := by
      rw [div_le_iff₀ hnr]; linarith
    linarith
  have hrow : ∀ i, ∫⁻ r, F i r ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1)
      ≤ ENNReal.ofReal (Real.exp (α i ^ 2 * v + 2 * β * v)) := fun i => by
    simp only [hF]
    rw [lintegral_row cw (f := fun x => ENNReal.ofReal (Real.exp (α i * x + β * x ^ 2))) (by fun_prop)]
    exact lintegral_exp_quad_le (α i) β hβ0 hdom'
  have hS : ∑ i, (α i ^ 2 * v + 2 * β * v) = 4 * lam ^ 2 * c ^ 2 * v / a + 2 * n * lam * c ^ 2 * v / a := by
    have hα2 : ∑ i, α i ^ 2 = 4 * lam ^ 2 * c ^ 2 / a := by
      calc ∑ i, α i ^ 2 = (2 * lam * c / a) ^ 2 * ∑ i, y i ^ 2 := by
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun i _ => by simp only [hα]; ring
        _ = _ := by
            rw [hya]
            field_simp
            ring
    rw [Finset.sum_add_distrib, ← Finset.sum_mul, hα2, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    simp only [hβ]
    field_simp
  calc ∫⁻ b, ENNReal.ofReal ((‖y + c • mop b w‖ ^ 2) ^ lam) ∂νb n
      ≤ ∫⁻ b, ENNReal.ofReal (a ^ lam) * ∏ i, F i (b i) ∂νb n := lintegral_mono hpt
    _ = ENNReal.ofReal (a ^ lam) * ∫⁻ b, ∏ i, F i (b i) ∂νb n :=
        lintegral_const_mul' _ _ ENNReal.ofReal_ne_top
    _ = ENNReal.ofReal (a ^ lam) * ∏ i, ∫⁻ r, F i r ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1) := by
        rw [lintegral_prod_rows F hFm]
    _ ≤ ENNReal.ofReal (a ^ lam) * ∏ i, ENNReal.ofReal (Real.exp (α i ^ 2 * v + 2 * β * v)) :=
        mul_le_mul_right (Finset.prod_le_prod fun i _ => hrow i) _
    _ = ENNReal.ofReal (a ^ lam * Real.exp (∑ i, (α i ^ 2 * v + 2 * β * v))) := by
        rw [← ENNReal.ofReal_prod_of_nonneg (fun i _ => (Real.exp_pos _).le), ← Real.exp_sum,
          ← ENNReal.ofReal_mul (Real.rpow_nonneg ha.le _)]
    _ ≤ _ := by
        refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_)
          (Real.rpow_nonneg ha.le _))
        rw [hS]
        have h1 : 4 * lam ^ 2 * c ^ 2 * v / a ≤ 4 * lam ^ 2 * c ^ 2 * q ^ 2 / n := by
          calc 4 * lam ^ 2 * c ^ 2 * v / a ≤ 4 * lam ^ 2 * c ^ 2 * (q ^ 2 * a / n) / a := by gcongr
            _ = _ := by field_simp
        have h2 : 2 * n * lam * c ^ 2 * v / a ≤ 2 * lam * c ^ 2 * q ^ 2 := by
          calc 2 * n * lam * c ^ 2 * v / a ≤ 2 * n * lam * c ^ 2 * (q ^ 2 * a / n) / a := by gcongr
            _ = _ := by field_simp
        linarith

end Step

section Fubini

/-- Block k's Gaussian map Z_k/√n as an operator on ℓ²(Fin n) (0 for k ≥ L). -/
def zop {L n : ℕ} (Ws : Idx L n → ℝ) (k : ℕ) : E n →L[ℝ] E n :=
  if h : k < L then Matrix.toEuclideanCLM (𝕜 := ℝ) (Matrix.of fun i j => blk Ws ⟨k, h⟩ i j / Real.sqrt n)
  else 0

/-- Q is causal: Q k reads only the blocks before k. -/
def Causal {L n : ℕ} (Q : ℕ → (Idx L n → ℝ) → (E n →L[ℝ] E n)) : Prop :=
  ∀ k Ws Ws', (∀ p : Idx L n, (p.1 : ℕ) < k → Ws p = Ws' p) → Q k Ws = Q k Ws'

/-- F reads only the blocks before k. -/
def Det {L n : ℕ} {β : Type*} (k : ℕ) (F : (Idx L n → ℝ) → β) : Prop :=
  ∀ Ws Ws', (∀ p : Idx L n, (p.1 : ℕ) < k → Ws p = Ws' p) → F Ws = F Ws'

lemma zop_of_lt {L n : ℕ} (Ws : Idx L n → ℝ) {k : ℕ} (hk : k < L) : zop Ws k = mop (blk Ws ⟨k, hk⟩) := by
  simp only [zop, hk, dite_true, mop, wmat]

lemma zop_congr {L n : ℕ} {Ws Ws' : Idx L n → ℝ} {k : ℕ} (hk : k < L)
    (h : ∀ p : Idx L n, (p.1 : ℕ) = k → Ws p = Ws' p) : zop Ws k = zop Ws' k := by
  rw [zop_of_lt Ws hk, zop_of_lt Ws' hk]
  have : blk Ws ⟨k, hk⟩ = blk Ws' ⟨k, hk⟩ := by
    funext i j
    exact h (⟨k, hk⟩, i, j) rfl
  rw [this]

instance (L n : ℕ) : IsProbabilityMeasure (matsLaw L n) := by
  unfold matsLaw
  infer_instance

/-- Integrate a function of (a variable, an independent variable): the inner integral is over the law of the first. -/
lemma lintegral_indep_split {Ω α β : Type*} [MeasurableSpace Ω] [MeasurableSpace α] [MeasurableSpace β]
    {μ : Measure Ω} [IsProbabilityMeasure μ] {X : Ω → α} {Y : Ω → β} (hX : Measurable X) (hY : Measurable Y)
    (h : IndepFun X Y μ) {Ψ : α → β → ℝ≥0∞} (hΨ : Measurable (Function.uncurry Ψ)) :
    ∫⁻ ω, Ψ (X ω) (Y ω) ∂μ = ∫⁻ y, ∫⁻ x, Ψ x y ∂(μ.map X) ∂(μ.map Y) := by
  have h1 := (indepFun_iff_map_prod_eq_prod_map_map hX.aemeasurable hY.aemeasurable).1 h
  have h2 : ∫⁻ ω, Ψ (X ω) (Y ω) ∂μ = ∫⁻ z, Function.uncurry Ψ z ∂(μ.map fun ω => (X ω, Y ω)) := by
    rw [lintegral_map hΨ (hX.prodMk hY)]
    rfl
  rw [h2, h1, lintegral_prod_symm' _ hΨ]
  rfl

/-- The law of block k of `matsLaw`. -/
lemma law_blk {L n : ℕ} (k : Fin L) : (matsLaw L n).map (fun Ws => blk Ws k) = νb n := by
  have hP : matsLaw L n = Measure.infinitePi (fun _ : Idx L n => gaussianReal 0 1) :=
    (Measure.infinitePi_eq_pi (fun _ : Idx L n => gaussianReal 0 1)).symm
  have h2 := Measure.map_infinitePi_infinitePi_of_inj (P := fun _ : Idx L n => gaussianReal 0 1)
    (f := fun ij : Fin n × Fin n => (k, ij.1, ij.2))
    (fun a b h => Prod.ext (by simpa using congrArg (fun t => t.2.1) h) (by simpa using congrArg (fun t => t.2.2) h))
  have h3 := Measure.infinitePi_map_curry (ι := Fin n) (κ := Fin n) (X := ℝ)
    (fun _ _ => gaussianReal 0 1)
  have h4 : (fun Ws : Idx L n → ℝ => blk Ws k)
      = (MeasurableEquiv.curry (Fin n) (Fin n) ℝ) ∘ (fun (ω : Idx L n → ℝ) (ij : Fin n × Fin n) => ω (k, ij.1, ij.2)) := rfl
  rw [h4, ← Measure.map_map (MeasurableEquiv.curry (Fin n) (Fin n) ℝ).measurable (by fun_prop), hP, h2]
  rw [h3, νb, Measure.infinitePi_eq_pi]
  congr 1
  funext i
  exact Measure.infinitePi_eq_pi _

/-- The coordinates of blocks before k, zero elsewhere. -/
def past {L n : ℕ} (k : ℕ) (Ws : Idx L n → ℝ) : Idx L n → ℝ := fun p => if (p.1 : ℕ) < k then Ws p else 0

lemma measurable_past {L n : ℕ} (k : ℕ) : Measurable (past (L := L) (n := n) k) :=
  measurable_pi_iff.2 fun p => by
    by_cases h : (p.1 : ℕ) < k <;> simp only [past, h, ite_true, ite_false] <;> fun_prop

/-- Block k is independent of the blocks before it. -/
lemma indep_blk_past {L n : ℕ} (k : Fin L) :
    IndepFun (fun Ws : Idx L n → ℝ => blk Ws k) (past k) (matsLaw L n) := by
  classical
  have hind : iIndepFun (fun p (Ws : Idx L n → ℝ) => Ws p) (matsLaw L n) :=
    iIndepFun_pi (X := fun _ (y : ℝ) => y) (fun _ => aemeasurable_id)
  set S : Finset (Idx L n) := Finset.univ.filter (fun p => p.1 = k) with hS
  set T : Finset (Idx L n) := Finset.univ.filter (fun p => (p.1 : ℕ) < k) with hT
  have hST : Disjoint S T := by
    rw [Finset.disjoint_left]
    intro p hp hp'
    simp only [hS, hT, Finset.mem_filter, Finset.mem_univ, true_and] at hp hp'
    rw [hp] at hp'
    exact lt_irrefl _ hp'
  have h := hind.indepFun_finset S T hST (fun p => measurable_pi_apply p)
  have g1 : Measurable (fun u : S → ℝ => (fun i j => u ⟨(k, i, j), by simp [hS]⟩ : Blk n)) := by
    refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_
    exact measurable_pi_apply _
  have g2 : Measurable (fun u : T → ℝ => (fun p => if hp : p ∈ T then u ⟨p, hp⟩ else 0 : Idx L n → ℝ)) := by
    refine measurable_pi_iff.2 fun p => ?_
    by_cases hp : p ∈ T <;> simp only [hp, dite_true, dite_false] <;> fun_prop
  have e2 : past (L := L) (n := n) k
      = (fun u : T → ℝ => (fun p => if hp : p ∈ T then u ⟨p, hp⟩ else 0 : Idx L n → ℝ)) ∘
        (fun (Ws : Idx L n → ℝ) (i : T) => Ws i) := by
    funext Ws p
    by_cases hp : (p.1 : ℕ) < k
    · have : p ∈ T := Finset.mem_filter.2 ⟨Finset.mem_univ _, hp⟩
      simp [past, hp, this]
    · have : p ∉ T := fun h => hp (Finset.mem_filter.1 h).2
      simp [past, hp, this]
  rw [e2]
  exact h.comp g1 g2

lemma measurable_coord {α : Type*} [MeasurableSpace α] {n : ℕ} {V : α → E n} (hV : Measurable V) (i : Fin n) :
    Measurable fun a => V a i :=
  (measurable_pi_apply i).comp ((WithLp.measurable_ofLp 2 (Fin n → ℝ)).comp hV)

lemma measurable_of_coord {α : Type*} [MeasurableSpace α] {n : ℕ} {V : α → E n}
    (h : ∀ i, Measurable fun a => V a i) : Measurable V :=
  (WithLp.measurable_toLp 2 (Fin n → ℝ)).comp (measurable_pi_iff.2 h)

/-- One block of the recursion, integrated over block k: if Y and W read only the blocks before k and
‖W‖ ≤ q‖Y‖, the 2λ-th moment of ‖Y + c Z_k/√n W‖ grows by at most exp(2λc²q² + 4λ²c²q²/n). -/
lemma fubini_step {L n : ℕ} (hn : 0 < n) {k : ℕ} (hk : k < L) {c q lam : ℝ} (hlam : 0 < lam)
    (hdom : 4 * lam * c ^ 2 * q ^ 2 ≤ n) {Y W : (Idx L n → ℝ) → E n} (hYm : Measurable Y)
    (hWm : Measurable W) (hYd : Det k Y) (hWd : Det k W) (hW : ∀ Ws, ‖W Ws‖ ≤ q * ‖Y Ws‖) :
    ∫⁻ Ws, ENNReal.ofReal ((‖Y Ws + c • zop Ws k (W Ws)‖ ^ 2) ^ lam) ∂matsLaw L n
      ≤ ENNReal.ofReal (Real.exp (2 * lam * c ^ 2 * q ^ 2 + 4 * lam ^ 2 * c ^ 2 * q ^ 2 / n))
        * ∫⁻ Ws, ENNReal.ofReal ((‖Y Ws‖ ^ 2) ^ lam) ∂matsLaw L n := by
  set Ψ : Blk n → (Idx L n → ℝ) → ℝ≥0∞ := fun b ω =>
    ENNReal.ofReal ((‖Y ω + c • mop b (W ω)‖ ^ 2) ^ lam) with hΨ
  have hΨm : Measurable (Function.uncurry Ψ) := by
    have hy : ∀ i, Measurable fun p : Blk n × (Idx L n → ℝ) => Y p.2 i := fun i =>
      (measurable_coord hYm i).comp measurable_snd
    have hw : ∀ j, Measurable fun p : Blk n × (Idx L n → ℝ) => W p.2 j := fun j =>
      (measurable_coord hWm j).comp measurable_snd
    simp only [hΨ, norm_sq_add_mop]
    change Measurable fun p : Blk n × (Idx L n → ℝ) => ENNReal.ofReal (( ∑ i, (Y p.2 i + c * ∑ j, p.1 i j * (W p.2 j / Real.sqrt n)) ^ 2) ^ lam)
    refine ENNReal.measurable_ofReal.comp (Measurable.pow_const (Finset.measurable_sum _ fun i _ => ?_) _)
    refine ((hy i).add (measurable_const.mul (Finset.measurable_sum _ fun j _ => ?_))).pow_const 2
    have hb : Measurable fun p : Blk n × (Idx L n → ℝ) => p.1 i j :=
      (measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_fst)
    exact hb.mul ((hw j).div_const _)
  have hYp : ∀ Ws, Y (past k Ws) = Y Ws := fun Ws => (hYd Ws _ fun p hp => by simp [past, hp]).symm
  have hWp : ∀ Ws, W (past k Ws) = W Ws := fun Ws => (hWd Ws _ fun p hp => by simp [past, hp]).symm
  have hdet : ∀ Ws, ENNReal.ofReal ((‖Y Ws + c • zop Ws k (W Ws)‖ ^ 2) ^ lam)
      = Ψ (blk Ws ⟨k, hk⟩) (past k Ws) := by
    intro Ws
    simp only [hΨ, hYp, hWp, zop_of_lt Ws hk]
  simp_rw [hdet]
  rw [lintegral_indep_split (X := fun Ws => blk Ws ⟨k, hk⟩) (Y := past k)
    (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => measurable_pi_apply _) (measurable_past k)
    (indep_blk_past ⟨k, hk⟩) hΨm, law_blk]
  calc ∫⁻ ω', ∫⁻ b, Ψ b ω' ∂νb n ∂(matsLaw L n).map (past k)
      ≤ ∫⁻ ω', ENNReal.ofReal (Real.exp (2 * lam * c ^ 2 * q ^ 2 + 4 * lam ^ 2 * c ^ 2 * q ^ 2 / n))
          * ENNReal.ofReal ((‖Y ω'‖ ^ 2) ^ lam) ∂(matsLaw L n).map (past k) := by
        refine lintegral_mono fun ω' => (step_bound hn hlam hdom (Y ω') (W ω') (hW ω')).trans ?_
        rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, mul_comm]
    _ = ENNReal.ofReal (Real.exp (2 * lam * c ^ 2 * q ^ 2 + 4 * lam ^ 2 * c ^ 2 * q ^ 2 / n))
          * ∫⁻ ω', ENNReal.ofReal ((‖Y ω'‖ ^ 2) ^ lam) ∂(matsLaw L n).map (past k) :=
        lintegral_const_mul' _ _ ENNReal.ofReal_ne_top
    _ = _ := by
        rw [lintegral_map (by
          refine ENNReal.measurable_ofReal.comp (Measurable.pow_const ?_ _)
          exact (continuous_norm.measurable.comp hYm).pow_const 2) (measurable_past k)]
        simp_rw [hYp]

end Fubini

section Iter

variable {L n : ℕ}

/-- The recursion operator A_k = 1 + c (Z_k/√n) Q_k. -/
abbrev Amat (c : ℝ) (Q : ℕ → (Idx L n → ℝ) → (E n →L[ℝ] E n)) (Ws : Idx L n → ℝ) (k : ℕ) : E n →L[ℝ] E n :=
  1 + c • (zop Ws k ∘L Q k Ws)

/-- The state y_m = A_(m-1) ⋯ A_l y. -/
def st (c : ℝ) (Q : ℕ → (Idx L n → ℝ) → (E n →L[ℝ] E n)) (Ws : Idx L n → ℝ) (l : ℕ) (y : E n) (m : ℕ) : E n :=
  HDepth.phi (Amat c Q Ws) m l y

lemma st_self (c : ℝ) (Q : ℕ → (Idx L n → ℝ) → (E n →L[ℝ] E n)) (Ws : Idx L n → ℝ) (l : ℕ) (y : E n) :
    st c Q Ws l y l = y := by
  simp [st, HDepth.phi_self]

lemma st_succ (c : ℝ) (Q : ℕ → (Idx L n → ℝ) → (E n →L[ℝ] E n)) (Ws : Idx L n → ℝ) {l m : ℕ} (y : E n)
    (h : l ≤ m) :
    st c Q Ws l y (m + 1) = st c Q Ws l y m + c • zop Ws m (Q m Ws (st c Q Ws l y m)) := by
  simp [st, HDepth.phi_succ _ h]

/-- Applying a measurable family of operators to a measurable family of vectors is measurable. -/
lemma measurable_clm_apply {α : Type*} [MeasurableSpace α] {T : α → E n →L[ℝ] E n} {V : α → E n}
    (hT : Measurable T) (hV : Measurable V) : Measurable fun a => T a (V a) := by
  have h : ∀ a, T a (V a) = ∑ j, V a j • T a (EuclideanSpace.single j 1) := by
    intro a
    conv_lhs => rw [← (EuclideanSpace.basisFun (Fin n) ℝ).sum_repr (V a)]
    simp [map_sum]
  simp_rw [h]
  exact Finset.measurable_sum _ fun j _ => (measurable_coord hV j).smul (hT.apply_continuousLinearMap _)

lemma measurable_zop_apply {α : Type*} [MeasurableSpace α] {Z : α → Idx L n → ℝ} {V : α → E n} {m : ℕ}
    (hZ : Measurable Z) (hm : m < L) (hV : Measurable V) : Measurable fun a => zop (Z a) m (V a) := by
  refine measurable_of_coord fun i => ?_
  simp only [zop_of_lt _ hm, mop_apply]
  refine Finset.measurable_sum _ fun j _ => ?_
  have hb : Measurable fun a => blk (Z a) ⟨m, hm⟩ i j := (measurable_pi_apply ((⟨m, hm⟩ : Fin L), i, j)).comp hZ
  exact hb.mul ((measurable_coord hV j).div_const _)

variable {c : ℝ} {Q : ℕ → (Idx L n → ℝ) → (E n →L[ℝ] E n)}

/-- The state is measurable and reads only the blocks before m. -/
lemma st_meas_det (hQm : ∀ k, Measurable (Q k)) (hQc : Causal Q) (l : ℕ) (y : E n) :
    ∀ m, l ≤ m → m ≤ L → Measurable (fun Ws => st c Q Ws l y m) ∧ Det m (fun Ws => st c Q Ws l y m) := by
  intro m hlm
  induction m, hlm using Nat.le_induction with
  | base =>
    intro _
    simp only [st_self]
    exact ⟨measurable_const, fun _ _ _ => rfl⟩
  | succ m hlm ih =>
    intro hmL
    obtain ⟨hm1, hm2⟩ := ih (by omega)
    have hmL' : m < L := by omega
    simp only [st_succ c Q _ y hlm]
    refine ⟨hm1.add ((measurable_zop_apply measurable_id hmL'
      (measurable_clm_apply (hQm m) hm1)).const_smul c), fun Ws Ws' h => ?_⟩
    have hs := hm2 Ws Ws' fun p hp => h p (by omega)
    have hq := hQc m Ws Ws' fun p hp => h p (by omega)
    have hz := zop_congr (Ws := Ws) (Ws' := Ws') hmL' fun p hp => h p (by omega)
    simp only [hs, hq, hz]

/-- Moment recursion: E‖y_m‖^(2λ) ≤ exp(2λc²q² + 4λ²c²q²/n)^(m-l) ‖y‖^(2λ). -/
lemma moment_iter (hn : 0 < n) {q lam : ℝ} (hlam : 0 < lam) (hdom : 4 * lam * c ^ 2 * q ^ 2 ≤ n)
    (hQm : ∀ k, Measurable (Q k)) (hQc : Causal Q) (hQb : ∀ k Ws, ‖Q k Ws‖ ≤ q) (l : ℕ) (y : E n) :
    ∀ m, l ≤ m → m ≤ L →
      ∫⁻ Ws, ENNReal.ofReal ((‖st c Q Ws l y m‖ ^ 2) ^ lam) ∂matsLaw L n
        ≤ ENNReal.ofReal (Real.exp (2 * lam * c ^ 2 * q ^ 2 + 4 * lam ^ 2 * c ^ 2 * q ^ 2 / n)) ^ (m - l)
          * ENNReal.ofReal ((‖y‖ ^ 2) ^ lam) := by
  intro m hlm
  induction m, hlm using Nat.le_induction with
  | base =>
    intro _
    simp [st_self]
  | succ m hlm ih =>
    intro hmL
    obtain ⟨hm1, hm2⟩ := st_meas_det (c := c) hQm hQc l y m hlm (by omega)
    have hmL' : m < L := by omega
    have hW : ∀ Ws, ‖Q m Ws (st c Q Ws l y m)‖ ≤ q * ‖st c Q Ws l y m‖ := fun Ws =>
      ((Q m Ws).le_opNorm _).trans (mul_le_mul_of_nonneg_right (hQb m Ws) (norm_nonneg _))
    have hWd : Det m fun Ws => Q m Ws (st c Q Ws l y m) := fun Ws Ws' h => by
      simp only [hQc m Ws Ws' h, hm2 Ws Ws' h]
    have h := fubini_step hn hmL' hlam hdom hm1 (measurable_clm_apply (hQm m) hm1) hm2 hWd hW
    simp only [st_succ c Q _ y hlm]
    calc _ ≤ _ := h
      _ ≤ _ := mul_le_mul_right (ih (by omega)) _
      _ = _ := by
        rw [show m + 1 - l = (m - l) + 1 by omega, pow_succ']
        ring

/-- A fixed direction y, ‖y‖ ≤ 1: P(‖y_j‖² > exp(2c₀²q² + s)) ≤ exp(4λ²c₀²q²/n - λs) for every λ in the domain. -/
lemma tail_fixed (hn : 0 < n) (hL : 0 < L) {c0 q s lam : ℝ} (hlam : 0 < lam)
    (hc : c = c0 / Real.sqrt L) (hdom : 4 * lam * c ^ 2 * q ^ 2 ≤ n)
    (hQm : ∀ k, Measurable (Q k)) (hQc : Causal Q) (hQb : ∀ k Ws, ‖Q k Ws‖ ≤ q) {l j : ℕ} (hlj : l ≤ j)
    (hjL : j ≤ L) (y : E n) (hy : ‖y‖ ≤ 1) :
    matsLaw L n {Ws | Real.exp (2 * c0 ^ 2 * q ^ 2 + s) < ‖st c Q Ws l y j‖ ^ 2}
      ≤ ENNReal.ofReal (Real.exp (4 * lam ^ 2 * c0 ^ 2 * q ^ 2 / n - lam * s)) := by
  have hnr : (0 : ℝ) < n := by exact_mod_cast hn
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  have hc2 : L * c ^ 2 = c0 ^ 2 := by
    rw [hc, div_pow, Real.sq_sqrt hLr.le]
    field_simp
  set κ : ℝ := 2 * lam * c ^ 2 * q ^ 2 + 4 * lam ^ 2 * c ^ 2 * q ^ 2 / n with hκ
  have hκ0 : 0 ≤ κ := by positivity
  have hLκ : L * κ = 2 * lam * c0 ^ 2 * q ^ 2 + 4 * lam ^ 2 * c0 ^ 2 * q ^ 2 / n := by
    rw [hκ, ← hc2]
    ring
  have hI : ∫⁻ Ws, ENNReal.ofReal ((‖st c Q Ws l y j‖ ^ 2) ^ lam) ∂matsLaw L n
      ≤ ENNReal.ofReal (Real.exp (2 * lam * c0 ^ 2 * q ^ 2 + 4 * lam ^ 2 * c0 ^ 2 * q ^ 2 / n)) := by
    refine (moment_iter hn hlam hdom hQm hQc hQb l y j hlj hjL).trans ?_
    rw [← ENNReal.ofReal_pow (Real.exp_pos _).le, ← ENNReal.ofReal_mul (by positivity), ← hLκ,
      Real.exp_nat_mul]
    refine ENNReal.ofReal_le_ofReal ?_
    have h1 : 1 ≤ Real.exp κ := Real.one_le_exp hκ0
    have h2 : Real.exp κ ^ (j - l) ≤ Real.exp κ ^ L := pow_le_pow_right₀ h1 (by omega)
    have h3 : (‖y‖ ^ 2) ^ lam ≤ 1 :=
      Real.rpow_le_one (by positivity) (pow_le_one₀ (norm_nonneg _) hy) hlam.le
    calc Real.exp κ ^ (j - l) * (‖y‖ ^ 2) ^ lam ≤ Real.exp κ ^ L * 1 :=
          mul_le_mul h2 h3 (by positivity) (by positivity)
      _ = _ := mul_one _
  obtain ⟨hm1, -⟩ := st_meas_det (c := c) hQm hQc l y j hlj hjL
  have hf : AEMeasurable (fun Ws => ENNReal.ofReal ((‖st c Q Ws l y j‖ ^ 2) ^ lam)) (matsLaw L n) :=
    (ENNReal.measurable_ofReal.comp
      (Measurable.pow_const ((continuous_norm.measurable.comp hm1).pow_const 2) _)).aemeasurable
  set τ : ℝ := 2 * c0 ^ 2 * q ^ 2 + s with hτ
  have hmark := mul_meas_ge_le_lintegral₀ hf (ENNReal.ofReal (Real.exp (lam * τ)))
  have hsub : {Ws | Real.exp τ < ‖st c Q Ws l y j‖ ^ 2} ⊆
      {Ws | ENNReal.ofReal (Real.exp (lam * τ)) ≤ ENNReal.ofReal ((‖st c Q Ws l y j‖ ^ 2) ^ lam)} := by
    intro Ws hWs
    refine ENNReal.ofReal_le_ofReal ?_
    calc Real.exp (lam * τ) = Real.exp τ ^ lam := by rw [mul_comm, Real.exp_mul]
      _ ≤ _ := Real.rpow_le_rpow (Real.exp_pos _).le (le_of_lt hWs) hlam.le
  have hE := (mul_le_mul_right (measure_mono hsub) (ENNReal.ofReal (Real.exp (lam * τ)))).trans
    (hmark.trans hI)
  have h1 : ENNReal.ofReal (Real.exp (-(lam * τ))) * ENNReal.ofReal (Real.exp (lam * τ)) = 1 := by
    rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]
    simp
  calc matsLaw L n {Ws | Real.exp τ < ‖st c Q Ws l y j‖ ^ 2}
      = ENNReal.ofReal (Real.exp (-(lam * τ))) * (ENNReal.ofReal (Real.exp (lam * τ))
          * matsLaw L n {Ws | Real.exp τ < ‖st c Q Ws l y j‖ ^ 2}) := by
        rw [← mul_assoc, h1, one_mul]
    _ ≤ ENNReal.ofReal (Real.exp (-(lam * τ)))
          * ENNReal.ofReal (Real.exp (2 * lam * c0 ^ 2 * q ^ 2 + 4 * lam ^ 2 * c0 ^ 2 * q ^ 2 / n)) :=
        mul_le_mul_right hE _
    _ = _ := by
        rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]
        congr 2
        rw [hτ]
        ring

end Iter

section Main

variable {L n : ℕ}

/-- A net of the unit ball controls the operator norm: ‖M‖ ≤ 2 max_N ‖M y‖. -/
lemma opNorm_le_two_mul_net {N : Finset (E n)} (hcov : ∀ x : E n, ‖x‖ ≤ 1 → ∃ y ∈ N, ‖x - y‖ ≤ 1 / 2)
    (M : E n →L[ℝ] E n) {T : ℝ} (hT : 0 ≤ T) (h : ∀ y ∈ N, ‖M y‖ ≤ T) : ‖M‖ ≤ 2 * T := by
  have h1 : ‖M‖ ≤ T + ‖M‖ / 2 := by
    refine ContinuousLinearMap.opNorm_le_of_unit_norm (by positivity) fun x hx => ?_
    obtain ⟨y, hy, hxy⟩ := hcov x hx.le
    calc ‖M x‖ = ‖M y + M (x - y)‖ := by rw [map_sub, add_sub_cancel]
      _ ≤ ‖M y‖ + ‖M (x - y)‖ := norm_add_le _ _
      _ ≤ T + ‖M‖ / 2 := add_le_add (h y hy) (((M.le_opNorm _).trans
          (mul_le_mul_of_nonneg_left hxy (norm_nonneg _))).trans_eq (by ring))
  linarith

/-- With Q causal, measurable and bounded by q, the products Π_[l,j) (1 + c₀/√L · Z_k/√n Q_k) have
operator norm ≤ 2 exp(c₀²q² + s/2) simultaneously for all l ≤ j ≤ L, except with probability
(L+1)² 5^n exp(-n min(s²/16, Ls/8)/(c₀²q²)). -/
theorem init_suffix_bound (hn : 0 < n) (hL : 0 < L) {c0 q s : ℝ} (hc0 : 0 < c0) (hq : 0 < q)
    (hs : 0 ≤ s) (Q : ℕ → (Idx L n → ℝ) → (E n →L[ℝ] E n))
    (hQm : ∀ k, Measurable (Q k)) (hQc : Causal Q) (hQb : ∀ k Ws, ‖Q k Ws‖ ≤ q) :
    matsLaw L n {Ws | ∃ l j : ℕ, l ≤ j ∧ j ≤ L ∧
        2 * Real.exp (c0 ^ 2 * q ^ 2 + s / 2) <
          ‖HDepth.phi (fun k => 1 + (c0 / Real.sqrt L) • (zop Ws k ∘L Q k Ws)) j l‖}
      ≤ ENNReal.ofReal ((L + 1) ^ 2 * 5 ^ n
          * Real.exp (-(n * min (s ^ 2 / 16) (L * s / 8)) / (c0 ^ 2 * q ^ 2))) := by
  have hnr : (0 : ℝ) < n := by exact_mod_cast hn
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  rcases hs.eq_or_lt with rfl | hspos
  · refine prob_le_one.trans ?_
    rw [← ENNReal.ofReal_one]
    refine ENNReal.ofReal_le_ofReal ?_
    have h1 : (1 : ℝ) ≤ (L + 1) ^ 2 * 5 ^ n :=
      one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) (one_le_pow₀ (by norm_num))
    simpa using h1
  set c : ℝ := c0 / Real.sqrt L with hc
  have hc2 : c ^ 2 = c0 ^ 2 / L := by rw [hc, div_pow, Real.sq_sqrt hLr.le]
  set D : ℝ := c0 ^ 2 * q ^ 2 with hD
  have hD0 : 0 < D := by positivity
  set mm : ℝ := min (s / 8) (L / 4) with hmm
  have hmm0 : 0 < mm := lt_min (by linarith) (by linarith)
  set lam : ℝ := n * mm / D with hlam_def
  have hlam : 0 < lam := by positivity
  have hdom : 4 * lam * c ^ 2 * q ^ 2 ≤ n := by
    have h1 : 4 * lam * c ^ 2 * q ^ 2 = 4 * n * mm / L := by
      rw [hlam_def, hc2, hD]
      field_simp
    rw [h1, div_le_iff₀ hLr]
    have : mm ≤ L / 4 := min_le_right _ _
    nlinarith
  set mn : ℝ := min (s ^ 2 / 16) (L * s / 8) with hmn
  have hmn_le : mn ≤ mm * s - 4 * mm ^ 2 := by
    rcases le_total (s / 8) (L / 4) with h | h
    · rw [hmm, min_eq_left h]
      have := min_le_left (s ^ 2 / 16) (L * s / 8)
      nlinarith
    · rw [hmm, min_eq_right h]
      have := min_le_right (s ^ 2 / 16) (L * s / 8)
      nlinarith
  have hexp : 4 * lam ^ 2 * c0 ^ 2 * q ^ 2 / n - lam * s ≤ -(n * mn) / D := by
    have h1 : 4 * lam ^ 2 * c0 ^ 2 * q ^ 2 / n - lam * s = n * (4 * mm ^ 2 - mm * s) / D := by
      rw [hlam_def, hD]
      field_simp
    rw [h1, div_le_div_iff_of_pos_right hD0]
    nlinarith
  obtain ⟨N, hN1, hcov, hcard⟩ := Programs.Stab.exists_net (n := n) (ε := 1 / 2) (by norm_num)
  have hcard5 : (N.card : ℝ) ≤ 5 ^ n := by
    have : (1 + 2 / (1 / 2 : ℝ)) = 5 := by norm_num
    rwa [this] at hcard
  set P : Finset (ℕ × ℕ) := ((Finset.range (L + 1)) ×ˢ (Finset.range (L + 1))).filter (fun p => p.1 ≤ p.2)
    with hP
  have hPcard : (P.card : ℝ) ≤ (L + 1) ^ 2 := by
    have : P.card ≤ (L + 1) * (L + 1) :=
      (Finset.card_filter_le _ _).trans (by simp)
    exact_mod_cast this.trans_eq (by ring)
  set T : ℝ := Real.exp (c0 ^ 2 * q ^ 2 + s / 2) with hT
  have hTT : T * T = Real.exp (2 * c0 ^ 2 * q ^ 2 + s) := by
    rw [hT, ← Real.exp_add]
    congr 1
    ring
  have hsub : {Ws : Idx L n → ℝ | ∃ l j : ℕ, l ≤ j ∧ j ≤ L ∧
        2 * T < ‖HDepth.phi (fun k => 1 + (c0 / Real.sqrt L) • (zop Ws k ∘L Q k Ws)) j l‖}
      ⊆ ⋃ p ∈ P, ⋃ y ∈ N, {Ws | Real.exp (2 * c0 ^ 2 * q ^ 2 + s) < ‖st c Q Ws p.1 y p.2‖ ^ 2} := by
    rintro Ws ⟨l, j, hlj, hjL, hlt⟩
    by_contra hcon
    simp only [Set.mem_iUnion, Set.mem_ofPred_eq, not_exists, not_lt] at hcon
    have hlP : (l, j) ∈ P := by
      simp only [hP, Finset.mem_filter, Finset.mem_product, Finset.mem_range]
      omega
    have hy : ∀ y ∈ N, ‖(HDepth.phi (fun k => 1 + (c0 / Real.sqrt L) • (zop Ws k ∘L Q k Ws)) j l) y‖ ≤ T := by
      intro y hy
      have h1 : ‖st c Q Ws l y j‖ ^ 2 ≤ Real.exp (2 * c0 ^ 2 * q ^ 2 + s) := hcon (l, j) hlP y hy
      have hT0 : 0 ≤ T := (Real.exp_pos _).le
      by_contra hh
      push Not at hh
      have hh' : T < ‖st c Q Ws l y j‖ := hh
      nlinarith [norm_nonneg (st c Q Ws l y j)]
    have := opNorm_le_two_mul_net hcov _ (Real.exp_pos _).le hy
    linarith
  set Ee : ℝ := Real.exp (-(n * mn) / D) with hEe
  have hEe0 : 0 ≤ Ee := (Real.exp_pos _).le
  have hone : ∀ p ∈ P, ∀ y ∈ N,
      matsLaw L n {Ws | Real.exp (2 * c0 ^ 2 * q ^ 2 + s) < ‖st c Q Ws p.1 y p.2‖ ^ 2}
        ≤ ENNReal.ofReal Ee := by
    intro p hp y hy
    obtain ⟨hp1, hlj⟩ := Finset.mem_filter.1 hp
    have hjL : p.2 ≤ L := Nat.lt_succ_iff.1 (Finset.mem_range.1 (Finset.mem_product.1 hp1).2)
    exact (tail_fixed hn hL hlam hc hdom hQm hQc hQb hlj hjL y (hN1 y hy)).trans
      (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 hexp))
  calc matsLaw L n {Ws | ∃ l j : ℕ, l ≤ j ∧ j ≤ L ∧
        2 * T < ‖HDepth.phi (fun k => 1 + (c0 / Real.sqrt L) • (zop Ws k ∘L Q k Ws)) j l‖}
      ≤ matsLaw L n (⋃ p ∈ P, ⋃ y ∈ N, {Ws | Real.exp (2 * c0 ^ 2 * q ^ 2 + s) < ‖st c Q Ws p.1 y p.2‖ ^ 2}) :=
        measure_mono hsub
    _ ≤ ∑ p ∈ P, matsLaw L n (⋃ y ∈ N, {Ws | Real.exp (2 * c0 ^ 2 * q ^ 2 + s) < ‖st c Q Ws p.1 y p.2‖ ^ 2}) :=
        measure_biUnion_finset_le _ _
    _ ≤ ∑ p ∈ P, ∑ y ∈ N, ENNReal.ofReal Ee :=
        Finset.sum_le_sum fun p hp => (measure_biUnion_finset_le _ _).trans
          (Finset.sum_le_sum fun y hy => hone p hp y hy)
    _ = ENNReal.ofReal ((P.card : ℝ) * N.card * Ee) := by
        rw [Finset.sum_const, Finset.sum_const, nsmul_eq_mul, nsmul_eq_mul, ← mul_assoc,
          ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_natCast,
          ENNReal.ofReal_natCast]
    _ ≤ _ := by
        refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right ?_ hEe0)
        exact mul_le_mul hPcard hcard5 (Nat.cast_nonneg _) (by positivity)

end Main

section Bridge

open scoped Matrix
open TensorEngine.Programs.PreNorm
open TensorEngine.Programs.ResNet (nrm nrm_nonneg nrm_smul Bounds ms_nonneg')

/-- Block k as a matrix (0 outside). -/
def wBlk {M n : ℕ} (Ws : Idx M n → ℝ) (k : ℕ) : Fin n → Fin n → ℝ :=
  if h : k < M then blk Ws ⟨k, h⟩ else fun _ _ => 0

/-- The Jacobian of the executed norm backward at x: (γ/r) δ_ij - γ x_i x_j / (n r³). -/
def vmat {n : ℕ} (ε γ : ℝ) (x : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => γ / rr ε x * (if i = j then 1 else 0) - γ / (n * rr ε x ^ 3) * (x i * x j)

/-- The activation derivative at the branch input, as a diagonal matrix. -/
def dmat {n : ℕ} (dact : ℝ → ℝ) (ε γ : ℝ) (x : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.diagonal fun i => dact (nz ε γ x i)

lemma vmat_mulVec {n : ℕ} (ε γ : ℝ) (x g : Fin n → ℝ) :
    Matrix.mulVec (vmat ε γ x) g = Ops.rmsnormGainVjp ε (fun _ => γ) g x := by
  funext i
  rw [vjp_apply]
  have h1 : ∑ j, (γ / rr ε x * (if i = j then 1 else 0)) * g j = γ / rr ε x * g i := by
    simp
  have h2 : ∑ j, (γ / (n * rr ε x ^ 3) * (x i * x j)) * g j
      = γ / (n * rr ε x ^ 3) * x i * ∑ j, g j * x j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp only [Matrix.mulVec, dotProduct, vmat, Matrix.of_apply, sub_mul, Finset.sum_sub_distrib]
  rw [h1, h2]
  ring

variable {act dact dl : ℝ → ℝ} {ε γ c : ℝ} {L n : ℕ}

/-- The executed backward step is a matrix: δ_l = (1 + c V_l D_l W_lᵀ/√n) δ_(l+1). -/
lemma netDk_succ_eq (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) (k : ℕ) :
    netDk act dact dl ε γ c L W u v (k + 1)
      = Matrix.mulVec (1 + c • (vmat ε γ (netX act ε γ c W u (L - (k + 1)))
          * dmat dact ε γ (netX act ε γ c W u (L - (k + 1))) * (wmat (W (L - (k + 1))))ᵀ))
          (netDk act dact dl ε γ c L W u v k) := by
  set x := netX act ε γ c W u (L - (k + 1)) with hx
  set δ := netDk act dact dl ε γ c L W u v k with hδ
  have hg : branchGrad dact ε γ c (W (L - (k + 1))) x δ
      = c • Matrix.mulVec (dmat dact ε γ x) (Matrix.mulVec (wmat (W (L - (k + 1))))ᵀ δ) := by
    funext j
    simp only [branchGrad, dmat, wmat, Matrix.mulVec, dotProduct,
      Matrix.transpose_apply, Matrix.of_apply, Pi.smul_apply, smul_eq_mul, Ops.linearT_apply]
    rw [Finset.sum_mul]
    simp only [Matrix.diagonal_apply, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
    rw [mul_assoc]
    congr 2
    exact Finset.sum_congr rfl fun i _ => by ring
  funext i
  have e : netDk act dact dl ε γ c L W u v (k + 1) i = δ i + Ops.rmsnormGainVjp ε (fun _ => γ)
      (branchGrad dact ε γ c (W (L - (k + 1))) x δ) x i := rfl
  have e2 : Matrix.mulVec (1 + c • (vmat ε γ x * dmat dact ε γ x * (wmat (W (L - (k + 1))))ᵀ)) δ
      = δ + c • Matrix.mulVec (vmat ε γ x) (Matrix.mulVec (dmat dact ε γ x)
          (Matrix.mulVec (wmat (W (L - (k + 1))))ᵀ δ)) := by
    rw [Matrix.add_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec, ← Matrix.mulVec_mulVec,
      ← Matrix.mulVec_mulVec]
  rw [e, hg, ← vmat_mulVec, Matrix.mulVec_smul, e2]
  rfl

lemma adjoint_toEuclideanCLM (A : Matrix (Fin n) (Fin n) ℝ) :
    ContinuousLinearMap.adjoint (Matrix.toEuclideanCLM (𝕜 := ℝ) A) = Matrix.toEuclideanCLM (𝕜 := ℝ) Aᵀ := by
  rw [← ContinuousLinearMap.star_eq_adjoint, ← map_star, Matrix.star_eq_conjTranspose,
    Matrix.conjTranspose_eq_transpose_of_trivial]

lemma norm_adjoint_eq (T : E n →L[ℝ] E n) : ‖ContinuousLinearMap.adjoint T‖ = ‖T‖ := by
  exact ContinuousLinearMap.adjoint.norm_map T

/-- The product A_(m-1) ⋯ A_l peels off its first factor from the right too. -/
lemma phi_split (A : ℕ → E n →L[ℝ] E n) {m j : ℕ} (h : j < m) :
    HDepth.phi A m j = HDepth.phi A m (j + 1) * A j := by
  induction m, h using Nat.le_induction with
  | base => simp [HDepth.phi_succ A (le_refl j), HDepth.phi_self]
  | succ m hjm ih =>
    rw [HDepth.phi_succ A (by omega : j ≤ m), ih, HDepth.phi_succ A (by omega : j + 1 ≤ m), mul_assoc]

lemma phi_congr {A B : ℕ → E n →L[ℝ] E n} (j : ℕ) :
    ∀ m, (∀ i < m, A i = B i) → HDepth.phi A m j = HDepth.phi B m j := by
  intro m
  induction m with
  | zero => intro _; simp [HDepth.phi]
  | succ m ih =>
    intro h
    by_cases hj : j ≤ m
    · rw [HDepth.phi_succ A hj, HDepth.phi_succ B hj, h m (by omega), ih fun i hi => h i (by omega)]
    · simp [HDepth.phi, hj]

lemma vmat_transpose (ε γ : ℝ) (x : Fin n → ℝ) : (vmat ε γ x)ᵀ = vmat ε γ x := by
  ext i j
  simp only [vmat, Matrix.transpose_apply, Matrix.of_apply]
  simp only [eq_comm (a := j), mul_comm (x j)]

lemma dmat_transpose (dact : ℝ → ℝ) (ε γ : ℝ) (x : Fin n → ℝ) : (dmat dact ε γ x)ᵀ = dmat dact ε γ x :=
  Matrix.diagonal_transpose _

/-- The transposed recursion matrix A_l = 1 + c (W_l/√n) D_l V_l (so δ_l = A_lᵀ δ_(l+1)). -/
def amat (dact : ℝ → ℝ) (ε γ c : ℝ) (W : Fin n → Fin n → ℝ) (x : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  1 + c • (wmat W * (dmat dact ε γ x * vmat ε γ x))

lemma amat_transpose (dact : ℝ → ℝ) (ε γ c : ℝ) (W : Fin n → Fin n → ℝ) (x : Fin n → ℝ) :
    (amat dact ε γ c W x)ᵀ = 1 + c • (vmat ε γ x * dmat dact ε γ x * (wmat W)ᵀ) := by
  simp only [amat, Matrix.transpose_add, Matrix.transpose_one, Matrix.transpose_smul, Matrix.transpose_mul,
    vmat_transpose, dmat_transpose, Matrix.mul_assoc]

section Explicit

variable (act dact dl ε γ c L) (u v : Fin n → ℝ)

/-- The recursion operators along the executed stream. -/
def atrue (Ws : Idx L n → ℝ) (m : ℕ) : E n →L[ℝ] E n :=
  Matrix.toEuclideanCLM (𝕜 := ℝ)
    (amat dact ε γ c (wBlk Ws m) (netX act ε γ c (wBlk Ws) u m))

/-- The backward signal δ_(L-k) as a vector of ℓ²(Fin n). -/
def dk (Ws : Idx L n → ℝ) (k : ℕ) : E n :=
  WithLp.toLp 2 (netDk act dact dl ε γ c L (wBlk Ws) u v k)

lemma dk_succ (Ws : Idx L n → ℝ) (k : ℕ) :
    dk act dact dl ε γ c L u v Ws (k + 1)
      = ContinuousLinearMap.adjoint (atrue act dact ε γ c L u Ws (L - (k + 1)))
          (dk act dact dl ε γ c L u v Ws k) := by
  rw [atrue, adjoint_toEuclideanCLM, amat_transpose]
  simp only [dk]
  rw [Matrix.toEuclideanCLM_toLp, netDk_succ_eq]

/-- The backward signal is the adjoint suffix product applied to δ_L. -/
lemma dk_eq (Ws : Idx L n → ℝ) :
    ∀ k, k ≤ L → dk act dact dl ε γ c L u v Ws k
      = ContinuousLinearMap.adjoint (HDepth.phi (atrue act dact ε γ c L u Ws) L (L - k))
          (dk act dact dl ε γ c L u v Ws 0) := by
  intro k
  induction k with
  | zero =>
    intro _
    rw [Nat.sub_zero, HDepth.phi_self, ← ContinuousLinearMap.star_eq_adjoint, star_one]
    rfl
  | succ k ih =>
    intro hk
    have hl : L - (k + 1) < L := by omega
    rw [dk_succ, ih (by omega), phi_split _ (show L - (k + 1) < L by omega),
      show L - (k + 1) + 1 = L - k by omega, ContinuousLinearMap.mul_def, ContinuousLinearMap.adjoint_comp]
    rfl

end Explicit

variable (u v : Fin n → ℝ)

lemma wBlk_congr {Ws Ws' : Idx L n → ℝ} (m : ℕ) (h : ∀ p : Idx L n, (p.1 : ℕ) = m → Ws p = Ws' p) :
    wBlk Ws m = wBlk Ws' m := by
  unfold wBlk
  split_ifs with hm
  · funext i j
    exact h (⟨m, hm⟩, i, j) rfl
  · rfl

/-- The executed stream x_m reads only the blocks before m. -/
lemma netX_det (m : ℕ) : Det m fun Ws : Idx L n → ℝ => netX act ε γ c (wBlk Ws) u m := by
  induction m with
  | zero => exact fun _ _ _ => rfl
  | succ m ih =>
    intro Ws Ws' h
    show blockMap act ε γ c (wBlk Ws m) (netX act ε γ c (wBlk Ws) u m)
      = blockMap act ε γ c (wBlk Ws' m) (netX act ε γ c (wBlk Ws') u m)
    rw [wBlk_congr m fun p hp => h p (by omega)]
    congr 1
    exact ih Ws Ws' fun p hp => h p (by omega)

lemma measurable_rr {α : Type*} [MeasurableSpace α] {x : α → Fin n → ℝ}
    (hx : ∀ i, Measurable fun a => x a i) : Measurable fun a => rr ε (x a) := by
  unfold rr Stab.ms
  exact (((Finset.measurable_sum _ fun i _ => (hx i).pow_const 2).div_const _).add_const ε).sqrt

lemma measurable_nz {α : Type*} [MeasurableSpace α] {x : α → Fin n → ℝ}
    (hx : ∀ i, Measurable fun a => x a i) (j : Fin n) : Measurable fun a => nz ε γ (x a) j := by
  simp only [nz_apply]
  exact (measurable_const.div (measurable_rr hx)).mul (hx j)

lemma measurable_wBlk (m : ℕ) (i j : Fin n) : Measurable fun Ws : Idx L n → ℝ => wBlk Ws m i j := by
  unfold wBlk
  by_cases hm : m < L
  · simp only [hm, dite_true]
    exact (measurable_pi_apply ((⟨m, hm⟩ : Fin L), i, j))
  · simp only [hm, dite_false]
    exact measurable_const

/-- The executed stream is measurable in the weights (act is Lipschitz, hence continuous). -/
lemma netX_meas (hact : Measurable act) (m : ℕ) (i : Fin n) :
    Measurable fun Ws : Idx L n → ℝ => netX act ε γ c (wBlk Ws) u m i := by
  induction m generalizing i with
  | zero => exact measurable_const
  | succ m ih =>
    have e : ∀ Ws : Idx L n → ℝ, netX act ε γ c (wBlk Ws) u (m + 1) i
        = netX act ε γ c (wBlk Ws) u m i + c * ((∑ j, wBlk Ws m i j
            * act (nz ε γ (netX act ε γ c (wBlk Ws) u m) j)) * (1 / Real.sqrt n)) := fun Ws => by
      simp [netX, blockMap, Ops.residualAdd]
    simp_rw [e]
    refine (ih i).add (measurable_const.mul ((Finset.measurable_sum _ fun j _ => ?_).mul_const _))
    exact (measurable_wBlk m i j).mul (hact.comp (measurable_nz ih j))

/-- A matrix-valued map with continuous... : entries ↦ operator is continuous (finite dimension). -/
lemma continuous_toEuclideanCLM_of :
    Continuous fun f : Fin n → Fin n → ℝ => Matrix.toEuclideanCLM (𝕜 := ℝ) (Matrix.of f) := by
  let T : (Fin n → Fin n → ℝ) →ₗ[ℝ] (E n →L[ℝ] E n) :=
    { toFun := fun f => Matrix.toEuclideanCLM (𝕜 := ℝ) (Matrix.of f)
      map_add' := fun f g => by
        rw [← map_add]
        rfl
      map_smul' := fun r f => by
        rw [← map_smul]
        rfl }
  exact T.continuous_of_finiteDimensional

variable (ρ : ℝ)

/-- Q_m: the norm backward composed with the activation derivative at the stream x_m,
cut off where the stream's scale r(x_m) is below ρ. -/
def qop (act dact : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (u : Fin n → ℝ) (Ws : Idx L n → ℝ) (m : ℕ) : E n →L[ℝ] E n :=
  Matrix.toEuclideanCLM (𝕜 := ℝ) (Matrix.of fun i j =>
    if ρ ≤ rr ε (netX act ε γ c (wBlk Ws) u m) then
      (dmat dact ε γ (netX act ε γ c (wBlk Ws) u m) * vmat ε γ (netX act ε γ c (wBlk Ws) u m)) i j
    else 0)

lemma qop_causal : Causal (fun k Ws => qop ρ act dact ε γ c L u (n := n) Ws k) := by
  intro k Ws Ws' h
  simp only [qop, netX_det u k Ws Ws' h]

lemma qop_good {Ws : Idx L n → ℝ} {m : ℕ} (h : ρ ≤ rr ε (netX act ε γ c (wBlk Ws) u m)) :
    qop ρ act dact ε γ c L u Ws m = Matrix.toEuclideanCLM (𝕜 := ℝ)
      (dmat dact ε γ (netX act ε γ c (wBlk Ws) u m) * vmat ε γ (netX act ε γ c (wBlk Ws) u m)) := by
  have e : (Matrix.of fun i j => if ρ ≤ rr ε (netX act ε γ c (wBlk Ws) u m) then
      (dmat dact ε γ (netX act ε γ c (wBlk Ws) u m) * vmat ε γ (netX act ε γ c (wBlk Ws) u m)) i j else 0)
      = dmat dact ε γ (netX act ε γ c (wBlk Ws) u m) * vmat ε γ (netX act ε γ c (wBlk Ws) u m) := by
    ext i j
    simp only [Matrix.of_apply, h, ite_true]
  rw [qop, e]

lemma qop_meas (hact : Measurable act) (hdm : Measurable dact) (m : ℕ) :
    Measurable (qop ρ act dact ε γ c L u (n := n) · m) := by
  have hx := netX_meas (L := L) (c := c) (ε := ε) (γ := γ) u hact m
  refine continuous_toEuclideanCLM_of.measurable.comp (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_)
  simp only [Matrix.of_apply, dmat, vmat, Matrix.diagonal_mul]
  refine Measurable.ite (measurableSet_le measurable_const (measurable_rr hx)) ?_ measurable_const
  refine (hdm.comp (measurable_nz hx i)).mul ?_
  exact ((measurable_const.div (measurable_rr hx)).mul measurable_const).sub
    ((measurable_const.div ((measurable_const.mul ((measurable_rr hx).pow_const 3)))).mul ((hx i).mul (hx j)))

lemma norm_toLp_eq (hn : 0 < n) (w : Fin n → ℝ) : ‖(WithLp.toLp 2 w : E n)‖ = Real.sqrt n * nrm w := by
  have hnr : (0 : ℝ) < n := by exact_mod_cast hn
  rw [EuclideanSpace.norm_eq]
  simp only [Real.norm_eq_abs, sq_abs]
  unfold nrm Stab.ms
  rw [← Real.sqrt_mul hnr.le]
  congr 1
  field_simp

/-- On the ρ-event the truncated Q_m is the executed (norm backward ∘ activation derivative) operator
and has operator norm at most B_d (2|γ|/ρ). -/
lemma qop_bound {A Bd Bl : ℝ} (hb : Bounds act dact dl A Bd Bl) (hε : 0 ≤ ε) (hn : 0 < n) (hρ : 0 < ρ)
    (Ws : Idx L n → ℝ) (m : ℕ) : ‖qop ρ act dact ε γ c L u Ws m‖ ≤ Bd * (2 * |γ| / ρ) := by
  have hq0 : 0 ≤ Bd * (2 * |γ| / ρ) := mul_nonneg hb.hBd (by positivity)
  by_cases h : ρ ≤ rr ε (netX act ε γ c (wBlk Ws) u m)
  · rw [qop_good u ρ h]
    refine ContinuousLinearMap.opNorm_le_bound _ hq0 fun z => ?_
    set x := netX act ε γ c (wBlk Ws) u m with hx
    have e : ∀ w : Fin n → ℝ, Matrix.toEuclideanCLM (𝕜 := ℝ) (dmat dact ε γ x * vmat ε γ x) (WithLp.toLp 2 w)
        = WithLp.toLp 2 (fun i => dact (nz ε γ x i) * Ops.rmsnormGainVjp ε (fun _ => γ) w x i) := by
      intro w
      rw [Matrix.toEuclideanCLM_toLp, ← Matrix.mulVec_mulVec, vmat_mulVec, dmat]
      exact congrArg _ (funext fun i => Matrix.mulVec_diagonal _ _ i)
    obtain ⟨w, rfl⟩ : ∃ w : Fin n → ℝ, z = WithLp.toLp 2 w := ⟨WithLp.ofLp z, rfl⟩
    rw [e, norm_toLp_eq hn, norm_toLp_eq hn]
    have h1 := nrm_vjp_le_rho hε hρ γ w x h
    have h2 : nrm (fun i => dact (nz ε γ x i) * Ops.rmsnormGainVjp ε (fun _ => γ) w x i)
        ≤ Bd * nrm (Ops.rmsnormGainVjp ε (fun _ => γ) w x) :=
      ResNet.nrm_le_mul hb.hBd _ _ fun i => by
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_right (hb.bdd _) (abs_nonneg _)
    calc Real.sqrt n * nrm (fun i => dact (nz ε γ x i) * Ops.rmsnormGainVjp ε (fun _ => γ) w x i)
        ≤ Real.sqrt n * (Bd * (2 * |γ| / ρ * nrm w)) :=
          mul_le_mul_of_nonneg_left (h2.trans (mul_le_mul_of_nonneg_left h1 hb.hBd)) (Real.sqrt_nonneg _)
      _ = Bd * (2 * |γ| / ρ) * (Real.sqrt n * nrm w) := by ring
  · have e : (Matrix.of fun i j => if ρ ≤ rr ε (netX act ε γ c (wBlk Ws) u m) then
        (dmat dact ε γ (netX act ε γ c (wBlk Ws) u m) * vmat ε γ (netX act ε γ c (wBlk Ws) u m)) i j else 0)
        = 0 := by
      ext i j
      simp only [Matrix.of_apply, h, ite_false, Matrix.zero_apply]
    rw [qop, e, map_zero, norm_zero]
    exact hq0

/-- On the ρ-event the cut-off recursion operator is the executed one. -/
lemma amat_eq {Ws : Idx L n → ℝ} {m : ℕ} (hm : m < L)
    (h : ρ ≤ rr ε (netX act ε γ c (wBlk Ws) u m)) :
    Amat c (fun k Ws => qop ρ act dact ε γ c L u Ws k) Ws m = atrue act dact ε γ c L u Ws m := by
  have hz : zop Ws m = Matrix.toEuclideanCLM (𝕜 := ℝ) (wmat (wBlk Ws m)) := by
    rw [zop_of_lt Ws hm, mop]
    simp [wBlk, hm]
  simp only [Amat, atrue, amat, hz, qop_good u ρ h, map_add, map_one, map_smul, map_mul]
  rfl

lemma measurable_act {A Bd Bl : ℝ} (hb : Bounds act dact dl A Bd Bl) : Measurable act := by
  have : LipschitzWith A.toNNReal act := LipschitzWith.of_dist_le_mul fun x y => by
    simpa [Real.dist_eq, Real.coe_toNNReal _ hb.hA] using hb.lipA x y
  exact this.continuous.measurable

/-- The executed backward signal of the single-matrix pre-norm network is O(1) uniformly in L with high
probability at the engine's α = ½ branch scale c = c₀/√L: with q = B_d · 2|γ|/ρ, every δ_(L-k) has
root mean square at most 2 exp(c₀²q² + s/2) B_ℓ ‖v‖, except on the ρ-event (some stream x_l has r(x_l) < ρ)
and with probability (L+1)² 5^n exp(-n min(s²/16, Ls/8)/(c₀²q²)). -/
theorem netDk_init_bound {A Bd Bl : ℝ} (hε : 0 ≤ ε) (hb : Bounds act dact dl A Bd Bl) (hdm : Measurable dact)
    (hn : 0 < n) (hL : 0 < L) {c0 ρ s : ℝ} (hc0 : 0 < c0) (hρ : 0 < ρ) (hs : 0 ≤ s) :
    matsLaw L n {Ws | ∃ k ≤ L,
        2 * Real.exp (c0 ^ 2 * (Bd * (2 * |γ| / ρ)) ^ 2 + s / 2) * Bl * nrm v
          < nrm (netDk act dact dl ε γ (c0 / Real.sqrt L) L (wBlk Ws) u v k)}
      ≤ ENNReal.ofReal ((L + 1) ^ 2 * 5 ^ n * Real.exp (-(n * min (s ^ 2 / 16) (L * s / 8))
            / (c0 ^ 2 * (Bd * (2 * |γ| / ρ)) ^ 2)))
        + matsLaw L n {Ws | ∃ l < L, rr ε (netX act ε γ (c0 / Real.sqrt L) (wBlk Ws) u l) < ρ} := by
  set q : ℝ := Bd * (2 * |γ| / ρ) with hq
  have hq0 : 0 ≤ q := mul_nonneg hb.hBd (by positivity)
  rcases hq0.eq_or_lt with hq00 | hqpos
  · refine prob_le_one.trans (le_add_of_le_of_nonneg ?_ zero_le)
    rw [← hq00, ← ENNReal.ofReal_one]
    refine ENNReal.ofReal_le_ofReal ?_
    have h1 : (1 : ℝ) ≤ (L + 1) ^ 2 * 5 ^ n :=
      one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by have := hL; norm_cast; omega)) (one_le_pow₀ (by norm_num))
    simpa using h1
  set c : ℝ := c0 / Real.sqrt L with hc
  have hS := init_suffix_bound hn hL hc0 hqpos hs
    (fun k Ws => qop ρ act dact ε γ c L u Ws k)
    (fun k => qop_meas u ρ (measurable_act hb) hdm k) (qop_causal u ρ)
    (fun k Ws => qop_bound u ρ hb hε hn hρ Ws k)
  refine (measure_mono ?_).trans ((measure_union_le _ _).trans (add_le_add_left hS _))
  intro Ws hWs
  obtain ⟨k, hkL, hk⟩ := hWs
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_exists, not_and, not_lt] at hcon
  obtain ⟨hcS, hcT⟩ := hcon
  have hgood : ∀ l < L, ρ ≤ rr ε (netX act ε γ c (wBlk Ws) u l) := fun l hl => hcT l hl
  have hphi : HDepth.phi (atrue act dact ε γ c L u Ws) L (L - k)
      = HDepth.phi (Amat c (fun k Ws => qop ρ act dact ε γ c L u Ws k) Ws) L (L - k) :=
    phi_congr _ L fun i hi => (amat_eq u ρ hi (hgood i hi)).symm
  have hnorm : ‖HDepth.phi (Amat c (fun k Ws => qop ρ act dact ε γ c L u Ws k) Ws) L (L - k)‖
      ≤ 2 * Real.exp (c0 ^ 2 * q ^ 2 + s / 2) := hcS (L - k) L (by omega) le_rfl
  have h0 : nrm (netDk act dact dl ε γ c L (wBlk Ws) u v 0) ≤ Bl * nrm v := by
    have : netDk act dact dl ε γ c L (wBlk Ws) u v 0
        = fun i => dl (netOut act ε γ c L (wBlk Ws) u v) * v i := rfl
    rw [this, nrm_smul]
    exact mul_le_mul_of_nonneg_right (hb.bddl _) (nrm_nonneg v)
  have h1 : ‖dk act dact dl ε γ c L u v Ws k‖
      ≤ 2 * Real.exp (c0 ^ 2 * q ^ 2 + s / 2) * ‖dk act dact dl ε γ c L u v Ws 0‖ := by
    rw [dk_eq act dact dl ε γ c L u v Ws k hkL, hphi]
    have hop := ContinuousLinearMap.le_opNorm (ContinuousLinearMap.adjoint
      (HDepth.phi (Amat c (fun k Ws => qop ρ act dact ε γ c L u Ws k) Ws) L (L - k)))
      (dk act dact dl ε γ c L u v Ws 0)
    rw [norm_adjoint_eq] at hop
    exact hop.trans (mul_le_mul_of_nonneg_right hnorm (norm_nonneg _))
  simp only [dk, norm_toLp_eq hn] at h1
  have hsn : 0 < Real.sqrt n := Real.sqrt_pos.2 (by exact_mod_cast hn)
  have h2 : nrm (netDk act dact dl ε γ c L (wBlk Ws) u v k)
      ≤ 2 * Real.exp (c0 ^ 2 * q ^ 2 + s / 2) * (Bl * nrm v) := by
    have h3 : Real.sqrt n * nrm (netDk act dact dl ε γ c L (wBlk Ws) u v k)
        ≤ Real.sqrt n * (2 * Real.exp (c0 ^ 2 * q ^ 2 + s / 2) * (Bl * nrm v)) := by
      calc _ ≤ 2 * Real.exp (c0 ^ 2 * q ^ 2 + s / 2) * (Real.sqrt n * nrm (netDk act dact dl ε γ c L (wBlk Ws) u v 0)) := h1
        _ ≤ 2 * Real.exp (c0 ^ 2 * q ^ 2 + s / 2) * (Real.sqrt n * (Bl * nrm v)) := by
            gcongr
        _ = _ := by ring
    exact le_of_mul_le_mul_left h3 hsn
  linarith

end Bridge

end TensorEngine.DepthRay
