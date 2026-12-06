/- Gaussian facts for the SP network at initialisation: the kernel constants q, χ, β, K and their
   variance comparison (coupling χ(s) = E φ²(√s Z)), the moments E Z⁸ = 105 and E|Z| ≤ 1, Chebyshev for
   iid averages on `Measure.pi`, and the joint law of (A a, g) for a fixed vector a. -/
import Mathlib.Analysis.Calculus.Deriv.Polynomial
import TensorEngine.Proofs.LearningRateTransfer.Instance.OneStep.Moments
import TensorEngine.Proofs.LearningRateTransfer.SPNet.Regular
import TensorEngine.Proofs.GaussPi
import TensorEngine.Proofs.Rates.Gaussian

open MeasureTheory ProbabilityTheory Polynomial

noncomputable section

namespace TensorEngine.LearningRateTransfer.SPNet

variable {φ d : ℝ → ℝ}

open Instance (integrable_bounded)
open Rates (integral_sq_std integrable_sq_std abs_sqrt_sub_le)

/-! ### The constants -/

/-- First-layer second moment. -/
def q (φ : ℝ → ℝ) : ℝ := ∫ x, φ x ^ 2 ∂gaussianReal 0 1

/-- χ(s) = E φ(√s Z)². -/
def chi (φ : ℝ → ℝ) (s : ℝ) : ℝ := ∫ x, φ x ^ 2 ∂gaussianReal 0 s.toNNReal

/-- β(s) = E d(√s Z)². -/
def beta (d : ℝ → ℝ) (s : ℝ) : ℝ := ∫ x, d x ^ 2 ∂gaussianReal 0 s.toNNReal

/-- K_SP = χ + qβ. -/
def K (φ d : ℝ → ℝ) : ℝ := chi φ (q φ) + (q φ) * beta d (q φ)

/-- Lipschitz constant of s ↦ χ(s) + s β(s) at q. -/
def kerLip (φ : ℝ → ℝ) : ℝ := 2 / Real.sqrt (q φ) + 1 + 2 * Real.sqrt (q φ)

/-- The constant of the kernel LLN: 4 · 6 from the conditional average, 4 kerLip² from the input average. -/
def kernelProbConst (φ : ℝ → ℝ) : ℝ := 24 + 4 * (kerLip φ) ^ 2

lemma kernelProbConst_nonneg : 0 ≤ (kernelProbConst φ) := by
  unfold kernelProbConst
  positivity

lemma integrable_bounded_sq {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsFiniteMeasure μ]
    {f : Ω → ℝ} (hm : Measurable f) (hb : ∀ x, f x ^ 2 ≤ 1) :
    Integrable (fun x => f x ^ 2) μ :=
  integrable_bounded (hm.pow_const 2).aestronglyMeasurable fun x => by
    rw [abs_of_nonneg (sq_nonneg _)]
    exact hb x

/-- A non-degenerate centred Gaussian gives no mass to a countable set. -/
lemma gaussian_countable_null {v : NNReal} {S : Set ℝ} (hv : v ≠ 0) (hS : S.Countable) :
    gaussianReal 0 v S = 0 := by
  have := nullSingletonClass_gaussianReal (μ := 0) hv
  exact hS.measure_zero _

/-- A coordinate of a non-degenerate centred Gaussian vector avoids countable sets. -/
lemma pi_coord_countable_null {n : ℕ} {v : NNReal} {S : Set ℝ} (hv : v ≠ 0)
    (hS : S.Countable) (i : Fin n) :
    (Measure.pi fun _ : Fin n => gaussianReal 0 v) {y | y i ∈ S} = 0 := by
  change (Measure.pi fun _ : Fin n => gaussianReal 0 v) (Function.eval i ⁻¹' S) = 0
  rw [(measurePreserving_eval _ i).measure_preimage hS.measurableSet.nullMeasurableSet]
  exact gaussian_countable_null hv hS

lemma act_sq_integral_pos (hφ : Regular φ d) {v : NNReal} (hv : v ≠ 0) : 0 < ∫ x, φ x ^ 2 ∂gaussianReal 0 v := by
  rw [integral_pos_iff_support_of_nonneg (fun x => sq_nonneg _)
    (integrable_bounded_sq hφ.continuous.measurable hφ.sq_le_one)]
  have hs : Function.support (fun x => φ x ^ 2) = {x | φ x = 0}ᶜ := by
    ext x
    simp [Function.mem_support]
  rw [hs, measure_compl hφ.countable_zeros.measurableSet (measure_ne_top _ _), gaussian_countable_null hv hφ.countable_zeros]
  simp

theorem q_pos (hφ : Regular φ d) : 0 < (q φ) := act_sq_integral_pos hφ one_ne_zero

theorem chi_pos (hφ : Regular φ d) : 0 < chi φ (q φ) :=
  act_sq_integral_pos hφ (Real.toNNReal_pos.2 (q_pos hφ)).ne'

lemma beta_nonneg (s : ℝ) : 0 ≤ beta d s := integral_nonneg fun _ => sq_nonneg _

lemma beta_le_one (hφ : Regular φ d) (s : ℝ) : beta d s ≤ 1 := by
  calc beta d s ≤ ∫ _, (1 : ℝ) ∂gaussianReal 0 s.toNNReal :=
        integral_mono (integrable_bounded_sq hφ.continuous_d.measurable hφ.d_sq_le_one) (integrable_const 1) hφ.d_sq_le_one
    _ = 1 := by simp

lemma continuous_avg_of_bounded {f : ℝ → ℝ} (hc : Continuous f) (hb : ∀ x, |f x| ≤ 1) :
    Continuous fun s : ℝ => ∫ x, f x ∂gaussianReal 0 s.toNNReal :=
  (Limits.continuous_gaussAvg hc (C := 1) (p := 0) fun x => by linarith [hb x]).comp
    continuous_real_toNNReal

lemma continuous_chi (hφ : Regular φ d) : Continuous (chi φ) :=
  continuous_avg_of_bounded (hφ.continuous.pow 2) fun x => by
    rw [abs_of_nonneg (sq_nonneg _)]
    exact hφ.sq_le_one x

lemma continuous_beta (hφ : Regular φ d) : Continuous (beta d) :=
  continuous_avg_of_bounded (hφ.continuous_d.pow 2) fun x => by
    rw [abs_of_nonneg (sq_nonneg _)]
    exact hφ.d_sq_le_one x

theorem K_pos (hφ : Regular φ d) : 0 < (K φ d) := by
  unfold K
  have := mul_nonneg (q_pos hφ).le (beta_nonneg (d := d) (q φ))
  linarith [chi_pos hφ]

/-! ### Gaussian moments -/

lemma integral_abs_std_le_one : ∫ x, |x| ∂gaussianReal 0 1 ≤ 1 := by
  calc ∫ x, |x| ∂gaussianReal 0 1 ≤ ∫ x, (1 + x ^ 2) / 2 ∂gaussianReal 0 1 :=
        integral_mono (by simpa using Limits.integrable_abs_pow_gaussian 1 1)
          (((integrable_const 1).add integrable_sq_std).div_const 2) fun x => by
            nlinarith [sq_abs x, sq_nonneg (|x| - 1)]
    _ = 1 := by
        rw [integral_div, integral_add (integrable_const 1) integrable_sq_std, integral_sq_std]
        norm_num

/-- P_{k+1} = P_k' + X P_k, so that the k-th derivative of exp(t²/2) is P_k(t) exp(t²/2). -/
def mgfPoly : ℕ → ℝ[X]
  | 0 => 1
  | k + 1 => derivative (mgfPoly k) + X * mgfPoly k

lemma iteratedDeriv_exp_sq_half (k : ℕ) :
    iteratedDeriv k (fun t : ℝ => Real.exp (t ^ 2 / 2))
      = fun t => (mgfPoly k).eval t * Real.exp (t ^ 2 / 2) := by
  induction k with
  | zero => simp [mgfPoly]
  | succ k ih =>
    rw [iteratedDeriv_succ, ih]
    funext t
    have he : HasDerivAt (fun t : ℝ => Real.exp (t ^ 2 / 2)) (t * Real.exp (t ^ 2 / 2)) t := by
      have h := ((hasDerivAt_pow 2 t).div_const 2).exp
      convert h using 1
      ring
    rw [((mgfPoly k).hasDerivAt t |>.fun_mul he).deriv, mgfPoly]
    simp only [eval_add, eval_mul, eval_X]
    ring

/-- E Z⁸ = 105 for Z ~ N(0, 1) (the eighth derivative of the mgf at 0). -/
lemma integral_pow_eight_std : ∫ x, x ^ 8 ∂gaussianReal 0 1 = 105 := by
  have hm : ∫ x, x ^ 8 ∂gaussianReal 0 1 = iteratedDeriv 8 (mgf (fun x => x) (gaussianReal 0 1)) 0 := by
    rw [iteratedDeriv_mgf_zero] <;> simp
  rw [hm, mgf_fun_id_gaussianReal]
  simp only [zero_mul, zero_add, NNReal.coe_one, one_mul]
  rw [iteratedDeriv_exp_sq_half]
  simp [mgfPoly]
  norm_num

/-! ### The variance comparison -/

lemma integral_gaussian_sqrt {f : ℝ → ℝ} (hm : Measurable f) {s : ℝ} (hs : 0 ≤ s) :
    ∫ x, f x ∂gaussianReal 0 s.toNNReal = ∫ z, f (Real.sqrt s * z) ∂gaussianReal 0 1 := by
  rw [Limits.gaussianReal_eq_map_sqrt, integral_map (by fun_prop) hm.aestronglyMeasurable]
  simp [Real.coe_sqrt, Real.coe_toNNReal _ hs]

/-- Coupling N(0, s) and N(0, t) through one standard Gaussian: an L-Lipschitz f bounded by 1 changes its
    mean by at most L |√s − √t|. -/
lemma abs_integral_gaussian_sub_le {f : ℝ → ℝ} (hm : Measurable f) (hb : ∀ x, |f x| ≤ 1) {L : ℝ}
    (hL0 : 0 ≤ L) (hL : ∀ x y, |f x - f y| ≤ L * |x - y|) {s t : ℝ} (hs : 0 ≤ s) (ht : 0 ≤ t) :
    |∫ x, f x ∂gaussianReal 0 s.toNNReal - ∫ x, f x ∂gaussianReal 0 t.toNNReal|
      ≤ L * |Real.sqrt s - Real.sqrt t| := by
  have hint : ∀ r : ℝ, Integrable (fun z => f (r * z)) (gaussianReal 0 1) := fun r =>
    integrable_bounded (B := 1) (hm.comp (measurable_const_mul r)).aestronglyMeasurable fun z => hb _
  rw [integral_gaussian_sqrt hm hs, integral_gaussian_sqrt hm ht, ← integral_sub (hint _) (hint _)]
  have hc : 0 ≤ L * |Real.sqrt s - Real.sqrt t| := mul_nonneg hL0 (abs_nonneg _)
  calc |∫ z, f (Real.sqrt s * z) - f (Real.sqrt t * z) ∂gaussianReal 0 1|
      ≤ ∫ z, |f (Real.sqrt s * z) - f (Real.sqrt t * z)| ∂gaussianReal 0 1 :=
        abs_integral_le_integral_abs
    _ ≤ ∫ z, L * |Real.sqrt s - Real.sqrt t| * |z| ∂gaussianReal 0 1 := by
        refine integral_mono ((hint _).sub (hint _)).abs
          ((by simpa using Limits.integrable_abs_pow_gaussian 1 1 :
            Integrable (fun z : ℝ => |z|) (gaussianReal 0 1)).const_mul _) fun z => ?_
        refine (hL _ _).trans_eq ?_
        rw [← sub_mul, abs_mul, mul_assoc]
    _ = L * |Real.sqrt s - Real.sqrt t| * ∫ z, |z| ∂gaussianReal 0 1 := integral_const_mul _ _
    _ ≤ L * |Real.sqrt s - Real.sqrt t| := mul_le_of_le_one_right hc integral_abs_std_le_one

/-- |χ(s) + s β(s) − K| ≤ kerLip |s − q|. -/
theorem abs_mean_sub_K_le (hφ : Regular φ d) {s : ℝ} (hs : 0 ≤ s) : |chi φ s + s * beta d s - (K φ d)| ≤ (kerLip φ) * |s - (q φ)| := by
  have hq := q_pos hφ
  have hsq : 0 < Real.sqrt (q φ) := Real.sqrt_pos.2 hq
  have hroot := abs_sqrt_sub_le hs hq
  have hchi : |chi φ s - chi φ (q φ)| ≤ 2 * (|s - (q φ)| / Real.sqrt (q φ)) :=
    (abs_integral_gaussian_sub_le (hφ.continuous.measurable.pow_const 2)
      (fun x => by rw [abs_of_nonneg (sq_nonneg _)]; exact hφ.sq_le_one x)
      zero_le_two hφ.abs_act_sq_sub_le hs hq.le).trans (mul_le_mul_of_nonneg_left hroot zero_le_two)
  have hbeta : |beta d s - beta d (q φ)| ≤ 2 * (|s - (q φ)| / Real.sqrt (q φ)) :=
    (abs_integral_gaussian_sub_le (hφ.continuous_d.measurable.pow_const 2)
      (fun x => by rw [abs_of_nonneg (sq_nonneg _)]; exact hφ.d_sq_le_one x)
      zero_le_two hφ.abs_d_sq_sub_le hs hq.le).trans (mul_le_mul_of_nonneg_left hroot zero_le_two)
  have hsplit : chi φ s + s * beta d s - (K φ d)
      = (chi φ s - chi φ (q φ)) + (s - (q φ)) * beta d s + (q φ) * (beta d s - beta d (q φ)) := by
    unfold K
    ring
  have hqq : (q φ) * (|s - (q φ)| / Real.sqrt (q φ)) = Real.sqrt (q φ) * |s - (q φ)| := by
    rw [mul_div_assoc', div_eq_iff hsq.ne', mul_comm _ (Real.sqrt (q φ)),
      ← mul_assoc, Real.mul_self_sqrt hq.le]
  have h1 : |(s - (q φ)) * beta d s| ≤ |s - (q φ)| := by
    rw [abs_mul, abs_of_nonneg (beta_nonneg s)]
    exact mul_le_of_le_one_right (abs_nonneg _) (beta_le_one hφ s)
  have h2 : |(q φ) * (beta d s - beta d (q φ))| ≤ 2 * (Real.sqrt (q φ) * |s - (q φ)|) := by
    rw [abs_mul, abs_of_pos hq, ← hqq]
    nlinarith
  rw [hsplit]
  calc |(chi φ s - chi φ (q φ)) + (s - (q φ)) * beta d s + (q φ) * (beta d s - beta d (q φ))|
      ≤ |chi φ s - chi φ (q φ)| + |(s - (q φ)) * beta d s| + |(q φ) * (beta d s - beta d (q φ))| := abs_add_three _ _ _
    _ ≤ 2 * (|s - (q φ)| / Real.sqrt (q φ)) + |s - (q φ)| + 2 * (Real.sqrt (q φ) * |s - (q φ)|) := by linarith
    _ = (kerLip φ) * |s - (q φ)| := by
        unfold kerLip
        ring

/-! ### Chebyshev for iid averages -/

/-- Chebyshev for the average of m iid samples of ψ, with the second moment in place of the variance
    (`Limits.lln_pi` applied to the law of ψ). -/
theorem iid_chebyshev {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) [IsProbabilityMeasure ν]
    {ψ : Ω → ℝ} (hψm : Measurable ψ) (hψ : MemLp ψ 2 ν) {m : ℕ} (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) :
    (Measure.pi fun _ : Fin m => ν) {y | ε ≤ |(∑ i, ψ (y i)) / m - ∫ x, ψ x ∂ν|}
      ≤ ENNReal.ofReal ((∫ x, ψ x ^ 2 ∂ν) / (m * ε ^ 2)) := by
  have hid : MemLp (fun x => x) 2 (ν.map ψ) :=
    (memLp_map_measure_iff aestronglyMeasurable_id hψm.aemeasurable).2 hψ
  have hmean : ∫ x, x ∂(ν.map ψ) = ∫ x, ψ x ∂ν :=
    integral_map hψm.aemeasurable aestronglyMeasurable_id
  have hpi := Measure.pi_map_pi (μ := fun _ : Fin m => ν) (f := fun _ => ψ) (fun _ => hψm.aemeasurable)
  have hvar : Var[fun x => x; ν.map ψ] ≤ ∫ x, ψ x ^ 2 ∂ν := by
    have h := variance_id_map (μ := ν) hψm.aemeasurable
    rw [show (id : ℝ → ℝ) = fun x => x from rfl] at h
    rw [h]
    exact variance_le_expectation_sq hψm.aestronglyMeasurable
  calc (Measure.pi fun _ : Fin m => ν) {y | ε ≤ |(∑ i, ψ (y i)) / m - ∫ x, ψ x ∂ν|}
      ≤ ((Measure.pi fun _ : Fin m => ν).map fun y i => ψ (y i))
          {x | ε ≤ |(∑ i, x i) / m - ∫ x, x ∂(ν.map ψ)|} := by
        rw [hmean]
        exact Measure.le_map_apply (f := fun (y : Fin m → Ω) i => ψ (y i))
          (Measurable.of_eval fun i => hψm.comp (measurable_pi_apply i)).aemeasurable
          {x | ε ≤ |(∑ i, x i) / m - ∫ x, ψ x ∂ν|}
    _ ≤ ENNReal.ofReal (Var[fun x => x; ν.map ψ] / (m * ε ^ 2)) := by
        rw [hpi]
        exact Limits.lln_pi (ν.map ψ) hid hm hε
    _ ≤ ENNReal.ofReal ((∫ x, ψ x ^ 2 ∂ν) / (m * ε ^ 2)) :=
        ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right hvar (by positivity))

/-! ### The conditional law of the hidden pre-activations -/

/-- For a fixed vector a, the rows of A a (A with iid N(0, 1) entries) paired with an independent standard
    Gaussian vector are iid N(0, k² ‖a‖²) ⊗ N(0, 1). -/
theorem pair_law {m d : ℕ} (k : ℝ) (a : Fin d → ℝ) :
    ((Limits.weightLaw m d).prod (Programs.stdPi m)).map (fun z i => (Ops.linear k z.1 a i, z.2 i))
      = Measure.pi fun _ : Fin m =>
          (gaussianReal 0 (k ^ 2 * ∑ j, a j ^ 2).toNNReal).prod (gaussianReal 0 1) := by
  let e := MeasurableEquiv.arrowProdEquivProdArrow ℝ ℝ (Fin m)
  have hL : Measurable fun W : Fin m → Fin d → ℝ => Ops.linear k W a := by
    refine measurable_pi_iff.2 fun i => ?_
    simp only [Ops.linear_apply]
    fun_prop
  have hf : (fun z : (Fin m → Fin d → ℝ) × (Fin m → ℝ) => fun i => (Ops.linear k z.1 a i, z.2 i))
      = e.symm ∘ Prod.map (fun W => Ops.linear k W a) id := rfl
  rw [hf, ← Measure.map_map e.symm.measurable (hL.prodMap measurable_id),
    ← Measure.map_prod_map _ _ hL measurable_id, Limits.map_linear_gaussian, Measure.map_id]
  exact ((measurePreserving_arrowProdEquivProdArrow ℝ ℝ (Fin m) _ _).symm e).map_eq

/-- ψ_s(x, y) = φ(x)² + s d(x)² y², a summand of (‖φ h‖² + ‖a‖² ‖p‖²) / n when ‖a‖² / n = s. -/
def kerTerm (φ d : ℝ → ℝ) (s : ℝ) (w : ℝ × ℝ) : ℝ := φ w.1 ^ 2 + s * (d w.1 ^ 2 * w.2 ^ 2)

/-- The law of one (h_i, g_i) given ‖a‖² / n = s. -/
abbrev pairLaw (s : ℝ) : Measure (ℝ × ℝ) := (gaussianReal 0 s.toNNReal).prod (gaussianReal 0 1)

lemma measurable_kerTerm (hφ : Regular φ d) (s : ℝ) : Measurable (kerTerm φ d s) := by
  have hact := hφ.continuous.measurable
  have hd := hφ.continuous_d.measurable
  unfold kerTerm
  fun_prop

theorem integral_kerTerm (hφ : Regular φ d) (s : ℝ) : ∫ w, kerTerm φ d s w ∂pairLaw s = chi φ s + s * beta d s := by
  have h1 : Integrable (fun w : ℝ × ℝ => φ w.1 ^ 2) (pairLaw s) :=
    integrable_bounded_sq (hφ.continuous.measurable.comp measurable_fst) fun w => hφ.sq_le_one w.1
  have h2 : Integrable (fun w : ℝ × ℝ => d w.1 ^ 2 * w.2 ^ 2) (pairLaw s) :=
    (integrable_bounded_sq hφ.continuous_d.measurable hφ.d_sq_le_one).mul_prod integrable_sq_std
  unfold kerTerm
  rw [integral_add h1 (h2.const_mul s), integral_const_mul,
    integral_prod_mul (fun x => d x ^ 2) (fun y => y ^ 2), integral_sq_std, mul_one,
    integral_fun_fst (fun x => φ x ^ 2)]
  simp [chi, beta]

lemma integrable_pow_four_std : Integrable (fun y : ℝ => y ^ 4) (gaussianReal 0 1) := by
  simpa [Even.pow_abs (by decide : Even 4)] using Limits.integrable_abs_pow_gaussian 4 1

lemma integrable_one_add_two_sq : Integrable (fun y : ℝ => 1 + 2 * y ^ 2) (gaussianReal 0 1) :=
  (integrable_const 1).add (integrable_sq_std.const_mul 2)

/-- The dominating function 1 + 2y² + y⁴ of ψ_s² for s ≤ 1. -/
lemma integrable_kerDom (s : ℝ) :
    Integrable (fun w : ℝ × ℝ => 1 + 2 * w.2 ^ 2 + w.2 ^ 4) (pairLaw s) := by
  have h : Integrable (fun y : ℝ => 1 + 2 * y ^ 2 + y ^ 4) (gaussianReal 0 1) :=
    integrable_one_add_two_sq.add integrable_pow_four_std
  exact h.comp_snd (gaussianReal 0 s.toNNReal)

lemma kerTerm_sq_le (hφ : Regular φ d) {s : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1) (w : ℝ × ℝ) :
    kerTerm φ d s w ^ 2 ≤ 1 + 2 * w.2 ^ 2 + w.2 ^ 4 := by
  have t0 := sq_nonneg (φ w.1)
  have t1 := hφ.sq_le_one w.1
  have hd0 := sq_nonneg (d w.1)
  have hd1 := hφ.d_sq_le_one w.1
  have hy := sq_nonneg w.2
  have h0 : 0 ≤ kerTerm φ d s w := by unfold kerTerm; positivity
  have h1 : kerTerm φ d s w ≤ 1 + w.2 ^ 2 := by
    unfold kerTerm
    have : s * (d w.1 ^ 2 * w.2 ^ 2) ≤ 1 * (1 * w.2 ^ 2) :=
      mul_le_mul hs1 (mul_le_mul_of_nonneg_right hd1 hy) (by positivity) zero_le_one
    linarith
  nlinarith

lemma memLp_kerTerm (hφ : Regular φ d) {s : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1) : MemLp (kerTerm φ d s) 2 (pairLaw s) := by
  rw [memLp_two_iff_integrable_sq (measurable_kerTerm hφ s).aestronglyMeasurable]
  refine (integrable_kerDom s).mono' ((measurable_kerTerm hφ s).pow_const 2).aestronglyMeasurable
    (ae_of_all _ fun w => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
  exact kerTerm_sq_le hφ hs0 hs1 w

/-- E ψ_s² ≤ 6 for 0 ≤ s ≤ 1. -/
theorem integral_kerTerm_sq_le (hφ : Regular φ d) {s : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1) :
    ∫ w, kerTerm φ d s w ^ 2 ∂pairLaw s ≤ 6 := by
  have hi := (memLp_two_iff_integrable_sq (measurable_kerTerm hφ s).aestronglyMeasurable).1
    (memLp_kerTerm hφ hs0 hs1)
  calc ∫ w, kerTerm φ d s w ^ 2 ∂pairLaw s ≤ ∫ w, 1 + 2 * w.2 ^ 2 + w.2 ^ 4 ∂pairLaw s :=
        integral_mono hi (integrable_kerDom s) (kerTerm_sq_le hφ hs0 hs1)
    _ = 6 := by
        rw [integral_fun_snd (fun y => 1 + 2 * y ^ 2 + y ^ 4), probReal_univ, one_smul,
          integral_add integrable_one_add_two_sq integrable_pow_four_std,
          integral_add (integrable_const 1) (integrable_sq_std.const_mul 2), integral_const_mul,
          integral_sq_std, Limits.integral_pow_four_gaussianReal 1]
        simp
        norm_num

end TensorEngine.LearningRateTransfer.SPNet
