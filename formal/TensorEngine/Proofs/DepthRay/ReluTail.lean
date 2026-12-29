/- Gaussian tails of a relu row: E exp(−c relu(z)²) for z ~ N(0, v) (`integral_exp_neg_relu_sq`), the law of a row
   of iid N(0, 1) weights against a fixed input (`integral_row`), and the Chernoff lower tail of the mean square of
   relu(W x/√n) (`lowerTail_relu_sq`), the init branch-floor tail of the normalised-stream transport
   (`SphereInit.lean`). -/
import TensorEngine.Proofs.ActLower.Gaussian
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Stability.Defs
import TensorEngine.Proofs.Programs.Stability.Tail

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DepthRay

open TensorEngine.Programs (stdG)
open Ops
open TensorEngine.Programs.Stab (ms)

/-- E exp(−c relu(z)²) = (1 + 1/√(1 + 2cv))/2 for z ~ N(0, v): relu(z)² + relu(−z)² = z². -/
lemma integral_exp_neg_relu_sq (v : NNReal) {c : ℝ} (hc : 0 ≤ c) :
    ∫ z, Real.exp (-(c * relu z ^ 2)) ∂gaussianReal 0 v = (1 + 1 / Real.sqrt (1 + 2 * c * v)) / 2 := by
  have hb : ∀ f : ℝ → ℝ, Measurable f → (∀ z, 0 ≤ f z ∧ f z ≤ 1) → Integrable f (gaussianReal 0 v) :=
    fun f hf h => (integrable_const (1 : ℝ)).mono' hf.aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => by simpa [abs_of_nonneg (h z).1] using (h z).2)
  have hexp : ∀ z : ℝ, 0 ≤ Real.exp (-(c * z ^ 2)) ∧ Real.exp (-(c * z ^ 2)) ≤ 1 := fun z =>
    ⟨(Real.exp_pos _).le, Real.exp_le_one_iff.2 (by nlinarith [sq_nonneg z])⟩
  have hf : Measurable fun z : ℝ => Real.exp (-(c * relu z ^ 2)) := by
    simp only [relu_real]
    fun_prop
  have hi := hb _ hf fun z => by
    simp only [relu_real]
    exact ⟨(Real.exp_pos _).le, Real.exp_le_one_iff.2 (by nlinarith [sq_nonneg (max z 0)])⟩
  rw [ActLower.integral_symmetrize v _ hf hi]
  have hsum : ∀ z : ℝ, Real.exp (-(c * relu z ^ 2)) + Real.exp (-(c * relu (-z) ^ 2))
      = 1 + Real.exp (-(c * z ^ 2)) := by
    intro z
    rcases le_total 0 z with h | h
    · simp [relu_real, max_eq_left h, max_eq_right (neg_nonpos.2 h), add_comm]
    · simp [relu_real, max_eq_right h, max_eq_left (neg_nonneg.2 h)]
  have hg : Measurable fun z : ℝ => Real.exp (-(c * z ^ 2)) := by fun_prop
  simp_rw [hsum]
  rw [integral_add (integrable_const 1) (hb _ hg hexp), ActLower.integral_exp_neg_mul_sq v hc]
  simp

/-- A linear form of one row of an iid Gaussian matrix has the Gaussian law of `map_sum_gaussian`. -/
lemma integral_row {p d : ℕ} (r : Fin p) (c : Fin d → ℝ) {f : ℝ → ℝ} (hf : Measurable f) :
    ∫ W : Fin p → Fin d → ℝ, f (∑ j, W r j * c j) ∂(Measure.pi fun _ : Fin p => stdG (Fin d))
      = ∫ z, f z ∂gaussianReal 0 (∑ j, c j ^ 2).toNNReal := by
  have hG : Measurable fun w : Fin d → ℝ => ∑ j, w j * c j := by fun_prop
  have hm : (stdG (Fin d)).map (fun w : Fin d → ℝ => ∑ j, w j * c j) = gaussianReal 0 (∑ j, c j ^ 2).toNNReal :=
    Programs.Stab.map_sum_gaussian c
  have h2 := integral_map (μ := Measure.pi fun _ : Fin p => stdG (Fin d)) (φ := Function.eval r)
    (measurable_pi_apply r).aemeasurable (f := fun w : Fin d → ℝ => f (∑ j, w j * c j))
    (hf.comp hG).aestronglyMeasurable
  rw [(measurePreserving_eval (fun _ : Fin p => stdG (Fin d)) r).map_eq] at h2
  rw [← hm, integral_map hG.aemeasurable hf.aestronglyMeasurable]
  exact h2.symm

/-- **Lower tail of a relu chi-square**: Σ_r relu((W v/√d)_r)² for a p × d iid Gaussian W is ≥ p·ms(v)/16 except
    with probability e^(−p/8) (Chernoff: E exp(−relu(g)²/ms v) = (1 + 1/√3)/2 ≤ 0.79). -/
lemma lowerTail_relu_sq {p d : ℕ} (hd : 0 < d) (v : Fin d → ℝ) (hs : 0 < Programs.Stab.ms v) :
    (Measure.pi fun _ : Fin p => stdG (Fin d))
        {W | ∑ r, relu (linear (1 / Real.sqrt d) W v r) ^ 2 ≤ p * Programs.Stab.ms v / 16}
      ≤ ENNReal.ofReal (Real.exp (-(p : ℝ) / 8)) := by
  set μ := Measure.pi fun _ : Fin p => stdG (Fin d)
  set s := Programs.Stab.ms v with hsdef
  set c : Fin d → ℝ := fun j => v j * (1 / Real.sqrt d) with hcdef
  have hdr : (0 : ℝ) < d := by exact_mod_cast hd
  have hc : ∑ j, c j ^ 2 = s := by
    simp only [hcdef, mul_pow, div_pow, one_pow, Real.sq_sqrt hdr.le, hsdef, Programs.Stab.ms]
    rw [← sum_mul]
    ring
  set Y : Fin p → (Fin p → Fin d → ℝ) → ℝ := fun r W => relu (∑ j, W r j * c j) ^ 2 with hY
  have hlin : ∀ (W : Fin p → Fin d → ℝ) r, relu (linear (1 / Real.sqrt d) W v r) ^ 2 = Y r W := by
    intro W r
    simp only [hY, linear_apply, hcdef, sum_mul]
    refine congrArg (fun x => relu x ^ 2) (sum_congr rfl fun j _ => by ring)
  have hYm : ∀ r, Measurable (Y r) := fun r => by
    simp only [hY, relu_real]
    fun_prop
  have hind : iIndepFun Y μ :=
    iIndepFun_pi (X := fun _ (z : Fin d → ℝ) => relu (∑ j, z j * c j) ^ 2) fun _ =>
      (by simp only [relu_real]; fun_prop : Measurable fun z : Fin d → ℝ => relu (∑ j, z j * c j) ^ 2).aemeasurable
  have hset : {W | ∑ r, relu (linear (1 / Real.sqrt d) W v r) ^ 2 ≤ p * s / 16}
      = {W | (∑ r, Y r) W ≤ p * s / 16} := by
    ext W
    simp only [Set.mem_ofPred_eq, hlin, Finset.sum_apply]
  rw [hset]
  have hint : Integrable (fun W => Real.exp (-1 / s * (∑ r, Y r) W)) μ :=
    (integrable_const (1 : ℝ)).mono' (by fun_prop) (Filter.Eventually.of_forall fun W => by
      have h0 : 0 ≤ (∑ r, Y r) W := by
        simp only [Finset.sum_apply, hY]
        exact sum_nonneg fun r _ => sq_nonneg _
      rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
      refine Real.exp_le_one_iff.2 ?_
      have : 0 ≤ 1 / s * (∑ r, Y r) W := by positivity
      linarith [neg_div s (1 : ℝ), show -1 / s * (∑ r, Y r) W = -(1 / s * (∑ r, Y r) W) by ring])
  have hch := measure_le_le_exp_mul_mgf (μ := μ) (X := ∑ r, Y r) (p * s / 16) (t := -1 / s)
    (by rw [neg_div]; exact neg_nonpos.2 (by positivity)) hint
  rw [hind.mgf_sum hYm] at hch
  have hmgf : ∀ r, mgf (Y r) μ (-1 / s) = (1 + 1 / Real.sqrt 3) / 2 := by
    intro r
    have e : ∀ W : Fin p → Fin d → ℝ, Real.exp (-1 / s * Y r W)
        = (fun z : ℝ => Real.exp (-((1 / s) * relu z ^ 2))) (∑ j, W r j * c j) := fun W => by
      simp only [hY]
      congr 1
      ring
    unfold mgf
    simp_rw [e]
    refine (integral_row r c (f := fun z : ℝ => Real.exp (-((1 / s) * relu z ^ 2)))
      (by simp only [relu_real]; fun_prop)).trans ?_
    rw [hc, integral_exp_neg_relu_sq _ (by positivity)]
    have : 1 + 2 * (1 / s) * ((s.toNNReal : NNReal) : ℝ) = 3 := by
      rw [Real.coe_toNNReal _ hs.le]
      field_simp
      norm_num
    rw [this]
  simp only [hmgf, prod_const, card_univ, Fintype.card_fin] at hch
  have h3 : (1 + 1 / Real.sqrt 3) / 2 ≤ 79 / 100 := by
    have : (173 : ℝ) / 100 ≤ Real.sqrt 3 := Real.le_sqrt_of_sq_le (by norm_num)
    have h1 : 1 / Real.sqrt 3 ≤ 100 / 173 := by
      rw [div_le_div_iff₀ (by positivity) (by norm_num)]
      linarith
    linarith
  have hexp : Real.exp (-(-1 / s) * (p * s / 16)) = Real.exp (1 / 16) ^ p := by
    rw [← Real.exp_nat_mul]
    congr 1
    field_simp
  have hbase : Real.exp (1 / 16) * (79 / 100) ≤ Real.exp (-1 / 8) := by
    have h1 : (79 : ℝ) / 100 ≤ Real.exp (-3 / 16) := by linarith [Real.add_one_le_exp (-3 / 16 : ℝ)]
    calc Real.exp (1 / 16) * (79 / 100) ≤ Real.exp (1 / 16) * Real.exp (-3 / 16) := by gcongr
      _ = Real.exp (-1 / 8) := by rw [← Real.exp_add]; norm_num
  calc μ {W | (∑ r, Y r) W ≤ p * s / 16} = ENNReal.ofReal (μ.real {W | (∑ r, Y r) W ≤ p * s / 16}) :=
        (ofReal_measureReal (measure_ne_top _ _)).symm
    _ ≤ ENNReal.ofReal (Real.exp (-(p : ℝ) / 8)) := by
        refine ENNReal.ofReal_le_ofReal (hch.trans ?_)
        rw [hexp, show -(p : ℝ) / 8 = (p : ℕ) * (-1 / 8) by ring, Real.exp_nat_mul, ← mul_pow]
        exact pow_le_pow_left₀ (by positivity) ((mul_le_mul_of_nonneg_left h3 (Real.exp_pos _).le).trans hbase) p

end TensorEngine.DepthRay
