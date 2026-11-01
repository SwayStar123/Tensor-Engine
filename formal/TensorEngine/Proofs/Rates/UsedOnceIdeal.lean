import TensorEngine.Proofs.Rates.UsedOnceDefs
import TensorEngine.Proofs.Rates.Gaussian
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.K4

/-! The ideal (limit-scale) program in ξ-space: the rows of the columns Ξ_0, ..., Ξ_(k-1) are iid `stdPi k`, so the
mean square of x*_i = ψ(√v ⊙ row_i) is an iid average (`xi_rms_dev`), and the identity functional
Σ_j a_j √v_j Ξ_j i has mean square within 2Q/n of Q = Σ a_j² v_j (`xi_linear_rms_dev`). -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Rates

open Limits Programs

/-! ### Rows of ξ-space -/

instance xiLaw_isProbabilityMeasure (n k : ℕ) : IsProbabilityMeasure (xiLaw n k) := by
  induction k with
  | zero => exact (inferInstance : IsProbabilityMeasure (Measure.dirac ()))
  | succ k ih => exact (inferInstance : IsProbabilityMeasure ((xiLaw n k).prod (stdPi n)))

/-- Row i of the n × k array of columns: `xiRow n k Ξ i j = Ξ_j i`. -/
def xiRow (n : ℕ) : (k : ℕ) → XSpace n k → Fin n → Fin k → ℝ
  | 0 => fun _ _ j => j.elim0
  | k + 1 => fun ω => snocCol (xiRow n k ω.1, ω.2)

lemma measurable_xiRow (n : ℕ) : ∀ k, Measurable (xiRow n k)
  | 0 => measurable_const
  | k + 1 => (measurable_snocCol n k).comp (((measurable_xiRow n k).comp measurable_fst).prodMk measurable_snd)

/-- The rows of ξ-space are iid `stdPi k`: the array of columns has the law `weightLaw n k`. -/
theorem xiLaw_map_xiRow (n : ℕ) : ∀ k, (xiLaw n k).map (xiRow n k) = weightLaw n k
  | 0 => by
      have hq : IsProbabilityMeasure (weightLaw n 0) := by
        unfold weightLaw
        infer_instance
      ext s hs
      rcases s.eq_empty_or_nonempty with rfl | ⟨x, hx⟩
      · simp
      · have : s = Set.univ := Set.eq_univ_of_forall fun y => by
          have : y = x := funext fun i => funext fun j => j.elim0
          rwa [this]
        rw [this, measure_univ, measure_univ]
  | k + 1 => by
      calc (xiLaw n (k + 1)).map (xiRow n (k + 1))
          = ((xiLaw n k).prod (stdPi n)).map (snocCol ∘ Prod.map (xiRow n k) id) := rfl
        _ = (((xiLaw n k).prod (stdPi n)).map (Prod.map (xiRow n k) id)).map snocCol :=
            (Measure.map_map (measurable_snocCol n k) ((measurable_xiRow n k).prodMap measurable_id)).symm
        _ = weightLaw n (k + 1) := by
            rw [← Measure.map_prod_map _ _ (measurable_xiRow n k) measurable_id, xiLaw_map_xiRow n k,
              Measure.map_id]
            exact (weightLaw_eq_snocCol n k).symm

/-! ### An iid average over the rows -/

/-- E ((1/n) Σ_i f(row_i) − c)² = Var f / n + (E f − c)² (lower integral: no integrability side condition). -/
lemma xi_avg_sq_dev {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hL2 : MemLp f 2 (stdPi k)) {n : ℕ}
    (hn : 0 < n) (c : ℝ) :
    ∫⁻ Ξ, ENNReal.ofReal (((∑ i, f (xiRow n k Ξ i)) / n - c) ^ 2) ∂(xiLaw n k)
      = ENNReal.ofReal (Var[f; stdPi k] / n + (∫ x, f x ∂(stdPi k) - c) ^ 2) := by
  set ν := (stdPi k).map f
  have hmem : MemLp id 2 ν := (memLp_map_measure_iff aestronglyMeasurable_id hf.aemeasurable).2 hL2
  have h := pi_avg_sq_dev ν hmem hn c
  have hpi : Measure.pi (fun _ : Fin n => ν)
      = (Measure.pi fun _ : Fin n => stdPi k).map (fun y i => f (y i)) :=
    (Measure.pi_map_pi (fun _ => hf.aemeasurable)).symm
  have hF : Measurable (fun y : Fin n → Fin k → ℝ => fun i => f (y i)) :=
    measurable_pi_iff.2 fun i => hf.comp (measurable_pi_apply i)
  have hG : Measurable (fun y : Fin n → ℝ => ENNReal.ofReal (((∑ i, id (y i)) / n - c) ^ 2)) := by
    fun_prop
  rw [hpi, lintegral_map hG hF, variance_map aemeasurable_id hf.aemeasurable,
    integral_map hf.aemeasurable aestronglyMeasurable_id] at h
  have hG' : Measurable (fun y : Fin n → Fin k → ℝ => ENNReal.ofReal (((∑ i, f (y i)) / n - c) ^ 2)) := by
    fun_prop
  rw [← lintegral_map hG' (measurable_xiRow n k), xiLaw_map_xiRow]
  exact h

/-- |√X − √G|² ≤ (X − G)² / G (X ≥ 0, G > 0). -/
lemma sq_sqrt_sub_le {X G : ℝ} (hX : 0 ≤ X) (hG : 0 < G) :
    (Real.sqrt X - Real.sqrt G) ^ 2 ≤ (X - G) ^ 2 / G := by
  have h := abs_sqrt_sub_le hX hG
  have h2 := pow_le_pow_left₀ (abs_nonneg _) h 2
  rw [sq_abs, div_pow, Real.sq_sqrt hG.le, sq_abs] at h2
  exact h2

/-- The RMS of a nonnegative L² row functional is within Var/(n G) of √G in mean square (G = E f;
    G = 0 forces f(row_i) = 0 a.s., and x / 0 = 0). -/
theorem xi_rms_dev {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hf0 : ∀ u, 0 ≤ f u)
    (hL2 : MemLp f 2 (stdPi k)) {n : ℕ} (hn : 0 < n) :
    ∫⁻ Ξ, ENNReal.ofReal ((Real.sqrt ((∑ i, f (xiRow n k Ξ i)) / n) - Real.sqrt (∫ x, f x ∂(stdPi k))) ^ 2)
        ∂(xiLaw n k)
      ≤ ENNReal.ofReal (Var[f; stdPi k] / (n * ∫ x, f x ∂(stdPi k))) := by
  set G := ∫ x, f x ∂(stdPi k) with hGdef
  have hG0 : 0 ≤ G := integral_nonneg hf0
  rcases hG0.eq_or_lt with hG | hG
  · rw [← hG, mul_zero, div_zero, ENNReal.ofReal_zero, nonpos_iff_eq_zero]
    have hae : ∀ᵐ x ∂(stdPi k), f x = 0 :=
      (integral_eq_zero_iff_of_nonneg hf0 (hL2.integrable one_le_two)).1 hG.symm
    have h1 : ∀ᵐ y ∂(weightLaw n k), ∀ i, f (y i) = 0 :=
      ae_all_iff.2 fun i => (measurePreserving_eval (fun _ : Fin n => stdPi k) i).quasiMeasurePreserving.ae hae
    have h2 : ∀ᵐ Ξ ∂(xiLaw n k), ∀ i, f (xiRow n k Ξ i) = 0 :=
      ae_of_ae_map (measurable_xiRow n k).aemeasurable (by rw [xiLaw_map_xiRow]; exact h1)
    rw [lintegral_congr_ae (g := fun _ => 0), lintegral_zero]
    filter_upwards [h2] with Ξ hΞ
    simp [hΞ]
  · have hmono : ∀ Ξ, ENNReal.ofReal ((Real.sqrt ((∑ i, f (xiRow n k Ξ i)) / n) - Real.sqrt G) ^ 2)
        ≤ ENNReal.ofReal G⁻¹ * ENNReal.ofReal (((∑ i, f (xiRow n k Ξ i)) / n - G) ^ 2) := by
      intro Ξ
      rw [← ENNReal.ofReal_mul (inv_nonneg.2 hG0)]
      refine ENNReal.ofReal_le_ofReal ?_
      have hX : 0 ≤ (∑ i, f (xiRow n k Ξ i)) / n := div_nonneg (Finset.sum_nonneg fun i _ => hf0 _) (by positivity)
      have := sq_sqrt_sub_le hX hG
      rwa [inv_mul_eq_div]
    refine (lintegral_mono hmono).trans ?_
    rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, xi_avg_sq_dev hf hL2 hn G, ← hGdef, sub_self,
      ← ENNReal.ofReal_mul (inv_nonneg.2 hG0)]
    refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
    field_simp
    ring

/-- Lipschitz through one linear functional is pseudo-Lipschitz of degree 0 (sup norm). -/
lemma pseudoLipschitz_of_lip_functional {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} (w : Fin k → ℝ)
    (h : ∀ u u', |ψ u - ψ u'| ≤ L * |∑ j, w j * (u j - u' j)|) :
    PseudoLipschitz ψ (|L| * ∑ j, |w j|) 0 := by
  intro u u'
  have hj : ∀ j, |w j * (u j - u' j)| ≤ |w j| * ‖u - u'‖ := fun j => by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (by simpa using norm_le_pi_norm (u - u') j) (abs_nonneg _)
  calc |ψ u - ψ u'| ≤ L * |∑ j, w j * (u j - u' j)| := h u u'
    _ ≤ |L| * |∑ j, w j * (u j - u' j)| := mul_le_mul_of_nonneg_right (le_abs_self L) (abs_nonneg _)
    _ ≤ |L| * ∑ j, |w j| * ‖u - u'‖ :=
        mul_le_mul_of_nonneg_left ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => hj j))
          (abs_nonneg _)
    _ = |L| * (∑ j, |w j|) * (1 + ‖u‖ + ‖u'‖) ^ 0 * ‖u - u'‖ := by
        rw [← Finset.sum_mul, pow_zero]
        ring

/-! ### The ideal program x*^k_i = φ_k(√v ⊙ row_i) -/

lemma stdPi_map_scale {k : ℕ} (v : Fin k → NNReal) :
    (stdPi k).map (fun ξ a => (NNReal.sqrt (v a) : ℝ) * ξ a) = Measure.pi fun a => gaussianReal 0 (v a) := by
  rw [stdPi, Measure.pi_map_pi (fun a => (measurable_const_mul _).aemeasurable)]
  congr 1
  funext a
  exact (gaussianReal_eq_map_sqrt (v a)).symm

/-- **The ideal program's fluctuation.** φ_k pseudo-Lipschitz: x*_i = φ_k(√v ⊙ row_i), v = `progVar`, has
    E (rms x* − √G_k)² ≤ Var_k / (n G_k) (G_k = `uoG`, Var_k = `uoVar`; x / 0 = 0). -/
theorem xi_ideal_rms_dev (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {k : ℕ} {L : ℝ} {p : ℕ}
    (hφ : PseudoLipschitz (φ k) L p) {n : ℕ} (hn : 0 < n) :
    ∫⁻ Ξ, ENNReal.ofReal ((Real.sqrt (Ops.meanSquare n
          (fun i => φ k (fun j => (NNReal.sqrt (progVar σ φ k j) : ℝ) * xiRow n k Ξ i j)))
        - Real.sqrt (uoG σ φ k)) ^ 2) ∂(xiLaw n k)
      ≤ ENNReal.ofReal (uoVar σ φ k / (n * uoG σ φ k)) := by
  set v := progVar σ φ k
  set s : (Fin k → ℝ) → Fin k → ℝ := fun ξ a => (NNReal.sqrt (v a) : ℝ) * ξ a with hs
  have hsc : Continuous s := continuous_pi fun a => continuous_const.mul (continuous_apply a)
  set f : (Fin k → ℝ) → ℝ := fun u => φ k (s u) ^ 2 with hf
  obtain ⟨L4, p4, hφ4⟩ : ∃ L4 p4, PseudoLipschitz (fun u => φ k u ^ 4) L4 p4 := by
    have : (fun u => φ k u ^ 4) = fun u => (φ k u ^ 2) ^ 2 := by
      funext u
      ring
    rw [this]
    exact ⟨_, _, hφ.sq.sq⟩
  have hfc : Continuous f := (hφ.continuous.comp hsc).pow 2
  have hint4 : Integrable (fun u => φ k u ^ 4) ((stdPi k).map s) := by
    rw [stdPi_map_scale]
    exact integrable_pi_gaussian hφ4 v
  have hL2 : MemLp f 2 (stdPi k) := by
    refine (memLp_two_iff_integrable_sq hfc.aestronglyMeasurable).2 ?_
    have := (integrable_map_measure (hφ.continuous.pow 4).aestronglyMeasurable hsc.aemeasurable).1 hint4
    refine this.congr (Filter.Eventually.of_forall fun u => ?_)
    simp only [Function.comp, hf, Pi.pow_apply]
    ring
  have hmean : ∫ x, f x ∂(stdPi k) = uoG σ φ k := integral_scaled_eq_gaussIter v hφ.sq
  have hmean4 : ∫ x, f x ^ 2 ∂(stdPi k) = gaussIter k v (fun u => φ k u ^ 4) := by
    rw [← integral_scaled_eq_gaussIter v hφ4]
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    simp only [hf]
    ring
  have hvar : Var[f; stdPi k] = uoVar σ φ k := by
    rw [variance_eq_sub hL2]
    simp only [Pi.pow_apply]
    rw [hmean4, hmean]
    rfl
  have h := xi_rms_dev hfc.measurable (fun u => sq_nonneg _) hL2 hn
  rw [hmean, hvar] at h
  have e : ∀ Ξ : XSpace n k, Ops.meanSquare n
      (fun i => φ k (fun j => (NNReal.sqrt (v j) : ℝ) * xiRow n k Ξ i j)) = (∑ i, f (xiRow n k Ξ i)) / n :=
    fun Ξ => Ops.meanSquare_eq n _
  simp_rw [e]
  exact h

/-! ### The identity functional -/

/-- **A fixed linear readout of the ideal columns.** Σ_j a_j √v_j Ξ_j i ~ N(0, Q) iid over i, Q = Σ a_j² v_j, so
    E (rms − √Q)² ≤ 2Q/n (Var (Z²) = 2Q²). -/
theorem xi_linear_rms_dev {k : ℕ} (a : Fin k → ℝ) (v : Fin k → NNReal) {n : ℕ} (hn : 0 < n) :
    ∫⁻ Ξ, ENNReal.ofReal ((Real.sqrt (Ops.meanSquare n
          (fun i => ∑ j, a j * ((NNReal.sqrt (v j) : ℝ) * xiRow n k Ξ i j)))
        - Real.sqrt (∑ j, a j ^ 2 * (v j : ℝ))) ^ 2) ∂(xiLaw n k)
      ≤ ENNReal.ofReal (2 * (∑ j, a j ^ 2 * (v j : ℝ)) / n) := by
  set c : Fin k → ℝ := fun j => a j * (NNReal.sqrt (v j) : ℝ) with hc
  have hQ : ∑ j, c j ^ 2 = ∑ j, a j ^ 2 * (v j : ℝ) := by
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hc, mul_pow, ← NNReal.coe_pow, NNReal.sq_sqrt]
  set Q : ℝ := ∑ j, c j ^ 2 with hQdef
  have hQ0 : 0 ≤ Q := Finset.sum_nonneg fun j _ => sq_nonneg _
  set ℓ : (Fin k → ℝ) → ℝ := fun u => (∑ j, u j * c j) * 1 with hℓ
  have hℓm : Measurable ℓ := by
    rw [hℓ]
    fun_prop
  have hmap : (stdPi k).map ℓ = gaussianReal 0 Q.toNNReal := by
    have h := map_row_gaussian (d := k) 1 c
    rw [one_pow, one_mul] at h
    exact h
  set f : (Fin k → ℝ) → ℝ := fun u => ℓ u ^ 2 with hf
  have hfm : Measurable f := hℓm.pow_const 2
  have hg : MemLp (fun x : ℝ => x ^ 2) 2 (gaussianReal 0 Q.toNNReal) :=
    memLp_two_of_growth (f := fun x : ℝ => x ^ 2) (by fun_prop) (C := 1) (p := 2)
      (fun y => by rw [abs_pow, one_mul]; linarith [sq_nonneg |y|]) Q.toNNReal
  have hL2 : MemLp f 2 (stdPi k) := by
    rw [← hmap] at hg
    exact (memLp_map_measure_iff hg.aestronglyMeasurable hℓm.aemeasurable).1 hg
  have hmean : ∫ x, f x ∂(stdPi k) = Q := by
    have h := integral_map hℓm.aemeasurable (f := fun x : ℝ => x ^ 2) (μ := stdPi k)
      (by rw [hmap]; fun_prop)
    rw [hmap, integral_sq_gaussian, Real.coe_toNNReal _ hQ0] at h
    exact h.symm
  have hvar : Var[f; stdPi k] = 2 * Q ^ 2 := by
    have h := variance_map (X := fun x : ℝ => x ^ 2) (μ := stdPi k) (Y := ℓ)
      (by rw [hmap]; fun_prop) hℓm.aemeasurable
    rw [hmap, variance_sq_gaussianReal, Real.coe_toNNReal _ hQ0] at h
    exact h.symm
  have h := xi_rms_dev hfm (fun u => sq_nonneg _) hL2 hn
  rw [hmean, hvar] at h
  have e : ∀ Ξ : XSpace n k, Ops.meanSquare n
      (fun i => ∑ j, a j * ((NNReal.sqrt (v j) : ℝ) * xiRow n k Ξ i j)) = (∑ i, f (xiRow n k Ξ i)) / n := by
    intro Ξ
    rw [Ops.meanSquare_eq]
    congr 2
    funext i
    simp only [hf, hℓ, mul_one, hc]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  simp_rw [e, ← hQ]
  refine h.trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  rcases hQ0.eq_or_lt with h0 | h0
  · rw [← h0]
    simp
  · field_simp
