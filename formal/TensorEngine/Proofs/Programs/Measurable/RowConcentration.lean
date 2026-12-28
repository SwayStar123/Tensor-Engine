/- Measurable Gaussian row concentration (through the standardised projected innovations of `Projected.lean`, gap G5a).

   For T ~ N(0, R) with R_ii = 1, 0 ⪯ R ⪯ 2I, every order s and Borel f_i with (1/n)Σ E|f_i(N)|^(4s+4) ≤ M,
   P(|(1/n)Σ (f_i(T_i) − E f_i(N))| ≥ η) ≤ 𝒢(s, M, η)/nˢ (`projected_gaussian_measurable_concentration`): the product
   inequality (4.5) (`gaussian_product_ineq_R_le_2I`) feeds `concentration_of_prodIneq`. By Cor. 4.2 this applies to
   the standardised projected innovations D^{-1/2}(I − P)e of e ~ N(0, I) when every leverage P_ii is ≤ ½, on the
   first r of the n rows through the product inequality of the r-marginal (`projected_innovation_concentration`). -/
import TensorEngine.Proofs.Programs.Measurable.Concentration
import TensorEngine.Proofs.Programs.Measurable.ProductIneq
import TensorEngine.Proofs.Programs.Measurable.Projected

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.Programs.Measurable

variable {n : ℕ} {R : Matrix (Fin n) (Fin n) ℝ}

/-- N(0, R) with R_ii = 1, 0 ⪯ R ⪯ 2I satisfies the product inequality (4.5). -/
lemma prodIneq_multivariateGaussian (hR : R.PosSemidef) (hdiag : ∀ i, R i i = 1)
    (h2 : ((2 : ℝ) • 1 - R).PosSemidef) : ProdIneq (multivariateGaussian 0 R) :=
  fun _ hmeas _ _ hc hb => gaussian_product_ineq_R_le_2I hR hdiag h2 hmeas hc hb

/-- Row concentration at order s: for T ~ N(0, R) with R_ii = 1, 0 ⪯ R ⪯ 2I, and Borel f_i with
(1/n)Σ E|f_i(N)|^(4s+4) ≤ M, P(|(1/n)Σ (f_i(T_i) − E f_i(N))| ≥ η) ≤ 𝒢(s, M, η)/nˢ. -/
theorem projected_gaussian_measurable_concentration (hR : R.PosSemidef) (hdiag : ∀ i, R i i = 1)
    (h2 : ((2 : ℝ) • 1 - R).PosSemidef) (s : ℕ) {f : Fin n → ℝ → ℝ} (hf : ∀ i, Measurable (f i))
    (hm : ∀ i, MemLp (f i) (4 * s + 4 : ℕ) (gaussianReal 0 1)) {M η : ℝ} (hη : 0 < η)
    (hM : (n : ℝ)⁻¹ * ∑ i, ∫ x, |f i x| ^ (4 * s + 4) ∂gaussianReal 0 1 ≤ M) :
    (multivariateGaussian 0 R).real {T | η ≤ |(n : ℝ)⁻¹ * ∑ i, (f i (T i) - ∫ x, f i x ∂gaussianReal 0 1)|} ≤
      concG s M η / n ^ s :=
  concentration_of_prodIneq (prodIneq_multivariateGaussian hR hdiag h2) (map_eval_multivariateGaussian hR hdiag)
    s hf hm hη hM

/-- The average of the first r of n values. -/
def winAvg (r : ℕ) (g : Fin n → ℝ) : ℝ := (r : ℝ)⁻¹ * ∑ i, if i.val < r then g i else 0

lemma winAvg_congr (r : ℕ) {g h : Fin n → ℝ} (hgh : ∀ i : Fin n, (i : ℕ) < r → g i = h i) :
    winAvg r g = winAvg r h :=
  congrArg (HMul.hMul _) (Finset.sum_congr rfl fun i _ => by
    split_ifs with hi
    exacts [hgh i hi, rfl])

lemma filter_val_lt {r : ℕ} (hr : r ≤ n) :
    (Finset.univ.filter fun j : Fin n => j.val < r) = Finset.univ.map (Fin.castLEEmb hr) := by
  ext j
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_map, Fin.castLEEmb_apply]
  exact ⟨fun h => ⟨⟨j, h⟩, rfl⟩, fun ⟨i, hi⟩ => hi ▸ i.isLt⟩

lemma winAvg_eq {r : ℕ} (hr : r ≤ n) (g : Fin n → ℝ) : winAvg r g = (r : ℝ)⁻¹ * ∑ i : Fin r, g (Fin.castLE hr i) := by
  rw [winAvg, ← Finset.sum_filter, filter_val_lt hr, Finset.sum_map]
  rfl

lemma measurable_winAvg {α : Type*} [MeasurableSpace α] (r : ℕ) {F : α → Fin n → ℝ}
    (hF : ∀ i, Measurable fun x => F x i) : Measurable fun x => winAvg r (F x) :=
  measurable_const.mul (Finset.measurable_sum _ fun i _ => by
    split_ifs
    exacts [hF i, measurable_const])

/-- Padding a product of r factors by the constant c. -/
lemma prod_window {r : ℕ} (hr : r ≤ n) (c : ℝ) (G : Fin r → ℝ) :
    ∏ j : Fin n, (if h : j.val < r then G ⟨j, h⟩ else c) = (∏ i, G i) * c ^ (n - r) := by
  rw [← Finset.prod_filter_mul_prod_filter_not Finset.univ fun j : Fin n => j.val < r, filter_val_lt hr,
    Finset.prod_map]
  congr 1
  · exact Finset.prod_congr rfl fun i _ => dite_eq_left i.isLt
  · rw [Finset.prod_congr rfl fun j hj => dite_eq_right (Finset.mem_filter.1 hj).2, Finset.prod_const,
      Finset.filter_not, Finset.card_sdiff_of_subset (Finset.filter_subset _ _), filter_val_lt hr,
      Finset.card_map, Finset.card_univ, Finset.card_univ, Fintype.card_fin, Fintype.card_fin]

/-- The product inequality (4.5) passes to the first r coordinates. -/
lemma ProdIneq.window {μ : Measure (EuclideanSpace ℝ (Fin n))} [IsProbabilityMeasure μ] (hμ : ProdIneq μ) {r : ℕ}
    (hr : r ≤ n) : ProdIneq (μ.map fun T => WithLp.toLp 2 fun i : Fin r => T (Fin.castLE hr i)) := by
  intro h hm c C hc hb
  have hmeas : Measurable fun T : EuclideanSpace ℝ (Fin n) => WithLp.toLp 2 fun i : Fin r => T (Fin.castLE hr i) :=
    (WithLp.measurable_toLp 2 _).comp (measurable_pi_iff.2 fun i => measurable_coord _)
  rcases Nat.eq_zero_or_pos r with rfl | hr0
  · simp
  set h' : Fin n → ℝ → ℝ := fun j => if hj : j.val < r then h ⟨j, hj⟩ else fun _ => c
  have hcC : c ≤ C := ((hb ⟨0, hr0⟩ 0).1).trans (hb ⟨0, hr0⟩ 0).2
  have hP := hμ h' (fun j => by
      by_cases hj : j.val < r
      · simpa only [h', dite_eq_left hj] using hm _
      · simp only [h', dite_eq_right hj]
        exact measurable_const) c C hc fun j x => by
    by_cases hj : j.val < r
    · simpa only [h', dite_eq_left hj] using hb _ x
    · simp only [h', dite_eq_right hj]
      exact ⟨le_rfl, hcC⟩
  have e1 : ∀ T : EuclideanSpace ℝ (Fin n), ∏ j, h' j (T j) = (∏ i, h i (T (Fin.castLE hr i))) * c ^ (n - r) :=
    fun T => by
      rw [← prod_window hr c fun i => h i (T (Fin.castLE hr i))]
      exact Finset.prod_congr rfl fun j _ => by by_cases hj : j.val < r <;> simp [h', hj]
  have e2 : ∏ j, √(∫ x, h' j x ^ 2 ∂gaussianReal 0 1) = (∏ i, √(∫ x, h i x ^ 2 ∂gaussianReal 0 1)) * c ^ (n - r) := by
    rw [← prod_window hr c fun i => √(∫ x, h i x ^ 2 ∂gaussianReal 0 1)]
    exact Finset.prod_congr rfl fun j _ => by by_cases hj : j.val < r <;> simp [h', hj, Real.sqrt_sq hc.le]
  simp_rw [e1, integral_mul_const] at hP
  rw [e2] at hP
  have hg : Measurable fun T : EuclideanSpace ℝ (Fin r) => ∏ i, h i (T i) :=
    Finset.measurable_prod _ fun i _ => (hm i).comp (measurable_coord i)
  rw [integral_map hmeas.aemeasurable hg.aestronglyMeasurable]
  exact le_of_mul_le_mul_right hP (pow_pos hc _)

/-- Lemma 4.1 through Cor. 4.2 on the first r of n rows: for an orthogonal projection P with leverages P_ii ≤ ½
and e ~ N(0, I), the standardised innovations u = D^{-1/2}(I − P)e satisfy
P(|(1/r)Σ_(i<r) (f_i(u_i) − E f_i(N))| ≥ η) ≤ 𝒢(s, M, η)/rˢ. -/
theorem projected_innovation_concentration {P : Matrix (Fin n) (Fin n) ℝ} (hs : Pᵀ = P) (hP : P * P = P)
    (hlev : ∀ i, P i i ≤ 1 / 2) (s : ℕ) {f : Fin n → ℝ → ℝ} (hf : ∀ i, Measurable (f i))
    (hm : ∀ i, MemLp (f i) (4 * s + 4 : ℕ) (gaussianReal 0 1)) {M η : ℝ} (hη : 0 < η) {r : ℕ} (hr : r ≤ n)
    (hM : winAvg r (fun i => ∫ x, |f i x| ^ (4 * s + 4) ∂gaussianReal 0 1) ≤ M) :
    (stdGaussian (EuclideanSpace ℝ (Fin n))).real {e | η ≤ |winAvg r fun i =>
      f i (toEuclideanCLM (𝕜 := ℝ) (projStd P) e i) - ∫ x, f i x ∂gaussianReal 0 1|} ≤ concG s M η / r ^ s := by
  have hdiag : ∀ i, projCorr P i i = 1 := fun i => projCorr_diag ((hlev i).trans_lt (by norm_num))
  set μ := multivariateGaussian 0 (projCorr P)
  set ρ : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin r) := fun T => WithLp.toLp 2 fun i => T (Fin.castLE hr i)
  have hρ : Measurable ρ := (WithLp.measurable_toLp 2 _).comp (measurable_pi_iff.2 fun i => measurable_coord _)
  have hmarg : ∀ i, (μ.map ρ).map (fun T => T i) = gaussianReal 0 1 := fun i => by
    rw [Measure.map_map (measurable_coord i) hρ]
    exact map_eval_multivariateGaussian (projCorr_posSemidef hs hP) hdiag (Fin.castLE hr i)
  have hconc := concentration_of_prodIneq
    ((prodIneq_multivariateGaussian (projCorr_posSemidef hs hP) hdiag (projCorr_le_two hs hP hlev)).window hr)
    hmarg s (f := fun i => f (Fin.castLE hr i)) (M := M) (fun i => hf _) (fun i => hm _) hη
    (by rwa [winAvg_eq hr] at hM)
  have hset : ∀ T : EuclideanSpace ℝ (Fin n), (winAvg r fun i => f i (T i) - ∫ x, f i x ∂gaussianReal 0 1)
      = (r : ℝ)⁻¹ * ∑ i : Fin r, (f (Fin.castLE hr i) (ρ T i) - ∫ x, f (Fin.castLE hr i) x ∂gaussianReal 0 1) :=
    fun T => winAvg_eq hr _
  have hB : MeasurableSet {T : EuclideanSpace ℝ (Fin r) | η ≤ |(r : ℝ)⁻¹ *
      ∑ i, (f (Fin.castLE hr i) (T i) - ∫ x, f (Fin.castLE hr i) x ∂gaussianReal 0 1)|} :=
    measurableSet_le measurable_const (measurable_const.mul (Finset.measurable_sum _ fun i _ =>
      ((hf _).comp (measurable_coord i)).sub_const _)).abs
  rw [map_measureReal_apply hρ hB, ← map_stdGaussian_projStd hs hP,
    map_measureReal_apply (toEuclideanCLM (𝕜 := ℝ) (projStd P)).continuous.measurable (hρ hB)] at hconc
  convert hconc using 2
  ext e
  simp only [Set.mem_preimage, Set.mem_ofPred_eq, hset]

end TensorEngine.Programs.Measurable
