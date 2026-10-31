/- The Gram-Schmidt defect of the coupling vanishes in probability, uniformly in the inputs (task 41). Under an iid
   N(0, 1) array A, the empirical Gram matrix (1/n) ⟨A u_a, A u_b⟩ of the first K adapted vectors concentrates at
   ⟨u_a, u_b⟩ (Chebyshev over the independent rows, `rows_lln`, with fourth moments of sub-Gaussian rows:
   `gram_dev_le`); Gram-Schmidt is stable (`norm_gramSchmidtNormed_sub_le`), so
   P(δ ≤ gsDefect (1/√n) A X) ≤ C/n with C depending only on δ and K (`defect_le`). -/
import TensorEngine.Proofs.Programs.Univ.Haar.Coupling
import TensorEngine.Proofs.Programs.Univ.Layered.Moment
import TensorEngine.Proofs.Programs.Univ.Laws
import TensorEngine.Proofs.Programs.Kernel

open MeasureTheory ProbabilityTheory InnerProductSpace Finset
open scoped NNReal

noncomputable section

namespace TensorEngine.Programs.Univ.Haar

variable {n K : ℕ}

/-- The N(0, 1) entry law. -/
local notation "γ" => gaussianReal 0 1

/-- The second moments of the row G-vars of a Gaussian row: E S_a S_b = Σ_j X_ja X_jb. -/
lemma integral_rowS_mul (X : Fin n → Fin K → ℝ) (a b : Fin K) :
    ∫ w, rowS X w a * rowS X w b ∂rowLaw γ n = ∑ j, X j a * X j b := by
  have hint : ∀ s t : Fin n, Integrable (fun w : Fin n → ℝ => w s * w t) (rowLaw γ n) := fun s t =>
    (memLp_coord s).integrable_mul (memLp_coord t)
  have hexp : ∀ w : Fin n → ℝ, rowS X w a * rowS X w b = ∑ s, ∑ t, (X s a * X t b) * (w s * w t) := by
    intro w
    simp only [rowS]
    rw [sum_mul_sum]
    exact sum_congr rfl fun s _ => sum_congr rfl fun t _ => by ring
  simp_rw [hexp]
  rw [integral_finsetSum _ fun s _ => integrable_finsetSum _ fun t _ => (hint s t).const_mul _]
  simp_rw [fun s => integral_finsetSum (μ := rowLaw γ n) (s := univ)
    (f := fun t (w : Fin n → ℝ) => (X s a * X t b) * (w s * w t)) fun t _ => (hint s t).const_mul _]
  simp_rw [integral_const_mul]
  simp_rw [show rowLaw γ n = stdPi n from rfl, integral_coord_mul, mul_ite, mul_one, mul_zero, sum_ite_eq,
    mem_univ, ite_true]

/-- Fourth moments: E (S_a S_b)² ≤ 48 e^{1/2} c² for columns of squared norm ≤ 1 (c the sub-Gaussian proxy). -/
lemma integral_rowS_mul_sq_le {c : ℝ≥0} (hc : HasSubgaussianMGF id c γ) (X : Fin n → Fin K → ℝ)
    (hX : ∀ b, ∑ j, X j b ^ 2 ≤ 1) (a b : Fin K) :
    Integrable (fun w => (rowS X w a * rowS X w b) ^ 2) (rowLaw γ n) ∧
      ∫ w, (rowS X w a * rowS X w b) ^ 2 ∂rowLaw γ n ≤ 48 * Real.exp (1 / 2) * c ^ 2 := by
  have hint : ∀ b, Integrable (fun w => |rowS X w b| ^ 4) (rowLaw γ n) := fun b => by
    simpa only [Real.norm_eq_abs] using ((hasSubgaussianMGF_rowS hc X b).memLp (4 : ℝ≥0)).integrable_norm_pow'
  have hmom : ∀ b, ∫ w, |rowS X w b| ^ 4 ∂rowLaw γ n ≤ 48 * Real.exp (1 / 2) * c ^ 2 := fun b => by
    refine (integral_abs_pow_le (hasSubgaussianMGF_rowS hc X b) 4).trans ?_
    have hs : ((c * ∑ j, ‖X j b‖₊ ^ 2 : ℝ≥0) : ℝ) ≤ c := by
      simp only [NNReal.coe_mul, NNReal.coe_sum, NNReal.coe_pow, coe_nnnorm, Real.norm_eq_abs, sq_abs]
      exact mul_le_of_le_one_right c.coe_nonneg (hX b)
    have h4 : Real.sqrt ((c * ∑ j, ‖X j b‖₊ ^ 2 : ℝ≥0) : ℝ) ^ 4 ≤ (c : ℝ) ^ 2 := by
      rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, Real.sq_sqrt (NNReal.coe_nonneg _)]
      exact pow_le_pow_left₀ (NNReal.coe_nonneg _) hs 2
    have hf : ((Nat.factorial 4 : ℕ) : ℝ) = 24 := by norm_num [Nat.factorial]
    rw [hf]
    calc _ = 48 * Real.exp (1 / 2) * Real.sqrt ((c * ∑ j, ‖X j b‖₊ ^ 2 : ℝ≥0) : ℝ) ^ 4 := by ring
      _ ≤ _ := by gcongr
  have hle : ∀ w, (rowS X w a * rowS X w b) ^ 2 ≤ (|rowS X w a| ^ 4 + |rowS X w b| ^ 4) / 2 := fun w => by
    have h1 : (rowS X w a) ^ 2 = |rowS X w a| ^ 2 := (sq_abs _).symm
    have h2 : (rowS X w b) ^ 2 = |rowS X w b| ^ 2 := (sq_abs _).symm
    nlinarith [sq_nonneg (|rowS X w a| ^ 2 - |rowS X w b| ^ 2)]
  have hdom : Integrable (fun w => (|rowS X w a| ^ 4 + |rowS X w b| ^ 4) / 2) (rowLaw γ n) :=
    ((hint a).add (hint b)).div_const 2
  have hmeas : AEStronglyMeasurable (fun w => (rowS X w a * rowS X w b) ^ 2) (rowLaw γ n) :=
    ((((measurable_pi_apply a).comp (measurable_rowS X)).mul
      ((measurable_pi_apply b).comp (measurable_rowS X))).pow_const 2).aestronglyMeasurable
  refine ⟨hdom.mono' hmeas (ae_of_all _ fun w => ?_), ?_⟩
  · rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    exact hle w
  · refine (integral_mono_of_nonneg (ae_of_all _ fun w => sq_nonneg _) hdom (ae_of_all _ hle)).trans ?_
    rw [integral_div, integral_add (hint a) (hint b)]
    linarith [hmom a, hmom b]

/-- The scaled images (1/√n) A u of a vector, as row G-vars: coordinate i is (Σ_k A_ik u_k)/√n. -/
lemma toEuclideanLin_apply (A : Fin n → Fin n → ℝ) (u : E n) (i : Fin n) :
    Matrix.toEuclideanLin (Matrix.of A) u i = ∑ k, A i k * u k := by
  simp [Matrix.toLpLin_apply, Matrix.mulVec, dotProduct]

/-- **Gram concentration.** For vectors u_a, u_b of norm ≤ 1 and an iid N(0, 1) array A,
    P(η ≤ |⟨A u_a/√n, A u_b/√n⟩ − ⟨u_a, u_b⟩|) ≤ 48 e^{1/2} c² / (η² n). -/
theorem gram_dev_le {c : ℝ≥0} (hc : HasSubgaussianMGF id c γ) (hn : 0 < n) (u : Fin K → E n)
    (hu : ∀ b, ‖u b‖ ≤ 1) (a b : Fin K) {η : ℝ} (hη : 0 < η) :
    (blockLaw γ n).real {A | η ≤ |⟪(Real.sqrt n)⁻¹ • Matrix.toEuclideanLin (Matrix.of A) (u a),
        (Real.sqrt n)⁻¹ • Matrix.toEuclideanLin (Matrix.of A) (u b)⟫_ℝ - ⟪u a, u b⟫_ℝ|}
      ≤ 48 * Real.exp (1 / 2) * c ^ 2 / (η ^ 2 * n) := by
  set X : Fin n → Fin K → ℝ := fun j b => u b j
  have hX : ∀ b, ∑ j, X j b ^ 2 ≤ 1 := fun b => by
    have := EuclideanSpace.norm_sq_eq (u b)
    simp only [Real.norm_eq_abs, sq_abs] at this
    rw [← this]
    exact pow_le_one₀ (norm_nonneg _) (hu b)
  obtain ⟨hint, hmom⟩ := integral_rowS_mul_sq_le hc X hX a b
  have hnr : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hgram : ∀ A : Fin n → Fin n → ℝ, ⟪(Real.sqrt n)⁻¹ • Matrix.toEuclideanLin (Matrix.of A) (u a),
      (Real.sqrt n)⁻¹ • Matrix.toEuclideanLin (Matrix.of A) (u b)⟫_ℝ
        = (∑ i, rowS X (A i) a * rowS X (A i) b) / n := by
    intro A
    rw [real_inner_smul_left, real_inner_smul_right, ← mul_assoc, ← sq, inv_pow,
      Real.sq_sqrt hnr.le, PiLp.inner_apply, inv_mul_eq_div]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    simp only [RCLike.inner_apply, conj_trivial, toEuclideanLin_apply, rowS, X, mul_comm]
  have hmean : (∑ _i : Fin n, ∫ w, rowS X w a * rowS X w b ∂rowLaw γ n) / n = ⟪u a, u b⟫_ℝ := by
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_div_cancel_left₀ _ hnr.ne', integral_rowS_mul,
      PiLp.inner_apply]
    exact sum_congr rfl fun j _ => by simp [X, mul_comm]
  have h := rows_lln γ X (f := fun _ S => S a * S b)
    (fun _ => ((measurable_pi_apply a).mul (measurable_pi_apply b))) (fun _ => hint) hη
  simp only [hmean] at h
  simp_rw [hgram]
  refine h.trans ?_
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, div_le_div_iff₀ (by positivity) (by positivity)]
  calc n * (∫ w, (rowS X w a * rowS X w b) ^ 2 ∂rowLaw γ n) * (η ^ 2 * n)
      ≤ n * (48 * Real.exp (1 / 2) * c ^ 2) * (η ^ 2 * n) := by gcongr
    _ = _ := by ring

/-- An η ≤ 1 with K (gsConst K η)² < δ. -/
lemma exists_eta (K : ℕ) {δ : ℝ} (hδ : 0 < δ) : ∃ η : ℝ, 0 < η ∧ η ≤ 1 ∧ K * (gsConst K * η) ^ 2 < δ := by
  set g := gsConst K
  have hg := gsConst_nonneg K
  set s := Real.sqrt (δ / (K + 1))
  have hs : 0 < s := Real.sqrt_pos.2 (by positivity)
  refine ⟨min 1 (s / (g + 1)), lt_min one_pos (by positivity), min_le_left _ _, ?_⟩
  have h1 : g * min 1 (s / (g + 1)) < s := by
    calc g * min 1 (s / (g + 1)) ≤ g * (s / (g + 1)) := mul_le_mul_of_nonneg_left (min_le_right _ _) hg
      _ < s := by
        rw [mul_div_assoc', div_lt_iff₀ (by positivity)]
        nlinarith
  have h2 : (g * min 1 (s / (g + 1))) ^ 2 < δ / (K + 1) := by
    rw [← Real.sq_sqrt (show 0 ≤ δ / (K + 1) by positivity)]
    exact pow_lt_pow_left₀ h1 (by positivity) two_ne_zero
  calc (K : ℝ) * (g * min 1 (s / (g + 1))) ^ 2 ≤ (K + 1) * (g * min 1 (s / (g + 1))) ^ 2 := by
        gcongr
        linarith
    _ < (K + 1) * (δ / (K + 1)) := by gcongr
    _ = δ := by field_simp

/-- **The defect vanishes in probability, uniformly in the inputs.** -/
theorem defect_le (K : ℕ) {δ : ℝ} (hδ : 0 < δ) : ∃ C : ℝ, ∀ n, 0 < n → ∀ X : Fin K → E n,
    (blockLaw γ n).real {A | δ ≤ gsDefect (Real.sqrt n)⁻¹ (Matrix.of A) X} ≤ C / n := by
  obtain ⟨c, hc⟩ := subG_gaussian
  obtain ⟨η, hη0, hη1, hηδ⟩ := exists_eta K hδ
  refine ⟨K ^ 2 * (48 * Real.exp (1 / 2) * c ^ 2 / η ^ 2), fun n hn X => ?_⟩
  have hnr : (0 : ℝ) < n := Nat.cast_pos.2 hn
  set u := adapted X
  set ev : Fin K × Fin K → Set (Fin n → Fin n → ℝ) := fun p =>
    {A | η ≤ |⟪(Real.sqrt n)⁻¹ • Matrix.toEuclideanLin (Matrix.of A) (u (Fin.castAdd n p.1)),
      (Real.sqrt n)⁻¹ • Matrix.toEuclideanLin (Matrix.of A) (u (Fin.castAdd n p.2))⟫_ℝ
        - ⟪u (Fin.castAdd n p.1), u (Fin.castAdd n p.2)⟫_ℝ|}
  have hsub : {A | δ ≤ gsDefect (Real.sqrt n)⁻¹ (Matrix.of A) X} ⊆ ⋃ p, ev p := by
    intro A hA
    by_contra hcon
    simp only [Set.mem_iUnion, not_exists, ev, Set.mem_ofPred_eq, not_le] at hcon
    set h : Fin (K + n) → E n := fun j => (Real.sqrt n)⁻¹ • images (Matrix.of A) X j
    have hgs : gramSchmidtNormed ℝ h = gsImages (Matrix.of A) X :=
      gramSchmidtNormed_smul _ (inv_pos.2 (Real.sqrt_pos.2 hnr))
    have hG : ∀ i j : Fin (K + n), (i : ℕ) < K → (j : ℕ) < K → |⟪h i, h j⟫_ℝ - ⟪u i, u j⟫_ℝ| ≤ η := by
      intro i j hi hj
      exact (hcon (⟨i, hi⟩, ⟨j, hj⟩)).le
    have hclose := norm_gramSchmidtNormed_sub_le (orthZ_adapted X) (fun i hi => by simp [h, images, hi]) hη1 hG
    have hD : gsDefect (Real.sqrt n)⁻¹ (Matrix.of A) X ≤ K * (gsConst K * η) ^ 2 := by
      unfold gsDefect
      calc _ ≤ ∑ _j : Fin K, (gsConst K * η) ^ 2 := by
            refine sum_le_sum fun j _ => pow_le_pow_left₀ (norm_nonneg _) ?_ 2
            rw [← hgs]
            exact hclose (Fin.castAdd n j) j.isLt
        _ = _ := by simp
    exact absurd (hA.trans hD) (not_le.2 hηδ)
  refine (measureReal_mono hsub).trans ((measureReal_iUnion_fintype_le _).trans ?_)
  calc ∑ p, (blockLaw γ n).real (ev p) ≤ ∑ _p : Fin K × Fin K, 48 * Real.exp (1 / 2) * c ^ 2 / (η ^ 2 * n) :=
        sum_le_sum fun p _ => gram_dev_le hc hn _ (fun b => (orthZ_adapted X).norm_le_one _) p.1 p.2 hη0
    _ = _ := by
      rw [sum_const, card_univ, Fintype.card_prod, Fintype.card_fin, nsmul_eq_mul]
      field_simp
      push_cast
      ring

end TensorEngine.Programs.Univ.Haar
