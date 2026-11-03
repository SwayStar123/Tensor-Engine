/- Gaussian interpolation (task 41): for g ~ N(0, I_n), g' ~ N(0, I_n') independent, Y = Σ_j g_j X_j and
   Y' = Σ_j g'_j X'_j, the expectations of a C² test function with bounded derivatives satisfy
   |E f(Y) - E f(Y')| ≤ (C₂ / 2) Σ_ac |Γ_ac - Γ'_ac| (Γ, Γ' the Gram matrices of the arrays X, X'). The path
   cos θ Y + sin θ Y' has derivative sin θ cos θ Σ_ac (Γ'_ac - Γ_ac) E ∂_a∂_c f (Stein's identity). -/
import TensorEngine.Proofs.Programs.Stein
import TensorEngine.Proofs.Programs.Univ.Layered.Rows

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.Univ

variable {B n n' : ℕ}

/-- The a-th partial derivative of F at x. -/
def pd (a : Fin B) (F : (Fin B → ℝ) → ℝ) (x : Fin B → ℝ) : ℝ := fderiv ℝ F x (Pi.single a 1)

lemma fderiv_apply_eq_sum (F : (Fin B → ℝ) → ℝ) (x w : Fin B → ℝ) :
    fderiv ℝ F x w = ∑ a, w a * pd a F x := by
  have hw : w = ∑ a, w a • (Pi.single a (1 : ℝ) : Fin B → ℝ) := by
    ext b
    simp [Finset.sum_apply, Pi.single_apply]
  conv_lhs => rw [hw]
  simp [map_sum, pd]

lemma integrable_coord (j : Fin n) : Integrable (fun g : Fin n → ℝ => g j) (stdPi n) :=
  (memLp_coord (A := Fin n) j).integrable one_le_two

lemma integrable_rowS_coord (X : Fin n → Fin B → ℝ) (a : Fin B) :
    Integrable (fun g => rowS X g a) (stdPi n) :=
  integrable_finsetSum _ fun j _ => (integrable_coord j).mul_const _

/-- Stein's identity for a coordinate of Σ_j g_j X_j against a bounded C¹ function with bounded derivative. -/
lemma stein_rowS (X : Fin n → Fin B → ℝ) (a : Fin B) {h : (Fin n → ℝ) → ℝ}
    {h' : (Fin n → ℝ) → (Fin n → ℝ) →L[ℝ] ℝ} (hd : ∀ g, HasFDerivAt h (h' g) g) {C : ℝ}
    (hb : ∀ g, |h g| ≤ C) (hb' : ∀ g j, |h' g (Pi.single j 1)| ≤ C) :
    ∫ g, rowS X g a * h g ∂stdPi n = ∑ j, X j a * ∫ g, h' g (Pi.single j 1) ∂stdPi n := by
  have hint : ∀ j, Integrable (fun g : Fin n → ℝ => g j * h g) (stdPi n) := fun j => by
    have := (integrable_coord (n := n) j).bdd_mul (c := C)
      (continuous_iff_continuousAt.2 fun g => (hd g).continuousAt).aestronglyMeasurable
      (ae_of_all _ fun g => by simpa using hb g)
    simpa [mul_comm] using this
  have hsum : ∀ g, rowS X g a * h g = ∑ j, X j a * (g j * h g) := fun g => by
    simp only [rowS, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp_rw [hsum]
  rw [integral_finsetSum _ fun j _ => (hint j).const_mul _]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [integral_const_mul, stein_stdPi j hd (C := C) (q := 0) (by simpa using hb) (by simpa using hb' · j)]


/-- Σ_j g_j X_j as a continuous linear map of g. -/
def rowSL (X : Fin n → Fin B → ℝ) : (Fin n → ℝ) →L[ℝ] (Fin B → ℝ) :=
  LinearMap.toContinuousLinearMap
    { toFun := rowS X
      map_add' := fun g h => by
        ext b
        simp [rowS, add_mul, Finset.sum_add_distrib]
      map_smul' := fun c g => by
        ext b
        simp [rowS, Finset.mul_sum, mul_assoc] }

lemma rowSL_apply (X : Fin n → Fin B → ℝ) (g : Fin n → ℝ) : rowSL X g = rowS X g := rfl

lemma continuous_rowS (X : Fin n → Fin B → ℝ) : Continuous (rowS X) := (rowSL X).continuous

lemma rowS_single (X : Fin n → Fin B → ℝ) (j : Fin n) : rowS X (Pi.single j 1) = X j := by
  ext b
  simp [rowS, Pi.single_apply]

/-- The Gram matrix of an array: Γ_ac = Σ_j X_ja X_jc. -/
def gram (X : Fin n → Fin B → ℝ) (a c : Fin B) : ℝ := ∑ j, X j a * X j c

/-- A linear functional of ℝ^B is the sum over the coordinate vectors. -/
lemma clm_apply_eq_sum {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (L : (Fin B → ℝ) →L[ℝ] E)
    (w : Fin B → ℝ) : L w = ∑ c, w c • L (Pi.single c 1) := by
  have hw : w = ∑ c, w c • (Pi.single c (1 : ℝ) : Fin B → ℝ) := by
    ext b
    simp [Finset.sum_apply, Pi.single_apply]
  conv_lhs => rw [hw]
  simp [map_sum]

/-- The second partial derivative ∂_c ∂_a f. -/
def hess (f : (Fin B → ℝ) → ℝ) (c a : Fin B) (x : Fin B → ℝ) : ℝ :=
  fderiv ℝ (fderiv ℝ f) x (Pi.single c 1) (Pi.single a 1)

lemma fderiv2_apply_eq_sum (f : (Fin B → ℝ) → ℝ) (a : Fin B) (x w : Fin B → ℝ) :
    fderiv ℝ (fderiv ℝ f) x w (Pi.single a 1) = ∑ c, w c * hess f c a x := by
  rw [clm_apply_eq_sum (fderiv ℝ (fderiv ℝ f) x) w]
  simp [hess]

lemma hasFDerivAt_pd {f : (Fin B → ℝ) → ℝ} (hf : ContDiff ℝ 2 f) (a : Fin B) (x : Fin B → ℝ) :
    HasFDerivAt (pd a f) ((fderiv ℝ (fderiv ℝ f) x).flip (Pi.single a 1)) x := by
  have hd : DifferentiableAt ℝ (fderiv ℝ f) x :=
    (hf.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num) x
  have := hd.hasFDerivAt.clm_apply (hasFDerivAt_const (Pi.single a (1 : ℝ)) x)
  have h2 : HasFDerivAt (fun y => fderiv ℝ f y (Pi.single a (1 : ℝ)))
      ((fderiv ℝ (fderiv ℝ f) x).flip (Pi.single a 1)) x := by simpa using this
  exact h2


lemma norm_le_sum_abs (w : Fin B → ℝ) : ‖w‖ ≤ ∑ a, |w a| := by
  refine (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _)).2 fun a => ?_
  simpa using Finset.single_le_sum (f := fun a => |w a|) (fun _ _ => abs_nonneg _) (Finset.mem_univ a)

section Prod

variable {β : Type*} [MeasurableSpace β] (ν' : Measure β) [IsProbabilityMeasure ν']

/-- Stein's identity for the first factor of a product law, against a bounded measurable H that is C¹ in g with
    bounded integrable partial derivatives D. -/
lemma stein_rowS_prod (X : Fin n → Fin B → ℝ) (a : Fin B) {H : (Fin n → ℝ) × β → ℝ} (hH : Measurable H)
    {D : (Fin n → ℝ) × β → (Fin n → ℝ) →L[ℝ] ℝ}
    (hd : ∀ g g', HasFDerivAt (fun g => H (g, g')) (D (g, g')) g) {C : ℝ} (hb : ∀ p, |H p| ≤ C)
    (hb' : ∀ p j, |D p (Pi.single j 1)| ≤ C) (hDi : ∀ j, Integrable (fun p => D p (Pi.single j 1))
      ((stdPi n).prod ν')) :
    ∫ p, rowS X p.1 a * H p ∂(stdPi n).prod ν' = ∑ j, X j a * ∫ p, D p (Pi.single j 1) ∂(stdPi n).prod ν' := by
  have hint : Integrable (fun p : (Fin n → ℝ) × β => rowS X p.1 a * H p) ((stdPi n).prod ν') := by
    have := ((integrable_rowS_coord X a).comp_fst ν').bdd_mul (c := C) hH.aestronglyMeasurable
      (ae_of_all _ fun p => by simpa using hb p)
    simpa [mul_comm] using this
  rw [integral_prod_symm _ hint]
  have hin : ∀ g', ∫ g, rowS X g a * H (g, g') ∂stdPi n = ∑ j, X j a * ∫ g, D (g, g') (Pi.single j 1) ∂stdPi n :=
    fun g' => stein_rowS X a (hd · g') (fun g => hb _) (fun g j => hb' _ j)
  simp_rw [hin]
  rw [integral_finsetSum _ fun j _ => ((hDi j).integral_prod_right).const_mul _]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [integral_const_mul, integral_prod_symm _ (hDi j)]

end Prod

section Mix

variable (X : Fin n → Fin B → ℝ) (X' : Fin n' → Fin B → ℝ)

/-- c Σ_j g_j X_j + s Σ_j g'_j X'_j. -/
def mixY (c s : ℝ) (p : (Fin n → ℝ) × (Fin n' → ℝ)) : Fin B → ℝ :=
  c • rowS X p.1 + s • rowS X' p.2

lemma continuous_mixY (c s : ℝ) : Continuous (mixY X X' c s) :=
  Continuous.add (((continuous_rowS X).comp continuous_fst).const_smul c)
    (((continuous_rowS X').comp continuous_snd).const_smul s)

lemma hasDerivAt_mixY (θ : ℝ) (p : (Fin n → ℝ) × (Fin n' → ℝ)) :
    HasDerivAt (fun θ => mixY X X' (Real.cos θ) (Real.sin θ) p) (mixY X X' (-Real.sin θ) (Real.cos θ) p) θ :=
  ((Real.hasDerivAt_cos θ).smul_const (rowS X p.1)).add ((Real.hasDerivAt_sin θ).smul_const (rowS X' p.2))

lemma norm_mixY_le {c s : ℝ} (hc : |c| ≤ 1) (hs : |s| ≤ 1) (p : (Fin n → ℝ) × (Fin n' → ℝ)) :
    ‖mixY X X' c s p‖ ≤ ∑ a, |rowS X p.1 a| + ∑ a, |rowS X' p.2 a| := by
  refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [norm_smul, Real.norm_eq_abs]
    calc |c| * ‖rowS X p.1‖ ≤ 1 * ‖rowS X p.1‖ := mul_le_mul_of_nonneg_right hc (norm_nonneg _)
      _ ≤ _ := by rw [one_mul]; exact norm_le_sum_abs _
  · rw [norm_smul, Real.norm_eq_abs]
    calc |s| * ‖rowS X' p.2‖ ≤ 1 * ‖rowS X' p.2‖ := mul_le_mul_of_nonneg_right hs (norm_nonneg _)
      _ ≤ _ := by rw [one_mul]; exact norm_le_sum_abs _

instance : IsProbabilityMeasure ((stdPi n).prod (stdPi n')) := by
  unfold stdPi
  infer_instance

lemma integrable_abs_rowS_prod :
    Integrable (fun p : (Fin n → ℝ) × (Fin n' → ℝ) =>
      ∑ a, |rowS X p.1 a| + ∑ a, |rowS X' p.2 a|) ((stdPi n).prod (stdPi n')) := by
  refine Integrable.add (integrable_finsetSum _ fun a _ => ?_) (integrable_finsetSum _ fun a _ => ?_)
  · exact ((integrable_rowS_coord X a).abs).comp_fst _
  · exact ((integrable_rowS_coord X' a).abs).comp_snd _

lemma hasDerivAt_mix {f : (Fin B → ℝ) → ℝ} (hf : ContDiff ℝ 2 f) {C0 C1 : ℝ} (h0 : ∀ x, |f x| ≤ C0)
    (h1 : ∀ x, ‖fderiv ℝ f x‖ ≤ C1) (θ : ℝ) :
    HasDerivAt (fun θ => ∫ p, f (mixY X X' (Real.cos θ) (Real.sin θ) p) ∂(stdPi n).prod (stdPi n'))
      (∫ p, fderiv ℝ f (mixY X X' (Real.cos θ) (Real.sin θ) p) (mixY X X' (-Real.sin θ) (Real.cos θ) p)
        ∂(stdPi n).prod (stdPi n')) θ := by
  have hfc : Continuous f := hf.continuous
  have hfd : Differentiable ℝ f := hf.differentiable (by norm_num)
  have hC1 : 0 ≤ C1 := (norm_nonneg _).trans (h1 0)
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (s := Set.univ) (Filter.univ_mem)
    (F := fun θ p => f (mixY X X' (Real.cos θ) (Real.sin θ) p))
    (F' := fun θ p => fderiv ℝ f (mixY X X' (Real.cos θ) (Real.sin θ) p) (mixY X X' (-Real.sin θ) (Real.cos θ) p))
    (bound := fun p => C1 * (∑ a, |rowS X p.1 a| + ∑ a, |rowS X' p.2 a|)) ?_ ?_ ?_ ?_ ?_ ?_).2
  · exact Filter.Eventually.of_forall fun θ => (hfc.comp (continuous_mixY X X' _ _)).aestronglyMeasurable
  · exact Integrable.of_bound (hfc.comp (continuous_mixY X X' _ _)).aestronglyMeasurable C0
      (ae_of_all _ fun p => by simpa using h0 _)
  · exact ((hf.continuous_fderiv (by norm_num)).comp (continuous_mixY X X' _ _)).clm_apply
      (continuous_mixY X X' _ _) |>.aestronglyMeasurable
  · refine ae_of_all _ fun p θ' _ => ?_
    refine ((fderiv ℝ f _).le_opNorm _).trans ?_
    exact mul_le_mul (h1 _) (norm_mixY_le X X' (by simpa using Real.abs_sin_le_one θ')
      (Real.abs_cos_le_one θ') p) (norm_nonneg _) hC1
  · exact (integrable_abs_rowS_prod X X').const_mul _
  · exact ae_of_all _ fun p θ' _ => (hfd _).hasFDerivAt.comp_hasDerivAt θ' (hasDerivAt_mixY X X' θ' p)

lemma continuous_pd {f : (Fin B → ℝ) → ℝ} (hf : ContDiff ℝ 2 f) (a : Fin B) : Continuous (pd a f) :=
  (hf.continuous_fderiv (by norm_num)).clm_apply continuous_const

lemma continuous_hess {f : (Fin B → ℝ) → ℝ} (hf : ContDiff ℝ 2 f) (c a : Fin B) : Continuous (hess f c a) :=
  (((hf.fderiv_right (m := 1) (by norm_num)).continuous_fderiv (by norm_num)).clm_apply continuous_const).clm_apply
    continuous_const

/-- Stein's identity along the first Gaussian: E[Σ_j g_j X_ja ∂_a f(Y)] = c Σ_d Γ_ad E ∂_d∂_a f(Y). -/
lemma integral_stein_fst {f : (Fin B → ℝ) → ℝ} (hf : ContDiff ℝ 2 f) {C1 C2 : ℝ} (h1 : ∀ x, ‖fderiv ℝ f x‖ ≤ C1)
    (h2 : ∀ x c a, |hess f c a x| ≤ C2) (a : Fin B) (c s : ℝ) :
    ∫ p, rowS X p.1 a * pd a f (mixY X X' c s p) ∂(stdPi n).prod (stdPi n')
      = c * ∑ d, gram X a d * ∫ p, hess f d a (mixY X X' c s p) ∂(stdPi n).prod (stdPi n') := by
  have hD : ∀ p j, ((fderiv ℝ (fderiv ℝ f) (mixY X X' c s p)).flip (Pi.single a 1)
      |>.comp (c • rowSL X)) (Pi.single j 1) = c * ∑ d, X j d * hess f d a (mixY X X' c s p) := by
    intro p j
    simp only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.flip_apply, smul_apply,
      rowSL_apply, rowS_single, map_smul, smul_eq_mul]
    rw [fderiv2_apply_eq_sum]
  have hC1 : 0 ≤ C1 := (norm_nonneg _).trans (h1 0)
  have hC2 : 0 ≤ C2 := (abs_nonneg _).trans (h2 0 a a)
  set CX := ∑ j, ∑ d, |X j d|
  have hCX : 0 ≤ CX := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hdjd : ∀ j p, |c * ∑ d, X j d * hess f d a (mixY X X' c s p)| ≤ |c| * (C2 * CX) := by
    intro j p
    rw [abs_mul]
    refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc ∑ d, |X j d * hess f d a (mixY X X' c s p)| ≤ ∑ d, |X j d| * C2 :=
          Finset.sum_le_sum fun d _ => by
            rw [abs_mul]
            exact mul_le_mul_of_nonneg_left (h2 _ d a) (abs_nonneg _)
      _ = C2 * ∑ d, |X j d| := by rw [← Finset.sum_mul, mul_comm]
      _ ≤ C2 * CX := mul_le_mul_of_nonneg_left
          (Finset.single_le_sum (f := fun j => ∑ d, |X j d|) (fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _)
            (Finset.mem_univ j)) hC2
  have hcont : ∀ j, Continuous fun p : (Fin n → ℝ) × (Fin n' → ℝ) =>
      c * ∑ d, X j d * hess f d a (mixY X X' c s p) := fun j =>
    continuous_const.mul (continuous_finsetSum _ fun d _ =>
      continuous_const.mul ((continuous_hess hf d a).comp (continuous_mixY X X' c s)))
  have hst := stein_rowS_prod (stdPi n') X a (H := fun p => pd a f (mixY X X' c s p))
    ((continuous_pd hf a).comp (continuous_mixY X X' c s)).measurable
    (D := fun p => (fderiv ℝ (fderiv ℝ f) (mixY X X' c s p)).flip (Pi.single a 1) |>.comp (c • rowSL X))
    (fun g g' => by
      have hmix : HasFDerivAt (fun g => mixY X X' c s (g, g')) (c • rowSL X) g :=
        (((rowSL X).hasFDerivAt).const_smul c).add_const (s • rowS X' g')
      exact (hasFDerivAt_pd hf a _).comp g hmix)
    (C := C1 + |c| * (C2 * CX)) (fun p => by
      have : |pd a f (mixY X X' c s p)| ≤ C1 := by
        unfold pd
        have := (fderiv ℝ f (mixY X X' c s p)).le_opNorm (Pi.single a (1 : ℝ))
        rw [Pi.norm_single, norm_one, mul_one, Real.norm_eq_abs] at this
        exact this.trans (h1 _)
      have : 0 ≤ |c| * (C2 * CX) := mul_nonneg (abs_nonneg _) (mul_nonneg hC2 hCX)
      linarith)
    (fun p j => by
      rw [hD]
      have : 0 ≤ C1 := hC1
      linarith [hdjd j p])
    (fun j => by
      simp only [hD]
      exact Integrable.of_bound (hcont j).aestronglyMeasurable (|c| * (C2 * CX))
        (ae_of_all _ fun p => by simpa using hdjd j p))
  rw [hst]
  simp only [hD]
  have hi : ∀ d, Integrable (fun p : (Fin n → ℝ) × (Fin n' → ℝ) => hess f d a (mixY X X' c s p))
      ((stdPi n).prod (stdPi n')) := fun d =>
    Integrable.of_bound (((continuous_hess hf d a).comp (continuous_mixY X X' c s)).aestronglyMeasurable) C2
      (ae_of_all _ fun p => by simpa using h2 _ d a)
  simp_rw [integral_const_mul, integral_finsetSum _ fun d _ => (hi d).const_mul _, integral_const_mul]
  simp only [gram, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun j _ => ?_
  ring

/-- The same along the second Gaussian: E[Σ_j g'_j X'_ja ∂_a f(Y)] = s Σ_d Γ'_ad E ∂_d∂_a f(Y). -/
lemma integral_stein_snd {f : (Fin B → ℝ) → ℝ} (hf : ContDiff ℝ 2 f) {C1 C2 : ℝ} (h1 : ∀ x, ‖fderiv ℝ f x‖ ≤ C1)
    (h2 : ∀ x c a, |hess f c a x| ≤ C2) (a : Fin B) (c s : ℝ) :
    ∫ p, rowS X' p.2 a * pd a f (mixY X X' c s p) ∂(stdPi n).prod (stdPi n')
      = s * ∑ d, gram X' a d * ∫ p, hess f d a (mixY X X' c s p) ∂(stdPi n).prod (stdPi n') := by
  have hswap : ∀ z : (Fin n' → ℝ) × (Fin n → ℝ), mixY X X' c s z.swap = mixY X' X s c z := fun z => by
    simp [mixY, add_comm]
  have e : ∀ d, ∫ p, hess f d a (mixY X X' c s p) ∂(stdPi n).prod (stdPi n')
      = ∫ z, hess f d a (mixY X' X s c z) ∂(stdPi n').prod (stdPi n) := fun d => by
    rw [← integral_prod_swap (fun p => hess f d a (mixY X X' c s p))]
    simp_rw [hswap]
  simp_rw [e]
  rw [← integral_prod_swap (fun p => rowS X' p.2 a * pd a f (mixY X X' c s p))]
  simp_rw [hswap, Prod.snd_swap]
  exact integral_stein_fst X' X hf h1 h2 a s c

lemma integral_deriv_mix {f : (Fin B → ℝ) → ℝ} (hf : ContDiff ℝ 2 f) {C1 C2 : ℝ} (h1 : ∀ x, ‖fderiv ℝ f x‖ ≤ C1)
    (h2 : ∀ x c a, |hess f c a x| ≤ C2) (θ : ℝ) :
    ∫ p, fderiv ℝ f (mixY X X' (Real.cos θ) (Real.sin θ) p) (mixY X X' (-Real.sin θ) (Real.cos θ) p)
        ∂(stdPi n).prod (stdPi n')
      = Real.sin θ * Real.cos θ * ∑ a, ∑ d, (gram X' a d - gram X a d) *
        ∫ p, hess f d a (mixY X X' (Real.cos θ) (Real.sin θ) p) ∂(stdPi n).prod (stdPi n') := by
  have hC1 : 0 ≤ C1 := (norm_nonneg _).trans (h1 0)
  have hpd : ∀ a x, |pd a f x| ≤ C1 := fun a x => by
    unfold pd
    have := (fderiv ℝ f x).le_opNorm (Pi.single a (1 : ℝ))
    rw [Pi.norm_single, norm_one, mul_one, Real.norm_eq_abs] at this
    exact this.trans (h1 _)
  have hpt : ∀ p, fderiv ℝ f (mixY X X' (Real.cos θ) (Real.sin θ) p) (mixY X X' (-Real.sin θ) (Real.cos θ) p)
      = ∑ a, (-Real.sin θ * (rowS X p.1 a * pd a f (mixY X X' (Real.cos θ) (Real.sin θ) p))
        + Real.cos θ * (rowS X' p.2 a * pd a f (mixY X X' (Real.cos θ) (Real.sin θ) p))) := fun p => by
    rw [fderiv_apply_eq_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    simp only [mixY, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have hi1 : ∀ a, Integrable (fun p : (Fin n → ℝ) × (Fin n' → ℝ) =>
      rowS X p.1 a * pd a f (mixY X X' (Real.cos θ) (Real.sin θ) p)) ((stdPi n).prod (stdPi n')) := fun a =>
    (((integrable_rowS_coord X a).abs).comp_fst _).const_mul C1 |>.mono'
      (((continuous_apply a).comp ((continuous_rowS X).comp continuous_fst)).mul
        ((continuous_pd hf a).comp (continuous_mixY X X' _ _))).aestronglyMeasurable
      (ae_of_all _ fun p => by
        simp only [Real.norm_eq_abs, abs_mul]
        rw [mul_comm C1]
        exact mul_le_mul_of_nonneg_left (hpd a _) (abs_nonneg _))
  have hi2 : ∀ a, Integrable (fun p : (Fin n → ℝ) × (Fin n' → ℝ) =>
      rowS X' p.2 a * pd a f (mixY X X' (Real.cos θ) (Real.sin θ) p)) ((stdPi n).prod (stdPi n')) := fun a =>
    (((integrable_rowS_coord X' a).abs).comp_snd _).const_mul C1 |>.mono'
      (((continuous_apply a).comp ((continuous_rowS X').comp continuous_snd)).mul
        ((continuous_pd hf a).comp (continuous_mixY X X' _ _))).aestronglyMeasurable
      (ae_of_all _ fun p => by
        simp only [Real.norm_eq_abs, abs_mul]
        rw [mul_comm C1]
        exact mul_le_mul_of_nonneg_left (hpd a _) (abs_nonneg _))
  have hint : ∀ a, Integrable (fun p : (Fin n → ℝ) × (Fin n' → ℝ) =>
      -Real.sin θ * (rowS X p.1 a * pd a f (mixY X X' (Real.cos θ) (Real.sin θ) p))
        + Real.cos θ * (rowS X' p.2 a * pd a f (mixY X X' (Real.cos θ) (Real.sin θ) p)))
      ((stdPi n).prod (stdPi n')) := fun a => ((hi1 a).const_mul _).add ((hi2 a).const_mul _)
  simp_rw [hpt]
  rw [integral_finsetSum _ fun a _ => hint a]
  simp_rw [integral_add ((hi1 _).const_mul _) ((hi2 _).const_mul _), integral_const_mul,
    integral_stein_fst X X' hf h1 h2, integral_stein_snd X X' hf h1 h2]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp only [sub_mul, Finset.sum_sub_distrib]
  ring

lemma abs_integral_hess_le {f : (Fin B → ℝ) → ℝ} {C2 : ℝ} (h2 : ∀ x c a, |hess f c a x| ≤ C2) (c a : Fin B)
    (g : (Fin n → ℝ) × (Fin n' → ℝ) → Fin B → ℝ) :
    |∫ p, hess f c a (g p) ∂(stdPi n).prod (stdPi n')| ≤ C2 := by
  have := norm_integral_le_of_norm_le_const (μ := (stdPi n).prod (stdPi n')) (f := fun p => hess f c a (g p))
    (C := C2) (ae_of_all _ fun p => by simpa using h2 (g p) c a)
  simpa using this

/-- **Gaussian interpolation.** E f(Σ_j g_j X_j) is C₂/2-Lipschitz in the Gram matrix of X (for f ∈ C² bounded
    with bounded first and second derivatives), whatever the lengths n, n' of the arrays. -/
theorem gauss_gram_lip (X : Fin n → Fin B → ℝ) (X' : Fin n' → Fin B → ℝ) {f : (Fin B → ℝ) → ℝ}
    (hf : ContDiff ℝ 2 f) {C0 C1 C2 : ℝ} (h0 : ∀ x, |f x| ≤ C0) (h1 : ∀ x, ‖fderiv ℝ f x‖ ≤ C1)
    (h2 : ∀ x c a, |hess f c a x| ≤ C2) :
    |∫ g, f (rowS X g) ∂stdPi n - ∫ g, f (rowS X' g) ∂stdPi n'|
      ≤ C2 / 2 * ∑ a, ∑ d, |gram X a d - gram X' a d| := by
  set μ₂ := (stdPi n).prod (stdPi n')
  set Φ : ℝ → ℝ := fun θ => ∫ p, f (mixY X X' (Real.cos θ) (Real.sin θ) p) ∂μ₂ with hΦdef
  set S : ℝ → ℝ := fun θ => ∑ a, ∑ d, (gram X' a d - gram X a d) *
    ∫ p, hess f d a (mixY X X' (Real.cos θ) (Real.sin θ) p) ∂μ₂ with hS
  set D := ∑ a, ∑ d, |gram X a d - gram X' a d| with hD
  have hD0 : 0 ≤ D := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hΦ : ∀ θ, HasDerivAt Φ (Real.sin θ * Real.cos θ * S θ) θ := fun θ => by
    have := hasDerivAt_mix X X' hf h0 h1 θ
    rwa [integral_deriv_mix X X' hf h1 h2 θ] at this
  have hSb : ∀ θ, |S θ| ≤ C2 * D := fun θ => by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    rw [hD, Finset.mul_sum]
    refine Finset.sum_le_sum fun a _ => (Finset.abs_sum_le_sum_abs _ _).trans ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun d _ => ?_
    rw [abs_mul, abs_sub_comm, mul_comm C2]
    exact mul_le_mul_of_nonneg_left (abs_integral_hess_le h2 d a _) (abs_nonneg _)
  have hΦ0 : Φ 0 = ∫ g, f (rowS X g) ∂stdPi n := by
    simp only [hΦdef, Real.cos_zero, Real.sin_zero, mixY, one_smul, zero_smul, add_zero]
    have := integral_map (μ := μ₂) (φ := Prod.fst) measurable_fst.aemeasurable
      (f := fun g => f (rowS X g)) (hf.continuous.comp (continuous_rowS X)).aestronglyMeasurable
    rw [(measurePreserving_fst (μ := stdPi n) (ν := stdPi n')).map_eq] at this
    exact this.symm
  have hΦ1 : Φ (Real.pi / 2) = ∫ g, f (rowS X' g) ∂stdPi n' := by
    simp only [hΦdef, Real.cos_pi_div_two, Real.sin_pi_div_two, mixY, one_smul, zero_smul, zero_add]
    have := integral_map (μ := μ₂) (φ := Prod.snd) measurable_snd.aemeasurable
      (f := fun g => f (rowS X' g)) (hf.continuous.comp (continuous_rowS X')).aestronglyMeasurable
    rw [(measurePreserving_snd (μ := stdPi n) (ν := stdPi n')).map_eq] at this
    exact this.symm
  have key : ∀ e : ℝ, |e| = 1 → e * (Φ (Real.pi / 2) - Φ 0) ≤ C2 * D / 2 := by
    intro e he
    set h : ℝ → ℝ := fun θ => e * Φ θ - C2 * D / 2 * Real.sin θ ^ 2 with hh
    have hd : ∀ θ, HasDerivAt h (e * (Real.sin θ * Real.cos θ * S θ)
        - C2 * D / 2 * (2 * Real.sin θ * Real.cos θ)) θ := fun θ => by
      have := ((hΦ θ).const_mul e).sub (((Real.hasDerivAt_sin θ).pow 2).const_mul (C2 * D / 2))
      convert this using 1
      simp
    have hanti : AntitoneOn h (Set.Icc 0 (Real.pi / 2)) := by
      refine antitoneOn_of_deriv_nonpos (convex_Icc _ _) (continuous_iff_continuousAt.2 fun θ =>
        (hd θ).continuousAt).continuousOn (fun θ _ => (hd θ).differentiableAt.differentiableWithinAt)
        fun θ hθ => ?_
      rw [interior_Icc] at hθ
      rw [(hd θ).deriv]
      have hs : 0 ≤ Real.sin θ := Real.sin_nonneg_of_nonneg_of_le_pi hθ.1.le (by linarith [hθ.2, Real.pi_pos])
      have hc : 0 ≤ Real.cos θ := Real.cos_nonneg_of_mem_Icc ⟨by linarith [hθ.1, Real.pi_pos], hθ.2.le⟩
      have hsc : 0 ≤ Real.sin θ * Real.cos θ := mul_nonneg hs hc
      have heS : e * S θ ≤ C2 * D := by
        have := hSb θ
        rcases abs_cases e with ⟨h1, _⟩ | ⟨h1, _⟩ <;> rw [h1] at he <;> [skip; skip] <;>
          nlinarith [abs_le.1 this, he]
      nlinarith [mul_nonneg hsc (sub_nonneg.2 heS)]
    have := hanti ⟨le_rfl, by linarith [Real.pi_pos]⟩ ⟨by linarith [Real.pi_pos], le_rfl⟩
      (by linarith [Real.pi_pos])
    simp only [hh, Real.sin_pi_div_two, Real.sin_zero] at this
    linarith
  rw [← hΦ0, ← hΦ1, abs_sub_comm]
  have h1' := key 1 (by simp)
  have h2' := key (-1) (by simp)
  rw [abs_le]
  constructor <;> nlinarith

end Mix

end TensorEngine.Programs.Univ
