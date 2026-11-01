/- Structural facts about the real-ratio recursion: stages extend each other, rows read only their prefix, the
   hat covariance is positive semidefinite, the first k hats of a later stage have stage k's law, and only the
   ratios of ρ matter. -/
import TensorEngine.Proofs.VardimReal.RealRecursion
import TensorEngine.Proofs.VardimReal.Propagate

open MeasureTheory ProbabilityTheory Finset
open scoped MatrixOrder RealInnerProductSpace Matrix

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ)

theorem Spec.stage_cov_of_le {k T : ℕ} (hk : k ≤ T) {i j : ℕ} (hi : i < k) (hj : j < k) :
    (S.stage ρ T).cov i j = (S.stage ρ k).cov i j := by
  induction T, hk using Nat.le_induction with
  | base => rfl
  | succ T hT ih =>
    rw [← ih]
    have h1 : ¬ (i = T ∧ j ≤ T) := fun h => by omega
    have h2 : ¬ (j = T ∧ i ≤ T) := fun h => by omega
    simp [Spec.stage, Stage.step, h1, h2]

theorem Spec.stage_coef_of_le {k T : ℕ} (hk : k ≤ T) {i : ℕ} (hi : i < k) (j : ℕ) :
    (S.stage ρ T).coef i j = (S.stage ρ k).coef i j := by
  induction T, hk using Nat.le_induction with
  | base => rfl
  | succ T hT ih =>
    rw [← ih]
    have h1 : i ≠ T := by omega
    simp [Spec.stage, Stage.step, h1]

theorem Spec.row_congr {a a' : ℕ → ℕ → ℝ} {h h' : ℕ → ℝ} {k : ℕ}
    (ha : ∀ i < k, ∀ j, a i j = a' i j) (hh : ∀ i < k, h i = h' i) : S.row a h k = S.row a' h' k := by
  induction k with
  | zero => exact Subsingleton.elim _ _
  | succ k ih =>
    have hrow := ih (fun i hi => ha i (by omega)) (fun i hi => hh i (by omega))
    simp only [Spec.row, hrow, ha k (by omega), hh k (by omega)]

theorem Spec.row_castLE (a : ℕ → ℕ → ℝ) (h : ℕ → ℝ) {k k' : ℕ} (hk : k ≤ k') (t : Fin k) :
    S.row a h k' (Fin.castLE hk t) = S.row a h k t := by
  induction k', hk using Nat.le_induction with
  | base => rfl
  | succ k' hk' ih =>
    have : Fin.castLE (hk'.trans (Nat.le_succ k')) t = Fin.castSucc (Fin.castLE hk' t) := rfl
    rw [this, Spec.row, Fin.snoc_castSucc, ih]

/-- The first k coordinates of a vector of k' ≥ k coordinates. -/
def trunc {k k' : ℕ} (hk : k ≤ k') : EuclideanSpace ℝ (Fin k') →L[ℝ] EuclideanSpace ℝ (Fin k) :=
  LinearMap.toContinuousLinearMap
    { toFun := fun x => WithLp.toLp 2 fun i => x (Fin.castLE hk i)
      map_add' := fun x y => by
        ext
        simp
      map_smul' := fun c x => by
        ext
        simp }

lemma trunc_apply {k k' : ℕ} (hk : k ≤ k') (x : EuclideanSpace ℝ (Fin k')) (i : Fin k) :
    trunc hk x i = x (Fin.castLE hk i) := rfl

/-- Truncating a centred Gaussian with covariance A to the first k coordinates gives covariance B. -/
lemma map_trunc {k k' : ℕ} (hk : k ≤ k') {A : Matrix (Fin k') (Fin k') ℝ}
    {B : Matrix (Fin k) (Fin k) ℝ} (hA : A.PosSemidef) (hB : B.PosSemidef)
    (hAB : ∀ i j : Fin k, A (Fin.castLE hk i) (Fin.castLE hk j) = B i j) :
    (multivariateGaussian 0 A).map (trunc hk) = multivariateGaussian 0 B := by
  apply IsGaussian.ext
  · simp only [id_eq, integral_id_multivariateGaussian]
    rw [ContinuousLinearMap.integral_id_map, integral_id_multivariateGaussian, map_zero]
    exact IsGaussian.integrable_id
  · rw [← ContinuousLinearMap.toBilinForm_inj]
    refine LinearMap.BilinForm.ext_basis (EuclideanSpace.basisFun (Fin k) ℝ).toBasis fun i j ↦ ?_
    rw [ContinuousLinearMap.toBilinForm_apply, ContinuousLinearMap.toBilinForm_apply,
      covarianceBilin_apply_eq_cov, covariance_map]
    · have (i : Fin k) : (fun u ↦ ⟪(EuclideanSpace.basisFun (Fin k) ℝ).toBasis i, u⟫) ∘ trunc hk =
          fun u ↦ u (Fin.castLE hk i) := by
        ext
        simp [PiLp.inner_apply, trunc_apply]
      simp_rw [this, covariance_eval_multivariateGaussian hA, hAB,
        covarianceBilin_multivariateGaussian hB]
      simp
    any_goals exact Measurable.aestronglyMeasurable (by fun_prop)
    · fun_prop
    · exact IsGaussian.memLp_two_id

/-- A function of the first k hats has the same mean under a Gaussian on more coordinates with matching marginal. -/
lemma integral_trunc {k k' : ℕ} (hk : k ≤ k') {A : Matrix (Fin k') (Fin k') ℝ}
    {B : Matrix (Fin k) (Fin k) ℝ} (hA : A.PosSemidef) (hB : B.PosSemidef)
    (hAB : ∀ i j : Fin k, A (Fin.castLE hk i) (Fin.castLE hk j) = B i j) (f : (ℕ → ℝ) → ℝ)
    (hf : ∀ h h', (∀ i < k, h i = h' i) → f h = f h')
    (hm : AEStronglyMeasurable (fun h : EuclideanSpace ℝ (Fin k) => f (padHats h))
      (multivariateGaussian 0 B)) :
    ∫ h, f (padHats h) ∂multivariateGaussian 0 A = ∫ h, f (padHats h) ∂multivariateGaussian 0 B := by
  have hpad : ∀ h : EuclideanSpace ℝ (Fin k'), f (padHats h) = f (padHats (trunc hk h)) := fun h =>
    hf _ _ fun i hi => by simp [padHats, hi, hi.trans_le hk, trunc_apply]
  have hmap := map_trunc hk hA hB hAB
  calc ∫ h, f (padHats h) ∂multivariateGaussian 0 A
      = ∫ h, f (padHats (trunc hk h)) ∂multivariateGaussian 0 A := integral_congr_ae (.of_forall hpad)
    _ = ∫ h, f (padHats h) ∂(multivariateGaussian 0 A).map (trunc hk) :=
      (integral_map (trunc hk).continuous.aemeasurable (hmap ▸ hm)).symm
    _ = _ := by rw [hmap]

/-- The input map of instruction i is Lipschitz with constant L in the ℓ¹ norm. -/
def Spec.Lip (i : ℕ) (L : ℝ) : Prop :=
  ∀ u v : Fin i → ℝ, |S.σ i * S.φ i 0 u - S.σ i * S.φ i 0 v| ≤ L * ∑ j, |u j - v j|

private lemma rowInput_diff {k i : ℕ} {L : ℝ} (hi : i ≤ k) (hL : 0 ≤ L) (hlip : S.Lip i L)
    (z z' : Fin k → ℝ) {B : ℝ} (hB : 0 ≤ B) (hz : ∀ t, |z t - z' t| ≤ B) :
    |S.rowInput z i - S.rowInput z' i| ≤ L * (i * B) := by
  unfold Spec.rowInput
  refine (hlip _ _).trans (mul_le_mul_of_nonneg_left ?_ hL)
  calc ∑ j : Fin i, |_| ≤ ∑ _j : Fin i, B := Finset.sum_le_sum fun t _ => ?_
    _ = i * B := by simp
  have ht : t.val < k := lt_of_lt_of_le t.isLt hi
  simp only [ht, dite_true]
  split_ifs
  · exact hz _
  · simpa using hB

lemma row_lip (a : ℕ → ℕ → ℝ) {L : ℝ} (hL : 0 ≤ L) (k : ℕ) (hlip : ∀ i < k, S.Lip i L) :
    ∃ C, 0 ≤ C ∧ ∀ h h' : ℕ → ℝ, ∀ t : Fin k,
      |S.row a h k t - S.row a h' k t| ≤ C * ∑ j ∈ range k, |h j - h' j| := by
  induction k with
  | zero => exact ⟨0, le_rfl, fun h h' t => t.elim0⟩
  | succ k ih =>
    obtain ⟨C, hC, hrow⟩ := ih fun i hi => hlip i (by omega)
    set A := ∑ i : Fin k, |a k i| with hA
    have hA0 : 0 ≤ A := Finset.sum_nonneg fun i _ => abs_nonneg _
    have hX : 0 ≤ A * L * k * C := by positivity
    refine ⟨C + 1 + A * L * k * C, by positivity, fun h h' t => ?_⟩
    have hS : 0 ≤ ∑ j ∈ range k, |h j - h' j| := Finset.sum_nonneg fun j _ => abs_nonneg _
    have hd : 0 ≤ |h k - h' k| := abs_nonneg _
    rw [Finset.sum_range_succ]
    refine Fin.lastCases ?_ (fun t => ?_) t
    · simp only [Spec.row, Fin.snoc_last]
      have hterm : ∀ i : Fin k, |a k i * S.rowInput (S.row a h k) i - a k i * S.rowInput (S.row a h' k) i| ≤
          |a k i| * (L * (k * (C * ∑ j ∈ range k, |h j - h' j|))) := fun i => by
        rw [← mul_sub, abs_mul]
        refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
        have := rowInput_diff S (i := i) (k := k) i.isLt.le hL (hlip i (by omega)) (S.row a h k)
          (S.row a h' k) (B := C * ∑ j ∈ range k, |h j - h' j|) (by positivity) (hrow h h')
        refine this.trans (mul_le_mul_of_nonneg_left ?_ hL)
        exact mul_le_mul_of_nonneg_right (by exact_mod_cast i.isLt.le) (by positivity)
      calc _ = |(h k - h' k) + ∑ i : Fin k, (a k i * S.rowInput (S.row a h k) i -
              a k i * S.rowInput (S.row a h' k) i)| := by
            rw [Finset.sum_sub_distrib]
            ring_nf
        _ ≤ |h k - h' k| + ∑ i : Fin k, |a k i * S.rowInput (S.row a h k) i -
              a k i * S.rowInput (S.row a h' k) i| :=
            (abs_add_le _ _).trans (add_le_add le_rfl (Finset.abs_sum_le_sum_abs _ _))
        _ ≤ |h k - h' k| + ∑ i : Fin k, |a k i| * (L * (k * (C * ∑ j ∈ range k, |h j - h' j|))) :=
            add_le_add le_rfl (Finset.sum_le_sum fun i _ => hterm i)
        _ = |h k - h' k| + A * (L * (k * (C * ∑ j ∈ range k, |h j - h' j|))) := by
            rw [← Finset.sum_mul]
        _ ≤ _ := by nlinarith [mul_nonneg hC hS, mul_nonneg hC hd, mul_nonneg hX hd, mul_nonneg hX hS]
    · simp only [Spec.row, Fin.snoc_castSucc]
      refine (hrow h h' t).trans ?_
      nlinarith [mul_nonneg hC hS, mul_nonneg hC hd, mul_nonneg hX hd, mul_nonneg hX hS]

lemma rowInput_row_lip (a : ℕ → ℕ → ℝ) {L : ℝ} (hL : 0 ≤ L) (i : ℕ) (hlip : ∀ i' ≤ i, S.Lip i' L) :
    ∃ C, 0 ≤ C ∧ ∀ h h' : ℕ → ℝ, |S.rowInput (S.row a h i) i - S.rowInput (S.row a h' i) i| ≤
      C * ∑ j ∈ range i, |h j - h' j| := by
  obtain ⟨C, hC, hrow⟩ := row_lip S a hL i fun i' hi' => hlip i' hi'.le
  refine ⟨L * (i * C), by positivity, fun h h' => ?_⟩
  have hS : 0 ≤ ∑ j ∈ range i, |h j - h' j| := Finset.sum_nonneg fun j _ => abs_nonneg _
  calc _ ≤ L * (i * (C * ∑ j ∈ range i, |h j - h' j|)) :=
        rowInput_diff S le_rfl hL (hlip i le_rfl) _ _ (by positivity) (hrow h h')
    _ = _ := by ring

/-- The input X_i of instruction i, as a function of the first k ≥ i hats, is continuous and in L² of any Gaussian. -/
lemma memLp_input (a : ℕ → ℕ → ℝ) {L : ℝ} (hL : 0 ≤ L) {i k : ℕ} (hik : i ≤ k)
    (hlip : ∀ i' ≤ i, S.Lip i' L) (μ : Measure (EuclideanSpace ℝ (Fin k))) [IsGaussian μ] :
    Continuous (fun h : EuclideanSpace ℝ (Fin k) => S.rowInput (S.row a (padHats h) i) i) ∧
      MemLp (fun h : EuclideanSpace ℝ (Fin k) => S.rowInput (S.row a (padHats h) i) i) 2 μ := by
  obtain ⟨C, hC, hX⟩ := rowInput_row_lip S a hL i hlip
  set F : EuclideanSpace ℝ (Fin k) → ℝ := fun h => S.rowInput (S.row a (padHats h) i) i with hF
  have hdist : ∀ h h' : EuclideanSpace ℝ (Fin k), dist (F h) (F h') ≤ (C * i) * dist h h' := by
    intro h h'
    rw [Real.dist_eq]
    refine (hX _ _).trans ?_
    have : ∑ j ∈ range i, |padHats h j - padHats h' j| ≤ ∑ _j ∈ range i, dist h h' := by
      refine Finset.sum_le_sum fun j hj => ?_
      have hj' : j < k := lt_of_lt_of_le (Finset.mem_range.1 hj) hik
      simp only [padHats, hj', dite_true]
      rw [← Real.norm_eq_abs, ← PiLp.sub_apply, dist_eq_norm]
      exact PiLp.norm_apply_le _ _
    calc _ ≤ C * ∑ _j ∈ range i, dist h h' := mul_le_mul_of_nonneg_left this hC
      _ = _ := by simp [mul_assoc]
  have hlipF : LipschitzWith (Real.toNNReal (C * i)) F := by
    refine LipschitzWith.of_dist_le_mul fun h h' => ?_
    rw [Real.coe_toNNReal _ (by positivity)]
    exact hdist h h'
  have hg : LipschitzWith (Real.toNNReal (C * i)) fun h => F h - F 0 := by
    refine LipschitzWith.of_dist_le_mul fun h h' => ?_
    rw [Real.coe_toNNReal _ (by positivity), Real.dist_eq, sub_sub_sub_cancel_right, ← Real.dist_eq]
    exact hdist h h'
  refine ⟨hlipF.continuous, ?_⟩
  have h2 := (hg.comp_memLp (by simp) (IsGaussian.memLp_two_id (μ := μ))).add
    (memLp_const (p := 2) (μ := μ) (F 0))
  refine h2.ae_eq (.of_forall fun h => ?_)
  simp

/-- A Gram-type matrix, constant weights on blocks of equal key, is positive semidefinite. -/
private lemma posSemidef_gram {n : ℕ} {Ω κ : Type} [MeasurableSpace Ω] {μ : Measure Ω} [DecidableEq κ] [Fintype κ]
    (key : Fin n → κ) (w : κ → ℝ) (hw : ∀ q, 0 ≤ w q) (Y : Fin n → Ω → ℝ)
    (hY : ∀ i j, Integrable (fun ω => Y i ω * Y j ω) μ) :
    (Matrix.of fun i j => if key i = key j then w (key i) * ∫ ω, Y i ω * Y j ω ∂μ else 0).PosSemidef := by
  refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
  · ext i j
    simp only [Matrix.conjTranspose_apply, Matrix.of_apply, star_trivial]
    by_cases h : key i = key j
    · simp [h, mul_comm]
    · simp [h, Ne.symm h]
  · set g : Fin n → Fin n → Ω → ℝ := fun i j ω =>
      if key i = key j then w (key i) * (x i * x j * (Y i ω * Y j ω)) else 0 with hg
    have hint : ∀ i j, Integrable (g i j) μ := fun i j => by
      by_cases h : key i = key j
      · simp only [hg, h, ↓reduceIte]
        exact ((hY i j).const_mul _).const_mul _
      · simp [hg, h]
    have hpt : ∀ ω, ∑ q, w q * (∑ i, if key i = q then x i * Y i ω else 0) ^ 2 = ∑ i, ∑ j, g i j ω := by
      intro ω
      simp_rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.sum_eq_single (key i)]
      · by_cases h : key i = key j
        · simp only [hg, h, ↓reduceIte]
          ring
        · simp [hg, h, Ne.symm h]
      · intro q _ hq
        simp [Ne.symm hq]
      · simp
    have hq : star x ⬝ᵥ (Matrix.of fun i j => if key i = key j then w (key i) * ∫ ω, Y i ω * Y j ω ∂μ
        else 0) *ᵥ x = ∫ ω, ∑ q, w q * (∑ i, if key i = q then x i * Y i ω else 0) ^ 2 ∂μ := by
      simp_rw [hpt]
      rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j]
      simp only [dotProduct, Matrix.mulVec, star_trivial, Matrix.of_apply]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [integral_finsetSum _ fun j _ => hint i j, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      by_cases h : key i = key j
      · simp only [hg, h, ↓reduceIte]
        rw [integral_const_mul, integral_const_mul]
        ring
      · simp [hg, h]
    rw [hq]
    exact integral_nonneg fun ω => Finset.sum_nonneg fun q _ => mul_nonneg (hw q) (sq_nonneg _)

lemma rowInput_row_of_le (a : ℕ → ℕ → ℝ) (h : ℕ → ℝ) {i m : ℕ} (hi : i ≤ m) :
    S.rowInput (S.row a h m) i = S.rowInput (S.row a h i) i := by
  have key : ∀ t : Fin i,
      (if hh : t.val < m then (if S.outputClass t = S.inputClass i then S.row a h m ⟨t, hh⟩ else 0) else 0) =
      (if hh : t.val < i then (if S.outputClass t = S.inputClass i then S.row a h i ⟨t, hh⟩ else 0) else 0) := by
    intro t
    have h1 : t.val < m := lt_of_lt_of_le t.isLt hi
    simp only [h1, t.isLt, dite_true]
    rw [show (⟨t.val, h1⟩ : Fin m) = Fin.castLE hi t from rfl, S.row_castLE a h hi t]
  unfold Spec.rowInput
  rw [funext key]

/-- Entry (i, j) of the covariance of stage T, written at the stage m = max i j < T where it was set. -/
lemma cov_eq {T m i j : ℕ} (hmT : m < T) (hi : i ≤ m) (hj : j ≤ m) (hij : i = m ∨ j = m) :
    (S.stage ρ T).cov i j = if S.sameClass i j then S.hatScale ρ i * (S.stage ρ m).expect m
      (fun h => S.rowInput (S.row (S.stage ρ T).coef h i) i * S.rowInput (S.row (S.stage ρ T).coef h j) j)
      else 0 := by
  have hX : ∀ (i : ℕ), i ≤ m → ∀ h, S.rowInput (S.row (S.stage ρ m).coef h m) i =
      S.rowInput (S.row (S.stage ρ T).coef h i) i := fun i hi h => by
    rw [rowInput_row_of_le S _ h hi]
    rw [S.row_congr (a' := (S.stage ρ T).coef) (h' := h) (fun i' hi' j => ?_) (fun _ _ => rfl)]
    exact (S.stage_coef_of_le ρ hmT.le (by omega) j).symm
  have hc : (i = m ∧ j ≤ m) ∨ (j = m ∧ i ≤ m) := by omega
  rw [S.stage_cov_of_le ρ (k := m + 1) hmT (by omega) (by omega)]
  simp only [Spec.stage, Stage.step, hc, ite_true, Stage.expect, hX i hi, hX j hj]

theorem Spec.stage_posSemidef {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) (hρ : ∀ c, 0 < ρ c)
    {k : ℕ} (hk : k ≤ T) : ((S.stage ρ k).hatCov k).PosSemidef := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    cases k with
    | zero =>
      refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => by simp
      ext i
      exact i.elim0
    | succ k =>
      have hkT : k < T := hk
      have hlip : ∀ i' ≤ k, S.Lip i' L := fun i' hi' => P.lipschitz i' (by omega)
      set μ := multivariateGaussian 0 ((S.stage ρ k).hatCov k) with hμ
      set X : ℕ → EuclideanSpace ℝ (Fin k) → ℝ := fun i h =>
        S.rowInput (S.row (S.stage ρ (k + 1)).coef (padHats h) i) i with hX
      have hmem : ∀ i ≤ k, Continuous (X i) ∧ MemLp (X i) 2 μ := fun i hi =>
        memLp_input S _ P.L_nonneg hi (fun i' hi' => hlip i' (hi'.trans hi)) μ
      have hmarg : ∀ i j m, i ≤ m → j ≤ m → m ≤ k →
          (S.stage ρ m).expect m (fun h => S.rowInput (S.row (S.stage ρ (k + 1)).coef h i) i *
            S.rowInput (S.row (S.stage ρ (k + 1)).coef h j) j) = ∫ h, X i h * X j h ∂μ := by
        intro i j m hi hj hm
        refine (integral_trunc hm (ih k (by omega) (by omega)) (ih m (by omega) (by omega)) ?_
          (fun h => S.rowInput (S.row (S.stage ρ (k + 1)).coef h i) i *
            S.rowInput (S.row (S.stage ρ (k + 1)).coef h j) j) ?_ ?_).symm
        · intro a b
          simp [Stage.hatCov, S.stage_cov_of_le ρ hm a.isLt b.isLt]
        · intro h h' hh
          have hrow : ∀ i ≤ m, S.rowInput (S.row (S.stage ρ (k + 1)).coef h i) i =
              S.rowInput (S.row (S.stage ρ (k + 1)).coef h' i) i := fun i hi =>
            by rw [S.row_congr (a' := (S.stage ρ (k + 1)).coef) (h' := h') (fun _ _ _ => rfl)
              (fun i' hi' => hh i' (by omega))]
          rw [hrow i hi, hrow j hj]
        · have hc : ∀ i ≤ m, Continuous fun h : EuclideanSpace ℝ (Fin m) =>
              S.rowInput (S.row (S.stage ρ (k + 1)).coef (padHats h) i) i := fun i hi =>
            (memLp_input S _ P.L_nonneg hi (fun i' hi' => hlip i' (by omega))
              (multivariateGaussian 0 ((S.stage ρ m).hatCov m))).1
          exact ((hc i hi).mul (hc j hj)).aestronglyMeasurable
      have hentry : (S.stage ρ (k + 1)).hatCov (k + 1) = Matrix.of fun i j : Fin (k + 1) =>
          if (S.mat i, S.tr i) = (S.mat j, S.tr j) then
            (fun q : Fin S.M × Bool => ρ (if q.2 then S.target q.1 else S.source q.1) / ρ (S.source q.1))
              (S.mat i, S.tr i) * ∫ h, X i h * X j h ∂μ else 0 := by
        ext i j
        have hm : max i.val j.val ≤ k := by omega
        rw [Stage.hatCov, Matrix.of_apply, Matrix.of_apply,
          cov_eq S ρ (m := max i.val j.val) (by omega) (le_max_left _ _) (le_max_right _ _)
            (by omega), Stage.expect]
        simp only [Spec.sameClass, Prod.mk.injEq]
        rw [← hmarg i j (max i.val j.val) (le_max_left _ _) (le_max_right _ _) hm]
        rfl
      rw [hentry]
      exact posSemidef_gram (fun i : Fin (k + 1) => (S.mat i, S.tr i))
        (fun q : Fin S.M × Bool => ρ (if q.2 then S.target q.1 else S.source q.1) / ρ (S.source q.1))
        (fun q => div_nonneg (hρ _).le (hρ _).le) (fun i => X i)
        fun i j => (hmem i (by omega)).2.integrable_mul (hmem j (by omega)).2

/-- The first k hats of stage T have the law of stage k's hats. -/
theorem Spec.expect_stage_of_le {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) (hρ : ∀ c, 0 < ρ c)
    {k : ℕ} (hk : k ≤ T) (f : (ℕ → ℝ) → ℝ) (hf : ∀ h h', (∀ i < k, h i = h' i) → f h = f h')
    (hm : AEStronglyMeasurable (fun h : EuclideanSpace ℝ (Fin k) => f (padHats h))
      (multivariateGaussian 0 ((S.stage ρ k).hatCov k))) :
    (S.stage ρ T).expect T f = (S.stage ρ k).expect k f :=
  integral_trunc hk (S.stage_posSemidef ρ P hρ le_rfl) (S.stage_posSemidef ρ P hρ hk)
    (fun a b => by simp [Stage.hatCov, S.stage_cov_of_le ρ hk a.isLt b.isLt]) f hf hm

/-- Only the ratios of ρ enter the recursion. -/
theorem Spec.stage_smul {κ : ℝ} (hκ : κ ≠ 0) (k : ℕ) : S.stage (fun c => κ * ρ c) k = S.stage ρ k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [Spec.stage, ih, Stage.step, Spec.aspect, Spec.hatScale, mul_div_mul_left _ _ hκ]

theorem Spec.realLimit_smul {κ : ℝ} (hκ : κ ≠ 0) {T : ℕ} (c : C) (ψ : (Fin T → ℝ) → ℝ) :
    S.realLimit (fun c => κ * ρ c) c ψ = S.realLimit ρ c ψ := by
  unfold Spec.realLimit Spec.realRow
  simp only [S.stage_smul ρ hκ]

#print axioms Spec.stage_cov_of_le
#print axioms Spec.stage_coef_of_le
#print axioms Spec.row_congr
#print axioms Spec.row_castLE
#print axioms Spec.stage_posSemidef
#print axioms Spec.expect_stage_of_le
#print axioms Spec.stage_smul
#print axioms Spec.realLimit_smul

end TensorEngine.VardimReal
