/- The real-ratio recursion at a size profile is the commensurate CDC limit. -/
import TensorEngine.Proofs.VardimReal.Master
import TensorEngine.Proofs.VardimReal.RealRecursionLaw
import TensorEngine.Proofs.Blocks.CDCCanonicalKernel

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.VardimReal

open Programs

section Pinv

variable {n : Type*} [Fintype n] [DecidableEq n] (G : Matrix n n ℝ)

/-- G G⁺ G = G for the spectral pseudo-inverse of a symmetric matrix. -/
theorem mul_cfc_inv_mul (hG : IsSelfAdjoint G) : G * cfc (·⁻¹ : ℝ → ℝ) G * G = G := by
  have hc : ContinuousOn (·⁻¹ : ℝ → ℝ) (spectrum ℝ G) := (Matrix.finite_spectrum G).continuousOn _
  have hi : ContinuousOn (fun x : ℝ => x) (spectrum ℝ G) := continuousOn_id
  have h1 := cfc_mul (fun x : ℝ => x) (·⁻¹ : ℝ → ℝ) G hi hc
  have h2 := cfc_mul (fun x : ℝ => x * x⁻¹) (fun x : ℝ => x) G (hi.mul hc) hi
  rw [cfc_id' ℝ G] at h1 h2
  rw [← h1, ← h2]
  nth_rw 2 [← cfc_id' ℝ G]
  refine cfc_congr fun x _ => ?_
  by_cases hx : x = 0
  · simp [hx]
  · field_simp

/-- G⁺ = G G⁺ G⁺: the pseudo-inverse maps into the range of G. -/
theorem cfc_inv_eq_mul (hG : IsSelfAdjoint G) :
    cfc (·⁻¹ : ℝ → ℝ) G = G * (cfc (·⁻¹ : ℝ → ℝ) G * cfc (·⁻¹ : ℝ → ℝ) G) := by
  have hc : ContinuousOn (·⁻¹ : ℝ → ℝ) (spectrum ℝ G) := (Matrix.finite_spectrum G).continuousOn _
  have hi : ContinuousOn (fun x : ℝ => x) (spectrum ℝ G) := continuousOn_id
  have h1 := cfc_mul (·⁻¹ : ℝ → ℝ) (·⁻¹ : ℝ → ℝ) G hc hc
  have h2 := cfc_mul (fun x : ℝ => x) (fun x : ℝ => x⁻¹ * x⁻¹) G hi (hc.mul hc)
  rw [cfc_id' ℝ G] at h2
  rw [← h1, ← h2]
  refine cfc_congr fun x _ => ?_
  by_cases hx : x = 0
  · simp [hx]
  · field_simp

variable {G}

/-- With b = G w, the coefficients κ G⁺ b solve the normal equations G a = κ b. -/
theorem mulVec_cfc_inv_normal (hG : IsSelfAdjoint G) {b w : n → ℝ} (hb : b = G *ᵥ w) (κ : ℝ) :
    G *ᵥ (κ • cfc (·⁻¹ : ℝ → ℝ) G *ᵥ b) = κ • b := by
  rw [Matrix.mulVec_smul, hb, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, mul_cfc_inv_mul G hG]

/-- G⁺ b vanishes on every index whose row of G is zero. -/
theorem cfc_inv_mulVec_eq_zero (hG : IsSelfAdjoint G) {i : n} (hi : ∀ j, G i j = 0) (b : n → ℝ) :
    (cfc (·⁻¹ : ℝ → ℝ) G *ᵥ b) i = 0 := by
  rw [cfc_inv_eq_mul G hG, ← Matrix.mulVec_mulVec]
  simp [Matrix.mulVec, dotProduct, hi]

end Pinv

section Law

variable {u m : ℕ} (X : ℕ → (Fin u → ℝ) → ℝ)

/-- A centered Gaussian vector with second moments Q has law N(0, Q). -/
theorem map_toLp_eq_multivariateGaussian
    (hX : HasGaussianLaw (fun ξ => WithLp.toLp 2 fun t : Fin m => X t ξ) (stdPi u))
    (hmean : ∀ t : Fin m, ∫ ξ, X t ξ ∂stdPi u = 0) {Q : Matrix (Fin m) (Fin m) ℝ} (hQ : Q.PosSemidef)
    (hcov : ∀ t l : Fin m, ∫ ξ, X t ξ * X l ξ ∂stdPi u = Q t l) :
    (stdPi u).map (fun ξ => WithLp.toLp 2 fun t : Fin m => X t ξ) = multivariateGaussian 0 Q := by
  have := hX.isGaussian_map
  have hL2 : ∀ t : Fin m, MemLp (X t) 2 (stdPi u) := fun t => by
    simpa using (hX.map_fun (EuclideanSpace.proj t)).memLp_two
  refine IsGaussian.ext ?_ ?_
  · rw [integral_id_multivariateGaussian', integral_map hX.aemeasurable aestronglyMeasurable_id]
    ext t
    have h := ContinuousLinearMap.integral_comp_comm (EuclideanSpace.proj (𝕜 := ℝ) t) hX.integrable
    simp only [EuclideanSpace.coe_proj] at h
    simp only [id, ← h, hmean t]
    rfl
  · ext x y
    rw [covarianceBilin_apply_pi hL2, covarianceBilin_multivariateGaussian hQ]
    have hc : ∀ t l : Fin m, cov[X t, X l; stdPi u] = Q t l := fun t l => by
      rw [covariance_eq_sub (hL2 t) (hL2 l), hmean, hmean, mul_zero, sub_zero]
      exact hcov t l
    simp only [hc, dotProduct, Matrix.mulVec, Finset.mul_sum]
    refine Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun l _ => ?_
    ring

end Law

section Recursion

variable {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ)

/-- The input X_i of instruction i in stage k, as a function of the hats. -/
def Spec.stageInput (k i : ℕ) (h : ℕ → ℝ) : ℝ := S.rowInput (S.row (S.stage ρ k).coef h k) i

/-- The reverse-history Gram C of instruction k. -/
def Spec.gram (k : ℕ) : Matrix (Fin k) (Fin k) ℝ := Matrix.of fun i j =>
  if S.reverse k i ∧ S.reverse k j then
    (S.stage ρ k).expect k (fun h => S.stageInput ρ k i h * S.stageInput ρ k j h) else 0

/-- The reverse-history cross moments b of instruction k. -/
def Spec.cross (k : ℕ) (i : Fin k) : ℝ :=
  if S.reverse k i then (S.stage ρ k).expect k (fun h => h i * S.stageInput ρ k k h) else 0

theorem Spec.stage_succ_coef (k : ℕ) {i : ℕ} (hi : i < k) :
    (S.stage ρ (k + 1)).coef k i =
      ((S.aspect ρ k)⁻¹ • cfc (·⁻¹ : ℝ → ℝ) (S.gram ρ k) *ᵥ S.cross ρ k) ⟨i, hi⟩ := by
  simp only [Spec.stage, Stage.step, dite_eq_left hi]
  rfl

theorem Spec.stage_succ_cov_old (k : ℕ) {i j : ℕ} (hi : i < k) (hj : j < k) :
    (S.stage ρ (k + 1)).cov i j = (S.stage ρ k).cov i j := by
  simp only [Spec.stage, Stage.step]
  rw [ite_eq_right (by omega)]

theorem Spec.stage_succ_cov_new (k : ℕ) {i j : ℕ} (hij : (i = k ∧ j ≤ k) ∨ (j = k ∧ i ≤ k)) :
    (S.stage ρ (k + 1)).cov i j = if S.sameClass i j then
      S.hatScale ρ i * (S.stage ρ k).expect k (fun h => S.stageInput ρ k i h * S.stageInput ρ k j h)
      else 0 := by
  simp only [Spec.stage, Stage.step]
  rw [ite_eq_left hij]
  rfl

theorem Spec.gram_isSelfAdjoint (k : ℕ) : IsSelfAdjoint (S.gram ρ k) :=
  Matrix.IsHermitian.ext fun i j => by
    simp only [Spec.gram, Matrix.of_apply, star_trivial, and_comm, mul_comm]

theorem Spec.gram_row_eq_zero {k : ℕ} {i : Fin k} (hi : ¬S.reverse k i) (j : Fin k) :
    S.gram ρ k i j = 0 := by
  simp only [Spec.gram, Matrix.of_apply, ite_eq_right (fun h : _ ∧ _ => hi h.1)]

/-- Rows are continuous in the hats when every input map σ_i φ_i(0, ·) with i < k is. -/
theorem Spec.continuous_row (a : ℕ → ℕ → ℝ) {k : ℕ}
    (hφ : ∀ i < k, Continuous fun u : Fin i → ℝ => S.σ i * S.φ i 0 u) :
    Continuous fun h : ℕ → ℝ => S.row a h k := by
  induction k with
  | zero => exact continuous_of_const fun _ _ => funext fun t => t.elim0
  | succ k ih =>
    have ih' := ih fun i hi => hφ i (by omega)
    refine ih'.finSnoc ((continuous_apply k).add (continuous_finsetSum _ fun i _ => ?_))
    refine continuous_const.mul ((hφ i (by omega)).comp (continuous_pi fun t => ?_))
    split_ifs
    · exact (continuous_apply _).comp ih'
    · exact continuous_const
    · exact continuous_const

theorem continuous_padHats (k : ℕ) : Continuous fun h : EuclideanSpace ℝ (Fin k) => padHats h :=
  continuous_pi fun i => by
    unfold padHats
    split_ifs
    · exact (EuclideanSpace.proj (𝕜 := ℝ) _).continuous
    · exact continuous_const

theorem Spec.continuous_rowInput {k : ℕ} {i : ℕ} (hi : Continuous fun u : Fin i → ℝ => S.σ i * S.φ i 0 u) :
    Continuous fun z : Fin k → ℝ => S.rowInput z i := by
  refine hi.comp (continuous_pi fun t => ?_)
  split_ifs
  · exact continuous_apply _
  · exact continuous_const
  · exact continuous_const

omit [DecidableEq C] in
variable {S} in
theorem LipschitzProgram.continuous {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) {i : ℕ} (hi : i < T) :
    Continuous fun u : Fin i → ℝ => S.σ i * S.φ i 0 u := by
  refine (LipschitzWith.of_dist_le_mul (K := (L * i).toNNReal) fun u v => ?_).continuous
  rw [Real.dist_eq, Real.coe_toNNReal _ (mul_nonneg P.L_nonneg i.cast_nonneg), mul_assoc]
  refine (P.lipschitz i hi u v).trans (mul_le_mul_of_nonneg_left ?_ P.L_nonneg)
  calc ∑ j, |u j - v j| ≤ ∑ _j : Fin i, dist u v :=
        sum_le_sum fun j _ => by simpa [Real.dist_eq] using dist_le_pi_dist u v j
    _ = i * dist u v := by simp

end Recursion

section Bridge

open Blocks Blocks.CDC Programs.GenX

variable {C : Type} [DecidableEq C] (S : Spec C) (T : ℕ) {s : C → ℕ} {D : ℕ} (hD : 0 < D)
  (hs : ∀ c, 0 < s c) (hle : ∀ c, s c ≤ D)

/-- The normalised CDC program of S at sizes s. -/
abbrev Spec.sizeCDC : CDC.Spec C D := (S.normalize T).cdc s hD hs hle

/-- The CDC Gaussian hats at channel 0 of the normalised program at sizes s, zero from T on. -/
def cdcHat (ξ : Fin (T * (D * D)) → ℝ) (t : ℕ) : ℝ :=
  if h : t < T then blockHat (S.sizeCDC T hD hs hle) ⟨t, h⟩ ⟨0, hD⟩ ξ else 0

theorem hasGaussianLaw_cdcHat (m : ℕ) :
    HasGaussianLaw (fun ξ => WithLp.toLp 2 fun t : Fin m => cdcHat S T hD hs hle ξ t)
      (stdPi (T * (D * D))) := by
  let L : (Fin T × Fin D → ℝ) →L[ℝ] (Fin m → ℝ) := ContinuousLinearMap.pi fun t =>
    if h : (t : ℕ) < T then ContinuousLinearMap.proj ((⟨t, h⟩, ⟨0, hD⟩) : Fin T × Fin D) else 0
  have hL := (hasGaussianLaw_blockHat (S.sizeCDC T hD hs hle) T).map_fun L
  convert hL.toLp_pi 2 using 3 with ξ t
  simp only [cdcHat, L, ContinuousLinearMap.pi_apply]
  funext t
  split_ifs <;> rfl

theorem integral_cdcHat (t : ℕ) : ∫ ξ, cdcHat S T hD hs hle ξ t ∂stdPi (T * (D * D)) = 0 := by
  unfold cdcHat
  split_ifs
  · exact integral_blockHat _ _ _
  · exact integral_zero _ _

/-- The hats with second moments Q on their first m coordinates have law N(0, Q). -/
theorem map_cdcHat {m : ℕ} {Q : Matrix (Fin m) (Fin m) ℝ} (hQ : Q.PosSemidef)
    (hcov : ∀ t l : Fin m, ∫ ξ, cdcHat S T hD hs hle ξ t * cdcHat S T hD hs hle ξ l ∂stdPi (T * (D * D)) =
      Q t l) :
    (stdPi (T * (D * D))).map (fun ξ => WithLp.toLp 2 fun t : Fin m => cdcHat S T hD hs hle ξ t) =
      multivariateGaussian 0 Q :=
  map_toLp_eq_multivariateGaussian (fun t ξ => cdcHat S T hD hs hle ξ t) (hasGaussianLaw_cdcHat S T hD hs hle m)
    (fun t => integral_cdcHat S T hD hs hle t) hQ hcov

/-- If the first m hats have stage law, a function of them has the stage expectation. -/
theorem integral_cdcHat_eq_expect {m : ℕ} (st : Stage)
    (hmap : (stdPi (T * (D * D))).map (fun ξ => WithLp.toLp 2 fun t : Fin m => cdcHat S T hD hs hle ξ t) =
      multivariateGaussian 0 (st.hatCov m))
    (F : (ℕ → ℝ) → ℝ) (hF : ∀ h h', (∀ i < m, h i = h' i) → F h = F h')
    (hc : Continuous fun h : EuclideanSpace ℝ (Fin m) => F (padHats h)) :
    ∫ ξ, F (cdcHat S T hD hs hle ξ) ∂stdPi (T * (D * D)) = st.expect m F := by
  have he : ∀ ξ, F (cdcHat S T hD hs hle ξ) =
      F (padHats (WithLp.toLp 2 fun t : Fin m => cdcHat S T hD hs hle ξ t)) := fun ξ =>
    hF _ _ fun i hi => by simp [padHats, hi]
  simp_rw [he]
  rw [Stage.expect, ← hmap, integral_map (hasGaussianLaw_cdcHat S T hD hs hle m).aemeasurable
    hc.aestronglyMeasurable]

/-- The real recursion's rows evaluated at the CDC hats, at ρ = s. -/
def cdcRealRow (ξ : Fin (T * (D * D)) → ℝ) : Fin T → ℝ :=
  S.row (S.stage (fun c => (s c : ℝ)) T).coef (cdcHat S T hD hs hle ξ) T

theorem momentFree_normalize : BlockMomentFree (S.sizeCDC T hD hs hle).blocks :=
  momentFree_blocks (S.normalize_momentFree T)

variable {S T hD hs hle} {L : ℝ} (P : LipschitzProgram S T L) (hPL : BlockPL (S.sizeCDC T hD hs hle).blocks)

include P in
theorem continuous_stageInput {k i : ℕ} (hk : k ≤ T) (hi : i < T) :
    Continuous fun h : EuclideanSpace ℝ (Fin k) => S.stageInput (fun c => (s c : ℝ)) k i (padHats h) :=
  (S.continuous_rowInput (P.continuous hi)).comp
    ((S.continuous_row _ fun j hj => P.continuous (by omega)).comp (continuous_padHats k))

theorem stageInput_congr (ρ : C → ℝ) {k : ℕ} (i : ℕ) {h h' : ℕ → ℝ} (hh : ∀ j < k, h j = h' j) :
    S.stageInput ρ k i h = S.stageInput ρ k i h' := by
  unfold Spec.stageInput
  rw [S.row_congr (fun _ _ _ => rfl) hh]

/-- Rows of the canonical CDC limit below k agree with the real rows at the CDC hats. -/
def RowsAgree (k : ℕ) : Prop :=
  ∀ t : Fin T, (t : ℕ) < k → ∀ ξ,
    canonicalRow (S.sizeCDC T hD hs hle) hPL T ξ t = cdcRealRow S T hD hs hle ξ t

theorem inputTest_eq_stageInput {k i : ℕ} (hk : k ≤ T) (hik : i ≤ k) (hi : i < T)
    (hrow : RowsAgree hPL k) (ξ : Fin (T * (D * D)) → ℝ) :
    inputTest (S.sizeCDC T hD hs hle) i hi.le (canonicalClassRow (S.sizeCDC T hD hs hle) hPL T (S.inputClass i) ξ) =
      S.stageInput (fun c => (s c : ℝ)) k i (cdcHat S T hD hs hle ξ) := by
  unfold inputTest Spec.stageInput Spec.rowInput
  change 1 * (if i < T then S.σ i * S.φ i 0 _ else 0) = _
  rw [ite_eq_left hi, one_mul]
  congr 2
  funext t
  rw [dite_eq_left (t.isLt.trans_le hik)]
  change (if S.outputClass t = S.inputClass i then _ else 0) = _
  split_ifs with hc
  · have h1 : canonicalClassRow (S.sizeCDC T hD hs hle) hPL T (S.inputClass i) ξ (Fin.castLE hi.le t) =
        canonicalRow (S.sizeCDC T hD hs hle) hPL T ξ (Fin.castLE hi.le t) := ite_eq_left hc
    have he : Fin.castLE hi.le t = Fin.castLE hk ⟨t, t.isLt.trans_le hik⟩ := Fin.ext rfl
    rw [h1, hrow _ (by simp only [Fin.val_castLE]; omega), cdcRealRow, he, S.row_castLE,
      S.row_congr (fun j hj l => S.stage_coef_of_le _ hk hj l) fun _ _ => rfl]
  · rfl

theorem regressionInput_eq_stageInput {k i : ℕ} (hk : k ≤ T) (hik : i ≤ k) (hi : i < T)
    (hrow : RowsAgree hPL k) (ξ : Fin (T * (D * D)) → ℝ) :
    (regressionInput (S.sizeCDC T hD hs hle) hPL T i : (Fin (T * (D * D)) → ℝ) → ℝ) ξ =
      (Real.sqrt (s (S.source (S.mat i))))⁻¹ *
        S.stageInput (fun c => (s c : ℝ)) k i (cdcHat S T hD hs hle ξ) := by
  rw [regressionInput_apply _ hPL (momentFree_normalize S T hD hs hle) hi ξ,
    history_eq_canonicalClassRow _ hPL (momentFree_normalize S T hD hs hle), scalarInput, dite_eq_left hi, one_div]
  exact congrArg _ (inputTest_eq_stageInput hPL hk hik hi hrow ξ)

variable (S T hD hs hle) in
/-- The hats below k have the law of stage k's hats. -/
def HatsAgree (k : ℕ) : Prop :=
  (stdPi (T * (D * D))).map (fun ξ => WithLp.toLp 2 fun t : Fin k => cdcHat S T hD hs hle ξ t) =
    multivariateGaussian 0 ((S.stage (fun c => (s c : ℝ)) k).hatCov k)

include P in
theorem integral_stageInput_mul {k i j : ℕ} (hk : k ≤ T) (hi : i < T) (hj : j < T)
    (hmap : HatsAgree S T hD hs hle k) :
    ∫ ξ, S.stageInput (fun c => (s c : ℝ)) k i (cdcHat S T hD hs hle ξ) *
        S.stageInput (fun c => (s c : ℝ)) k j (cdcHat S T hD hs hle ξ) ∂stdPi (T * (D * D)) =
      (S.stage (fun c => (s c : ℝ)) k).expect k
        (fun h => S.stageInput (fun c => (s c : ℝ)) k i h * S.stageInput (fun c => (s c : ℝ)) k j h) :=
  integral_cdcHat_eq_expect S T hD hs hle _ hmap
    (fun h => S.stageInput (fun c => (s c : ℝ)) k i h * S.stageInput (fun c => (s c : ℝ)) k j h)
    (fun _ _ hh => by rw [stageInput_congr _ i hh, stageInput_congr _ j hh])
    ((continuous_stageInput P hk hi).mul (continuous_stageInput P hk hj))

include P in
theorem integral_cdcHat_mul_stageInput {k i : ℕ} (hk : k < T) (hi : i < k) (hmap : HatsAgree S T hD hs hle k) :
    ∫ ξ, cdcHat S T hD hs hle ξ i * S.stageInput (fun c => (s c : ℝ)) k k (cdcHat S T hD hs hle ξ)
        ∂stdPi (T * (D * D)) =
      (S.stage (fun c => (s c : ℝ)) k).expect k (fun h => h i * S.stageInput (fun c => (s c : ℝ)) k k h) := by
  refine integral_cdcHat_eq_expect S T hD hs hle _ hmap (fun h => h i * _)
    (fun _ _ hh => by rw [hh i hi, stageInput_congr _ k hh]) ?_
  refine Continuous.mul ?_ (continuous_stageInput P hk.le hk)
  exact (continuous_apply i).comp (continuous_padHats k)

include P in
/-- The new hat covariances of stage k + 1 are the CDC hat covariances. -/
theorem integral_cdcHat_mul_new {k t l : ℕ} (hk : k < T) (htl : (t = k ∧ l ≤ k) ∨ (l = k ∧ t ≤ k))
    (hrow : RowsAgree hPL k) (hmap : HatsAgree S T hD hs hle k) :
    ∫ ξ, cdcHat S T hD hs hle ξ t * cdcHat S T hD hs hle ξ l ∂stdPi (T * (D * D)) =
      (S.stage (fun c => (s c : ℝ)) (k + 1)).cov t l := by
  have ht : t < T := by omega
  have hl : l < T := by omega
  rw [S.stage_succ_cov_new _ k htl]
  simp only [cdcHat, dite_eq_left ht, dite_eq_left hl]
  rw [blockHat_kernel_canonical _ hPL (momentFree_normalize S T hD hs hle) ⟨t, ht⟩ ⟨l, hl⟩ ⟨0, hD⟩
    ⟨0, hD⟩ (cdc_outD_pos _ t) (cdc_outD_pos _ l)]
  by_cases hc : S.sameClass t l
  · rw [ite_eq_left ⟨(Programs.cls_eq_iff _ _).2 hc, rfl⟩, ite_eq_left hc]
    have hin : S.inputClass l = S.inputClass t := by simp only [Spec.inputClass, hc.1, hc.2]
    have hint : ∀ ξ, inputTest (S.sizeCDC T hD hs hle) t ht.le
          (canonicalClassRow (S.sizeCDC T hD hs hle) hPL T (S.inputClass t) ξ) *
        inputTest (S.sizeCDC T hD hs hle) l hl.le
          (canonicalClassRow (S.sizeCDC T hD hs hle) hPL T (S.inputClass t) ξ) =
        S.stageInput (fun c => (s c : ℝ)) k t (cdcHat S T hD hs hle ξ) *
          S.stageInput (fun c => (s c : ℝ)) k l (cdcHat S T hD hs hle ξ) := fun ξ => by
      rw [inputTest_eq_stageInput hPL hk.le (by omega) ht hrow, ← hin,
        inputTest_eq_stageInput hPL hk.le (by omega) hl hrow]
    refine congrArg _ ((integral_congr_ae (ae_of_all _ hint)).trans ?_)
    exact integral_stageInput_mul P hk.le ht hl hmap
  · rw [ite_eq_right (fun h => hc ((Programs.cls_eq_iff _ _).1 h.1)), ite_eq_right hc]

omit [DecidableEq C] in
variable (S T hD hs hle) in
theorem cls_eq_opp_iff_reverse (k i : ℕ) :
    cls (S.sizeCDC T hD hs hle).mat (S.sizeCDC T hD hs hle).tr i =
      oppClass (S.sizeCDC T hD hs hle).mat (S.sizeCDC T hD hs hle).tr k ↔ S.reverse k i :=
  Programs.cls_eq_opp_iff _ _

/-- A reverse-history input is the source-normalised stage input; the source is k's. -/
theorem regressionInput_eq_reverse {k : ℕ} (hk : k < T) (hrow : RowsAgree hPL k) {i : ℕ} (hik : i ≤ k)
    (hi : i = k ∨ S.reverse k i) (ξ : Fin (T * (D * D)) → ℝ) :
    (regressionInput (S.sizeCDC T hD hs hle) hPL T i : (Fin (T * (D * D)) → ℝ) → ℝ) ξ =
      (Real.sqrt (s (S.source (S.mat k))))⁻¹ *
        S.stageInput (fun c => (s c : ℝ)) k i (cdcHat S T hD hs hle ξ) := by
  have hm : S.mat i = S.mat k := by
    rcases hi with rfl | hi
    · rfl
    · exact hi.1
  rw [regressionInput_eq_stageInput hPL hk.le hik (by omega) hrow, hm]

include P in
theorem l2Form_regressionInput {k : ℕ} (hk : k < T) (hrow : RowsAgree hPL k)
    (hmap : HatsAgree S T hD hs hle k) (i j : Fin k) (hi : S.reverse k i) :
    (if S.reverse k j then l2Form (T * (D * D)) (regressionInput (S.sizeCDC T hD hs hle) hPL T i)
      (regressionInput (S.sizeCDC T hD hs hle) hPL T j) else 0) =
      (Real.sqrt (s (S.source (S.mat k))))⁻¹ ^ 2 * S.gram (fun c => (s c : ℝ)) k i j := by
  by_cases hj : S.reverse k j
  · rw [ite_eq_left hj, l2Form_apply]
    simp_rw [regressionInput_eq_reverse hPL hk hrow i.isLt.le (Or.inr hi),
      regressionInput_eq_reverse hPL hk hrow j.isLt.le (Or.inr hj)]
    have he : ∀ ξ, (Real.sqrt (s (S.source (S.mat k))))⁻¹ *
          S.stageInput (fun c => (s c : ℝ)) k i (cdcHat S T hD hs hle ξ) *
        ((Real.sqrt (s (S.source (S.mat k))))⁻¹ *
          S.stageInput (fun c => (s c : ℝ)) k j (cdcHat S T hD hs hle ξ)) =
        (Real.sqrt (s (S.source (S.mat k))))⁻¹ ^ 2 *
          (S.stageInput (fun c => (s c : ℝ)) k i (cdcHat S T hD hs hle ξ) *
            S.stageInput (fun c => (s c : ℝ)) k j (cdcHat S T hD hs hle ξ)) := fun ξ => by ring
    simp_rw [he]
    rw [integral_const_mul, integral_stageInput_mul P hk.le (by omega) (by omega) hmap]
    simp only [Spec.gram, Matrix.of_apply, ite_eq_left (And.intro hi hj)]
  · rw [ite_eq_right hj]
    simp only [Spec.gram, Matrix.of_apply, ite_eq_right (fun h : _ ∧ _ => hj h.2), mul_zero]

include P in
theorem l2Form_regressionHat {k : ℕ} (hk : k < T) (hrow : RowsAgree hPL k)
    (hmap : HatsAgree S T hD hs hle k) (i : Fin k) (hi : S.reverse k i) :
    l2Form (T * (D * D)) (regressionHat (S.sizeCDC T hD hs hle) T i)
      (regressionInput (S.sizeCDC T hD hs hle) hPL T k) =
      (Real.sqrt (s (S.source (S.mat k))))⁻¹ * S.cross (fun c => (s c : ℝ)) k i := by
  have hiT : (i : ℕ) < T := by omega
  rw [l2Form_apply]
  simp_rw [regressionHat_apply _ hiT, regressionInput_eq_reverse hPL hk hrow le_rfl (Or.inl rfl)]
  have he : ∀ ξ, blockHat (S.sizeCDC T hD hs hle) ⟨i, hiT⟩ ⟨0, hD⟩ ξ *
        ((Real.sqrt (s (S.source (S.mat k))))⁻¹ *
          S.stageInput (fun c => (s c : ℝ)) k k (cdcHat S T hD hs hle ξ)) =
      (Real.sqrt (s (S.source (S.mat k))))⁻¹ *
        (cdcHat S T hD hs hle ξ i * S.stageInput (fun c => (s c : ℝ)) k k (cdcHat S T hD hs hle ξ)) :=
    fun ξ => by
      rw [cdcHat, dite_eq_left hiT]
      ring
  simp_rw [he]
  rw [integral_const_mul, integral_cdcHat_mul_stageInput P hk i.isLt hmap]
  simp only [Spec.cross, ite_eq_left hi]

variable (S T hD hs hle) in
theorem cdc_inD_div_outD (k : ℕ) :
    ((S.sizeCDC T hD hs hle).blocks.inD k : ℝ) / (S.sizeCDC T hD hs hle).blocks.outD k =
      (S.aspect (fun c => (s c : ℝ)) k)⁻¹ := by
  change ((if S.tr k then s (S.target (S.mat k)) else s (S.source (S.mat k)) : ℕ) : ℝ) /
      ((if S.tr k then s (S.source (S.mat k)) else s (S.target (S.mat k)) : ℕ) : ℝ) =
    ((s (S.outputClass k) : ℝ) / s (S.inputClass k))⁻¹
  unfold Spec.inputClass Spec.outputClass
  cases S.tr k <;> simp [inv_div]

include P in
/-- The canonical CDC correction is the real recursion's correction γ⁻¹ C⁺ b at the CDC hats. -/
theorem canonicalDot_eq_real {k : ℕ} (hk : k < T) (hrow : RowsAgree hPL k)
    (hmap : HatsAgree S T hD hs hle k) (ξ : Fin (T * (D * D)) → ℝ) :
    (canonicalDot (S.sizeCDC T hD hs hle) hPL (⟨k, hk⟩ : Fin T) : (Fin (T * (D * D)) → ℝ) → ℝ) ξ =
      ∑ i : Fin k, (S.stage (fun c => (s c : ℝ)) (k + 1)).coef k i *
        S.stageInput (fun c => (s c : ℝ)) k i (cdcHat S T hD hs hle ξ) := by
  set ρ : C → ℝ := fun c => (s c : ℝ)
  set G := S.gram ρ k
  set b := S.cross ρ k
  set r := Real.sqrt (s (S.source (S.mat k)))
  set γ := S.aspect ρ k
  have hr : r ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hs _)).ne'
  have hγ : γ⁻¹ = ((S.sizeCDC T hD hs hle).blocks.inD k : ℝ) / (S.sizeCDC T hD hs hle).blocks.outD k :=
    (cdc_inD_div_outD S T hD hs hle k).symm
  have hγ0 : γ ≠ 0 := by
    have hpos := div_pos ((Nat.cast_pos (α := ℝ)).2 (cdc_inD_pos (S.sizeCDC T hD hs hle) k))
      ((Nat.cast_pos (α := ℝ)).2 (cdc_outD_pos (S.sizeCDC T hD hs hle) k))
    rw [← hγ] at hpos
    exact fun h => by simp [h] at hpos
  have hG := S.gram_isSelfAdjoint ρ k
  have hnormal : ∀ i : Fin k, S.reverse k i →
      l2Form (T * (D * D)) (regressionInput (S.sizeCDC T hD hs hle) hPL T i)
        (canonicalDot (S.sizeCDC T hD hs hle) hPL (⟨k, hk⟩ : Fin T)) = γ⁻¹ * (r⁻¹ * b i) := by
    intro i hi
    rw [canonicalDot_normal (S.sizeCDC T hD hs hle) hPL (momentFree_normalize S T hD hs hle) ⟨k, hk⟩ i.isLt
      ((cls_eq_opp_iff_reverse S T hD hs hle k i).2 hi), ← hγ]
    exact congrArg _ (l2Form_regressionHat P hPL hk hrow hmap i hi)
  have hrange : ∃ w, b = G *ᵥ w := by
    have hf := canonicalDot_mem_selectedSpan (S.sizeCDC T hD hs hle) hPL (⟨k, hk⟩ : Fin T)
    obtain ⟨cc, hcc⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).mp hf
    refine ⟨(γ * r⁻¹) • cc, funext fun i => ?_⟩
    by_cases hi : S.reverse k i
    · have h1 := hnormal i hi
      rw [← hcc, map_sum] at h1
      have h2 : ∀ j : Fin k, l2Form (T * (D * D)) (regressionInput (S.sizeCDC T hD hs hle) hPL T i)
          (cc j • if cls (S.sizeCDC T hD hs hle).mat (S.sizeCDC T hD hs hle).tr j =
              oppClass (S.sizeCDC T hD hs hle).mat (S.sizeCDC T hD hs hle).tr k then
            regressionInput (S.sizeCDC T hD hs hle) hPL T j else 0) =
          cc j * (r⁻¹ ^ 2 * G i j) := fun j => by
        rw [map_smul, smul_eq_mul, ← l2Form_regressionInput P hPL hk hrow hmap i j hi]
        simp only [cls_eq_opp_iff_reverse S T hD hs hle k j]
        split_ifs <;> simp
      simp_rw [h2] at h1
      have hb : b i = r * γ * (γ⁻¹ * (r⁻¹ * b i)) := by field_simp
      simp only [Matrix.mulVec, dotProduct, Pi.smul_apply, smul_eq_mul]
      rw [hb, ← h1, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      field_simp
    · have hG0 : ∀ j, G i j = 0 := S.gram_row_eq_zero ρ hi
      simp only [b, Spec.cross, ite_eq_right hi, Matrix.mulVec, dotProduct, hG0, zero_mul, Finset.sum_const_zero]
  obtain ⟨w, hw⟩ := hrange
  set a := γ⁻¹ • cfc (·⁻¹ : ℝ → ℝ) G *ᵥ b
  have ha : G *ᵥ a = γ⁻¹ • b := mulVec_cfc_inv_normal hG hw γ⁻¹
  have ha0 : ∀ j : Fin k, ¬S.reverse k j → a j = 0 := fun j hj => by
    have hG0 : ∀ l, G j l = 0 := S.gram_row_eq_zero ρ hj
    change (γ⁻¹ • cfc (·⁻¹ : ℝ → ℝ) G *ᵥ b) j = 0
    rw [Pi.smul_apply, cfc_inv_mulVec_eq_zero hG hG0 b, smul_zero]
  have hcoef : ∀ i < k, cls (S.sizeCDC T hD hs hle).mat (S.sizeCDC T hD hs hle).tr i =
      oppClass (S.sizeCDC T hD hs hle).mat (S.sizeCDC T hD hs hle).tr k →
      1 * (∑ j : Fin k, if cls (S.sizeCDC T hD hs hle).mat (S.sizeCDC T hD hs hle).tr j =
          oppClass (S.sizeCDC T hD hs hle).mat (S.sizeCDC T hD hs hle).tr k then
        r * a j * l2Form (T * (D * D)) (regressionInput (S.sizeCDC T hD hs hle) hPL T i)
          (regressionInput (S.sizeCDC T hD hs hle) hPL T j) else 0) =
      l2Form (T * (D * D)) (regressionInput (S.sizeCDC T hD hs hle) hPL T i)
        (canonicalDot (S.sizeCDC T hD hs hle) hPL (⟨k, hk⟩ : Fin T)) := by
    intro i hi hc
    have hi' := (cls_eq_opp_iff_reverse S T hD hs hle k i).1 hc
    have h3 : ∀ j : Fin k, (if cls (S.sizeCDC T hD hs hle).mat (S.sizeCDC T hD hs hle).tr j =
          oppClass (S.sizeCDC T hD hs hle).mat (S.sizeCDC T hD hs hle).tr k then
        r * a j * l2Form (T * (D * D)) (regressionInput (S.sizeCDC T hD hs hle) hPL T i)
          (regressionInput (S.sizeCDC T hD hs hle) hPL T j) else 0) =
        r * a j * (r⁻¹ ^ 2 * G ⟨i, hi⟩ j) := fun j => by
      rw [← l2Form_regressionInput P hPL hk hrow hmap ⟨i, hi⟩ j hi', mul_ite, mul_zero]
      simp only [cls_eq_opp_iff_reverse S T hD hs hle k j]
    rw [Finset.sum_congr rfl fun j _ => h3 j, one_mul, hnormal ⟨i, hi⟩ hi']
    have h4 := congrFun ha ⟨i, hi⟩
    simp only [Matrix.mulVec, dotProduct, Pi.smul_apply, smul_eq_mul] at h4
    rw [show γ⁻¹ * (r⁻¹ * b ⟨i, hi⟩) = r⁻¹ * (γ⁻¹ * b ⟨i, hi⟩) by ring, ← h4, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    field_simp
  have hsum := pl_selectedSpan_eq_sum_of_scaled_normal_eq
    (cls (S.sizeCDC T hD hs hle).mat (S.sizeCDC T hD hs hle).tr) (regressionInput (S.sizeCDC T hD hs hle) hPL T)
    k (oppClass (S.sizeCDC T hD hs hle).mat (S.sizeCDC T hD hs hle).tr k) 1 one_ne_zero
    (fun i => l2Form (T * (D * D)) (regressionInput (S.sizeCDC T hD hs hle) hPL T i)
      (canonicalDot (S.sizeCDC T hD hs hle) hPL (⟨k, hk⟩ : Fin T)))
    (canonicalDot_mem_selectedSpan (S.sizeCDC T hD hs hle) hPL (⟨k, hk⟩ : Fin T))
    (fun i _ _ => one_mul _) (fun j => r * a j) hcoef
  rw [hsum, Submodule.coe_sum, Finset.sum_apply]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [S.stage_succ_coef ρ k j.isLt]
  by_cases hj : S.reverse k j
  · rw [ite_eq_left ((cls_eq_opp_iff_reverse S T hD hs hle k j).2 hj), Submodule.coe_smul, Pi.smul_apply,
      smul_eq_mul, regressionInput_eq_reverse hPL hk hrow j.isLt.le (Or.inr hj)]
    change r * a j * (r⁻¹ * _) = a ⟨j, j.isLt⟩ * _
    rw [Fin.eta]
    field_simp
    rfl
  · rw [ite_eq_right (fun h => hj ((cls_eq_opp_iff_reverse S T hD hs hle k j).1 h))]
    change (0 : ℝ) = a ⟨j, j.isLt⟩ * _
    rw [ha0 _ hj, zero_mul]

include P in
theorem canonicalRow_eq_real {k : ℕ} (hk : k < T) (hrow : RowsAgree hPL k)
    (hmap : HatsAgree S T hD hs hle k) (ξ : Fin (T * (D * D)) → ℝ) :
    canonicalRow (S.sizeCDC T hD hs hle) hPL T ξ ⟨k, hk⟩ = cdcRealRow S T hD hs hle ξ ⟨k, hk⟩ := by
  rw [canonicalRow, canonicalDot_eq_real P hPL hk hrow hmap ξ, cdcRealRow,
    show (⟨k, hk⟩ : Fin T) = Fin.castLE hk (Fin.last k) from Fin.ext rfl, S.row_castLE, Spec.row,
    Fin.snoc_last]
  congr 1
  · rw [cdcHat, dite_eq_left hk]
    rfl
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [S.stage_coef_of_le _ hk (Nat.lt_succ_self k), Spec.stageInput,
      S.row_congr (fun j hj l => S.stage_coef_of_le _ hk.le hj l) fun _ _ => rfl]

include P in
/-- Up to every k ≤ T, the canonical rows are the real rows and the hats have stage k's covariance. -/
theorem agree_of_le : ∀ k ≤ T, RowsAgree hPL k ∧ ∀ t l : Fin k,
    ∫ ξ, cdcHat S T hD hs hle ξ t * cdcHat S T hD hs hle ξ l ∂stdPi (T * (D * D)) =
      (S.stage (fun c => (s c : ℝ)) k).cov t l
  | 0, _ => ⟨fun t ht => absurd ht (Nat.not_lt_zero _), fun t => t.elim0⟩
  | k + 1, hk => by
    obtain ⟨hrow, hcov⟩ := agree_of_le k (by omega)
    have hmap : HatsAgree S T hD hs hle k := map_cdcHat S T hD hs hle
      (S.stage_posSemidef _ P (fun c => Nat.cast_pos.2 (hs c)) (by omega)) hcov
    refine ⟨fun t ht ξ => ?_, fun t l => ?_⟩
    · rcases Nat.lt_succ_iff_lt_or_eq.mp ht with ht | ht
      · exact hrow t ht ξ
      · obtain ⟨t, htT⟩ := t
        subst ht
        exact canonicalRow_eq_real P hPL htT hrow hmap ξ
    · by_cases htl : (t : ℕ) < k ∧ (l : ℕ) < k
      · rw [S.stage_succ_cov_old _ k htl.1 htl.2]
        exact hcov ⟨t, htl.1⟩ ⟨l, htl.2⟩
      · exact integral_cdcHat_mul_new P hPL (by omega) (by omega) hrow hmap

include P in
/-- **Real recursion = commensurate limit.** At a positive size profile s, the commensurate CDC limit of the
    normalised program is the real-ratio recursion's E ψ(Z_ρ) at ρ = s, for every measurable test ψ. -/
theorem integral_canonicalClassRow_eq_realLimit (c : C) {ψ : (Fin T → ℝ) → ℝ} (hψ : Measurable ψ) :
    ∫ ξ, ψ (canonicalClassRow (S.sizeCDC T hD hs hle) hPL T c ξ) ∂stdPi (T * (D * D)) =
      S.realLimit (fun c => (s c : ℝ)) c ψ := by
  obtain ⟨hrow, hcov⟩ := agree_of_le P hPL T le_rfl
  have hmap := map_cdcHat S T hD hs hle
    (S.stage_posSemidef _ P (fun c => Nat.cast_pos.2 (hs c)) le_rfl) hcov
  have hpad : ∀ ξ, padHats (WithLp.toLp 2 fun t : Fin T => cdcHat S T hD hs hle ξ t) =
      cdcHat S T hD hs hle ξ := fun ξ => funext fun i => by
    unfold padHats
    split_ifs with hi
    · rfl
    · simp only [cdcHat, dite_eq_right hi]
  have he : ∀ ξ, canonicalClassRow (S.sizeCDC T hD hs hle) hPL T c ξ =
      S.realRow (fun c => (s c : ℝ)) T c (WithLp.toLp 2 fun t : Fin T => cdcHat S T hD hs hle ξ t) :=
    fun ξ => funext fun k => by
      simp only [canonicalClassRow, Spec.realRow, hpad]
      congr 1
      exact hrow k k.isLt ξ
  have hc : Continuous (S.realRow (fun c => (s c : ℝ)) T c) := continuous_pi fun k => by
    unfold Spec.realRow
    split_ifs
    · exact (continuous_apply k).comp
        ((S.continuous_row _ fun i hi => P.continuous hi).comp (continuous_padHats T))
    · exact continuous_const
  simp_rw [he]
  rw [Spec.realLimit, ← hmap]
  exact (integral_map (hasGaussianLaw_cdcHat S T hD hs hle T).aemeasurable
    (hψ.comp hc.measurable).aestronglyMeasurable).symm

end Bridge

section Profile

variable {C : Type} [Fintype C]

/-- The class ratios s_j / D_j of the chosen rational profile j of ρ. -/
def profileRatio (ρ : C → ℝ) (j : ℕ) (c : C) : ℝ :=
  ((rationalApproximant ρ (profileGap j)).2 c : ℝ) / (rationalApproximant ρ (profileGap j)).1

theorem profileRatio_tendsto {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) : Tendsto (profileRatio ρ) atTop (𝓝 ρ) := by
  refine tendsto_pi_nhds.2 fun c => ?_
  have hup : Tendsto (fun j => ρ c + profileGap j) atTop (𝓝 (ρ c)) := by
    simpa using tendsto_const_nhds.add profileGap_tendsto
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hup (fun j => ?_) fun j => ?_
  · exact ((rationalApproximant_spec ρ hρ (profileGap_pos j)).2.2.1 c).1.le
  · exact ((rationalApproximant_spec ρ hρ (profileGap_pos j)).2.2.1 c).2.le

variable [DecidableEq C] (S : Spec C)

/-- **Profile limits are real-recursion limits.** The commensurate limit at the chosen rational profile j of ρ
    is E ψ(Z) of the real-ratio recursion at that profile's ratios. -/
theorem Spec.profileLimit_eq_realLimit (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) {T : ℕ} {L Lψ : ℝ}
    (P : LipschitzProgram S T L) (hLψ : 0 ≤ Lψ) (c : C) (ψ : (Fin T → ℝ) → ℝ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|) (j : ℕ) :
    S.profileLimit P ρ c ψ j = S.realLimit (profileRatio ρ j) c ψ := by
  obtain ⟨_, _, hpl⟩ := plx_of_lipschitz hLψ hψ
  have hD : ((rationalApproximant ρ (profileGap j)).1 : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.2 (rationalApproximant_spec ρ hρ (profileGap_pos j)).1.ne'
  have hr : profileRatio ρ j = fun c => ((rationalApproximant ρ (profileGap j)).1 : ℝ)⁻¹ *
      ((rationalApproximant ρ (profileGap j)).2 c : ℝ) := funext fun c => div_eq_inv_mul _ _
  rw [hr, S.realLimit_smul _ (inv_ne_zero hD)]
  exact integral_canonicalClassRow_eq_realLimit P _ c hpl.continuous.measurable

end Profile

#print axioms integral_canonicalClassRow_eq_realLimit
#print axioms Spec.profileLimit_eq_realLimit
#print axioms profileRatio_tendsto

end TensorEngine.VardimReal
