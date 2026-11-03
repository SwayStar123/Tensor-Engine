/- The real-ratio recursion at a size profile is the commensurate CDC limit. -/
import TensorEngine.Proofs.VardimReal.CfcPinv
import TensorEngine.Proofs.VardimReal.Normalize
import TensorEngine.Proofs.VardimReal.RealRecursionStep
import TensorEngine.Proofs.Blocks.CDCCanonicalKernel

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.VardimReal

open Programs

section Bridge

open Blocks Blocks.CDC Programs.GenX

variable {C : Type} [DecidableEq C] (S : Spec C) (T : ℕ) {s : C → ℕ} {D : ℕ} (hD : 0 < D)
  (hs : ∀ c, 0 < s c) (hle : ∀ c, s c ≤ D)

/-- The normalised CDC program of S at sizes s. -/
abbrev Spec.sizeCDC : CDC.Spec C D := (S.normalize T).cdc s hD hs hle

set_option hygiene false in
local notation "𝒞" => Spec.sizeCDC S T hD hs hle

set_option hygiene false in
/-- The class ratios s_c of the size profile, as the recursion's ρ. -/
local notation "ρₛ" => (fun c => (s c : ℝ))

/-- The CDC Gaussian hats at channel 0 of the normalised program at sizes s, zero from T on. -/
def cdcHat (ξ : Fin (T * (D * D)) → ℝ) (t : ℕ) : ℝ :=
  if h : t < T then blockHat 𝒞 ⟨t, h⟩ ⟨0, hD⟩ ξ else 0

theorem hasGaussianLaw_cdcHat (m : ℕ) :
    HasGaussianLaw (fun ξ => WithLp.toLp 2 fun t : Fin m => cdcHat S T hD hs hle ξ t)
      (stdPi (T * (D * D))) := by
  let L : (Fin T × Fin D → ℝ) →L[ℝ] (Fin m → ℝ) := ContinuousLinearMap.pi fun t =>
    if h : (t : ℕ) < T then ContinuousLinearMap.proj ((⟨t, h⟩, ⟨0, hD⟩) : Fin T × Fin D) else 0
  have hL := (hasGaussianLaw_blockHat 𝒞 T).map_fun L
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
  S.row (S.stage ρₛ T).coef (cdcHat S T hD hs hle ξ) T

theorem momentFree_normalize : BlockMomentFree (𝒞).blocks :=
  momentFree_blocks (S.normalize_momentFree T)

omit [DecidableEq C] in
include hs in
theorem aspect_sizes_ne_zero (k : ℕ) : S.aspect ρₛ k ≠ 0 :=
  div_ne_zero (Nat.cast_ne_zero.2 (hs _).ne') (Nat.cast_ne_zero.2 (hs _).ne')

omit [DecidableEq C] in
include hs in
theorem sqrt_size_ne_zero (c : C) : Real.sqrt (s c) ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hs c)).ne'

variable {S T hD hs hle} {L : ℝ} (P : LipschitzProgram S T L) (hPL : BlockPL (𝒞).blocks)

include P in
theorem continuous_stageInput {k i : ℕ} (hk : k ≤ T) (hik : i ≤ k) (hi : i < T) :
    Continuous fun h : EuclideanSpace ℝ (Fin k) => (S.stage ρₛ k).input S k i (padHats h) := by
  obtain ⟨K, hK, hX⟩ := S.exists_prefixLip_rowInput P (S.stage ρₛ k).coef hk hik hi
  exact hX.continuous hK k

theorem stageInput_congr (ρ : C → ℝ) {k : ℕ} (i : ℕ) {h h' : ℕ → ℝ} (hh : ∀ j < k, h j = h' j) :
    (S.stage ρ k).input S k i h = (S.stage ρ k).input S k i h' := by
  unfold Stage.input
  rw [S.row_congr (fun _ _ _ => rfl) hh]

/-- Rows of the canonical CDC limit below k agree with the real rows at the CDC hats. -/
def RowsAgree (k : ℕ) : Prop :=
  ∀ t : Fin T, (t : ℕ) < k → ∀ ξ,
    canonicalRow 𝒞 hPL T ξ t = cdcRealRow S T hD hs hle ξ t

theorem inputTest_eq_stageInput {k i : ℕ} (hk : k ≤ T) (hik : i ≤ k) (hi : i < T)
    (hrow : RowsAgree hPL k) (ξ : Fin (T * (D * D)) → ℝ) :
    inputTest 𝒞 i hi.le (canonicalClassRow 𝒞 hPL T (S.inputClass i) ξ) =
      (S.stage ρₛ k).input S k i (cdcHat S T hD hs hle ξ) := by
  unfold inputTest Stage.input Spec.rowInput
  change 1 * (if i < T then S.σ i * S.φ i 0 _ else 0) = _
  rw [ite_eq_left hi, one_mul]
  congr 2
  funext t
  rw [dite_eq_left (t.isLt.trans_le hik)]
  change (if S.outputClass t = S.inputClass i then _ else 0) = _
  split_ifs with hc
  · have h1 : canonicalClassRow 𝒞 hPL T (S.inputClass i) ξ (Fin.castLE hi.le t) =
        canonicalRow 𝒞 hPL T ξ (Fin.castLE hi.le t) := ite_eq_left hc
    have he : Fin.castLE hi.le t = Fin.castLE hk ⟨t, t.isLt.trans_le hik⟩ := Fin.ext rfl
    rw [h1, hrow _ (by simp only [Fin.val_castLE]; omega), cdcRealRow, he, S.row_castLE,
      S.row_congr (fun j hj l => S.stage_coef_of_le _ hk hj l) fun _ _ => rfl]
  · rfl

variable (S T hD hs hle) in
/-- The hats below k have the law of stage k's hats. -/
def HatsAgree (k : ℕ) : Prop :=
  (stdPi (T * (D * D))).map (fun ξ => WithLp.toLp 2 fun t : Fin k => cdcHat S T hD hs hle ξ t) =
    multivariateGaussian 0 ((S.stage ρₛ k).hatCov k)

include P in
theorem integral_stageInput_mul {k i j : ℕ} (hk : k ≤ T) (hik : i ≤ k) (hjk : j ≤ k) (hi : i < T)
    (hj : j < T)
    (hmap : HatsAgree S T hD hs hle k) :
    ∫ ξ, (S.stage ρₛ k).input S k i (cdcHat S T hD hs hle ξ) *
        (S.stage ρₛ k).input S k j (cdcHat S T hD hs hle ξ) ∂stdPi (T * (D * D)) =
      (S.stage ρₛ k).expect k
        (fun h => (S.stage ρₛ k).input S k i h * (S.stage ρₛ k).input S k j h) :=
  integral_cdcHat_eq_expect S T hD hs hle _ hmap
    (fun h => (S.stage ρₛ k).input S k i h * (S.stage ρₛ k).input S k j h)
    (fun _ _ hh => by rw [stageInput_congr _ i hh, stageInput_congr _ j hh])
    ((continuous_stageInput P hk hik hi).mul (continuous_stageInput P hk hjk hj))

include P in
theorem integral_cdcHat_mul_stageInput {k i : ℕ} (hk : k < T) (hi : i < k) (hmap : HatsAgree S T hD hs hle k) :
    ∫ ξ, cdcHat S T hD hs hle ξ i * (S.stage ρₛ k).input S k k (cdcHat S T hD hs hle ξ)
        ∂stdPi (T * (D * D)) =
      (S.stage ρₛ k).expect k (fun h => h i * (S.stage ρₛ k).input S k k h) := by
  refine integral_cdcHat_eq_expect S T hD hs hle _ hmap (fun h => h i * _)
    (fun _ _ hh => by rw [hh i hi, stageInput_congr _ k hh]) ?_
  exact ((prefixLip_coord hi).continuous zero_le_one k).mul (continuous_stageInput P hk.le le_rfl hk)

include P in
/-- The new hat covariances of stage k + 1 are the CDC hat covariances. -/
theorem integral_cdcHat_mul_new {k t l : ℕ} (hk : k < T) (htl : (t = k ∧ l ≤ k) ∨ (l = k ∧ t ≤ k))
    (hrow : RowsAgree hPL k) (hmap : HatsAgree S T hD hs hle k) :
    ∫ ξ, cdcHat S T hD hs hle ξ t * cdcHat S T hD hs hle ξ l ∂stdPi (T * (D * D)) =
      (S.stage ρₛ (k + 1)).cov t l := by
  have ht : t < T := by omega
  have hl : l < T := by omega
  rw [S.stage_succ_cov_new _ k htl]
  simp only [cdcHat, dite_eq_left ht, dite_eq_left hl]
  rw [blockHat_kernel_canonical _ hPL (momentFree_normalize S T hD hs hle) ⟨t, ht⟩ ⟨l, hl⟩ ⟨0, hD⟩
    ⟨0, hD⟩ (cdc_outD_pos _ t) (cdc_outD_pos _ l)]
  by_cases hc : S.sameClass t l
  · rw [ite_eq_left ⟨(Programs.cls_eq_iff _ _).2 hc, rfl⟩, ite_eq_left hc]
    have hin : S.inputClass l = S.inputClass t := by simp only [Spec.inputClass, hc.1, hc.2]
    have hint : ∀ ξ, inputTest 𝒞 t ht.le
          (canonicalClassRow 𝒞 hPL T (S.inputClass t) ξ) *
        inputTest 𝒞 l hl.le
          (canonicalClassRow 𝒞 hPL T (S.inputClass t) ξ) =
        (S.stage ρₛ k).input S k t (cdcHat S T hD hs hle ξ) *
          (S.stage ρₛ k).input S k l (cdcHat S T hD hs hle ξ) := fun ξ => by
      rw [inputTest_eq_stageInput hPL hk.le (by omega) ht hrow, ← hin,
        inputTest_eq_stageInput hPL hk.le (by omega) hl hrow]
    refine congrArg _ ((integral_congr_ae (ae_of_all _ hint)).trans ?_)
    exact integral_stageInput_mul P hk.le (by omega) (by omega) ht hl hmap
  · rw [ite_eq_right (fun h => hc ((Programs.cls_eq_iff _ _).1 h.1)), ite_eq_right hc]

omit [DecidableEq C] in
variable (S T hD hs hle) in
theorem cls_eq_opp_iff_reverse (k i : ℕ) :
    cls (𝒞).mat (𝒞).tr i =
      oppClass (𝒞).mat (𝒞).tr k ↔ S.reverse k i :=
  Programs.cls_eq_opp_iff _ _

/-- A reverse-history input is the source-normalised stage input; the source is k's. -/
theorem regressionInput_eq_reverse {k : ℕ} (hk : k < T) (hrow : RowsAgree hPL k) {i : ℕ} (hik : i ≤ k)
    (hi : i = k ∨ S.reverse k i) (ξ : Fin (T * (D * D)) → ℝ) :
    (regressionInput 𝒞 hPL T i : (Fin (T * (D * D)) → ℝ) → ℝ) ξ =
      (Real.sqrt (s (S.source (S.mat k))))⁻¹ *
        (S.stage ρₛ k).input S k i (cdcHat S T hD hs hle ξ) := by
  have hm : S.mat i = S.mat k := by
    rcases hi with rfl | hi
    · rfl
    · exact hi.1
  have hiT : i < T := by omega
  rw [regressionInput_apply _ hPL (momentFree_normalize S T hD hs hle) hiT ξ,
    history_eq_canonicalClassRow _ hPL (momentFree_normalize S T hD hs hle), scalarInput, dite_eq_left hiT, one_div]
  change (Real.sqrt (s (S.source (S.mat i))))⁻¹ * _ = _
  rw [hm]
  exact congrArg _ (inputTest_eq_stageInput hPL hk.le hik hiT hrow ξ)

include P in
theorem l2Form_regressionInput {k : ℕ} (hk : k < T) (hrow : RowsAgree hPL k)
    (hmap : HatsAgree S T hD hs hle k) (i j : Fin k) (hi : S.reverse k i) :
    (if S.reverse k j then l2Form (T * (D * D)) (regressionInput 𝒞 hPL T i)
      (regressionInput 𝒞 hPL T j) else 0) =
      (Real.sqrt (s (S.source (S.mat k))))⁻¹ ^ 2 * (S.stage ρₛ k).gram S k i j := by
  by_cases hj : S.reverse k j
  · rw [ite_eq_left hj, l2Form_apply]
    simp_rw [regressionInput_eq_reverse hPL hk hrow i.isLt.le (Or.inr hi),
      regressionInput_eq_reverse hPL hk hrow j.isLt.le (Or.inr hj)]
    have he : ∀ ξ, (Real.sqrt (s (S.source (S.mat k))))⁻¹ *
          (S.stage ρₛ k).input S k i (cdcHat S T hD hs hle ξ) *
        ((Real.sqrt (s (S.source (S.mat k))))⁻¹ *
          (S.stage ρₛ k).input S k j (cdcHat S T hD hs hle ξ)) =
        (Real.sqrt (s (S.source (S.mat k))))⁻¹ ^ 2 *
          ((S.stage ρₛ k).input S k i (cdcHat S T hD hs hle ξ) *
            (S.stage ρₛ k).input S k j (cdcHat S T hD hs hle ξ)) := fun ξ => by ring
    simp_rw [he]
    rw [integral_const_mul, integral_stageInput_mul P hk.le i.isLt.le j.isLt.le (by omega) (by omega) hmap]
    simp only [Stage.gram, Matrix.of_apply, ite_eq_left (And.intro hi hj)]
  · rw [ite_eq_right hj]
    simp only [Stage.gram, Matrix.of_apply, ite_eq_right (fun h : _ ∧ _ => hj h.2), mul_zero]

include P in
theorem l2Form_regressionHat {k : ℕ} (hk : k < T) (hrow : RowsAgree hPL k)
    (hmap : HatsAgree S T hD hs hle k) (i : Fin k) (hi : S.reverse k i) :
    l2Form (T * (D * D)) (regressionHat 𝒞 T i)
      (regressionInput 𝒞 hPL T k) =
      (Real.sqrt (s (S.source (S.mat k))))⁻¹ * (S.stage ρₛ k).cross S k i := by
  have hiT : (i : ℕ) < T := by omega
  rw [l2Form_apply]
  simp_rw [regressionHat_apply _ hiT, regressionInput_eq_reverse hPL hk hrow le_rfl (Or.inl rfl)]
  have he : ∀ ξ, blockHat 𝒞 ⟨i, hiT⟩ ⟨0, hD⟩ ξ *
        ((Real.sqrt (s (S.source (S.mat k))))⁻¹ *
          (S.stage ρₛ k).input S k k (cdcHat S T hD hs hle ξ)) =
      (Real.sqrt (s (S.source (S.mat k))))⁻¹ *
        (cdcHat S T hD hs hle ξ i * (S.stage ρₛ k).input S k k (cdcHat S T hD hs hle ξ)) :=
    fun ξ => by
      rw [cdcHat, dite_eq_left hiT]
      ring
  simp_rw [he]
  rw [integral_const_mul, integral_cdcHat_mul_stageInput P hk i.isLt hmap]
  simp only [Stage.cross, ite_eq_left hi]

variable (S T hD hs hle) in
theorem cdc_inD_div_outD (k : ℕ) :
    ((𝒞).blocks.inD k : ℝ) / (𝒞).blocks.outD k =
      (S.aspect ρₛ k)⁻¹ := by
  change ((if S.tr k then s (S.target (S.mat k)) else s (S.source (S.mat k)) : ℕ) : ℝ) /
      ((if S.tr k then s (S.source (S.mat k)) else s (S.target (S.mat k)) : ℕ) : ℝ) =
    ((s (S.outputClass k) : ℝ) / s (S.inputClass k))⁻¹
  unfold Spec.inputClass Spec.outputClass
  cases S.tr k <;> simp [inv_div]

include P in
/-- The canonical correction's inner products with the reverse-history regression inputs are γ⁻¹ r⁻¹ b. -/
theorem l2Form_canonicalDot {k : ℕ} (hk : k < T) (hrow : RowsAgree hPL k) (hmap : HatsAgree S T hD hs hle k)
    (i : Fin k) (hi : S.reverse k i) :
    l2Form (T * (D * D)) (regressionInput 𝒞 hPL T i) (canonicalDot 𝒞 hPL (⟨k, hk⟩ : Fin T)) =
      (S.aspect ρₛ k)⁻¹ * ((Real.sqrt (s (S.source (S.mat k))))⁻¹ * (S.stage ρₛ k).cross S k i) := by
  rw [canonicalDot_normal 𝒞 hPL (momentFree_normalize S T hD hs hle) ⟨k, hk⟩ i.isLt
    ((cls_eq_opp_iff_reverse S T hD hs hle k i).2 hi), cdc_inD_div_outD S T hD hs hle k]
  exact congrArg _ (l2Form_regressionHat P hPL hk hrow hmap i hi)

include P in
/-- The cross vector b of instruction k lies in the range of its Gram matrix G. -/
theorem cross_mem_range_gram {k : ℕ} (hk : k < T) (hrow : RowsAgree hPL k) (hmap : HatsAgree S T hD hs hle k) :
    ∃ w, (S.stage ρₛ k).cross S k = (S.stage ρₛ k).gram S k *ᵥ w := by
  have hnormal := l2Form_canonicalDot P hPL hk hrow hmap
  set G := (S.stage ρₛ k).gram S k
  set b := (S.stage ρₛ k).cross S k
  set r := Real.sqrt (s (S.source (S.mat k)))
  set γ := S.aspect ρₛ k
  have hr : r ≠ 0 := sqrt_size_ne_zero hs _
  have hγ0 : γ ≠ 0 := aspect_sizes_ne_zero S hs k
  obtain ⟨cc, hcc⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).mp
    (canonicalDot_mem_selectedSpan 𝒞 hPL (⟨k, hk⟩ : Fin T))
  refine ⟨(γ * r⁻¹) • cc, funext fun i => ?_⟩
  by_cases hi : S.reverse k i
  · have h1 := hnormal i hi
    rw [← hcc, map_sum] at h1
    have h2 : ∀ j : Fin k, l2Form (T * (D * D)) (regressionInput 𝒞 hPL T i)
        (cc j • if cls (𝒞).mat (𝒞).tr j = oppClass (𝒞).mat (𝒞).tr k then regressionInput 𝒞 hPL T j else 0) =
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
  · have hG0 : ∀ j, G i j = 0 := (S.stage ρₛ k).gram_row_eq_zero S hi
    simp only [b, Stage.cross, ite_eq_right hi, Matrix.mulVec, dotProduct, hG0, zero_mul, Finset.sum_const_zero]

include P in
/-- The canonical CDC correction is the real recursion's correction γ⁻¹ G⁺ b at the CDC hats. -/
theorem canonicalDot_eq_real {k : ℕ} (hk : k < T) (hrow : RowsAgree hPL k)
    (hmap : HatsAgree S T hD hs hle k) (ξ : Fin (T * (D * D)) → ℝ) :
    (canonicalDot 𝒞 hPL (⟨k, hk⟩ : Fin T) : (Fin (T * (D * D)) → ℝ) → ℝ) ξ =
      ∑ i : Fin k, (S.stage ρₛ (k + 1)).coef k i *
        (S.stage ρₛ k).input S k i (cdcHat S T hD hs hle ξ) := by
  have hnormal := l2Form_canonicalDot P hPL hk hrow hmap
  obtain ⟨w, hw⟩ := cross_mem_range_gram P hPL hk hrow hmap
  set ρ : C → ℝ := ρₛ
  set G := (S.stage ρ k).gram S k
  set b := (S.stage ρ k).cross S k
  set r := Real.sqrt (s (S.source (S.mat k)))
  set γ := S.aspect ρ k
  have hr : r ≠ 0 := sqrt_size_ne_zero hs _
  have hγ0 : γ ≠ 0 := aspect_sizes_ne_zero S hs k
  have hG := (S.stage ρ k).gram_isSelfAdjoint S k
  set a := γ⁻¹ • cfc (·⁻¹ : ℝ → ℝ) G *ᵥ b
  have ha : G *ᵥ a = γ⁻¹ • b := mulVec_cfc_inv_normal hG hw γ⁻¹
  have ha0 : ∀ j : Fin k, ¬S.reverse k j → a j = 0 := fun j hj => by
    have hG0 : ∀ l, G j l = 0 := (S.stage ρ k).gram_row_eq_zero S hj
    change (γ⁻¹ • cfc (·⁻¹ : ℝ → ℝ) G *ᵥ b) j = 0
    rw [Pi.smul_apply, cfc_inv_mulVec_eq_zero hG hG0 b, smul_zero]
  have hcoef : ∀ i < k, cls (𝒞).mat (𝒞).tr i =
      oppClass (𝒞).mat (𝒞).tr k →
      1 * (∑ j : Fin k, if cls (𝒞).mat (𝒞).tr j =
          oppClass (𝒞).mat (𝒞).tr k then
        r * a j * l2Form (T * (D * D)) (regressionInput 𝒞 hPL T i)
          (regressionInput 𝒞 hPL T j) else 0) =
      l2Form (T * (D * D)) (regressionInput 𝒞 hPL T i)
        (canonicalDot 𝒞 hPL (⟨k, hk⟩ : Fin T)) := by
    intro i hi hc
    have hi' := (cls_eq_opp_iff_reverse S T hD hs hle k i).1 hc
    have h3 : ∀ j : Fin k, (if cls (𝒞).mat (𝒞).tr j =
          oppClass (𝒞).mat (𝒞).tr k then
        r * a j * l2Form (T * (D * D)) (regressionInput 𝒞 hPL T i)
          (regressionInput 𝒞 hPL T j) else 0) =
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
    (cls (𝒞).mat (𝒞).tr) (regressionInput 𝒞 hPL T)
    k (oppClass (𝒞).mat (𝒞).tr k) 1 one_ne_zero
    (fun i => l2Form (T * (D * D)) (regressionInput 𝒞 hPL T i)
      (canonicalDot 𝒞 hPL (⟨k, hk⟩ : Fin T)))
    (canonicalDot_mem_selectedSpan 𝒞 hPL (⟨k, hk⟩ : Fin T))
    (fun i _ _ => one_mul _) (fun j => r * a j) hcoef
  rw [hsum, Submodule.coe_sum, Finset.sum_apply]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [S.stage_succ_coef ρ k k j, ite_eq_left rfl, dite_eq_left j.isLt]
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
    canonicalRow 𝒞 hPL T ξ ⟨k, hk⟩ = cdcRealRow S T hD hs hle ξ ⟨k, hk⟩ := by
  rw [canonicalRow, canonicalDot_eq_real P hPL hk hrow hmap ξ, cdcRealRow,
    show (⟨k, hk⟩ : Fin T) = Fin.castLE hk (Fin.last k) from Fin.ext rfl, S.row_castLE, Spec.row,
    Fin.snoc_last]
  congr 1
  · rw [cdcHat, dite_eq_left hk]
    rfl
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [S.stage_coef_of_le _ hk (Nat.lt_succ_self k), Stage.input,
      S.row_congr (fun j hj l => S.stage_coef_of_le _ hk.le hj l) fun _ _ => rfl]

include P in
/-- Up to every k ≤ T, the canonical rows are the real rows and the hats have stage k's covariance. -/
theorem agree_of_le : ∀ k ≤ T, RowsAgree hPL k ∧ ∀ t l : Fin k,
    ∫ ξ, cdcHat S T hD hs hle ξ t * cdcHat S T hD hs hle ξ l ∂stdPi (T * (D * D)) =
      (S.stage ρₛ k).cov t l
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
      · rw [S.stage_cov_of_le _ k.le_succ htl.1 htl.2]
        exact hcov ⟨t, htl.1⟩ ⟨l, htl.2⟩
      · exact integral_cdcHat_mul_new P hPL (by omega) (by omega) hrow hmap

include P in
/-- **Real recursion = commensurate limit.** At a positive size profile s, the commensurate CDC limit of the
    normalised program is the real-ratio recursion's E ψ(Z_ρ) at ρ = s, for every measurable test ψ. -/
theorem integral_canonicalClassRow_eq_realLimit (c : C) {ψ : (Fin T → ℝ) → ℝ} (hψ : Measurable ψ) :
    ∫ ξ, ψ (canonicalClassRow 𝒞 hPL T c ξ) ∂stdPi (T * (D * D)) =
      S.realLimit ρₛ c ψ := by
  obtain ⟨hrow, hcov⟩ := agree_of_le P hPL T le_rfl
  have hmap := map_cdcHat S T hD hs hle
    (S.stage_posSemidef _ P (fun c => Nat.cast_pos.2 (hs c)) le_rfl) hcov
  have hpad : ∀ ξ, padHats (WithLp.toLp 2 fun t : Fin T => cdcHat S T hD hs hle ξ t) =
      cdcHat S T hD hs hle ξ := fun ξ => funext fun i => by
    unfold padHats
    split_ifs with hi
    · rfl
    · simp only [cdcHat, dite_eq_right hi]
  have he : ∀ ξ, canonicalClassRow 𝒞 hPL T c ξ =
      S.realRow ρₛ T c (WithLp.toLp 2 fun t : Fin T => cdcHat S T hD hs hle ξ t) :=
    fun ξ => funext fun k => by
      simp only [canonicalClassRow, Spec.realRow, hpad]
      congr 1
      exact hrow k k.isLt ξ
  have hc : Continuous (S.realRow ρₛ T c) := continuous_pi fun k => by
    unfold Spec.realRow
    split_ifs
    · obtain ⟨K, hK, hX⟩ := S.exists_prefixLip_row P (S.stage ρₛ T).coef le_rfl k
      exact hX.continuous hK T
    · exact continuous_const
  simp_rw [he]
  rw [Spec.realLimit, ← hmap]
  exact (integral_map (hasGaussianLaw_cdcHat S T hD hs hle T).aemeasurable
    (hψ.comp hc.measurable).aestronglyMeasurable).symm

end Bridge


#print axioms integral_canonicalClassRow_eq_realLimit

end TensorEngine.VardimReal
