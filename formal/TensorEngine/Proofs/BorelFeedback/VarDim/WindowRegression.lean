import TensorEngine.Proofs.BorelFeedback.VarDim.PrefixTransport
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowSeedData
import TensorEngine.Proofs.Programs.Measurable.ParamError
import TensorEngine.Proofs.Programs.Measurable.SeedGood

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical Ring Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {M k : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool}
  {σ γ : ℕ → ℝ} {φ : (a : ℕ) → Row a → ℝ} {μ : Measure (Row k)}

/-- The empirical regression reads only the two retained Gram blocks and their actual cross block. -/
lemma coefF_selected_congr {Γ Γ' Ξ Ξ' : ℕ → ℕ → ℝ}
    (hX : ∀ a ∈ insert k (retained mat tr σ φ μ (cls mat tr k)),
      ∀ b ∈ insert k (retained mat tr σ φ μ (cls mat tr k)), Γ a b = Γ' a b)
    (hU : ∀ a ∈ retained mat tr σ φ μ (oppClass mat tr k),
      ∀ b ∈ retained mat tr σ φ μ (oppClass mat tr k), Γ a b = Γ' a b)
    (hΞ : ∀ a ∈ retained mat tr σ φ μ (oppClass mat tr k),
      ∀ b ∈ insert k (retained mat tr σ φ μ (cls mat tr k)), Ξ a b = Ξ' a b) :
    coefF mat tr σ φ μ Γ Ξ = coefF mat tr σ φ μ Γ' Ξ' := by
  let S := retained mat tr σ φ μ (cls mat tr k)
  let U := retained mat tr σ φ μ (oppClass mat tr k)
  have hC : solveMat Γ S (fun j => Γ j k) = solveMat Γ' S (fun j => Γ' j k) :=
    solveMat_congr (fun a ha b hb => hX a (mem_insert_of_mem ha) b (mem_insert_of_mem hb))
      (fun a ha => hX a (mem_insert_of_mem ha) k (mem_insert_self _ _))
  have hD : dF S U k Γ Ξ = dF S U k Γ' Ξ' := by
    unfold dF
    rw [hC]
    refine solveMat_congr hU fun i hi => ?_
    rw [hΞ i hi k (mem_insert_self _ _)]
    congr 1
    apply Finset.sum_congr rfl
    intro j _
    by_cases hj : j ∈ S
    · rw [hΞ i hi j (mem_insert_of_mem hj)]
    · rw [solveMat_of_not_mem hj, zero_mul, zero_mul]
  change regCoef mat tr σ φ μ (solveMat Γ S (fun j => Γ j k)) (dF S U k Γ Ξ) =
    regCoef mat tr σ φ μ (solveMat Γ' S (fun j => Γ' j k)) (dF S U k Γ' Ξ')
  rw [hC,hD]

/-- Continuous regression in the actually sampled seed coordinates, at an invertible center. -/
lemma scaled_coefficient_tol (hL : ∀ j, MemLp (inp σ φ k j) 2 μ)
    (Ξ₀ : ℕ → ℕ → ℝ) {ε : ℝ} (hε : 0 < ε) :
    let Γ₀ := popGram σ φ μ
    let S := retained mat tr σ φ μ (cls mat tr k)
    let U := retained mat tr σ φ μ (oppClass mat tr k)
    ∃ δ > 0, ∀ Γ Ξ : ℕ → ℕ → ℝ,
      (∀ a b, (a ∈ insert k S ∧ b ∈ insert k S) ∨ (a ∈ U ∧ b ∈ U) →
        |Γ a b - Γ₀ a b| < δ) →
      (∀ a ∈ U, ∀ b ∈ insert k S, |Ξ a b - Ξ₀ a b| < δ) →
      dist (coefF mat tr σ φ μ Γ Ξ) (coefF mat tr σ φ μ Γ₀ Ξ₀) < ε := by
  classical
  intro Γ₀ S U
  have hdet (w : Fin (2*M)) :
      detF (retained mat tr σ φ μ w) (gramExt (k+1) (gramRestr (k+1) Γ₀)) ≠ 0 := by
    rw [detF, gramMat_ext_restr _ (fun j hj => Finset.mem_range.2
      ((mem_retained_iff.1 hj).1.trans (Nat.lt_succ_self k)))]
    exact (isUnit_det_gramMat_retained hL subset_rfl).ne_zero
  obtain ⟨δ,hδ,hδ'⟩ := exists_delta_of_continuousAt₂ (K := k+1)
    (F := coefF mat tr σ φ μ) (Γ₀ := Γ₀) (Ξ₀ := Ξ₀)
    (fun _ _ _ _ h => coefF_congr h) (continuousAt_coefF (hdet _) (hdet _)) hε
  refine ⟨δ,hδ,fun Γ Ξ hΓ hΞ => ?_⟩
  let R (a b : ℕ) : Prop := (a ∈ insert k S ∧ b ∈ insert k S) ∨ (a ∈ U ∧ b ∈ U)
  let T (a b : ℕ) : Prop := a ∈ U ∧ b ∈ insert k S
  let B (a b : ℕ) := if R a b then Γ a b else Γ₀ a b
  let D (a b : ℕ) := if T a b then Ξ a b else Ξ₀ a b
  have hc : coefF mat tr σ φ μ B D = coefF mat tr σ φ μ Γ Ξ :=
    coefF_selected_congr (fun a ha b hb => if_pos (Or.inl ⟨ha,hb⟩))
      (fun a ha b hb => if_pos (Or.inr ⟨ha,hb⟩)) (fun a ha b hb => if_pos ⟨ha,hb⟩)
  rw [← hc]
  apply hδ'
  intro a _ b _
  constructor
  · by_cases hab : R a b
    · simpa [B,hab] using hΓ a b hab
    · simpa [B,hab] using hδ
  · by_cases hab : T a b
    · simpa [D,hab] using hΞ a hab.1 b hab.2
    · simpa [D,hab] using hδ

/-- Normalize only the cross seed by the directed Stein factor, not the retained Gram seeds. -/
lemma scaled_coefF_population
    (hi : ∀ a b, Integrable (fun u => eg u a * inp σ φ k b u) μ) :
    coefF mat tr σ φ μ (popGram σ φ μ) (fun a b => γ k * crossGram σ φ μ a b) =
      regCoef mat tr σ φ μ (cStar mat tr σ φ μ) (dStar mat tr σ φ γ μ) := by
  let S := retained mat tr σ φ μ (cls mat tr k)
  let U := retained mat tr σ φ μ (oppClass mat tr k)
  let Γ := popGram σ φ μ
  let Ξ := crossGram σ φ μ
  let c := cStar mat tr σ φ μ
  have he (a : ℕ) : Ξ a k - (∑ j ∈ Finset.range k, c j * Ξ a j) =
      ∫ u, eg u a * resStar mat tr σ φ μ u ∂μ := by
    have hS : S ⊆ Finset.range k := fun j hj => mem_range.2 (mem_retained_iff.1 hj).1
    rw [← Finset.sum_subset hS (fun j _ hj => by
      change solveMat Γ S (fun a => Γ a k) j * Ξ a j = 0
      rw [solveMat_of_not_mem hj,zero_mul])]
    dsimp only [Ξ,crossGram]
    simp_rw [← integral_const_mul]
    rw [← integral_finset_sum _ (fun j _ => (hi a j).const_mul _),
      ← integral_sub (hi a k) (integrable_finset_sum _ fun j _ => (hi a j).const_mul _)]
    apply integral_congr_ae
    refine ae_of_all _ fun u => ?_
    unfold resStar
    dsimp only
    rw [mul_sub,Finset.mul_sum]
    exact congrArg _ (Finset.sum_congr rfl fun j _ => by ring)
  change regCoef mat tr σ φ μ c (dF S U k Γ (fun a b => γ k * Ξ a b)) =
    regCoef mat tr σ φ μ c (dStar mat tr σ φ γ μ)
  congr 1
  unfold dF dStar
  apply congrArg (solveMat Γ U)
  funext a
  change γ k * Ξ a k - (∑ j ∈ Finset.range k, c j * (γ k * Ξ a j)) =
    γ k * ∫ u, eg u a * resStar mat tr σ φ μ u ∂μ
  rw [← he a, mul_sub, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun j _ => by ring

/-- Invertibility and inverse-norm tolerances do not require a positive next pivot. -/
lemma scaled_retained_basis_tol (hL2 : ∀ a, MemLp (inp σ φ k a) 2 μ) :
    let J := retained mat tr σ φ μ (cls mat tr k)
    let U := retained mat tr σ φ μ (oppClass mat tr k)
    ∃ δ > 0, ∃ H : ℝ, 0 ≤ H ∧ ∀ Γ : ℕ → ℕ → ℝ,
      (∀ a b, (a ∈ insert k J ∧ b ∈ insert k J) ∨ (a ∈ U ∧ b ∈ U) →
        |Γ a b - popGram σ φ μ a b| < δ) →
      IsUnit (gramMat Γ J).det ∧ IsUnit (gramMat Γ U).det ∧ invNormF U Γ ≤ 2*H := by
  classical
  intro J U
  let Γ₀ := popGram σ φ μ
  have hunit (w : Fin (2*M)) : IsUnit (gramMat Γ₀ (retained mat tr σ φ μ w)).det :=
    isUnit_det_gramMat_retained hL2 subset_rfl
  have hk (w : Fin (2*M)) : retained mat tr σ φ μ w ⊆ range (k+1) :=
    (retained_subset_range w).trans (range_subset_range.2 k.le_succ)
  obtain ⟨δ₁,hδ₁,h₁⟩ := exists_delta_of_continuousAt
    (readsBelow_gramMat J (hk _) (F := Matrix.det)) (continuous_detF J).continuousAt
      (abs_pos.2 (hunit (cls mat tr k)).ne_zero)
  obtain ⟨δ₂,hδ₂,h₂⟩ := exists_delta_of_continuousAt
    (readsBelow_gramMat U (hk _) (F := Matrix.det)) (continuous_detF U).continuousAt
      (abs_pos.2 (hunit (oppClass mat tr k)).ne_zero)
  have hdet : detF U (gramExt (k+1) (gramRestr (k+1) Γ₀)) ≠ 0 := by
    rw [detF,gramMat_ext_restr _ (hk _)]
    exact (hunit (oppClass mat tr k)).ne_zero
  obtain ⟨δ₃,hδ₃,h₃⟩ := exists_delta_of_continuousAt
    (readsBelow_gramMat U (hk _) (F := fun A => ‖(Matrix.toEuclideanCLM (𝕜 := ℝ) A)⁻¹ʳ‖))
    (continuousAt_invNormF U hdet) one_pos
  let δ := min δ₁ (min δ₂ δ₃)
  have hδ : 0 < δ := lt_min hδ₁ (lt_min hδ₂ hδ₃)
  refine ⟨δ,hδ,(invNormF U Γ₀+1)/2,by unfold invNormF; positivity,?_⟩
  intro Γ hΓ
  let R (a b : ℕ) : Prop := (a ∈ insert k J ∧ b ∈ insert k J) ∨ (a ∈ U ∧ b ∈ U)
  let B (a b : ℕ) := if R a b then Γ a b else Γ₀ a b
  have he (a : ℕ) (_ : a < k+1) (b : ℕ) (_ : b < k+1) : |B a b-Γ₀ a b| < δ := by
    by_cases hab : R a b
    · simpa only [B,hab,ite_true] using hΓ a b hab
    · simp [B,hab,hδ]
  have hJ : gramMat B J = gramMat Γ J := Matrix.ext fun a b =>
    if_pos (Or.inl ⟨mem_insert_of_mem a.property,mem_insert_of_mem b.property⟩)
  have hU : gramMat B U = gramMat Γ U := Matrix.ext fun a b => if_pos (Or.inr ⟨a.property,b.property⟩)
  have hu₁ := h₁ B (fun a ha b hb => (he a ha b hb).trans_le (min_le_left _ _))
  have hu₂ := h₂ B (fun a ha b hb => (he a ha b hb).trans_le ((min_le_right _ _).trans (min_le_left _ _)))
  have hu₃ := h₃ B (fun a ha b hb => (he a ha b hb).trans_le ((min_le_right _ _).trans (min_le_right _ _)))
  refine ⟨isUnit_iff_ne_zero.2 (fun h => ?_),isUnit_iff_ne_zero.2 (fun h => ?_),?_⟩
  · change |(gramMat B J).det - (gramMat Γ₀ J).det| < |(gramMat Γ₀ J).det| at hu₁
    rw [hJ,h,zero_sub,abs_neg] at hu₁
    exact (lt_irrefl _ hu₁)
  · change |(gramMat B U).det - (gramMat Γ₀ U).det| < |(gramMat Γ₀ U).det| at hu₂
    rw [hU,h,zero_sub,abs_neg] at hu₂
    exact (lt_irrefl _ hu₂)
  · have hEq : invNormF U B = invNormF U Γ := by simp only [invNormF,hU]
    change |invNormF U B-invNormF U Γ₀| < 1 at hu₃
    rw [hEq] at hu₃
    linarith [le_abs_self (invNormF U Γ-invNormF U Γ₀)]

/-- Positive-pivot structural tests depend only on the two retained Gram blocks. -/
lemma scaled_positive_seed_tol (hL2 : ∀ a, MemLp (inp σ φ k a) 2 μ)
    (hp : 0 < qStar mat tr σ φ μ) :
    let J := retained mat tr σ φ μ (cls mat tr k)
    let U := retained mat tr σ φ μ (oppClass mat tr k)
    ∃ δ > 0, ∃ H : ℝ, ∀ Γ : ℕ → ℕ → ℝ,
      (∀ a b, (a ∈ insert k J ∧ b ∈ insert k J) ∨ (a ∈ U ∧ b ∈ U) →
        |Γ a b - popGram σ φ μ a b| < δ) →
      IsUnit (gramMat Γ J).det ∧ IsUnit (gramMat Γ U).det ∧
        0 < qF J k Γ ∧ invNormF U Γ ≤ 2*H := by
  classical
  intro J U
  obtain ⟨δ,hδ,H,htol⟩ := exists_seed_tol hL2 hp
  refine ⟨δ,hδ,H,fun Γ hΓ => ?_⟩
  let R (a b : ℕ) : Prop := (a ∈ insert k J ∧ b ∈ insert k J) ∨ (a ∈ U ∧ b ∈ U)
  let B (a b : ℕ) := if R a b then Γ a b else popGram σ φ μ a b
  have hB (a : ℕ) (_ : a < k+1) (b : ℕ) (_ : b < k+1) :
      |B a b - popGram σ φ μ a b| < δ := by
    by_cases hab : R a b
    · simpa [B,hab] using hΓ a b hab
    · simpa [B,hab] using hδ
  obtain ⟨h₁,h₂,h₃,h₄⟩ := htol B hB
  have hBX (a b : ℕ) (ha : a ∈ insert k J) (hb : b ∈ insert k J) : B a b = Γ a b :=
    if_pos (Or.inl ⟨ha,hb⟩)
  have hX : gramMat B J = gramMat Γ J :=
    Matrix.ext fun a b => hBX a b (mem_insert_of_mem a.property) (mem_insert_of_mem b.property)
  have hU : gramMat B U = gramMat Γ U :=
    Matrix.ext fun a b => if_pos (Or.inr ⟨a.property,b.property⟩)
  have hXk (a : ℕ) (ha : a ∈ J) : B a k = Γ a k :=
    hBX a k (mem_insert_of_mem ha) (mem_insert_self _ _)
  have hSolve : solveMat B J (fun a => B a k) = solveMat Γ J (fun a => Γ a k) := by
    unfold solveMat
    funext j
    split_ifs
    · rw [hX]
      congr 1
      exact funext fun a => hXk a a.property
    · rfl
  have hq : qF J k B = qF J k Γ := by
    unfold qF
    rw [hBX k k (mem_insert_self _ _) (mem_insert_self _ _),hSolve]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    by_cases hi : i ∈ J
    · rw [hXk i hi]
    · rw [solveMat_of_not_mem hi,zero_mul,zero_mul]
  change IsUnit (gramMat B J).det at h₁
  change IsUnit (gramMat B U).det at h₂
  change 0 < qF J k B at h₃
  change invNormF U B ≤ 2*H at h₄
  have hInv : invNormF U B = invNormF U Γ := by simp only [invNormF,hU]
  exact ⟨hX ▸ h₁,hU ▸ h₂,hq ▸ h₃,hInv ▸ h₄⟩

/-- Retaining a padded zero row does not alter the Gram or leverage of an active row. -/
lemma projU_active_crop {N r : ℕ} (hr : 0 < r) (hN : r ≤ N)
    (x : ℕ → Fin N → ℝ) (J : Finset ℕ) (hZero : ∀ j ∈ J, ∀ i, r ≤ i.val → x j i = 0)
    (i : Fin N) : projU x J i i =
      if hi : i.val < r then projU (fun j a => x j (Fin.castLE hN a)) J ⟨i.val,hi⟩ ⟨i.val,hi⟩ else 0 := by
  let A := colMat x J
  let B := colMat (fun j a => x j (Fin.castLE hN a)) J
  have hSum (f : Fin N → ℝ) : (∑ i : Fin N, if i.val < r then f i else 0) =
      ∑ i : Fin r, f (Fin.castLE hN i) := by
    have h := winAvg_eq hN f
    unfold winAvg at h
    exact mul_left_cancel₀ (inv_ne_zero (Nat.cast_ne_zero.2 hr.ne')) h
  have hGram : Aᵀ * A = Bᵀ * B := by
    ext a b
    simp only [Matrix.mul_apply,Matrix.transpose_apply,A,B,colMat,Matrix.of_apply]
    rw [← hSum (fun i => x a.val i * x b.val i)]
    apply Finset.sum_congr rfl
    intro i _
    split_ifs with hi
    · rfl
    · simp [hZero a.val a.property i (le_of_not_gt hi)]
  change (A * (Aᵀ*A)⁻¹ * Aᵀ) i i =
    if hi : i.val < r then (B * (Bᵀ*B)⁻¹ * Bᵀ) ⟨i.val,hi⟩ ⟨i.val,hi⟩ else 0
  rw [hGram]
  by_cases hi : i.val < r
  · have he : Fin.castLE hN (⟨i.val,hi⟩ : Fin r) = i := Fin.ext rfl
    simp only [dite_eq_left hi,Matrix.mul_apply,Matrix.transpose_apply,A,B,colMat,Matrix.of_apply,he]
  · simp only [dite_eq_right hi,Matrix.mul_apply,Matrix.transpose_apply,A,colMat,Matrix.of_apply,
      hZero _ (Subtype.property _) i (le_of_not_gt hi),mul_zero,Finset.sum_const_zero]

/-- Multiplying all columns of a retained block by the same nonzero factor leaves its projection unchanged. -/
lemma projU_same_block_scale {n : ℕ} (x y : ℕ → Fin n → ℝ) (J : Finset ℕ)
    {a : ℝ} (ha : a ≠ 0) (h : ∀ j ∈ J, x j = a • y j)
    (_hdet : IsUnit (((colMat y J)ᵀ * colMat y J).det)) :
    projU x J = projU y J := by
  let B := colMat y J
  have hA : colMat x J = a • B := by
    ext i j
    simp only [colMat,B,Matrix.of_apply,Matrix.smul_apply,smul_eq_mul]
    exact congrFun (h j.val j.property) i
  unfold projU
  rw [hA]
  change (a • B) * (((a • B)ᵀ * (a • B))⁻¹) * (a • B)ᵀ = _
  have hgram : (a • B)ᵀ * (a • B) = (a*a) • (Bᵀ*B) := by
    rw [Matrix.transpose_smul,Matrix.smul_mul,Matrix.mul_smul,smul_smul]
  rw [hgram,Matrix.transpose_smul]
  have he : ((a*a) • (Bᵀ*B))⁻¹ = (a*a)⁻¹ • (Bᵀ*B)⁻¹ := by
    exact inv_smul_of_ne_zero _ (mul_ne_zero ha ha)
  have hprod : (a • B) * ((a*a)⁻¹ • (Bᵀ*B)⁻¹) =
      (a*((a*a)⁻¹)) • (B * (Bᵀ*B)⁻¹) := by
    rw [Matrix.smul_mul,Matrix.mul_smul,smul_smul]
  rw [he,hprod,Matrix.smul_mul,Matrix.mul_smul,smul_smul]
  have hc : (a*((a*a)⁻¹))*a = 1 := by field_simp [ha]
  rw [hc,one_smul]

/-- The P76 leverage cutoff uses the actual active rows, independently of padding and
    the common normalization factor applied to that orientation. -/
lemma leverage_from_scaled_window {N r : ℕ} (hr : 0 < r) (hN : r ≤ N)
    (x : ℕ → Fin N → ℝ) (y : ℕ → Fin r → ℝ) (J : Finset ℕ) {a H M₀ : ℝ}
    (ha : a ≠ 0)
    (hPad : ∀ j ∈ J, ∀ i, x j i = if hi : i.val < r then a * y j ⟨i.val, hi⟩ else 0)
    (hGram : IsUnit (gramMat (fun j l => ip (y j) (y l)) J).det)
    (hInv : invNormF J (fun j l => ip (y j) (y l)) ≤ 2*H)
    (hM : (r : ℝ)⁻¹ * ∑ i, (∑ j ∈ J, y j i^2)^2 ≤ M₀)
    {η : ℝ} (hη : 0 < η) (hWidth : max 1 ⌈((2*H*√M₀)/η)^2⌉₊ ≤ r) :
    ∀ i, projU x J i i ≤ η := by
  have hZero (j : ℕ) (hj : j ∈ J) (i : Fin N) (hi : r ≤ i.val) : x j i = 0 := by
    rw [hPad j hj i,dite_eq_right (not_lt_of_ge hi)]
  let z (j : ℕ) (i : Fin r) := x j (Fin.castLE hN i)
  have hz (j : ℕ) (hj : j ∈ J) : z j = a • y j := by
    funext i
    dsimp [z]
    rw [hPad j hj]
    simp [i.isLt]
  have hDet : IsUnit (((colMat y J)ᵀ * colMat y J).det) := by
    apply isUnit_iff_ne_zero.2
    intro h0
    have he := congrArg Matrix.det (gramOn_eq_smul y J)
    rw [Matrix.det_smul,h0,mul_zero] at he
    exact hGram.ne_zero he
  intro i
  rw [projU_active_crop hr hN x J hZero]
  split_ifs with hi
  · change projU z J ⟨i.val,hi⟩ ⟨i.val,hi⟩ ≤ _
    rw [projU_same_block_scale z y J ha hz hDet]
    refine (projU_le y J hInv hM _).trans ?_
    have h₁ : (2*H*√M₀)/η ≤ √(r : ℝ) := by
      refine (le_abs_self _).trans ?_
      rw [← Real.sqrt_sq_eq_abs]
      exact Real.sqrt_le_sqrt ((Nat.le_ceil _).trans (by exact_mod_cast (le_max_right 1 _).trans hWidth))
    exact (div_le_iff₀ (Real.sqrt_pos.2 (Nat.cast_pos.2 hr))).2
      (by simpa only [mul_comm η] using (div_le_iff₀ hη).1 h₁)
  · exact hη.le

/-- The common opposite-column multiplier acts on the cross seeds, not on the Gram inverse. -/
lemma scaled_dReg_eq_dF {n : ℕ} (x Y : ℕ → Fin n → ℝ) (J U : Finset ℕ) (k : ℕ) (a : ℝ) :
    (fun j => a*dReg x Y J U k j) =
      dF J U k (fun i j => ip (x i) (x j)) (fun i j => a*ip (Y i) (x j)) := by
  let Γ (i j : ℕ) := ip (x i) (x j)
  let r (i : ℕ) := ip (Y i) (x k - ∑ j ∈ Finset.range k, cReg x J k j • x j)
  have he (i : ℕ) : a*r i = a*ip (Y i) (x k) -
      ∑ j ∈ Finset.range k, cReg x J k j * (a*ip (Y i) (x j)) := by
    unfold r
    have hsub (u v w : Fin n → ℝ) : ip u (v - w) = ip u v - ip u w :=
      (ip_sub_right u v w).symm
    rw [hsub,ip_sum_right,mul_sub,Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by rw [ip_smul_right]; ring
  funext j
  change a*solveMat Γ U r j = _
  rw [← solveMat_mul]
  unfold dF
  congr 1
  funext i
  exact he i

section WindowGeometry

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {L : ℕ}
    {P : Program C M L} {v : Convention}

/-- Gram of two inputs of a single orientation is normalized by its own active width. -/
lemma padded_same_gram (n : PosProfile C) (seed : Fin L → Option ℝ)
    (G : Fin (Width n) → Row k) {a b : ℕ} (ha : a ≤ k) (hb : b ≤ k)
    (hab : cls P.mat P.tr a = cls P.mat P.tr b) :
    GenX.empGram (P.paddedWith v n seed) G a b =
      (n.1 (P.inputClass a) : ℝ) / n.1 (P.normalizer v a) *
        winAvg (n.1 (P.inputClass a)) (fun i =>
          P.gate a (GenX.restrRow ha (G i)) (P.scalarsWith n seed G) *
          P.gate b (GenX.restrRow hb (G i)) (P.scalarsWith n seed G)) := by
  obtain ⟨hm,ht⟩ := (cls_eq_iff P.mat P.tr).1 hab
  have hIn : P.inputClass a = P.inputClass b := by simp [Program.inputClass,hm,ht]
  have hNorm : P.normalizer v a = P.normalizer v b := by
    cases v <;> simp [Program.normalizer, hm, hIn]
  let N : ℝ := Width n
  let w := n.1 (P.inputClass a)
  let d : ℝ := n.1 (P.normalizer v a)
  let ℓ := √(N/d)
  let f (i : Fin (Width n)) := P.gate a (GenX.restrRow ha (G i)) (P.scalarsWith n seed G)
  let g (i : Fin (Width n)) := P.gate b (GenX.restrRow hb (G i)) (P.scalarsWith n seed G)
  change ip (GenX.xin (P.paddedWith v n seed) G a) (GenX.xin (P.paddedWith v n seed) G b) =
    (w : ℝ) / d * winAvg w (fun i => f i * g i)
  have hf (i : Fin (Width n)) : GenX.xin (P.paddedWith v n seed) G a i =
      if i.val < w then ℓ * f i else 0 := window_xin_eq n seed G ha i
  have hg (i : Fin (Width n)) : GenX.xin (P.paddedWith v n seed) G b i =
      if i.val < w then ℓ * g i else 0 := by
    simpa only [← hIn, ← hNorm, w,d,N,ℓ,g] using window_xin_eq (P := P) (v := v) n seed G hb i
  have hsq : ℓ^2 = N/d := Real.sq_sqrt (by dsimp [N,d]; positivity)
  have hsum : ∑ i : Fin (Width n), (GenX.xin (P.paddedWith v n seed) G a i) *
      (GenX.xin (P.paddedWith v n seed) G b i) =
      ℓ^2 * ∑ i : Fin (Width n), if i.val < w then f i * g i else 0 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [hf i,hg i]
    split_ifs <;> ring
  have hN : N ≠ 0 := by
    dsimp [N]
    exact Nat.cast_ne_zero.2 ((n.2 (P.inputClass a)).trans_le (le_outerWidth n.1 _)).ne'
  have hw : (w : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (n.2 _).ne'
  have hd : d ≠ 0 := Nat.cast_ne_zero.2 (n.2 _).ne'
  unfold ip winAvg
  rw [hsum,hsq]
  change (N / d * ∑ i : Fin (Width n), if i.val < w then f i * g i else 0) / N =
    (w : ℝ) / d * ((w : ℝ)⁻¹ * ∑ i : Fin (Width n), if i.val < w then f i * g i else 0)
  field_simp [hN,hw,hd] <;> ring

/-- The two same-orientation Gram entries differ from their seed averages only by
    the explicit deterministic gram scale. -/
lemma padded_same_gram_scaled (n : PosProfile C) (seed : Fin L → Option ℝ) (p : Scales)
    (G : Fin (Width n) → Row k) {a b : ℕ} (ha : a ≤ k) (hb : b ≤ k)
    (hab : cls P.mat P.tr a = cls P.mat P.tr b) (hp : p.σ a ≠ 0) (hσ : p.σ a = p.σ b) :
    GenX.empGram (P.paddedWith v n seed) G a b =
      gramScale P v p n a * winAvg (n.1 (P.inputClass a)) (fun i =>
        windowSeedGate P p a (G i,P.scalarsWith n seed G) *
        windowSeedGate P p b (G i,P.scalarsWith n seed G)) := by
  have hprod (i : Fin (Width n)) :
      windowSeedGate P p a (G i,P.scalarsWith n seed G) *
        windowSeedGate P p b (G i,P.scalarsWith n seed G) =
      (P.gate a (GenX.restrRow ha (G i)) (P.scalarsWith n seed G) *
        P.gate b (GenX.restrRow hb (G i)) (P.scalarsWith n seed G)) * p.σ a^2 := by
    simp only [windowSeedGate,dite_eq_left ha,dite_eq_left hb,← hσ]
    ring
  simp_rw [hprod]
  rw [padded_same_gram n seed G ha hb hab,winAvg_mul_const]
  unfold gramScale
  have hn : (n.1 (P.normalizer v a) : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (n.2 _).ne'
  field_simp [hp,hn]

/-- The cross Gram normalizes the earlier output and the current gate in their common window. -/
lemma padded_cross_weighted_seed (n : PosProfile C) (seed : Fin L → Option ℝ) (p : Scales)
    (G : Fin (Width n) → Row k) (Y : Fin (Width n) → ℝ) {b j : ℕ} (hb : b ≤ k)
    (hwin : P.inputClass b = P.inputClass k) (hNorm : P.normalizer v b = P.normalizer v k)
    (hσ : p.σ b = p.σ k) (hσ₀ : p.σ k ≠ 0) (hσ₁ : p.σ j ≠ 0) :
    (√((Width n : ℝ)/n.1 (P.normalizer v j)) / p.σ j) *
        ip Y (GenX.xin (P.paddedWith v n seed) G b) =
      crossWeight P v p n k j * winAvg (n.1 (P.inputClass k)) (fun i =>
        Y i * windowSeedGate P p b (G i,P.scalarsWith n seed G)) := by
  let W : ℝ := Width n
  let I := n.1 (P.inputClass k)
  let a : ℝ := n.1 (P.normalizer v k)
  let b' : ℝ := n.1 (P.normalizer v j)
  let f (i : Fin (Width n)) := P.gate b (GenX.restrRow hb (G i)) (P.scalarsWith n seed G)
  have hW : 0 < W := Nat.cast_pos.2 ((n.2 _).trans_le (le_outerWidth n.1 (P.inputClass k)))
  have ha : 0 < a := Nat.cast_pos.2 (n.2 _)
  have hb' : 0 < b' := Nat.cast_pos.2 (n.2 _)
  have hI : (0 : ℝ) < I := Nat.cast_pos.2 (n.2 _)
  have hX (i : Fin (Width n)) : GenX.xin (P.paddedWith v n seed) G b i =
      if i.val < I then √(W/a) * f i else 0 := by
    simpa only [hwin,hNorm] using window_xin_eq (P := P) (v := v) n seed G hb i
  unfold crossWeight ip winAvg
  simp only [hX,windowSeedGate,dite_eq_left hb,hσ]
  have hs (i : Fin (Width n)) :
      Y i * (if i.val < I then √(W/a)*f i else 0) =
        √(W/a)*(if i.val < I then Y i * f i else 0) := by split_ifs <;> ring
  have hS (i : Fin (Width n)) :
      (if i.val < I then Y i*(p.σ k*f i) else 0) = p.σ k*(if i.val < I then Y i*f i else 0) := by
    split_ifs <;> ring
  change √(W/b') / p.σ j * ((∑ i : Fin (Width n), Y i * (if i.val < I then √(W/a)*f i else 0)) / W) =
    (I : ℝ)/(√a*√b'*p.σ k*p.σ j) *
      ((I : ℝ)⁻¹ * ∑ i : Fin (Width n), if i.val < I then Y i * (p.σ k * f i) else 0)
  simp_rw [hs,hS,← Finset.mul_sum]
  change √(W/b') / p.σ j * (√(W/a) * (∑ i : Fin (Width n), if i.val < I then Y i*f i else 0) / W) =
      (I : ℝ)/(√a*√b'*p.σ k*p.σ j) *
        ((I : ℝ)⁻¹*(p.σ k*(∑ i : Fin (Width n), if i.val < I then Y i*f i else 0)))
  rw [Real.sqrt_div hW.le,Real.sqrt_div hW.le]
  field_simp [(Real.sqrt_pos.2 ha).ne',(Real.sqrt_pos.2 hb').ne',hW.ne',hI.ne',hσ₀,hσ₁]
  rw [Real.sq_sqrt hW.le, mul_comm]

end WindowGeometry

end TensorEngine.BorelFeedback.VarDim
