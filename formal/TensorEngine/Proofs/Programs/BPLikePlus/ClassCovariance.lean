import Mathlib.Algebra.Module.Projective
import Mathlib.LinearAlgebra.Basis.VectorSpace
import TensorEngine.Proofs.Programs.BPLikePlus.Initial
import TensorEngine.Proofs.Programs.BPLikePlus.VarDim

open MeasureTheory ProbabilityTheory
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal.ClassSeeds

open Programs

variable {C : Type} [DecidableEq C] {S : Spec C} {D T : ℕ} (E : ClassSeeds S D T) (ρ : C → ℝ)

abbrev rowMean (c : C) : Fin T → ℝ := E.decode c 0

/-- Congruence of the padded raw covariance by the linear part of the classwise affine read. -/
def rowCov (c : C) : Matrix (Fin T) (Fin T) ℝ :=
  let B : Matrix (Fin T) (Fin T) ℝ := Matrix.of fun i j => E.decode c (Pi.single j 1) i - E.rowMean c i
  B * E.encoded.classCov ρ T c * Bᵀ

abbrev rowLaw (c : C) := IV.ivRow (E.rowMean c) (E.rowCov ρ c)

local notation "α" => E.encoded.alpha ρ

/-- TP2 [F:544–564] in the coordinates of the sampled inputs and the executed MatMuls. -/
structure Covariance : Prop where
  psd : ∀ c, (E.rowCov ρ c).PosSemidef
  mean_inputs : ∀ c a i, E.rowMean c (Fin.castLE E.prefix_le (E.slot ⟨a, i⟩)) =
    if a = c then E.mean a i else 0
  mean_outputs : ∀ c (j : Fin T), D ≤ j.val → E.rowMean c j = 0
  inputs : ∀ c i j, E.rowCov ρ c (Fin.castLE E.prefix_le (E.slot ⟨c, i⟩))
    (Fin.castLE E.prefix_le (E.slot ⟨c, j⟩)) = E.cov c i j
  mixed : ∀ c i (j : Fin T), D ≤ j.val →
    E.rowCov ρ c (Fin.castLE E.prefix_le (E.slot ⟨c, i⟩)) j = 0
  matmuls : ∀ c (i j : Fin T), D ≤ i.val → D ≤ j.val →
    E.rowCov ρ c i j = if S.outputClass i = c ∧ S.sameClass i j then
      S.hatScale ρ i * ∫ u, (S.σ i * S.φ i (fun b => α b) (fun t => u (Fin.castLE i.isLt.le t))) *
        (S.σ j * S.φ j (fun b => α b) (fun t => u (Fin.castLE j.isLt.le t))) ∂(E.rowLaw ρ (S.inputClass i))
      else 0

local notation "H" => E.encoded.feedbackHats ρ T
local notation "Z" => E.encoded.feedbackRow ρ T

/-- The row coordinate of the i-th initial vector of class c. -/
abbrev seed (c : C) (i : Fin (E.dim c)) : Fin T :=
  Fin.castLE E.prefix_le (E.slot ⟨c, i⟩)

private abbrev decodeMatrix (c : C) : Matrix (Fin T) (Fin T) ℝ :=
  Matrix.of fun i j => E.decode c (Pi.single j 1) i - E.rowMean c i

private lemma decode_affine (c : C) (u : Fin T → ℝ) :
    E.decode c u = E.rowMean c + E.decodeMatrix c *ᵥ u := by
  classical
  have hslot (v : Fin T → ℝ) (a : C) (l : Fin (E.dim a)) :
      eg v (E.slot ⟨a, l⟩) = v (E.seed a l) := dif_pos (E.seed a l).isLt
  funext i
  change E.decode c u i = E.decode c 0 i +
    ∑ j : Fin T, (E.decode c (Pi.single j 1) i - E.decode c 0 i) * u j
  by_cases hi : i.val < D
  · by_cases hs : (E.slot.symm ⟨i, hi⟩).1 = c
    · simp only [decode, dif_pos hi, if_pos hs, hslot, Pi.zero_apply, mul_zero,
        Finset.sum_const_zero, add_zero, add_sub_cancel_left]
      -- Sum the basis columns first at each class-local seed coordinate.
      apply congrArg (_ + ·)
      simp_rw [Finset.sum_mul]
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro l _
      simp [Pi.single_apply, mul_ite, ite_mul]
    · simp [decode, hi, hs]
  · simp [decode, hi, Pi.single_apply, ite_mul]

/-- The decoded limit has mean μ on input slots, zero on outputs, and the affine Gaussian covariance. -/
theorem decoded_class_law (c : C) (hK : (E.encoded.classCov ρ T c).PosSemidef)
    (hZ : HasLaw (Z c) (IV.ivRow 0 (E.encoded.classCov ρ T c)) H) :
    HasLaw (fun h => E.decode c (Z c h)) (E.rowLaw ρ c) H := by
  let K := E.encoded.classCov ρ T c
  let B := E.decodeMatrix c
  let V := E.rowCov ρ c
  have hV : V.PosSemidef := hK.mul_mul_conjTranspose_same B
  -- Both square-root representations have the same Gram matrix, including at zero pivots.
  have hgram : (B * CFC.sqrt K) * (B * CFC.sqrt K)ᵀ = CFC.sqrt V * (CFC.sqrt V)ᵀ := by
    calc
      _ = B * (CFC.sqrt K * (CFC.sqrt K)ᵀ) * Bᵀ := by
        simp only [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = B * K * Bᵀ := by rw [CLT.sqrt_mul_transpose (S := K) hK]
      _ = V := rfl
      _ = _ := (CLT.sqrt_mul_transpose hV).symm
  have hcenter := Blocks.map_rows_eq _ _ hgram
  let shift := fun v : Fin T → ℝ => E.rowMean c + v
  have hm : Measurable shift := (continuous_const.add continuous_id).measurable
  have hshift := congrArg (fun m : Measure (Fin T → ℝ) => m.map shift) hcenter
  rw [Measure.map_map hm (Blocks.measurable_mulVec _),
    Measure.map_map hm (Blocks.measurable_mulVec _)] at hshift
  have hd : (E.decode c : (Fin T → ℝ) → _) = fun u => E.rowMean c + B *ᵥ u :=
    funext (E.decode_affine c)
  -- Push the centered raw law through the linear read and then translate by its mean.
  have hlaw : HasLaw (E.decode c) (E.rowLaw ρ c) (IV.ivRow 0 K) := by
    rw [hd]
    refine ⟨(IV.measurable_mulVec_add _ _).aemeasurable, ?_⟩
    change (IV.ivRow 0 K).map _ = IV.ivRow (E.rowMean c) V
    rw [IV.ivRow_eq, IV.ivRow_eq, Measure.map_map (IV.measurable_mulVec_add _ _)
      (IV.measurable_mulVec_add _ _)]
    -- Both pushforwards use the same finite product of standard Gaussians.
    simpa only [stdG_fin, Function.comp_def, zero_add, Matrix.mulVec_mulVec, shift] using hshift
  exact hlaw.comp hZ

/-- Decoding at a seed coordinate is the class's affine Gaussian read. -/
theorem decode_seed (c : C) (i : Fin (E.dim c)) (u : Fin T → ℝ) :
    E.decode c u (E.seed c i) =
      E.mean c i + ∑ l, CFC.sqrt (E.cov c) i l * u (E.seed c l) := by
  let j : Fin T := E.seed c i
  let readSlot (s : Σ a : C, Fin (E.dim a)) : ℝ :=
    if s.1 = c then E.mean s.1 s.2 + ∑ l, CFC.sqrt (E.cov s.1) s.2 l * eg u (E.slot ⟨s.1, l⟩)
    else 0
  have hi : j.val < D := (E.slot ⟨c, i⟩).isLt
  have hs : E.slot.symm ⟨j.val, hi⟩ = ⟨c, i⟩ := E.slot.symm_apply_apply ⟨c, i⟩
  have he (l : Fin (E.dim c)) : eg u (E.slot ⟨c, l⟩) = u (E.seed c l) :=
    dite_eq_left (E.seed c l).isLt
  calc
    E.decode c u j = readSlot (E.slot.symm ⟨j.val, hi⟩) := by
      -- The seed lies in the decoded prefix.
      change (if h : j.val < D then readSlot (E.slot.symm ⟨j.val, h⟩) else u j) = _
      exact dite_eq_left hi
    -- Apply the complete slot read to the equality of dependent pairs.
    _ = readSlot ⟨c, i⟩ := congrArg readSlot hs
    _ = _ := by
      -- In the matching class, each raw seed coordinate is in bounds.
      change (if c = c then E.mean c i + ∑ l, CFC.sqrt (E.cov c) i l * eg u (E.slot ⟨c, l⟩)
        else 0) = _
      simp only [he, eq_self_iff_true, ite_true]

/-- Decoding commutes with restriction to the prefix read by a program instruction. -/
theorem decode_prefix (c : C) (k : Fin T) (hk : D ≤ k.val) (u : Fin T → ℝ) :
    E.decode c (fun t => u (Fin.castLE k.isLt.le t)) =
      fun t => E.decode c u (Fin.castLE k.isLt.le t) := by
  -- Every coordinate used by the square root is already present at this instruction.
  have he (s : Fin D) : eg (fun t => u (Fin.castLE k.isLt.le t)) s = eg u s := by
    simp [eg, s.isLt.trans_le hk, s.isLt.trans_le E.prefix_le]
  funext t
  simp only [decode, Fin.val_castLE, he]

private lemma raw_seed_cov {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.encoded T L p)
    (hρ : ∀ c, 0 < ρ c) (hz : ∀ c, HasLaw (Z c) (IV.ivRow 0 (E.encoded.classCov ρ T c)) H)
    (c : C) (i : Fin (E.dim c)) (j : Fin T) :
    E.encoded.classCov ρ T c (E.seed c i) j = if E.seed c i = j then 1 else 0 := by
  let s := E.slot ⟨c, i⟩
  let a := E.seed c i
  change E.encoded.classCov ρ T c a j = if a = j then 1 else 0
  rw [feedback_class_covariance E.encoded ρ P hρ hz]
  by_cases hij : a = j
  · subst j
    have hi : a.val < D := s.isLt
    have ht : S.tr a = false := E.forward s
    have htgt : S.target (S.mat a) = c := by
      change S.target (S.mat s) = c
      rw [E.target_eq s]
      simp [s]
    have hout : E.encoded.outputClass a = c := by
      change S.outputClass a = c
      simp [Spec.outputClass, ht, htgt]
    have hscale : E.encoded.hatScale ρ a = 1 := by
      change ρ (S.inputClass a) / ρ (S.source (S.mat a)) = 1
      simp [Spec.inputClass, ht, (hρ (S.source (S.mat a))).ne']
    have hσ : E.encoded.σ a = 1 := if_pos hi
    have hφ (m v : Fin a.val → ℝ) : E.encoded.φ a m v = 1 := if_pos hi
    letI : IsProbabilityMeasure (IV.ivRow (0 : Fin T → ℝ)
        (E.encoded.classCov ρ T (E.encoded.inputClass a))) := by
      unfold IV.ivRow
      infer_instance
    -- The seed is forward and both factors in its variance integral are one.
    have hon : E.encoded.outputClass a = c ∧ E.encoded.sameClass a a := ⟨hout, rfl, rfl⟩
    rw [if_pos hon]
    simp [hscale, hσ, hφ]
  · have hlabel : E.encoded.mat a ≠ E.encoded.mat j := by
      intro he
      by_cases hj : j.val < D
      · have h : s = ⟨j.val, hj⟩ := E.distinct (show S.mat s = S.mat (⟨j.val, hj⟩ : Fin D) from he)
        -- Embed both equal prefix slots into the full row.
        exact hij (congrArg (Fin.castLE E.prefix_le) h)
      · exact E.reserved j (Nat.le_of_not_gt hj) s he.symm
    have hoff : ¬(E.encoded.outputClass a = c ∧ E.encoded.sameClass a j) :=
      fun h => hlabel h.2.1
    rw [if_neg hoff, if_neg hij]

private lemma integral_decode (c : C)
    (hz : HasLaw (Z c) (IV.ivRow 0 (E.encoded.classCov ρ T c)) H)
    (hu : HasLaw (fun h => E.decode c (Z c h)) (E.rowLaw ρ c) H)
    (f : (Fin T → ℝ) → ℝ) (hf : Continuous (fun x => f (E.decode c x))) :
    (∫ x, f (E.decode c x) ∂(IV.ivRow 0 (E.encoded.classCov ρ T c))) = ∫ y, f y ∂(E.rowLaw ρ c) := by
  -- A linear section on the range supplies a continuous representative even for singular inputs.
  let A := (E.decodeMatrix c).mulVecLin
  -- Write the affine read with the same linear map used by the section.
  have haff (x : Fin T → ℝ) : E.decode c x = E.rowMean c + A x := by
    simpa only [A, Matrix.mulVecLin_apply] using E.decode_affine c x
  obtain ⟨s, hs⟩ := A.rangeRestrict.exists_rightInverse_of_surjective A.range_rangeRestrict
  obtain ⟨g, hg⟩ := s.exists_extend
  let preimageRow := fun y => g (y - E.rowMean c)
  have hLift : Continuous preimageRow :=
    g.continuous_of_finiteDimensional.comp (continuous_id.sub continuous_const)
  have hd : Continuous (E.decode c : (Fin T → ℝ) → _) := by
    rw [funext haff]
    exact continuous_const.add A.continuous_of_finiteDimensional
  have hfix (x : Fin T → ℝ) : E.decode c (preimageRow (E.decode c x)) = E.decode c x := by
    have hgx : g (A x) = s (A.rangeRestrict x) := LinearMap.congr_fun hg (A.rangeRestrict x)
    have hsx : A (s (A.rangeRestrict x)) = A x :=
      congrArg Subtype.val (LinearMap.congr_fun hs (A.rangeRestrict x))
    have hx : preimageRow (E.decode c x) = g (A x) := by
      change g (E.decode c x - E.rowMean c) = _
      rw [haff x, add_sub_cancel_left]
    calc
      _ = E.rowMean c + A (g (A x)) := by rw [hx, haff (g (A x))]
      _ = E.rowMean c + A x := by rw [hgx, hsx]
      _ = _ := (haff x).symm
  have hae : ∀ᵐ y ∂(E.rowLaw ρ c), E.decode c (preimageRow y) = y := by
    rw [← hu.map_eq]
    exact (ae_map_iff hu.aemeasurable (isClosed_eq (hd.comp hLift) continuous_id).measurableSet).2
      (Filter.Eventually.of_forall fun h => hfix (Z c h))
  have hfm : AEStronglyMeasurable f (E.rowLaw ρ c) :=
    (hf.comp hLift).measurable.aestronglyMeasurable.congr (hae.mono fun y hy => congrArg f hy)
  exact (hz.integral_comp hf.measurable.aestronglyMeasurable).symm.trans (hu.integral_comp hfm)

/-- Disjoint seed labels kill every mixed term before the change of variables in the MatMul integrals. -/
theorem decoded_covariance {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.encoded T L p) (hρ : ∀ c, 0 < ρ c)
    (hc : ∀ c, (E.encoded.classCov ρ T c).PosSemidef ∧ HasLaw (Z c) (IV.ivRow 0 (E.encoded.classCov ρ T c)) H)
    (hu : ∀ c, HasLaw (fun h => E.decode c (Z c h)) (E.rowLaw ρ c) H) : E.Covariance ρ := by
  classical
  let K := E.encoded.classCov ρ T
  let B := E.decodeMatrix
  have hz := fun c => (hc c).2
  have hout (c : C) (i : Fin T) (hi : D ≤ i.val) (u : Fin T → ℝ) :
      E.decode c u i = u i := dif_neg (Nat.not_lt_of_ge hi)
  have hBout (c : C) (i : Fin T) (hi : D ≤ i.val) (l : Fin T) :
      B c i l = (Pi.single l 1 : Fin T → ℝ) i := by
    simp only [B, decodeMatrix, Matrix.of_apply, rowMean, hout c i hi, Pi.zero_apply, sub_zero]
  -- Apply the left factor of the congruence by decoding one column of K Bᵀ.
  have hentry (c : C) (i j : Fin T) : E.rowCov ρ c i j =
      E.decode c (fun a => (K c * (B c)ᵀ) a j) i - E.rowMean c i := by
    let v := fun a => (K c * (B c)ᵀ) a j
    change (B c * K c * (B c)ᵀ) i j = E.decode c v i - E.rowMean c i
    rw [Matrix.mul_assoc]
    change (B c *ᵥ v) i = _
    rw [E.decode_affine c v]
    exact (add_sub_cancel_left _ _).symm
  have hseed (c : C) (i : Fin (E.dim c)) (j : Fin T) :
      E.rowCov ρ c (E.seed c i) j = ∑ l, CFC.sqrt (E.cov c) i l * B c j (E.seed c l) := by
    rw [hentry]
    simp only [rowMean, E.decode_seed, Pi.zero_apply, mul_zero, Finset.sum_const_zero,
      add_zero, add_sub_cancel_left]
    apply Finset.sum_congr rfl
    intro l _
    have hs (b : Fin T) : K c (E.seed c l) b = if E.seed c l = b then 1 else 0 :=
      E.raw_seed_cov ρ P hρ hz c l b
    simp [Matrix.mul_apply, hs, ite_mul]
  refine ⟨fun c => (hc c).1.mul_mul_conjTranspose_same (B c), ?_, ?_, ?_, ?_, ?_⟩
  · intro c a i
    let s := E.slot ⟨a, i⟩
    change E.decode c (0 : Fin T → ℝ) (Fin.castLE E.prefix_le s) = _
    simp [decode, s, (E.slot ⟨a, i⟩).isLt, eg]
    -- Transport the class and its dependent coordinate together through the slot equivalence.
    exact congrArg (fun t : Σ b : C, Fin (E.dim b) => if a = c then E.mean t.1 t.2 else 0)
      (E.slot.symm_apply_apply ⟨a, i⟩)
  · intro c j hj
    exact hout c j hj 0
  · intro c i j
    have hinj : Function.Injective (E.seed c) := by
      intro l r he
      -- Cancel padding and the slot equivalence to recover the index in the fixed class.
      have hs : E.slot ⟨c, l⟩ = E.slot ⟨c, r⟩ := Fin.castLE_injective E.prefix_le he
      exact sigma_mk_injective (β := fun a : C => Fin (E.dim a)) (i := c) (E.slot.injective hs)
    have hBin (l : Fin (E.dim c)) : B c (E.seed c j) (E.seed c l) = CFC.sqrt (E.cov c) j l := by
      simp only [B, decodeMatrix, Matrix.of_apply, rowMean, E.decode_seed, Pi.zero_apply, mul_zero,
        Finset.sum_const_zero, add_zero, add_sub_cancel_left]
      simp [Pi.single_apply, hinj.eq_iff, mul_ite]
    -- The two input rows pair to the Gram matrix of the prescribed square root.
    rw [hseed]
    simp only [hBin]
    exact congrArg (fun M : Matrix (Fin (E.dim c)) (Fin (E.dim c)) ℝ => M i j)
      (CLT.sqrt_mul_transpose (E.psd c))
  · intro c i j hj
    rw [hseed]
    apply Finset.sum_eq_zero
    intro l _
    have hne : E.seed c l ≠ j := by
      intro he
      have hl : (E.seed c l).val < D := (E.slot ⟨c, l⟩).isLt
      rw [he] at hl
      exact (Nat.not_lt_of_ge hj) hl
    simp [hBout c j hj, Pi.single_apply, hne, Ne.symm hne]
  · intro c i j hi hj
    have houtCov : E.rowCov ρ c i j = K c i j := by
      rw [hentry]
      simp only [rowMean, hout c i hi, Pi.zero_apply, sub_zero, Matrix.mul_apply, Matrix.transpose_apply,
        hBout c j hj, Pi.single_apply, mul_ite, mul_one, mul_zero]
      simp
    let rawRead (k : Fin T) (u : Fin T → ℝ) := E.encoded.σ k *
      E.encoded.φ k (fun b => α b) (fun t => u (Fin.castLE k.isLt.le t))
    let nativeRead (k : Fin T) (u : Fin T → ℝ) := S.σ k *
      S.φ k (fun b => α b) (fun t => u (Fin.castLE k.isLt.le t))
    have hraw (k : Fin T) : Continuous (rawRead k) :=
      (P.continuous_input k.isLt).comp ((continuous_const (y := fun b : Fin k.val => α b)).prodMk
        (continuous_pi fun t => continuous_apply (Fin.castLE k.isLt.le t)))
    have hread (k : Fin T) (hk : D ≤ k.val) (a : C) (ha : S.inputClass k = a) (u : Fin T → ℝ) :
        rawRead k u = nativeRead k (E.decode a u) := by
      have hσ : E.encoded.σ k = S.σ k := if_neg (Nat.not_lt_of_ge hk)
      have hφ (m v : Fin k.val → ℝ) : E.encoded.φ k m v = S.φ k m (E.decode (S.inputClass k) v) :=
        if_neg (Nat.not_lt_of_ge hk)
      simp only [rawRead, nativeRead, hσ, hφ, ha, E.decode_prefix a k hk]
    rw [houtCov]
    change E.encoded.classCov ρ T c i j = _
    rw [feedback_class_covariance E.encoded ρ P hρ hz c i j]
    change (if S.outputClass i = c ∧ S.sameClass i j then S.hatScale ρ i *
      ∫ u, rawRead i u * rawRead j u ∂(IV.ivRow 0 (K (S.inputClass i))) else 0) = _
    by_cases h : S.outputClass i = c ∧ S.sameClass i j
    · simp only [if_pos h]
      apply congrArg (S.hatScale ρ i * ·)
      -- Equal oriented labels let both reads use the same decoded input-class law.
      have hclass : S.inputClass j = S.inputClass i := by
        simp only [Spec.inputClass, h.2.1, h.2.2]
      let f := fun u => nativeRead i u * nativeRead j u
      have he (u : Fin T → ℝ) : rawRead i u * rawRead j u = f (E.decode (S.inputClass i) u) :=
        congrArg₂ (· * ·) (hread i hi _ rfl u) (hread j hj _ hclass u)
      have hf : Continuous (fun u => f (E.decode (S.inputClass i) u)) :=
        ((hraw i).mul (hraw j)).congr he
      exact (integral_congr_ae (Filter.Eventually.of_forall he)).trans
        (E.integral_decode ρ _ (hz _) (hu _) f hf)
    · simp only [if_neg h]

end TensorEngine.VardimReal.ClassSeeds
