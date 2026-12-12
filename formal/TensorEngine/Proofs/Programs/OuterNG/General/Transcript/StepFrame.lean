import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.FrameAlgebra
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.FrameCalculus
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.FrameStack
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Geometry

/-! Local tangent maps and residual columns for forward and transposed MatMul. -/

open scoped Matrix

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open TensorEngine.Gaussian.AdaptiveQueries

open OuterAS

variable {M V d n K : ℕ}

private def scaledBlock {n M : ℕ} (W : Entries M n) (w : Fin M) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of (fun i j => blk W w i j / Real.sqrt n)

def stepCLM (s : PrimitiveStep M V) (W : Entries M n) : VecE n →L[ℝ] VecE n :=
  match s with
  | .matMul w false a => a • Matrix.toEuclideanCLM (𝕜 := ℝ) (scaledBlock W w)
  | .matMul w true a => a • Matrix.toEuclideanCLM (𝕜 := ℝ) (scaledBlock W w).transpose
  | _ => 0

lemma stepCLM_apply (s : PrimitiveStep M V) (W : Entries M n) (v : VecE n) :
    stepCLM s W v = WithLp.toLp 2 (linearStep s W (WithLp.ofLp v)) := by
  cases s with
  | input v => rfl
  | register => rfl
  | matMul w t a =>
    ext i
    cases t <;>
      simp only [stepCLM,LinearMap.smul_apply,ContinuousLinearMap.smul_apply,PiLp.smul_apply,
        linearStep,stepValue,Bool.false_eq_true, ↓reduceIte,Ops.linear,Ops.linearT,Ops.dot,Ops.sumFin_eq_sum,
        Matrix.ofLp_toEuclideanCLM, Matrix.mulVec,dotProduct,scaledBlock,Matrix.of_apply,
        Matrix.transpose_apply,smul_eq_mul] <;>
      rw [Finset.mul_sum,Finset.sum_mul] <;> apply Finset.sum_congr rfl <;> intro j _ <;> ring

lemma measurable_stepCLM_apply {T : Type*} [MeasurableSpace T]
    (s : PrimitiveStep M V) {W : T → Entries M n} {v : T → VecE n}
    (hW : Measurable W) (hv : Measurable v) :
    Measurable fun z => stepCLM s (W z) (v z) := by
  simp_rw [stepCLM_apply]
  have h := ((WithLp.linearEquiv 2 ℝ (Fin n → ℝ)).symm.toContinuousLinearEquiv.continuous).measurable
  have hV : Measurable fun z => WithLp.ofLp (v z) :=
    ((WithLp.linearEquiv 2 ℝ (Fin n → ℝ)).toContinuousLinearEquiv.continuous).measurable.comp hv
  refine h.comp (measurable_pi_iff.2 fun i => ?_)
  cases s with
  | register => exact measurable_const
  | input a => exact measurable_const
  | matMul w t a =>
    have hc (i j : Fin n) : Measurable fun z => blk (W z) w i j := (measurable_pi_apply (w,i,j)).comp hW
    have hV' (j : Fin n) : Measurable fun z => a*(WithLp.ofLp (v z)) j :=
      ((measurable_pi_apply j).comp hV).const_mul _
    cases t
    · simp only [linearStep,stepValue,Bool.false_eq_true,↓reduceIte,Ops.linear,Ops.dot,Ops.sumFin_eq_sum]
      exact (Finset.measurable_sum _ fun j _ => (hc i j).mul (hV' j)).mul_const _
    · simp only [linearStep,stepValue,↓reduceIte,Ops.linearT,Ops.dot,Ops.sumFin_eq_sum]
      exact (Finset.measurable_sum _ fun j _ => (hV' j).mul (hc j i)).mul_const _

lemma measurable_residualEntry (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (e : Idx M n) : Measurable fun x : PrimitiveDraw M V n => residualEntry P K c x e := by
  refine measurable_mv (fun i j => ?_) measurable_const
  exact measurable_const.sub (((measurable_pi_apply j).comp ((measurable_pi_apply i).comp
    (measurable_observedProjection P K n c))).comp
    (measurable_fst.prodMk (measurable_matMulOutputs P K c n)))

lemma stepCLM_add (s : PrimitiveStep M V) (A B : Entries M n) :
    stepCLM s (A+B) = stepCLM s A + stepCLM s B := by
  have h (w : Fin M) : scaledBlock (A+B) w = scaledBlock A w + scaledBlock B w := by
    ext i j
    simp [scaledBlock, blk, add_div]
  cases s with
  | register => simp [stepCLM]
  | input v => simp [stepCLM]
  | matMul w t a => cases t <;> simp [stepCLM,h,map_add,smul_add]

lemma stepCLM_smul (s : PrimitiveStep M V) (v : ℝ) (A : Entries M n) :
    stepCLM s (v • A) = v • stepCLM s A := by
  have h (w : Fin M) : scaledBlock (v • A) w = v • scaledBlock A w := by
    ext i j
    simp [scaledBlock, blk, smul_eq_mul, mul_div_assoc]
  cases s with
  | register =>
    ext j i
    simp [stepCLM]
  | input w =>
    ext j i
    simp [stepCLM]
  | matMul w t a =>
    cases t <;>
      simp only [stepCLM,h,Matrix.transpose_smul,map_smul,smul_smul,mul_comm a v]

lemma stepCLM_norm (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (s : PrimitiveStep M V) (x : PrimitiveDraw M V n) :
    ‖stepCLM s x.2‖ ≤ stepScale s * Lambda P K c x := by
  cases s with
  | register => simp [stepCLM, stepScale]
  | input v => simp [stepCLM,stepScale]
  | matMul w t a =>
    have h : matOpNorm x w ≤ Lambda P K c x := by
      have hc := matOpNorm_le_sumOpNorm x w
      unfold Lambda
      linarith [norm_nonneg (P.rows K c x)]
    cases t
    · change ‖a • Matrix.toEuclideanCLM (𝕜 := ℝ) (scaledBlock x.2 w)‖ ≤ _
      rw [norm_smul]
      exact mul_le_mul_of_nonneg_left h (norm_nonneg a)
    · change ‖a • Matrix.toEuclideanCLM (𝕜 := ℝ) (scaledBlock x.2 w).transpose‖ ≤ _
      rw [norm_smul]
      change ‖a‖ * Univ.opNorm (fun i j => blk x.2 w j i / Real.sqrt n) ≤ _
      rw [Univ.opNorm_transpose]
      exact mul_le_mul_of_nonneg_left h (norm_nonneg a)

lemma stepCLM_matmul_apply (w : Fin M) (t : Bool) (a : ℝ) (W : Entries M n) (v : VecE n) :
    stepCLM (.matMul (V := V) w t a) W v =
      (a/Real.sqrt n) • WithLp.toLp 2
        ((if t then (Matrix.of (blk W w)).transpose else Matrix.of (blk W w)).mulVec (WithLp.ofLp v)) := by
  rw [stepCLM_apply]
  ext i
  cases t <;> simp only [linearStep,stepValue,Bool.false_eq_true,↓reduceIte,Ops.linear,Ops.linearT,Ops.dot,
    Ops.sumFin_eq_sum,PiLp.smul_apply,smul_eq_mul,Matrix.mulVec,dotProduct,Matrix.of_apply,Matrix.transpose_apply,
    WithLp.ofLp_toLp,div_eq_mul_inv,one_mul] <;>
    rw [Finset.sum_mul,Finset.mul_sum] <;> apply Finset.sum_congr rfl <;> intro j _ <;> ring

private lemma single_block (w : Fin M) (e : Idx M n) :
    Matrix.of (blk (Pi.single e (1:ℝ)) w) =
      if e.1=w then Matrix.vecMulVec (Pi.single e.2.1 1) (Pi.single e.2.2 1) else 0 := by
  ext i j
  rcases e with ⟨u,k,l⟩
  by_cases h : u=w
  · subst u
    simp only [if_true,Matrix.of_apply,blk,Matrix.vecMulVec_apply]
    by_cases hi : i=k <;> by_cases hj : j=l <;> simp [Pi.single_apply,Prod.ext_iff,hi,hj]
  · simp [blk,Pi.single_apply,Prod.ext_iff,Ne.symm h,h]

lemma stepCLM_single (w : Fin M) (t : Bool) (a : ℝ) (e : Idx M n) (v : Fin n → ℝ) :
    stepCLM (.matMul (V := V) w t a) (Pi.single e 1) (WithLp.toLp 2 v) =
      labelColumn w t 1 (fun e => a * v (if t then e.2.1 else e.2.2)) e := by
  rw [stepCLM_matmul_apply,single_block,WithLp.ofLp_toLp]
  by_cases h : e.1=w
  · rw [if_pos h, labelColumn,if_pos h]
    cases t
    · simp only [Bool.false_eq_true,↓reduceIte,Matrix.one_mulVec,Matrix.vecMulVec_mulVec,
        single_dotProduct,one_mul]
      ext j
      change (a/Real.sqrt n) * ((Pi.single e.2.1 (1:ℝ) : Fin n → ℝ) j * v e.2.2) =
        (a*v e.2.2 / Real.sqrt n) * (Pi.single e.2.1 (1:ℝ) : Fin n → ℝ) j
      ring
    · simp only [↓reduceIte,Matrix.one_mulVec,Matrix.transpose_vecMulVec,Matrix.vecMulVec_mulVec,
        single_dotProduct,one_mul]
      ext j
      change (a/Real.sqrt n) * ((Pi.single e.2.2 (1:ℝ) : Fin n → ℝ) j * v e.2.1) =
        (a*v e.2.1 / Real.sqrt n) * (Pi.single e.2.2 (1:ℝ) : Fin n → ℝ) j
      ring
  · simp [h,labelColumn]

def blockQ (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x : PrimitiveDraw M V n)
    (K : ℕ) (w : Fin M) (t : Bool) : Matrix (Fin n) (Fin n) ℝ :=
  1 - columnProjection (blockInputs P c x.1 (matMulOutputs P K c x) w t)

lemma blockQ_symm (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x : PrimitiveDraw M V n)
    (K : ℕ) (w : Fin M) (t : Bool) :
    (blockQ P c x K w t).transpose = blockQ P c x K w t := by simp [blockQ,(columnProjection_spec _).1]

lemma blockQ_idem (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x : PrimitiveDraw M V n)
    (K : ℕ) (w : Fin M) (t : Bool) :
    blockQ P c x K w t * blockQ P c x K w t = blockQ P c x K w t := by
  simp [blockQ,Matrix.sub_mul,Matrix.mul_sub,(columnProjection_spec _).2.1]

lemma stepCLM_residual (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x : PrimitiveDraw M V n)
    (K : ℕ) (w : Fin M) (t : Bool) (a : ℝ) (e : Idx M n) (v : VecE n) :
    stepCLM (.matMul (V := V) w t a) (residualEntry P K c x e) v =
      labelColumn w t (blockQ P c x K w (!t))
        (fun e => a * (blockQ P c x K w t).mulVec (WithLp.ofLp v) (if t then e.2.1 else e.2.2)) e := by
  let U := blockQ P c x K w true
  let X := blockQ P c x K w false
  have hmat : Matrix.of (blk (residualEntry P K c x e) w) =
      U * Matrix.of (blk (Pi.single e 1) w) * X := by
    ext i j
    exact residual_two_sided P c x K (Pi.single e 1) w i j
  rw [stepCLM_matmul_apply,hmat,single_block]
  by_cases he : e.1=w
  · rw [if_pos he,labelColumn,if_pos he]
    cases t
    · simp only [Bool.false_eq_true,↓reduceIte,Matrix.mulVec_mulVec,Matrix.vecMulVec_mulVec,single_dotProduct,one_mul]
      change (a/Real.sqrt n) • WithLp.toLp 2 ((U * Matrix.vecMulVec (Pi.single e.2.1 1)
        (Pi.single e.2.2 1) * X).mulVec (WithLp.ofLp v)) = _
      simp only [← Matrix.mulVec_mulVec,Matrix.vecMulVec_mulVec,single_dotProduct,one_mul,Matrix.mulVec_smul]
      ext i
      simp [PiLp.smul_apply,Pi.smul_apply,MulOpposite.smul_eq_mul_unop,smul_eq_mul,U,X]
      <;> ring
    · simp only [↓reduceIte,Matrix.transpose_mul,Matrix.transpose_vecMulVec,
        show U.transpose=U from blockQ_symm P c x K w true,show X.transpose=X from blockQ_symm P c x K w false,
        ← Matrix.mulVec_mulVec,Matrix.vecMulVec_mulVec,single_dotProduct,one_mul,Matrix.mulVec_smul]
      ext i
      simp [PiLp.smul_apply,Pi.smul_apply,MulOpposite.smul_eq_mul_unop,smul_eq_mul,U,X]
      <;> ring
  · simp [he,labelColumn]

end TensorEngine.Programs.OuterNG.Transcript
