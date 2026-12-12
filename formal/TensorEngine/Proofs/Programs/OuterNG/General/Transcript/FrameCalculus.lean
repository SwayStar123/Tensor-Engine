import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.PathRegularity
import Mathlib.Analysis.Calculus.ContDiff.Operations
import Mathlib.Analysis.Normed.Module.FiniteDimension

/-! Register and row differentiation for a smooth primitive program. -/

open MeasureTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n k K : ℕ}

def rowsLinear (n k : ℕ) : Rows n k ≃ₗ[ℝ] EuclideanSpace ℝ (Fin n × Fin k) where
  toFun := euclideanRows
  invFun R i j := R (i,j)
  left_inv R := by funext i j; rfl
  right_inv R := by ext ij; rfl
  map_add' R S := by ext ij; rfl
  map_smul' b R := by ext ij; rfl

lemma contDiff_line_reg (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (hk : k < K) :
    ContDiff ℝ ∞ (fun R : Rows n (k+k) => (P.line k).reg c R) := by
  refine contDiff_pi.2 fun i => ?_
  let r := P.order k
  let pack (β : Fin r → Fin n) (R : Rows n (k+k)) (j : Fin (Fintype.card (KernelIndex d k r))) : ℝ :=
    match (Fintype.equivFin (KernelIndex d k r)).symm j with
    | .inl a => c a
    | .inr (none,l) => R i l
    | .inr (some t,l) => R (β t) l
  have hpack (β : Fin r → Fin n) : ContDiff ℝ ∞ (pack β) := by
    refine contDiff_pi.2 fun j => ?_
    unfold pack
    split
    · exact contDiff_const
    · rename_i l _
      exact (contDiff_apply ℝ ℝ l).comp (contDiff_apply ℝ (Fin (k+k) → ℝ) i)
    · rename_i t l _
      exact (contDiff_apply ℝ ℝ l).comp (contDiff_apply ℝ (Fin (k+k) → ℝ) (β t))
  have heq (β : Fin r → Fin n) (R : Rows n (k+k)) :
      flatKernel P.encoded.toScalarKernels k (pack β R) =
        stepKernel (P.line k).step ((P.line k).kernel c) (R i) (fun l => R (β l)) := by
    let u := unflatten (d := d) (k := k) (r := r) (pack β R)
    have hu : u = (c,R i,fun l => R (β l)) := by
      refine Prod.ext ?_ (Prod.ext ?_ ?_)
      · funext j
        change pack β R (Fintype.equivFin (KernelIndex d k r) (.inl j)) = c j
        simp only [pack,Equiv.symm_apply_apply]
      · funext j
        change pack β R (Fintype.equivFin (KernelIndex d k r) (.inr (none,j))) = _
        simp only [pack,Equiv.symm_apply_apply]
      · funext l j
        change pack β R (Fintype.equivFin (KernelIndex d k r) (.inr (some l,j))) = _
        simp only [pack,Equiv.symm_apply_apply]
    change P.lineKernel u.1 k u.2.1 u.2.2 = _
    rw [hu]
    rfl
  unfold Line.reg
  refine ContDiff.div_const (ContDiff.sum fun β _ => ?_) _
  simp_rw [← heq β]
  exact (hs k hk).1.comp (hpack β)

open private polyC2_program_rows from TensorEngine.Proofs.Programs.OuterNG.General.Transcript.PathRegularity

lemma contDiff_program_rows (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (hk : k ≤ K) :
    ContDiff ℝ 2 (fun x : PrimitiveDraw M V n => P.rows k c x) :=
  (polyC2_program_rows P hs c k hk).1

/-- The ambient register linearisation, represented on Euclidean row arrays. -/
def registerLinear (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (R : Rows n (k+k)) :
    EuclideanSpace ℝ (Fin n × Fin (k+k)) →L[ℝ] EuclideanSpace ℝ (Fin n) :=
  (fderiv ℝ (fun R : Rows n (k+k) => WithLp.toLp 2 ((P.line k).reg c R)) R).comp
    ((rowsLinear n (k+k)).symm.toContinuousLinearEquiv.toContinuousLinearMap)

lemma registerLinear_apply (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (hk : k < K) (R dR : Rows n (k+k)) :
    registerLinear P c R (euclideanRows dR) = registerTangent P c R dR := by
  let f : Rows n (k+k) → EuclideanSpace ℝ (Fin n) := fun R => WithLp.toLp 2 ((P.line k).reg c R)
  have h : ContDiff ℝ ∞ f := ((WithLp.linearEquiv 2 ℝ (Fin n → ℝ)).symm.toContinuousLinearEquiv.contDiff).comp
    (contDiff_line_reg P hs c hk)
  have hg : HasDerivAt (fun t : ℝ => R+t • dR) dR 0 := by
    simpa only [one_smul,id_eq] using ((hasDerivAt_id (0:ℝ)).smul_const dR).const_add R
  have hf : HasFDerivAt f (fderiv ℝ f R) (R+(0:ℝ) • dR) := by
    simpa only [zero_smul,add_zero] using (h.differentiable (by simp) R).hasFDerivAt
  exact (hf.comp_hasDerivAt 0 hg).deriv.symm

lemma registerLinear_bound (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (hk : k < K) :
    ∃ C : ℝ, ∃ D : ℕ, 0 ≤ C ∧ ∀ n (R : Rows n (k+k)),
      ‖registerLinear P c R‖ ≤ C*(1+‖R‖)^D := by
  obtain ⟨C,D,hC⟩ := registerTangent_bound P hs c hk
  refine ⟨max C 0,D,le_max_right _ _,fun n R => ?_⟩
  refine ContinuousLinearMap.opNorm_le_bound _ (by positivity) fun v => ?_
  let dR := (rowsLinear n (k+k)).symm v
  have hEq : euclideanRows dR = v := (rowsLinear n (k+k)).apply_symm_apply v
  rw [← hEq, registerLinear_apply P hs c hk]
  exact (hC n R dR).trans (by gcongr; exact le_max_left _ _)

lemma continuous_registerLinear (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (hk : k < K) :
    Continuous (fun R : Rows n (k+k) => registerLinear P c R) := by
  let f : Rows n (k+k) → EuclideanSpace ℝ (Fin n) := fun R => WithLp.toLp 2 ((P.line k).reg c R)
  have hf : ContDiff ℝ ∞ f := ((WithLp.linearEquiv 2 ℝ (Fin n → ℝ)).symm.toContinuousLinearEquiv.contDiff).comp
    (contDiff_line_reg P hs c hk)
  exact (hf.continuous_fderiv (by simp)).clm_comp continuous_const

lemma measurable_apply_continuousLinearMap
    {T H E : Type*} [MeasurableSpace T] [NormedAddCommGroup H] [NormedSpace ℝ H]
    [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ H] [FiniteDimensional ℝ E]
    [MeasurableSpace H] [BorelSpace H] [MeasurableSpace E] [BorelSpace E]
    [MeasurableSpace (H →L[ℝ] E)] [BorelSpace (H →L[ℝ] E)]
    {F : T → H →L[ℝ] E} {g : T → H} (hF : Measurable F) (hg : Measurable g) :
    Measurable fun x => F x (g x) := by
  have h : Continuous fun z : (H →L[ℝ] E) × H => z.1 z.2 := continuous_fst.clm_apply continuous_snd
  exact h.measurable.comp (hF.prodMk hg)

def rawRowTangent (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) (e : Idx M n) (k : ℕ) : Rows n (k+k) :=
  deriv (fun t : ℝ => P.rows k c (x.1,x.2+t • Pi.single e 1)) 0

lemma hasDerivAt_rawRows (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (x : PrimitiveDraw M V n) (e : Idx M n) (hk : k ≤ K) :
    HasDerivAt (fun t : ℝ => P.rows k c (x.1,x.2+t • Pi.single e 1))
      (rawRowTangent P c x e k) 0 := by
  have hx : Differentiable ℝ (fun t : ℝ => (x.1,x.2+t • (Pi.single e 1 : Entries M n))) :=
    (differentiable_const x.1).prodMk ((differentiable_const x.2).add (differentiable_id.smul_const _))
  exact ((contDiff_program_rows P hs c hk).differentiable (by norm_num) |>.comp hx 0).hasDerivAt

lemma rowTangent_toRaw (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (x : PrimitiveDraw M V n) (e : Idx M n) (hk : k ≤ K) :
    rowTangent P k c x e = euclideanRows (rawRowTangent P c x e k) :=
  (((rowsLinear n (k+k)).toContinuousLinearEquiv.toContinuousLinearMap.hasFDerivAt).comp_hasDerivAt
    0 (hasDerivAt_rawRows P hs c x e hk)).deriv

/-- The linear action of either the base matrix or a matrix perturbation in a single step. -/
def linearStep (s : PrimitiveStep M V) (W : Entries M n) (v : Fin n → ℝ) : Fin n → ℝ :=
  stepValue s (0,W) v

private lemma hasDerivAt_stepValue (s : PrimitiveStep M V) (x₀ : Inputs V n)
    {W : ℝ → Entries M n} {dW : Entries M n} (hW : HasDerivAt W dW 0)
    {v : ℝ → Fin n → ℝ} {dv : Fin n → ℝ} (hv : HasDerivAt v dv 0) :
    HasDerivAt (fun t => stepValue s (x₀,W t) (v t))
      (linearStep s (W 0) dv + linearStep s dW (v 0)) 0 := by
  refine hasDerivAt_pi.2 fun i => ?_
  cases s with
  | register => simpa [linearStep] using hasDerivAt_const (0:ℝ) (0:ℝ)
  | input l => simpa [linearStep] using hasDerivAt_const (0:ℝ) (x₀ i l)
  | matMul w t r =>
    have hW' (i j : Fin n) : HasDerivAt (fun t => W t (w,i,j)) (dW (w,i,j)) 0 :=
      (hasDerivAt_pi.1 hW) _
    have hv' (i : Fin n) : HasDerivAt (fun t => r*v t i) (r*dv i) 0 :=
      ((hasDerivAt_pi.1 hv) i).const_mul r
    cases t
    · simp only [linearStep,stepValue,Bool.false_eq_true,↓reduceIte,Ops.linear,Ops.dot,
        Ops.sumFin_eq_sum,blk,Pi.add_apply]
      convert (HasDerivAt.fun_sum (u := Finset.univ) fun j _ => (hW' i j).mul (hv' j)).mul_const
        (1/Real.sqrt n) using 1
      rw [Finset.sum_add_distrib,add_mul]
      <;> ring
    · simp only [linearStep,stepValue,↓reduceIte,Ops.linearT,Ops.dot,Ops.sumFin_eq_sum,blk,Pi.add_apply]
      convert (HasDerivAt.fun_sum (u := Finset.univ) fun j _ => (hv' j).mul (hW' j i)).mul_const
        (1/Real.sqrt n) using 1
      rw [Finset.sum_add_distrib,add_mul]
      <;> ring

/-- Differentiate the deterministic execution of one line, carrying both tangent halves. -/
lemma rawRowTangent_succ (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (x : PrimitiveDraw M V n) (e : Idx M n) (hk : k < K) :
    let r := (P.line k).reg c (P.rows k c x)
    let D := rawRowTangent P c x e k
    let dr := WithLp.ofLp (registerLinear P c (P.rows k c x) (euclideanRows D))
    let dg := linearStep (P.step k) x.2 dr + linearStep (P.step k) (Pi.single e 1) r
    rawRowTangent P c x e (k+1) =
      fun i => Fin.append (Fin.snoc (fun j => D i (Fin.castAdd k j)) (dg i))
        (Fin.snoc (fun j => D i (Fin.natAdd k j)) (dr i)) := by
  let W := fun t : ℝ => x.2 + t • Pi.single e 1
  let X := fun t : ℝ => P.rows k c (x.1,W t)
  let R := P.rows k c x
  let D := rawRowTangent P c x e k
  let f := fun R : Rows n (k+k) => (P.line k).reg c R
  have hX : HasDerivAt X D 0 := hasDerivAt_rawRows P hs c x e hk.le
  have h0 : X 0 = R := by simp [X,W,R]
  have hf : HasFDerivAt f (fderiv ℝ f R) (X 0) := by
    rw [h0]
    exact ((contDiff_line_reg P hs c hk).differentiable (by simp) R).hasFDerivAt
  have hr := hf.comp_hasDerivAt 0 hX
  have hW : HasDerivAt W (Pi.single e 1) 0 := by
    simpa only [one_smul,id_eq] using ((hasDerivAt_id (0:ℝ)).smul_const (Pi.single e 1 : Entries M n)).const_add x.2
  have hG := hasDerivAt_stepValue (P.step k) x.1 hW hr
  have hR : (fderiv ℝ f R) D = WithLp.ofLp (registerLinear P c R (euclideanRows D)) := by
    let L := (WithLp.linearEquiv 2 ℝ (Fin n → ℝ)).symm.toContinuousLinearEquiv.toContinuousLinearMap
    have hfR : HasFDerivAt f (fderiv ℝ f R) R := by simpa only [h0] using hf
    have he := (L.hasFDerivAt.comp R hfR).fderiv
    change _ = WithLp.ofLp (fderiv ℝ (fun R => L (f R)) R D)
    rw [show fderiv ℝ (fun R => L (f R)) R = _ from he]
    rfl
  change rawRowTangent P c x e (k+1) = _
  have hrow : (fun t : ℝ => P.rows (k+1) c (x.1,W t)) =
      fun t i => Fin.append (Fin.snoc (fun j => X t i (Fin.castAdd k j))
        (stepValue (P.step k) (x.1,W t) (f (X t)) i))
      (Fin.snoc (fun j => X t i (Fin.natAdd k j)) (f (X t) i)) := by
    funext t
    exact rows_succ P c _ k
  change deriv (fun t => P.rows (k+1) c (x.1,W t)) 0 = _
  rw [hrow]
  apply HasDerivAt.deriv
  refine hasDerivAt_pi.2 fun i => hasDerivAt_pi.2 fun j => ?_
  refine Fin.addCases (fun j => ?_) (fun j => ?_) j
  · refine Fin.lastCases ?_ (fun q => ?_) j
    · simp only [Fin.append_left,Fin.snoc_last]
      have hg := (hasDerivAt_pi.1 hG) i
      have hW₀ : W 0 = x.2 := by simp [W]
      rw [hW₀,hR,show (f ∘ X) 0 = f R from congrArg f h0] at hg
      exact hg
    · simp only [Fin.append_left,Fin.snoc_castSucc]
      exact (hasDerivAt_pi.1 ((hasDerivAt_pi.1 hX) i)) _
  · refine Fin.lastCases ?_ (fun q => ?_) j
    · simp only [Fin.append_right,Fin.snoc_last]
      have hrr := (hasDerivAt_pi.1 hr) i
      rw [hR] at hrr
      exact hrr
    · simp only [Fin.append_right,Fin.snoc_castSucc]
      exact (hasDerivAt_pi.1 ((hasDerivAt_pi.1 hX) i)) _

end TensorEngine.Programs.OuterNG.Transcript
