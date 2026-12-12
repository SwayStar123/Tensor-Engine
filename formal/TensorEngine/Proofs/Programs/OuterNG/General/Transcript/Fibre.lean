import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.History
import TensorEngine.Proofs.Programs.OuterNG.Setup

/-! Transcript invariance and program tangents along residual fibre shifts. -/

open MeasureTheory Filter Topology
open scoped Matrix

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open TensorEngine.Gaussian.AdaptiveQueries

open OuterAS OuterRate

variable {M V d n K : ℕ}

def euclideanRows (S : Rows n K) : EuclideanSpace ℝ (Fin n × Fin K) :=
  WithLp.toLp 2 fun p => S p.1 p.2

lemma traceDistance_eq_euclidean {n k : ℕ} (A B : Rows n k) :
    traceDistance A B = ‖euclideanRows (A-B)‖ / Real.sqrt n := by
  rw [traceDistance,EuclideanSpace.norm_eq]
  simp only [euclideanRows, WithLp.ofLp_toLp, Real.norm_eq_abs,sq_abs, Pi.sub_apply, Stab.ms]
  rw [← Finset.sum_div, Fintype.sum_prod_type, Finset.sum_comm, Real.sqrt_div (by positivity)]

def shiftedDraw (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) (e : Idx M n) (v : ℝ) : PrimitiveDraw M V n :=
  (x.1, x.2 + v • residualEntry P K c x e)

lemma matMulOutputs_on_fibre (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) (e : Idx M n) (v : ℝ) :
    matMulOutputs P K c (shiftedDraw P K c x e v) = matMulOutputs P K c x := by
  let Q := programQueries P K n c
  have h := observe_add_residual Q x.1 x.2 (v • Pi.single e 1) (K*n)
  rw [Matrix.mulVec_smul] at h
  have hS : observe Q x.1 x.2 (K*n) = flattenHistory (matMulOutputs P K c x) :=
    observe_program P K c x
  conv at h =>
    lhs
    rw [hS]
  have ho : flattenHistory (matMulOutputs P K c (shiftedDraw P K c x e v)) =
      flattenHistory (matMulOutputs P K c x) := by
    rw [← observe_program, ← observe_program]
    exact h
  funext i k
  have hi := congrFun ho (finProdFinEquiv (k,i))
  simpa only [flattenHistory,Equiv.symm_apply_apply] using hi

lemma rows_on_fibre (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) (e : Idx M n) (v : ℝ) {k : ℕ} (hk : k ≤ K) :
    P.rows k c (shiftedDraw P K c x e v) = P.rows k c x := by
  rw [← wFreeRows_matMulOutputs P K c (shiftedDraw P K c x e v) hk, matMulOutputs_on_fibre]
  exact wFreeRows_matMulOutputs P K c x hk

def rowTangent (P : PrimitiveProgram M V d) (k : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) (e : Idx M n) : EuclideanSpace ℝ (Fin n × Fin (k + k)) :=
  deriv (fun v : ℝ => euclideanRows (P.rows k c (x.1, x.2 + v • Pi.single e 1))) 0

def transcriptTangent (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) (e : Idx M n) : EuclideanSpace ℝ (Fin n × Fin K) :=
  deriv (fun v : ℝ => euclideanRows (matMulOutputs P K c (x.1, x.2 + v • Pi.single e 1))) 0

def registerTangent {k : ℕ} (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (R dR : Rows n (k + k)) : EuclideanSpace ℝ (Fin n) :=
  deriv (fun t : ℝ => WithLp.toLp 2 ((P.line k).reg c (R + t • dR))) 0

/-- Outer averaging costs at most a polynomial in row size in the Euclidean tangent norm. -/
lemma registerTangent_bound (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) {k : ℕ} (hk : k < K) :
    ∃ C : ℝ, ∃ D : ℕ, ∀ (n : ℕ) (R dR : Rows n (k + k)),
      ‖registerTangent P c R dR‖ ≤ C * (1 + ‖R‖)^D * ‖euclideanRows dR‖ := by
  obtain ⟨L,hL,p,hreg⟩ := sqrt_ms_reg_sub_le (P.line k)
  refine ⟨L*(2+2*‖c‖)^p*(1+(P.line k).order),p,fun n R dR => ?_⟩
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have hz : registerTangent P c R dR = 0 := Subsingleton.elim _ _
    rw [hz,norm_zero]
    positivity
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  have hn'' := Real.sqrt_pos.2 hn'
  let f := fun t : ℝ => (WithLp.toLp 2 ((P.line k).reg c (R+t • dR)) : EuclideanSpace ℝ (Fin n))
  let C := L*(2+2*‖c‖)^p*(1+(P.line k).order)*(1+‖R‖)^p*‖euclideanRows dR‖
  have hC : 0 ≤ C := by dsimp [C]; positivity
  change ‖deriv f 0‖ ≤ _
  refine (norm_deriv_le_of_lip' hC ?_).trans_eq (by dsimp [C] <;> ring)
  have hnear : ∀ᶠ t : ℝ in nhds 0, |t| < 1/(1+‖dR‖) :=
    (continuous_abs.continuousAt (x := 0)).eventually (gt_mem_nhds (by simpa using
      (show 0 < 1/(1+‖dR‖) by positivity)))
  filter_upwards [hnear] with t ht
  have ht' : |t| * ‖dR‖ ≤ 1 := by
    have h := (lt_div_iff₀ (by positivity : 0 < 1+‖dR‖)).1 ht
    nlinarith [abs_nonneg t]
  have hnorm : ‖R+t • dR‖ ≤ ‖R‖+1 :=
    (norm_add_le R (t • dR)).trans (add_le_add le_rfl (by
      rw [norm_smul,Real.norm_eq_abs]
      exact ht'))
  have he : euclideanRows ((R+t • dR)-R) = t • euclideanRows dR := by
    ext i
    simp [euclideanRows,Pi.smul_apply,smul_eq_mul]
  have hregnorm :
      Real.sqrt (Stab.ms fun i => (P.line k).reg c (R+t • dR) i - (P.line k).reg c R i) =
        ‖f t-f 0‖ / Real.sqrt n := by
    unfold Stab.ms
    rw [EuclideanSpace.norm_eq, ← Real.sqrt_div (by positivity)]
    congr 2
    apply Finset.sum_congr rfl
    intro i _
    simp [f,Real.norm_eq_abs,sq_abs]
  have hh := hreg c c (R+t • dR) R
  rw [hregnorm,traceDistance_eq_euclidean, he, norm_smul,Real.norm_eq_abs,sub_self,norm_zero,zero_add] at hh
  rw [← mul_div_assoc,← mul_div_assoc,div_le_div_iff_of_pos_right hn''] at hh
  have hbase : 1+‖c‖+‖c‖+‖R+t • dR‖+‖R‖ ≤ (2+2*‖c‖)*(1+‖R‖) := by
    nlinarith [mul_nonneg (norm_nonneg c) (norm_nonneg R)]
  have hp := pow_le_pow_left₀ (by positivity : 0 ≤ 1+‖c‖+‖c‖+‖R+t • dR‖+‖R‖) hbase p
  rw [mul_pow] at hp
  rw [sub_zero,Real.norm_eq_abs]
  refine hh.trans ?_
  calc
    _ ≤ L * ((2+2*‖c‖)^p*(1+‖R‖)^p) * ((1+(P.line k).order) * (|t| * ‖euclideanRows dR‖)) := by
      gcongr
    _ = C* |t| := by dsimp [C]; ring

end TensorEngine.Programs.OuterNG.Transcript
