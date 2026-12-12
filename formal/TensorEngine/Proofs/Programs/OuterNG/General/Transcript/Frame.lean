import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Interpolator
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Fibre
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.FrameAlgebra
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.FrameCalculus
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.FrameStack
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.FramePolynomial
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.StepFrame

/-! Program-order induction for the residual tangent frame. -/

open MeasureTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

namespace FrameBound

variable {I H E : Type*} [Fintype I] [NormedAddCommGroup H] [NormedSpace ℝ H]
  [NormedAddCommGroup E] [NormedSpace ℝ E]
  {u v : I → H} {n h : ℕ} {B C : ℝ}

lemma mono (hu : FrameBound u n h B) (hBC : B ≤ C) : FrameBound u n h C := by
  refine ⟨fun t => (hu.1 t).trans ?_,fun e => (hu.2 e).trans ?_⟩
  · gcongr
  · exact mul_le_mul_of_nonneg_right hBC (by positivity)

lemma zero (hB : 0 ≤ B) : FrameBound (fun _ : I => (0 : H)) n h B := by
  constructor
  · intro t; simp only [Pi.zero_apply,smul_zero,Finset.sum_const_zero,norm_zero]; positivity
  · intro e; simp only [Pi.zero_apply,norm_zero]; positivity

lemma add (hu : FrameBound u n h B) (hv : FrameBound v n h C) :
    FrameBound (fun e => u e+v e) n h (B+C) := by
  constructor
  · intro t
    simp_rw [smul_add,Finset.sum_add_distrib]
    exact (norm_add_le _ _).trans ((add_le_add (hu.1 t) (hv.1 t)).trans_eq (by ring))
  · intro e
    exact (norm_add_le _ _).trans ((add_le_add (hu.2 e) (hv.2 e)).trans_eq (by ring))

lemma map (hu : FrameBound u n h B) (L : H →L[ℝ] E) (hL : ‖L‖ ≤ C) :
    FrameBound (fun e => L (u e)) n h (C*B) := by
  have hC : 0 ≤ C := (norm_nonneg _).trans hL
  constructor
  · intro t
    simp_rw [← map_smul,← map_sum]
    calc
      _ ≤ ‖L‖ * ‖∑ e, t e • u e‖ := L.le_opNorm _
      _ ≤ C*(B*(n:ℝ)^(-(h:ℝ)/2)*Real.sqrt (dotProduct t t)) :=
        mul_le_mul hL (hu.1 t) (norm_nonneg _) hC
      _ = _ := by ring
  · intro e
    refine (L.le_opNorm _).trans ((mul_le_mul hL (hu.2 e) (norm_nonneg _) hC).trans_eq ?_)
    ring

lemma smul (hu : FrameBound u n h B) (a : ℝ) : FrameBound (fun e => a • u e) n h (|a| * B) := by
  constructor
  · intro t
    have he : (∑ e, t e • (a • u e)) = a • ∑ e, t e • u e := by
      rw [Finset.smul_sum]
      refine Finset.sum_congr rfl fun e _ => ?_
      rw [smul_smul,smul_smul,mul_comm]
    rw [he,norm_smul,Real.norm_eq_abs]
    exact (mul_le_mul_of_nonneg_left (hu.1 t) (abs_nonneg a)).trans_eq (by ring)
  · intro e
    rw [norm_smul,Real.norm_eq_abs]
    exact (mul_le_mul_of_nonneg_left (hu.2 e) (abs_nonneg a)).trans_eq (by ring)

end FrameBound

lemma single_entry_frame (s : PrimitiveStep M V) {n : ℕ} (hn : 0 < n) (v : Fin n → ℝ) :
    FrameBound (fun (e : Idx M n) => stepCLM s (Pi.single e 1) (WithLp.toLp 2 v))
      n 0 (stepScale s * ‖v‖) := by
  cases s with
  | register => simpa only [stepCLM,ContinuousLinearMap.zero_apply,stepScale,zero_mul]
      using (FrameBound.zero (I := Idx M n) (H := VecE n) (n := n) (h := 0) (show (0:ℝ) ≤ 0 from le_rfl))
  | input l => simpa only [stepCLM,ContinuousLinearMap.zero_apply,stepScale,zero_mul]
      using (FrameBound.zero (I := Idx M n) (H := VecE n) (n := n) (h := 0) (show (0:ℝ) ≤ 0 from le_rfl))
  | matMul w t a =>
    let c := fun e : Idx M n => a*v (if t then e.2.1 else e.2.2)
    have hc (e : Idx M n) : |c e| ≤ |a| * ‖v‖ := by
      rw [show c e = a*v _ from rfl,abs_mul]
      exact mul_le_mul_of_nonneg_left (norm_le_pi_norm v _) (abs_nonneg _)
    obtain ⟨h₁,h₂⟩ := labelled_row_synthesis hn w t (1 : Matrix (Fin n) (Fin n) ℝ)
      Matrix.transpose_one (one_mul _) c (by positivity) hc
    simp_rw [stepCLM_single]
    refine ⟨?_,?_⟩
    · simpa only [stepScale,Nat.cast_zero,neg_zero,zero_div,Real.rpow_zero,mul_one] using h₁
    · intro e
      refine (h₂ e).trans_eq ?_
      have hh := width_shift_power (n := n) (h := 0) hn
      simp only [Nat.cast_zero,neg_zero,zero_div,Real.rpow_zero] at hh
      rw [stepScale,Nat.cast_zero, ← hh]
      <;> ring

lemma residual_entry_frame (P : PrimitiveProgram M V d) (x : PrimitiveDraw M V n) (c : Fin d → ℝ)
    (K : ℕ) (s : PrimitiveStep M V) (hn : 0 < n) {h : ℕ} {B : ℝ} (hB : 0 ≤ B)
    (u : Idx M n → VecE n)
    (hu : ∀ e, ‖u e‖ ≤ B*(n:ℝ)^(-((h:ℝ)+1)/2)) :
    FrameBound (fun e => stepCLM s (residualEntry P K c x e) (u e))
      n (h+1) (stepScale s * B) := by
  cases s with
  | register => simpa only [stepCLM,ContinuousLinearMap.zero_apply,stepScale,zero_mul]
      using (FrameBound.zero (I := Idx M n) (H := VecE n) (n := n) (h := h+1) (show (0:ℝ) ≤ 0 from le_rfl))
  | input l => simpa only [stepCLM,ContinuousLinearMap.zero_apply,stepScale,zero_mul]
      using (FrameBound.zero (I := Idx M n) (H := VecE n) (n := n) (h := h+1) (show (0:ℝ) ≤ 0 from le_rfl))
  | matMul w t a =>
    let Q := blockQ P c x K w t
    let coeff := fun e : Idx M n => a * (Q.mulVec (WithLp.ofLp (u e))) (if t then e.2.1 else e.2.2)
    let C := (|a| * B)*(n:ℝ)^(-((h:ℝ)+1)/2)
    have hC : 0 ≤ C := by dsimp [C]; positivity
    have hc (e : Idx M n) : |coeff e| ≤ C := by
      rw [show coeff e = a * _ from rfl,abs_mul]
      have h₁ : |(Q.mulVec (WithLp.ofLp (u e))) (if t then e.2.1 else e.2.2)| ≤ ‖u e‖ := by
        have hh := PiLp.norm_apply_le (WithLp.toLp 2 (Q.mulVec (WithLp.ofLp (u e))) : VecE n)
          (if t then e.2.1 else e.2.2)
        exact hh.trans (projection_norm_le Q (blockQ_symm P c x K w t) (blockQ_idem P c x K w t) _)
      refine (mul_le_mul_of_nonneg_left (h₁.trans (hu e)) (abs_nonneg _)).trans_eq ?_
      dsimp [C]
      ring
    obtain ⟨h₁,h₂⟩ := labelled_row_synthesis hn w t (blockQ P c x K w (!t))
      (blockQ_symm ..) (blockQ_idem ..) coeff hC hc
    have hcol (e : Idx M n) : stepCLM (.matMul (V := V) w t a) (residualEntry P K c x e) (u e) =
        labelColumn w t (blockQ P c x K w (!t)) coeff e := by
      rw [stepCLM_residual]
      by_cases he : e.1 = w <;> simp [labelColumn,he,coeff,Q]
    simp_rw [hcol]
    refine ⟨?_,?_⟩
    · simpa only [stepScale,Nat.cast_add,Nat.cast_one,C] using h₁
    · intro e
      refine (h₂ e).trans_eq ?_
      rw [stepScale,show C = (|a| * B)*(n:ℝ)^(-((h:ℝ)+1)/2) from rfl, mul_div_assoc]
      have hh := width_shift_power (n := n) (h := h+1) hn
      simpa only [Nat.cast_add,Nat.cast_one] using congrArg (fun s : ℝ => |a| * B*s) hh

private lemma frameSize_ge_one (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) : 1 ≤ (Lambda P K c x + ‖x.1‖) :=
  (one_le_Lambda P K c x).trans (le_add_of_nonneg_right (norm_nonneg x.1))

private lemma norm_row_le_frameSize (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) {k : ℕ} (hk : k ≤ K) : ‖P.rows k c x‖ ≤ (Lambda P K c x + ‖x.1‖) := by
  refine (norm_rows_mono P c hk x).trans ?_
  unfold Lambda
  linarith [sumOpNorm_nonneg x,norm_nonneg x.1]

private lemma norm_line_reg_le_frameSize (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) {k : ℕ} (hk : k < K) :
    ‖(P.line k).reg c (P.rows k c x)‖ ≤ (Lambda P K c x + ‖x.1‖) := by
  refine (pi_norm_le_iff_of_nonneg (zero_le_one.trans (frameSize_ge_one P K c x))).2 fun i => ?_
  rw [← rows_reg_slot P c x (⟨k,hk⟩ : Fin K) i]
  exact ((norm_le_pi_norm (P.rows K c x i) _).trans (norm_le_pi_norm (P.rows K c x) i)).trans
    (norm_row_le_frameSize P K c x le_rfl)

private lemma row_frame_at (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) {k : ℕ} (hk : k ≤ K) :
    ∃ C : ℝ, ∃ D : ℕ, 0 ≤ C ∧ ∀ n > 0,
      ∃ A : PrimitiveDraw M V n → Fin (k+1) → Idx M n → RowE n k,
        (∀ h e, Measurable fun x => A x h e) ∧
        ∀ x, (∀ v e, rowTangent P k c (shiftedDraw P K c x e v) e =
          ∑ h, v^h.val • A x h e) ∧
        ∀ h, FrameBound (A x h) n h (C * (Lambda P K c x + ‖x.1‖)^D) := by
  induction k with
  | zero =>
    refine ⟨0,0,le_rfl,fun n hn => ⟨0,fun _ _ => measurable_const,fun x => ?_⟩⟩
    refine ⟨?_,fun _ => by simp; exact FrameBound.zero le_rfl⟩
    intro v e
    apply WithLp.ofLp_injective
    funext i
    exact Fin.elim0 i.2
  | succ k ih =>
    have hk' : k < K := hk
    obtain ⟨C,D,hC,hA⟩ := ih hk'.le
    obtain ⟨L,E,hL,hReg⟩ := registerLinear_bound P hs c hk'
    let s := P.step k
    let s₀ := stepScale s
    let β := (L*2^E)*C
    let C' := C + (s₀*β+(s₀*β+s₀)) + β
    let D' := D+E+1
    have hs₀ : 0 ≤ s₀ := stepScale_nonneg _
    have hβ : 0 ≤ β := by dsimp [β]; positivity
    refine ⟨C',D',by dsimp [C']; positivity,fun n hn => ?_⟩
    obtain ⟨A,hAm,hAf⟩ := hA n hn
    let Z := PrimitiveDraw M V n
    let R := fun x : Z => P.rows k c x
    let r : Z → VecE n := fun x => WithLp.toLp 2 ((P.line k).reg c (R x))
    let B := fun x : Z => registerLinear P c (R x)
    let V := fun x h e => B x (A x h e)
    let a₀ := fun x h e => prolongCoeffs (fun j => A x j e) h
    let a₁ := fun x h e => prolongCoeffs (fun j => V x j e) h
    let a₂ := fun x h e => shiftCoeffs (fun j => V x j e) h
    let rE := fun (x : Z) e => residualEntry P K c x e
    let Dg := fun (x : Z) e => stepCLM s (Pi.single e 1) (r x)
    let G := fun x h e => stepCLM s x.2 (a₁ x h e) +
      (stepCLM s (rE x e) (a₂ x h e) + constantCoeffs (k := k) (Dg x e) h)
    let A' := fun x h e => stack n k (a₀ x h e,G x h e,a₁ x h e)
    have hR : Measurable R := measurable_rows P k c n
    have hBm : Measurable B := (continuous_registerLinear P hs c hk').measurable.comp hR
    have hrm : Measurable r := ((WithLp.linearEquiv 2 ℝ (Fin n → ℝ)).symm.toContinuousLinearEquiv.continuous).measurable.comp
      ((contDiff_line_reg P hs c hk').continuous.measurable.comp hR)
    have hV (h e) : Measurable fun x => V x h e := measurable_apply_continuousLinearMap hBm (hAm h e)
    have hm₀ (h e) : Measurable fun x => a₀ x h e := measurable_prolongCoeffs (fun j => hAm j e) h
    have hm₁ (h e) : Measurable fun x => a₁ x h e := measurable_prolongCoeffs (fun j => hV j e) h
    have hm₂ (h e) : Measurable fun x => a₂ x h e := measurable_shiftCoeffs (fun j => hV j e) h
    have hDm (e) : Measurable fun x => Dg x e := measurable_stepCLM_apply s measurable_const hrm
    refine ⟨A',fun h e => ?_,fun x => ⟨?_,?_⟩⟩
    · have hG : Measurable fun x => G x h e := (measurable_stepCLM_apply s measurable_snd (hm₁ h e)).add
        ((measurable_stepCLM_apply s (measurable_residualEntry P K c e) (hm₂ h e)).add
          (measurable_constantCoeffs (hDm e) h))
      exact (stack n k).continuous.measurable.comp ((hm₀ h e).prodMk (hG.prodMk (hm₁ h e)))
    · intro v e
      let Y := shiftedDraw P K c x e v
      have hR' : P.rows k c Y = R x := rows_on_fibre P K c x e v hk'.le
      let S₀ := ∑ j, v^j.val • A x j e
      have hOld : euclideanRows (rawRowTangent P c Y e k) = S₀ :=
        (rowTangent_toRaw P hs c Y e hk'.le).symm.trans ((hAf x).1 v e)
      have hnext := rawRowTangent_succ P hs c Y e hk'
      dsimp only at hnext
      rw [hR'] at hnext
      rw [rowTangent_toRaw P hs c Y e hk,hnext, ← stack_apply, hOld]
      simp only [WithLp.toLp_ofLp,WithLp.toLp_add, ← stepCLM_apply]
      have hDg : WithLp.toLp 2 (linearStep s (Pi.single e 1) ((P.line k).reg c (R x))) =
          Dg x e := (stepCLM_apply s (Pi.single e 1) (r x)).symm
      rw [hDg]
      change stack n k (S₀, stepCLM s Y.2 (B x S₀) + Dg x e, B x S₀) = _
      have hs' : stepCLM s Y.2 = stepCLM s x.2+v • stepCLM s (rE x e) := by
        change stepCLM s (x.2+v • rE x e) = _
        rw [stepCLM_add,stepCLM_smul]
      have h₁eval : (∑ h, v^h.val • a₁ x h e) = ∑ h, v^h.val • V x h e :=
        eval_prolong (fun h => V x h e) v
      have h₂eval : (∑ h, v^h.val • a₂ x h e) = v • ∑ h, v^h.val • V x h e :=
        eval_shift (fun h => V x h e) v
      have hVsum : (∑ j, v^j.val • V x j e) = B x S₀ := by
        simp only [V,S₀,map_sum,map_smul]
      rw [hs']
      simp only [A', ←map_smul,←map_sum]
      apply congrArg (stack n k)
      refine Prod.ext ?_ ?_
      · simp only [Prod.fst_sum,Prod.smul_fst]
        exact (eval_prolong (fun j => A x j e) v).symm
      · simp only [Prod.snd_sum,Prod.smul_snd]
        refine Prod.ext ?_ ?_
        · simp only [Prod.fst_sum,Prod.smul_fst,ContinuousLinearMap.add_apply,
            ContinuousLinearMap.smul_apply,G]
          simp_rw [smul_add,Finset.sum_add_distrib,←map_smul,←map_sum]
          rw [h₁eval,h₂eval,eval_constant,hVsum,map_smul]
          abel
        · simp only [Prod.snd_sum,Prod.smul_snd,h₁eval,hVsum]
    · intro j
      let F := (Lambda P K c x + ‖x.1‖)
      have hF : 1 ≤ F := frameSize_ge_one P K c x
      have hp : 0 ≤ F := zero_le_one.trans hF
      have hReg' : ‖B x‖ ≤ (L*2^E)*F^E := by
        refine (hReg n (R x)).trans ?_
        rw [mul_assoc,←mul_pow]
        have hR' : ‖R x‖ ≤ F := norm_row_le_frameSize P K c x hk'.le
        have hbase : 1+‖R x‖ ≤ 2*F := by linarith
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbase _) hL
      have hreg (j : Fin (k+1)) : FrameBound (V x j) n j (β*F^(D+E)) := by
        have h := ((hAf x).2 j).map (B x) hReg'
        change FrameBound (V x j) n j _ at h
        convert h using 1
        dsimp [β]
        rw [pow_add]
        ring
      have hb₀ : 0 ≤ C*F^D := by positivity
      have hb₁ : 0 ≤ β*F^(D+E) := by positivity
      have ha₀ : FrameBound (a₀ x j) n j (C*F^D) := by
        refine Fin.lastCases ?_ (fun i => ?_) j
        · simpa only [a₀,prolongCoeffs,Fin.snoc_last,Fin.val_last,Pi.zero_apply] using
            (FrameBound.zero (I := Idx M n) (H := RowE n k) (n := n) (h := k+1) hb₀)
        · simpa only [a₀,prolongCoeffs,Fin.snoc_castSucc,Fin.val_castSucc] using (hAf x).2 i
      have ha₁ : FrameBound (a₁ x j) n j (β*F^(D+E)) := by
        refine Fin.lastCases ?_ (fun i => ?_) j
        · simpa only [a₁,prolongCoeffs,Fin.snoc_last,Fin.val_last,Pi.zero_apply] using
            (FrameBound.zero (I := Idx M n) (H := VecE n) (n := n) (h := k+1) hb₁)
        · simpa only [a₁,prolongCoeffs,Fin.snoc_castSucc,Fin.val_castSucc] using hreg i
      have hg₁ : FrameBound (fun e => stepCLM s x.2 (a₁ x j e)) n j ((s₀*β)*F^D') := by
        have hnorm := (stepCLM_norm P K c s x).trans (mul_le_mul_of_nonneg_left
          (le_add_of_nonneg_right (norm_nonneg x.1)) hs₀)
        have hh := ha₁.map (stepCLM s x.2) hnorm
        convert hh using 1
        dsimp [D']
        rw [pow_succ]
        ring
      have hg₂ : FrameBound (fun e => stepCLM s (rE x e) (a₂ x j e)) n j ((s₀*β)*F^D') := by
        refine Fin.cases ?_ (fun i => ?_) j
        · simpa only [a₂,shiftCoeffs,Fin.cons_zero,map_zero,Fin.val_zero,Pi.zero_apply] using
            (FrameBound.zero (I := Idx M n) (H := VecE n) (n := n) (h := 0)
              (show 0 ≤ (s₀*β)*F^D' by positivity))
        · have hh := residual_entry_frame P x c K s hn hb₁ _ (hreg i).2
          simp only [a₂,shiftCoeffs,Fin.cons_succ,Fin.val_succ,rE]
          refine hh.mono ?_
          rw [show stepScale s = s₀ from rfl, ← mul_assoc]
          exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hF (Nat.le_succ _)) (by positivity)
      have hg₃ : FrameBound (fun e => constantCoeffs (k := k) (Dg x e) j) n j (s₀*F^D') := by
        refine Fin.cases ?_ (fun i => ?_) j
        · simp only [constantCoeffs,Fin.cons_zero]
          refine (single_entry_frame s hn _).mono (mul_le_mul_of_nonneg_left ?_ hs₀)
          exact (norm_line_reg_le_frameSize P K c x hk').trans (by
            simpa only [pow_one] using pow_le_pow_right₀ hF (show 1 ≤ D' by dsimp [D']; omega))
        · simpa only [constantCoeffs,Fin.cons_succ,Fin.val_succ,Pi.zero_apply] using
            (FrameBound.zero (I := Idx M n) (H := VecE n) (n := n) (h := i.val+1)
              (show 0 ≤ s₀*F^D' by positivity))
      have hgAll := hg₁.add (hg₂.add hg₃)
      have hsOld := (ha₀.mono (mul_le_mul_of_nonneg_left
        (pow_le_pow_right₀ hF (show D ≤ D' by dsimp [D']; omega)) hC)).map
          (stackOld n k) (norm_stackOld n k)
      have hsG := hgAll.map (stackG n k) (norm_stackG n k)
      have hsR := (ha₁.mono (mul_le_mul_of_nonneg_left
        (pow_le_pow_right₀ hF (show D+E ≤ D' by dsimp [D']; omega)) hβ)).map
          (stackR n k) (norm_stackR n k)
      have hsum := (hsOld.add hsG).add hsR
      simp only [A',stack_eq_sum]
      convert hsum using 1
      dsimp [C',G,F]
      ring

/-- One program-order induction carries register and G-var tangents and both frame estimates. -/
lemma row_fibre_frame (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ) :
    ∃ C : ℝ, ∃ D : ℕ, 0 ≤ C ∧ ∀ k ≤ K, ∀ n > 0,
      ∃ A : PrimitiveDraw M V n → Fin (k + 1) → Idx M n → EuclideanSpace ℝ (Fin n × Fin (k + k)),
        (∀ h e, Measurable fun x => A x h e) ∧
        ∀ x, (∀ v e, rowTangent P k c (shiftedDraw P K c x e v) e =
          ∑ h, v^h.val • A x h e) ∧
        ∀ h, FrameBound (A x h) n h (C * (frameSize P K c x)^D) := by
  have h (k : Fin (K+1)) := row_frame_at P hs c (Nat.le_of_lt_succ k.isLt)
  choose C D hC hA using h
  let C' := ∑ j, C j
  let D' := ∑ j, D j
  refine ⟨C',D',Finset.sum_nonneg fun j _ => hC j,?_⟩
  intro k hk n hn
  let j : Fin (K+1) := ⟨k,Nat.lt_succ_of_le hk⟩
  obtain ⟨A,hAm,hAf⟩ := hA j n hn
  refine ⟨A,hAm,fun x => ⟨(hAf x).1,fun h => ((hAf x).2 h).mono ?_⟩⟩
  have hc : C j ≤ C' := Finset.single_le_sum (fun j _ => hC j) (Finset.mem_univ j)
  have hd : D j ≤ D' := Finset.single_le_sum (fun j _ => Nat.zero_le _) (Finset.mem_univ j)
  exact mul_le_mul hc (pow_le_pow_right₀ (frameSize_ge_one P K c x) hd)
    (pow_nonneg (zero_le_one.trans (frameSize_ge_one P K c x)) _) (Finset.sum_nonneg fun j _ => hC j)

private def transcriptMaskLin (P : PrimitiveProgram M V d) (K n : ℕ) :
    RowE n K →ₗ[ℝ] EuclideanSpace ℝ (Fin n × Fin K) where
  toFun z := euclideanRows fun i j => match P.step j with
    | .matMul _ _ _ => z (i,Fin.castAdd K j)
    | _ => 0
  map_add' x y := by
    ext ⟨i,j⟩
    cases h : P.step j <;> simp [euclideanRows,h]
  map_smul' v x := by
    ext ⟨i,j⟩
    cases h : P.step j <;> simp [euclideanRows,h]

private def transcriptMask (P : PrimitiveProgram M V d) (K n : ℕ) :
    RowE n K →L[ℝ] EuclideanSpace ℝ (Fin n × Fin K) :=
  (transcriptMaskLin P K n).toContinuousLinearMap

private lemma norm_transcriptMask (P : PrimitiveProgram M V d) (K n : ℕ) :
    ‖transcriptMask P K n‖ ≤ 1 := by
  refine ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun z => ?_
  rw [one_mul]
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).1
  simp only [EuclideanSpace.norm_sq_eq,Fintype.sum_prod_type,Real.norm_eq_abs,sq_abs]
  refine Finset.sum_le_sum fun i _ => ?_
  calc
    _ ≤ ∑ k : Fin K, z (i,Fin.castAdd K k)^2 := by
      refine Finset.sum_le_sum fun k _ => ?_
      cases h : P.step k <;> simp [transcriptMask,transcriptMaskLin,euclideanRows,h] <;> positivity
    _ ≤ _ := by
      rw [Fin.sum_univ_add]
      exact le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => sq_nonneg _)

private lemma transcriptTangent_mask (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (x : PrimitiveDraw M V n) (e : Idx M n) :
    transcriptTangent P K c x e = transcriptMask P K n (rowTangent P K c x e) := by
  let g := fun t : ℝ => euclideanRows (P.rows K c (x.1,x.2+t • Pi.single e 1))
  have h : HasDerivAt g (rowTangent P K c x e) 0 := by
    rw [rowTangent_toRaw P hs c x e le_rfl]
    exact ((rowsLinear n (K+K)).toContinuousLinearEquiv.toContinuousLinearMap.hasFDerivAt).comp_hasDerivAt
      0 (hasDerivAt_rawRows P hs c x e le_rfl)
  exact ((transcriptMask P K n).hasFDerivAt.comp_hasDerivAt 0 h).deriv

/-- The ambient Jacobian in unit-entry coordinates is polynomial along each residual fibre. -/
lemma transcript_fibre_frame (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ) :
    ∃ C : ℝ, ∃ D : ℕ, 0 ≤ C ∧ ∀ n > 0,
      ∃ A : PrimitiveDraw M V n → Fin (K + 1) → Idx M n → EuclideanSpace ℝ (Fin n × Fin K),
        (∀ h e, Measurable fun x => A x h e) ∧
        ∀ x, (∀ v e, transcriptTangent P K c (shiftedDraw P K c x e v) e =
          ∑ h, v^h.val • A x h e) ∧
        ∀ h, FrameBound (A x h) n h (C * (frameSize P K c x)^D) := by
  obtain ⟨C,D,hC,hA⟩ := row_fibre_frame P hs c
  refine ⟨C,D,hC,fun n hn => ?_⟩
  obtain ⟨A,hm,hf⟩ := hA K le_rfl n hn
  let L := transcriptMask P K n
  refine ⟨fun x h e => L (A x h e),fun h e => L.continuous.measurable.comp (hm h e),fun x => ?_⟩
  refine ⟨fun v e => ?_,fun h => ?_⟩
  · rw [transcriptTangent_mask P hs, (hf x).1 v e]
    simp only [map_sum,map_smul,L]
  · simpa only [one_mul] using ((hf x).2 h).map L (norm_transcriptMask P K n)

end TensorEngine.Programs.OuterNG.Transcript
