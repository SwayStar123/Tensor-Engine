/- Compact equicontinuity for the linear-history realization. -/
import Mathlib.Topology.UniformSpace.HeineCantor
import TensorEngine.Proofs.LearningRateTransfer.BackpropUI
import TensorEngine.Proofs.LearningRateTransfer.EquicontinuityBounds
import TensorEngine.Proofs.LearningRateTransferOneStep
import TensorEngine.Proofs.LearningRateTransfer.EquicontinuityMatrix
import TensorEngine.Proofs.LearningRateTransfer.EquicontinuityOps
import TensorEngine.Proofs.LearningRateTransfer.InitUI

open MeasureTheory Filter Topology Finset Set

noncomputable section

namespace TensorEngine.LearningRateTransfer.FilterEquicont

open Programs Programs.GenX Programs.Stab LearningRateTransferOneStep

variable {M : ℕ} {I : Set ℝ}
private abbrev Field (M : ℕ) := (n : ℕ) → (Idx M n → ℝ) → ℝ → Fin n → ℝ

/-- A stochastic modulus together with a simultaneous second-moment bound. -/
structure Control (F : Field M) : Prop where
  equicont : MsEquicont I F
  bound : UniformMsBound I F

variable {F G : Field M}

private theorem Control.add (hF : Control (I := I) F) (hG : Control (I := I) G) :
    Control (I := I) (fun n Ws η i => F n Ws η i + G n Ws η i) :=
  ⟨hF.equicont.add hG.equicont, hF.bound.add hG.bound⟩

private theorem Control.scalar_mul {c : ∀ n, (Idx M n → ℝ) → ℝ → ℝ}
    (hc : Control (I := I) (fun n Ws η _ => c n Ws η)) (hF : Control (I := I) F) :
    Control (I := I) (fun n Ws η i => c n Ws η * F n Ws η i) :=
  ⟨hc.equicont.scalar_mul hF.equicont hc.bound hF.bound, hc.bound.scalar_mul hF.bound⟩

private theorem Control.sum {ι : Type*} [Fintype ι] (A : ι → Field M)
    (hA : ∀ s, Control (I := I) (A s)) :
    Control (I := I) (fun n Ws η i => ∑ s, A s n Ws η i) :=
  ⟨MsEquicont.finset_sum univ A (fun s _ => (hA s).equicont),
    UniformMsBound.finset_sum univ A (fun s _ => (hA s).bound)⟩

private theorem Control.inner (hF : Control (I := I) F) (hG : Control (I := I) G) :
    Control (I := I) (fun n Ws η _ => (∑ i, F n Ws η i * G n Ws η i) / n) :=
  ⟨hF.equicont.inner hG.equicont hF.bound hG.bound, hF.bound.inner hG.bound⟩

private theorem Control.mul_bdd (hF : Control (I := I) F) (hG : MsEquicont I G)
    (hUI : UniformEmpUI I F) {κ : ℝ} (hκ : 0 ≤ κ) (hg : ∀ n Ws η, η ∈ I → ∀ i, |G n Ws η i| ≤ κ) :
    Control (I := I) (fun n Ws η i => F n Ws η i * G n Ws η i) :=
  ⟨hF.equicont.mul_bounded hG hUI hg, hF.bound.mul_bounded hκ hg⟩

private theorem Control.lip_bdd (hF : MsEquicont I F) {g : ℝ → ℝ} {κ B : ℝ}
    (hκ : 0 ≤ κ) (hg : ∀ x y, |g x - g y| ≤ κ * |x - y|) (hB : ∀ x, |g x| ≤ B) :
    Control (I := I) (fun n Ws η i => g (F n Ws η i)) :=
  ⟨hF.lipschitz hκ hg, UniformMsBound.bounded (fun _ _ _ _ _ => hB _)⟩

private theorem Control.congr (hF : Control (I := I) F) (h : ∀ n Ws η, F n Ws η = G n Ws η) :
    Control (I := I) G := by
  have he : F = G := funext fun n => funext fun Ws => funext fun η => h n Ws η
  exact he ▸ hF

private theorem Control.rate (hI : IsCompact I) {c : ℝ → ℝ} (hc : ContinuousOn c I) :
    Control (I := I) (M := M) (fun _ _ η _ => c η) := by
  constructor
  · intro ε hε
    obtain ⟨δ, hδ, hm⟩ := Metric.uniformContinuousOn_iff_le.mp
      (hI.uniformContinuousOn_of_continuous hc) (Real.sqrt (ε / 2)) (by positivity)
    refine ⟨δ, hδ, ?_⟩
    have he (n : ℕ) : {Ws : Idx M n → ℝ | ∃ η ∈ I, ∃ ζ ∈ I,
        |η - ζ| ≤ δ ∧ ε ≤ ms (fun _ : Fin n => c η - c ζ)} = ∅ := by
      apply Set.eq_empty_of_forall_notMem
      rintro Ws ⟨η, hη, ζ, hζ, hdist, hbad⟩
      have hh := hm η hη ζ hζ (by simpa only [Real.dist_eq] using hdist)
      by_cases hn : n = 0
      · subst n
        simp [ms, hε.not_ge] at hbad
      · have hb := ms_le_const (Nat.pos_of_ne_zero hn) (u := fun _ : Fin n => c η - c ζ) fun _ => by
          simpa only [Real.dist_eq] using hh
        rw [Real.sq_sqrt (by positivity : 0 ≤ ε / 2)] at hb
        linarith
    simp only [he, measure_empty]
    exact tendsto_const_nhds
  · obtain ⟨B, hB⟩ := (hI.image_of_continuousOn hc.abs).bddAbove
    exact UniformMsBound.bounded (fun _ _ η hη _ => hB (mem_image_of_mem _ hη))

private theorem Control.matrix (hF : Control (I := I) F) (w : Fin M) (b : Bool) :
    Control (I := I) (fun n Ws η =>
      if b then Ops.linearT (1 / Real.sqrt n) (blk Ws w) (F n Ws η)
      else Ops.linear (1 / Real.sqrt n) (blk Ws w) (F n Ws η)) := by
  refine ⟨hF.equicont.matrix w b, ?_⟩
  obtain ⟨B, hB, hprob⟩ := hF.bound
  refine ⟨64 * B, by positivity, tendsto_measure_zero_of_subset ?_ (opNormBoundC_eight M w) hprob⟩
  rintro n Ws ⟨η, hη, hbad⟩
  by_cases hw : OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 8
  · right
    refine ⟨η, hη, ?_⟩
    have hz := ms_op_sub_le b (blk Ws w) (F n Ws η) 0 hw
    have hzero : (if b then Ops.linearT (1 / Real.sqrt n) (blk Ws w) 0
        else Ops.linear (1 / Real.sqrt n) (blk Ws w) 0) = (0 : Fin n → ℝ) := by
      funext i
      cases b <;> simp [Ops.linear_apply, Ops.linearT_apply]
    rw [hzero] at hz
    simp only [Pi.zero_apply, sub_zero, show (8 : ℝ) ^ 2 = 64 by norm_num] at hz
    exact lt_of_mul_lt_mul_left (hbad.trans_le hz) (by norm_num)
  · exact Or.inl hw

private theorem Control.lip (hF : Control (I := I) F) {g : ℝ → ℝ} {κ : ℝ}
    (hκ : 0 ≤ κ) (hg : ∀ x y, |g x - g y| ≤ κ * |x - y|) :
    Control (I := I) (fun n Ws η i => g (F n Ws η i)) := by
  refine ⟨hF.equicont.lipschitz hκ hg, ?_⟩
  have hκB : UniformMsBound (M := M) I (fun _ _ _ _ => κ) :=
    UniformMsBound.bounded (fun _ _ _ _ _ => abs_of_nonneg hκ |>.le)
  have he : UniformMsBound I (fun n Ws η i => g (F n Ws η i) - g 0) := by
    refine hκB.of_le_mul hF.bound fun n Ws η _ => ?_
    by_cases hn : n = 0
    · subst n
      simp [ms]
    rw [ms_const_eq_square (Nat.pos_of_ne_zero hn)]
    unfold ms
    rw [mul_div_assoc', mul_sum]
    apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
    apply sum_le_sum
    intro i _
    have hi := pow_le_pow_left₀ (abs_nonneg _) (hg (F n Ws η i) 0) 2
    simpa only [sub_zero, sq_abs, mul_pow] using hi
  have hzero : UniformMsBound (M := M) I (fun _ _ _ _ => g 0) :=
    UniformMsBound.bounded (fun _ _ _ _ _ => le_rfl)
  simpa only [sub_add_cancel] using he.add hzero

section Trajectory

variable {act dact dl : ℝ → ℝ} {T : ℕ} (U W V : ℝ → HistoryLinear)

local notation "State" => Idx (tK T + 1)

abbrev state (t n : ℕ) (Ws : State n → ℝ) (η : ℝ) :=
  filterState act dact dl T (U η) (W η) (V η) Ws t

abbrev first (t n : ℕ) (Ws : State n → ℝ) (η : ℝ) (i : Fin n) :=
  netH1 (state (act := act) (dact := dact) (dl := dl) U W V t n Ws η).1 ![1, 0] i

abbrev second (t n : ℕ) (Ws : State n → ℝ) (η : ℝ) (i : Fin n) :=
  let s := state (act := act) (dact := dact) (dl := dl) U W V t n Ws η
  netH2 act s.2.1 s.1 ![1, 0] i

abbrev last (t n : ℕ) (Ws : State n → ℝ) (η : ℝ) :=
  (state (act := act) (dact := dact) (dl := dl) U W V t n Ws η).2.2

abbrev out (t n : ℕ) (Ws : State n → ℝ) (η : ℝ) :=
  let s := state (act := act) (dact := dact) (dl := dl) U W V t n Ws η
  netOut act s.2.1 s.1 s.2.2 ![1, 0]

abbrev delta (t n : ℕ) (Ws : State n → ℝ) (η : ℝ) :=
  let s := state (act := act) (dact := dact) (dl := dl) U W V t n Ws η
  netDelta2 act dact dl s.2.1 s.1 s.2.2 ![1, 0]

abbrev back (t n : ℕ) (Ws : State n → ℝ) (η : ℝ) :=
  let s := state (act := act) (dact := dact) (dl := dl) U W V t n Ws η
  netDx1 act dact dl s.2.1 s.1 s.2.2 ![1, 0]

local notation "F" => first (act := act) (dact := dact) (dl := dl) (T := T) U W V
local notation "H" => second (act := act) (dact := dact) (dl := dl) (T := T) U W V
local notation "R" => last (act := act) (dact := dact) (dl := dl) (T := T) U W V
local notation "O" => out (act := act) (dact := dact) (dl := dl) (T := T) U W V
local notation "D" => delta (act := act) (dact := dact) (dl := dl) (T := T) U W V
local notation "X" => back (act := act) (dact := dact) (dl := dl) (T := T) U W V

private lemma netH1_input {n : ℕ} (u : Fin n → Fin 2 → ℝ) (i : Fin n) :
    netH1 u ![1, 0] i = u i 0 := by
  simp [netH1_apply, Fin.sum_univ_two]

private lemma first_step {t n : ℕ} (ht : t < T) (Ws : State n → ℝ) (η : ℝ) (i : Fin n) :
    F (t + 1) n Ws η i = (U η).c t * F t n Ws η i +
      ∑ s : Fin (t + 1), (U η).k t s * (X s n Ws η i * dact (F s n Ws η i)) := by
  simp only [first, state, netH1_input]
  rw [filterState_succ _ _ _ _ _ _ _ _ ht]
  simp only [historyStep, HistoryLinear.entry, Matrix.cons_val_zero, mul_one, netH1_input] <;> rfl

private lemma last_step {t n : ℕ} (ht : t < T) (Ws : State n → ℝ) (η : ℝ) (i : Fin n) :
    R (t + 1) n Ws η i = (V η).c t * R t n Ws η i +
      ∑ s : Fin (t + 1), (V η).k t s * (dl (O s n Ws η) * act (H s n Ws η i)) := by
  unfold last state
  rw [filterState_succ _ _ _ _ _ _ _ _ ht] <;> rfl

private lemma second_history {t n : ℕ} (ht : t ≤ T) (Ws : State n → ℝ) (η : ℝ) (i : Fin n) :
    H t n Ws η i = (W η).retention t *
      Ops.linear (1 / Real.sqrt n) (blk Ws 0) (fun j => act (F t n Ws η j)) i +
      ∑ s : Fin t, (W η).weight t s *
        (((∑ j, act (F s n Ws η j) * act (F t n Ws η j)) / n) * D s n Ws η i) := by
  unfold second state netH2
  rw [filterState_linear]
  simp_rw [first, state, filterState_h1]
  congr 1
  exact sum_congr rfl fun s _ => by
    simp only [delta, state, filterState_delta act dact dl T (U η) (W η) (V η) Ws (s.isLt.le.trans ht)]

private lemma back_history {t n : ℕ} (ht : t ≤ T) (Ws : State n → ℝ) (η : ℝ) (i : Fin n) :
    X t n Ws η i = (W η).retention t * Ops.linearT (1 / Real.sqrt n) (blk Ws 0) (D t n Ws η) i +
      ∑ s : Fin t, (W η).weight t s * (((∑ j, D s n Ws η j * D t n Ws η j) / n) * act (F s n Ws η i)) := by
  unfold back state netDx1
  rw [filterState_linearT]
  congr 1
  apply sum_congr rfl
  intro s _
  simp_rw [first, state, delta, filterState_delta act dact dl T (U η) (W η) (V η) Ws (s.isLt.le.trans ht),
    filterState_h1]

structure Regular (I : Set ℝ) (t : ℕ) : Prop where
  first : Control (I := I) (F t)
  second : MsEquicont I (H t)
  last : Control (I := I) (R t)
  out : Control (I := I) (fun n Ws η _ => O t n Ws η)
  delta : Control (I := I) (D t)
  back : Control (I := I) (X t)

/-- Continuous rate-dependent coefficients preserve the compact stochastic modulus. -/
theorem regular {I : Set ℝ} (hI : IsCompact I) {κ : ℝ} (hκ : 0 ≤ κ)
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|)
    (hd : ∀ x y, |dact x - dact y| ≤ κ * |x - y|)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|)
    (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ)
    (hU : ∀ η, HistoryLinear.ContinuousAt U η) (hW : ∀ η, HistoryLinear.ContinuousAt W η)
    (hV : ∀ η, HistoryLinear.ContinuousAt V η) :
    ∀ t ≤ T, Regular (act := act) (dact := dact) (dl := dl) (T := T) U W V I t := by
  have coeff (c : ℝ → ℝ) (h : ∀ η, ContinuousAt c η) :=
    Control.rate (M := tK T + 1) hI (continuous_iff_continuousAt.mpr h).continuousOn
  have initial (w : Fin (tK T + 1)) :
      Control (I := I) (fun n (Ws : State n → ℝ) _ => gaussianColumn Ws w) := by
    have hc := MsEquicont.constant (I := I) (fun _ Ws => gaussianColumn Ws w)
    exact ⟨hc, (uniformEmpUI_of_msEquicont hI hc (fun _ _ => gaussianColumn_empUI w)).toUniformMsBound⟩
  have haL : Lip act := ⟨κ, hκ, ha⟩
  have hdL : Lip dact := ⟨κ, hκ, hd⟩
  have hlL : Lip dl := ⟨κ, hκ, hl⟩
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro ht
    have hfr : Control (I := I) (F t) ∧ Control (I := I) (R t) := by
      cases t with
      | zero =>
        constructor
        · apply (initial ⟨1, by unfold tK bsz; omega⟩).congr
          intro n Ws η
          funext i
          rw [first, state, filterState_zero, netH1_apply]
          simpa [Fin.sum_univ_two] using (congrFun
            (filterG_zero_eq_gaussianColumn act dact dl T n (U η) (W η) (V η) Ws) i).symm
        · apply (initial ⟨2, by unfold tK bsz; omega⟩).congr
          intro n Ws η
          rw [last, state, filterState_zero]
          exact (filterG_one_eq_gaussianColumn act dact dl T n (U η) (W η) (V η) Ws).symm
      | succ t =>
        have ht' : t < T := by omega
        have prev (s : Fin (t + 1)) := ih s s.isLt (s.isLt.trans_le ht).le
        have backUI (s : Fin (t + 1)) : UniformEmpUI I (X s) :=
          uniformEmpUI_of_msEquicont hI (prev s).back.equicont (fun η _ =>
            filterState_dx1_empUI haL hdL hdb hlL T (U η) (W η) (V η) (s.isLt.trans_le ht))
        have hu (s : Fin (t + 1)) : Control (I := I) (fun n Ws η i =>
            (U η).k t s * (X s n Ws η i * dact (F s n Ws η i))) :=
          (coeff _ (fun η => (hU η).k t s)).scalar_mul
            ((prev s).back.mul_bdd ((prev s).first.equicont.lipschitz hκ hd) (backUI s) hκ
              (fun _ _ _ _ _ => hdb _))
        have hv (s : Fin (t + 1)) : Control (I := I) (fun n Ws η i =>
            (V η).k t s * (dl (O s n Ws η) * act (H s n Ws η i))) :=
          (coeff _ (fun η => (hV η).k t s)).scalar_mul
            (((prev s).out.lip hκ hl).scalar_mul (Control.lip_bdd (prev s).second hκ ha hab))
        exact ⟨(((coeff _ (fun η => (hU η).c t)).scalar_mul (ih t (by omega) ht'.le).first).add
            (Control.sum _ hu)).congr (fun _ Ws η => funext fun i => (first_step U W V ht' Ws η i).symm),
          (((coeff _ (fun η => (hV η).c t)).scalar_mul (ih t (by omega) ht'.le).last).add
            (Control.sum _ hv)).congr (fun _ Ws η => funext fun i => (last_step U W V ht' Ws η i).symm)⟩
    have hact := Control.lip_bdd hfr.1.equicont hκ ha hab
    have past (s : Fin t) := ih s s.isLt (s.isLt.le.trans ht)
    have hC := coeff _ (fun η => (hW η).retention t)
    have hterm (s : Fin t) : Control (I := I) (fun n Ws η i =>
        (W η).weight t s * (((∑ j, act (F s n Ws η j) * act (F t n Ws η j)) / n) * D s n Ws η i)) :=
      (coeff _ (fun η => (hW η).weight t s)).scalar_mul
        (((Control.lip_bdd (past s).first.equicont hκ ha hab).inner hact).scalar_mul (past s).delta)
    have hsecond := ((hC.scalar_mul (hact.matrix 0 false)).add (Control.sum _ hterm)).congr
      (fun _ Ws η => funext fun i => (second_history U W V ht Ws η i).symm)
    have hout : Control (I := I) (fun n Ws η _ => O t n Ws η) := (hfr.2.inner (Control.lip_bdd hsecond.equicont hκ ha hab)).congr (fun n Ws η => by
      funext i
      rw [out, netOut_apply, mul_one_div])
    have hvUI : UniformEmpUI I (R t) := uniformEmpUI_of_msEquicont hI hfr.2.equicont (fun η _ =>
      filterState_readout_empUI haL hdL hdb hlL T (U η) (W η) (V η) ht)
    have hdelta : Control (I := I) (D t) := ((hout.lip hκ hl).scalar_mul (hfr.2.mul_bdd (hsecond.equicont.lipschitz hκ hd) hvUI hκ
      (fun _ _ _ _ _ => hdb _))).congr (fun n Ws η => by
        funext i
        unfold delta netDelta2
        ring)
    have hbterm (s : Fin t) : Control (I := I) (fun n Ws η i =>
        (W η).weight t s * (((∑ j, D s n Ws η j * D t n Ws η j) / n) * act (F s n Ws η i))) :=
      (coeff _ (fun η => (hW η).weight t s)).scalar_mul
        (((past s).delta.inner hdelta).scalar_mul (Control.lip_bdd (past s).first.equicont hκ ha hab))
    have hback := ((hC.scalar_mul (hdelta.matrix 0 true)).add (Control.sum _ hbterm)).congr
      (fun _ Ws η => funext fun i => (back_history U W V ht Ws η i).symm)
    exact ⟨hfr.1, hsecond.equicont, hfr.2, hout, hdelta, hback⟩

end Trajectory

end TensorEngine.LearningRateTransfer.FilterEquicont
