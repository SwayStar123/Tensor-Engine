/- The T-step rate constants (`tPhiC`, `tPsiC`) grow with |η|, so the rate of `netsor_mlp_t_steps_rate` at a bound b
   holds with one constant (`trainingRate κ lam b T`) for every learning rate with |η| ≤ |b|. -/
import TensorEngine.Proofs.LearningRateTransferNet

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

open Programs.GenX

/-- x ≤ y with a nonnegative Lipschitz constant on the smaller side. -/
def QC.LeNN (x y : QC) : Prop := 0 ≤ x.L ∧ x ≤ y

section Mono

variable {x x' y y' : QC}

lemma QC.LeNN.refl {x : QC} (hx : 0 ≤ x.L) : QC.LeNN x x := ⟨hx, le_rfl, le_rfl, le_rfl⟩

lemma QC.LeNN.qAdd (hx : QC.LeNN x x') (hy : QC.LeNN y y') : QC.LeNN (qAdd x y) (qAdd x' y') :=
  ⟨add_nonneg hx.1 hy.1, add_le_add hx.2.1 hy.2.1, max_le_max hx.2.2.1 hy.2.2.1, max_le_max hx.2.2.2 hy.2.2.2⟩

lemma QC.LeNN.qMax (hx : QC.LeNN x x') (hy : QC.LeNN y y') : QC.LeNN (qMax x y) (qMax x' y') :=
  ⟨hx.1.trans (le_max_left _ _), max_le_max hx.2.1 hy.2.1, max_le_max hx.2.2.1 hy.2.2.1,
    max_le_max hx.2.2.2 hy.2.2.2⟩

lemma QC.LeNN.qMul (hx : QC.LeNN x x') (hy : QC.LeNN y y') : QC.LeNN (qMul x y) (qMul x' y') := by
  have h := mul_le_mul hx.2.1 hy.2.1 hy.1 (hx.1.trans hx.2.1)
  refine ⟨?_, ?_, max_le_max (add_le_add hx.2.2.2 hy.2.2.1) (add_le_add hy.2.2.2 hx.2.2.1),
    add_le_add hx.2.2.2 hy.2.2.2⟩
  · change 0 ≤ 2 * x.L * y.L
    have := mul_nonneg hx.1 hy.1
    linarith
  · change 2 * x.L * y.L ≤ 2 * x'.L * y'.L
    linarith

lemma QC.LeNN.qSum (m : ℕ) (hx : QC.LeNN x x') : QC.LeNN (qSum m x) (qSum m x') :=
  ⟨mul_nonneg (Nat.cast_nonneg m) hx.1, mul_le_mul_of_nonneg_left hx.2.1 (Nat.cast_nonneg m), hx.2.2⟩

lemma QC.LeNN.qSmul {c c' : ℝ} (hc : |c| ≤ |c'|) (hx : QC.LeNN x x') : QC.LeNN (qSmul c x) (qSmul c' x') :=
  ⟨mul_nonneg (abs_nonneg c) hx.1, mul_le_mul hc hx.2.1 hx.1 (abs_nonneg c'), hx.2.2⟩

lemma QC.LeNN.qComp {Lψ : ℝ} (pψ : ℕ) (hL : 0 ≤ Lψ) (hx : QC.LeNN x x') :
    QC.LeNN (qComp Lψ pψ x) (qComp Lψ pψ x') :=
  ⟨mul_nonneg hL (pow_nonneg (by linarith [hx.1]) _),
    mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by linarith [hx.1]) (by linarith [hx.2.1]) _) hL,
    Nat.add_le_add (Nat.mul_le_mul_right _ hx.2.2.2) hx.2.2.1, Nat.mul_le_mul_right _ hx.2.2.2⟩

lemma QC.LeNN.qBdd {κ : ℝ} (hκ : 0 ≤ κ) (hx : QC.LeNN x x') : QC.LeNN (qBdd κ x) (qBdd κ x') :=
  ⟨mul_nonneg hκ (by linarith [hx.1]), mul_le_mul_of_nonneg_left (by linarith [hx.2.1]) hκ, hx.2.2.1, le_rfl⟩

lemma qPar_leNN {Θ : ℝ} (hΘ : 0 ≤ Θ) : QC.LeNN (qPar Θ) (qPar Θ) := QC.LeNN.refl (by simp only [qPar]; linarith)

lemma qCoord_leNN : QC.LeNN qCoord qCoord := QC.LeNN.refl (by simp only [qCoord]; norm_num)

end Mono

section Train

variable {κ η b Θ : ℝ} (T : ℕ) (hκ : 0 ≤ κ) (hΘ : 0 ≤ Θ) (hη : |η| ≤ |b|)

include hκ hΘ hη

lemma tH1_leNN (t : ℕ) : QC.LeNN (tH1 κ η Θ T t) (tH1 κ b Θ T t) := by
  have hP := qPar_leNN hΘ
  induction t with
  | zero => exact qCoord_leNN
  | succ t ih =>
    exact ih.qMax (ih.qAdd ((((qCoord_leNN).qAdd ((hP.qMul (ih.qComp 0 hκ)).qSum T |>.qSmul hη)).qSmul
      hη).qMul (ih.qBdd hκ)))

lemma tV_leNN {x x' : QC} (hx : QC.LeNN x x') : QC.LeNN (tV κ η Θ T x) (tV κ b Θ T x') :=
  (qCoord_leNN).qAdd ((((qPar_leNN hΘ).qComp 0 hκ).qMul (hx.qComp 0 hκ)).qSum T |>.qSmul hη)

lemma tH2_leNN (t : ℕ) : QC.LeNN (tH2 κ η Θ T t) (tH2 κ b Θ T t) := by
  induction t with
  | zero => exact qCoord_leNN
  | succ t ih =>
    exact ih.qMax ((qCoord_leNN).qAdd (((qPar_leNN hΘ).qMul
      ((((qPar_leNN hΘ).qComp 0 hκ).qMul (tV_leNN T hκ hΘ hη ih)).qMul (ih.qBdd hκ))).qSum T |>.qSmul hη))

lemma tD2_leNN : QC.LeNN (tD2 κ η Θ T) (tD2 κ b Θ T) :=
  (((qPar_leNN hΘ).qComp 0 hκ).qMul (tV_leNN T hκ hΘ hη (tH2_leNN T hκ hΘ hη T))).qMul
    ((tH2_leNN T hκ hΘ hη T).qBdd hκ)

lemma tPhiC_le : tPhiC κ η Θ T ≤ tPhiC κ b Θ T :=
  ((QC.LeNN.refl (x := ⟨1, 0, 0⟩) zero_le_one).qMax
    (((tH1_leNN T hκ hΘ hη (T + 1)).qComp 0 hκ).qMax (tD2_leNN T hκ hΘ hη))).2

lemma tPsiC_le : tPsiC κ η Θ T ≤ tPsiC κ b Θ T := by
  have h1 := (tH1_leNN T hκ hΘ hη (T + 1)).qComp 0 hκ
  have h2 := tH2_leNN T hκ hΘ hη T
  exact ((h1.qMul h1).qMax (((tV_leNN T hκ hΘ hη h2).qMul (h2.qComp 0 hκ)).qMax
    ((tD2_leNN T hκ hΘ hη).qMul (tD2_leNN T hκ hΘ hη)))).2

end Train

end TensorEngine.RatesGen

namespace TensorEngine.LearningRateTransfer

open Programs.GenX RatesGen

/-- The rate of `netsor_mlp_t_steps_rate` at a bound b holds for every learning rate with |η| ≤ |b| and limit pivots
    bounded below by lam. -/
theorem executed_rate_of_abs_le {act dact dl : ℝ → ℝ} {κ lam η b : ℝ} {T t : ℕ}
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|) (hd : ∀ x y, |dact x - dact y| ≤ κ * |x - y|)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|) (ha0 : |act 0| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ) (hl0 : |dl 0| ≤ κ)
    (hη : |η| ≤ |b|) (hlam : 0 < lam) (hpiv : TrainingPivots act dact dl T lam η) (ht : t ≤ T)
    (n : ℕ) (hn : 1 ≤ n) (ε : ℝ) (hε : 0 < ε) :
    Programs.matsLaw (tK T + 1) n
        {Ws | ε ≤ |executedOutput act dact dl T t n Ws η - limitingOutput act dact dl T t η|}
      ≤ ENNReal.ofReal ((trainingRate κ lam b T).A / (n * ε ^ 2) + (trainingRate κ lam b T).B / n) := by
  have hκ : 0 ≤ κ := (abs_nonneg _).trans ha0
  have hP (Θ : ℝ) (hΘ : 0 ≤ Θ) : PhiReg (tPhi act dact dl η T) (fun _ => tPhiC κ b Θ T) Θ (tK T) :=
    fun a haK m₀ hm => (phiReg_tPhi ha ha0 hd hdb hl hl0 Θ a haK m₀ hm).mono (tPhiC_le T hκ hΘ hη)
  have hQ (Θ : ℝ) (hΘ : 0 ≤ Θ) : PhiReg (tPsi act dact dl η T) (fun _ => tPsiC κ b Θ T) Θ (tK T) :=
    fun a haK m₀ hm => (phiReg_tPsi ha ha0 hd hdb hl hl0 Θ a haK m₀ hm).mono (tPsiC_le T hκ hΘ hη)
  let cφ := fun Θ (_ : ℕ) => tPhiC κ b Θ T
  let cψ := fun Θ (_ : ℕ) => tPsiC κ b Θ T
  let Θ := thBd (fun _ => 1) cφ cψ lam (cMax (Programs.cls (tMat T) (tTr T)) (tK T)) (tK T)
  have hΘ : 0 ≤ Θ := thBd_nonneg _ _ _ _ _ _
  have hbd := netsor_limit_param_bound (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T)
    (tK T) cφ cψ lam hP hQ hlam hpiv
  have hM := (netsor_master_rate (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T)
    (cφ Θ) (cψ Θ) lam Θ (hP Θ hΘ) (hQ Θ hΘ) hlam hpiv hbd).2
    (outIdx T t) (idx_lt_tK T (by unfold bsz; omega) ht).le n hn ε hε
  refine le_of_eq_of_le (congrArg _ ?_) hM
  ext Ws
  simp only [Set.mem_ofPred_eq, executedOutput, limitingOutput]
  rw [(tState_out (act := act) (dact := dact) (dl := dl) (η := η) (Ws := Ws) ht).1]

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.executed_rate_of_abs_le
