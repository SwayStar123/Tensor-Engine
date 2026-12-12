import TensorEngine.Proofs.VardimRate.BorelTails.PriorMoments
import TensorEngine.Proofs.VardimRate.GaussianRow

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable Forward
open GenX (restrRow measurable_restrRow)

variable {C : Type} [Fintype C] [DecidableEq C] (S : Spec C) {T : ℕ}

private abbrev forwardLaw (S : Spec C) (T j : ℕ) :=
  limLaw S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 j

private abbrev hats (S : Spec C) (T : ℕ) (e : Fin T → ℝ) (i : Fin T) :=
  zHat S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 T i e

private abbrev gram (S : Spec C) (T : ℕ) :=
  popGram (fun _ => 1) (rowGate S T) (forwardLaw S T T)

private abbrev ForwardL2 (S : Spec C) (T : ℕ) : Prop :=
  ∀ j ≤ T, ∀ a, MemLp (inp (fun _ => 1) (rowGate S T) j a) 2 (forwardLaw S T j)

/-- Identify the whole law by the already proved singular Cholesky representation. -/
private lemma forwardLaw_hats (hp : MeasProgram S T) (hi : ForwardL2 S T) :
    (stdPi T).map (hats S T) = forwardLaw S T T := by
  let tr := fun _ : ℕ => false
  let φ := rowGate S T
  have hm := measurable_rowGate S hp
  have he (k : ℕ) (hk : k ≤ T) :
      forwardLaw S T k = TPCor.choleskyLaw S.mat tr (fun _ => 1) φ k := by
    induction k using Nat.strong_induction_on with
    | h k ih =>
      refine TPCor.regression_law_eq_cholesky _ _ _ _ hm k (fun j hj t _ => ?_)
        (fun j _ t ht => absurd (mem_retained_iff.1 ht).2.1 (cls_false_ne_oppClass S.mat t j))
      rw [← ih j hj (hj.le.trans hk)]
      exact hi j (hj.le.trans hk) t
  let L := limStage (cls S.mat tr) (fun _ => 1) φ T
  have hg : limGram (fun _ => 1) φ L = gram S T := by
    funext a b
    unfold gram popGram
    rw [he T le_rfl]
    exact (integral_map (continuous_mv L).measurable.aemeasurable
      ((Programs.Measurable.measurable_inp (σ := fun _ => 1) hm T a).mul
        (Programs.Measurable.measurable_inp hm T b)).aestronglyMeasurable).symm
  have hh : hats S T = mv L := by
    funext e i
    change (∑ j : Fin T, cholRec (cls S.mat tr) (gram S T) i j * e j) =
      ∑ j : Fin T, L i j * e j
    rw [← hg]
    exact Finset.sum_congr rfl fun j _ => congrArg (· * e j)
      (TPCor.limStage_eq_cholRec_borel S.mat tr (fun _ => 1) φ hm T i j).symm
  rw [hh]
  exact (he T le_rfl).symm

private lemma forward_row (hf : S.Forward T) {k : ℕ} (hk : k ≤ T)
    (u : Fin k → ℝ) :
    S.row (S.stage (fun _ => 1) k).coef (padHats (WithLp.toLp 2 u)) k = u := by
  funext i
  have hcoef (j : Fin i.val) : (S.stage (fun _ => 1) k).coef i j = 0 := by
    have hc : (S.stage (fun _ => 1) i).cross S i = 0 := by
      funext a
      have hi := i.isLt.trans_le hk
      simp [Stage.cross,Spec.reverse,hf i hi,hf a (a.isLt.trans hi)]
    rw [S.stage_coef_of_le _ i.isLt (Nat.lt_succ_self _),S.stage_succ_coef,
      ite_eq_left rfl,dite_eq_left j.isLt,Stage.coefVec,hc]
    simp
  have he : Fin.castLE i.isLt (Fin.last i.val) = i := Fin.ext rfl
  conv_lhs => rw [← he,S.row_castLE,Spec.row,Fin.snoc_last]
  simp only [hcoef,zero_mul,Finset.sum_const_zero,add_zero]
  rw [padHats,dite_eq_left i.isLt]

private def CovAgrees (S : Spec C) (T k : ℕ) : Prop :=
  ∀ i < k, ∀ j < k, (S.stage (fun _ => 1) k).cov i j =
    if S.mat i = S.mat j then gram S T i j else 0

/-- An equal covariance identifies the two Gaussian measures, including singular prefixes. -/
private lemma forward_map (hp : MeasProgram S T) (hi : ForwardL2 S T)
    {k : ℕ} (hk : k ≤ T) (hc : CovAgrees S T k) :
    (forwardLaw S T k).map (WithLp.toLp 2) =
      multivariateGaussian 0 ((S.stage (fun _ => 1) k).hatCov k) := by
  have hcov (i : ℕ) (hi' : i < k) (j : ℕ) (hj : j < k) :
      (∫ e, hats S T e ⟨i,hi'.trans_le hk⟩ * hats S T e ⟨j,hj.trans_le hk⟩ ∂stdPi T) =
      (S.stage (fun _ => 1) k).cov i j := by
    rw [hc _ hi' _ hj]
    let L := fun a b : Fin T => cholStar S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 T a b
    change (∫ e, mv L e ⟨i,hi'.trans_le hk⟩ * mv L e ⟨j,hj.trans_le hk⟩ ∂stdPi T) = _
    rw [integral_mv_mul]
    by_cases h : S.mat i = S.mat j
    · rw [ite_eq_left h]
      exact sum_cholRec_popGram (hi T le_rfl) (hj.trans_le hk) ((cls_false_iff _).2 h)
    rw [ite_eq_right h]
    exact cholRec_inner_ne (cls S.mat fun _ => false) _ (mt (cls_false_iff S.mat).1 h)
  have he := map_hats S (tr := fun _ => false) (ρ := fun _ => 1) hk
    (by simpa only [localScale_one,localTheta_one] using hcov)
  have hm := measurable_rowGate S hp
  have hr := limLaw_restriction (mat := S.mat) (tr := fun _ => false)
    (σ := fun _ => 1) (θ := 1) hm hk
  have hh : Measurable (hats S T) := measurable_pi_iff.2 fun _ =>
    Finset.measurable_sum _ fun _ _ => (measurable_pi_apply _).const_mul _
  have he' : (forwardLaw S T T).map (restrRow hk) = forwardLaw S T k := hr.map_eq
  rw [← he',← forwardLaw_hats S hp hi,Measure.map_map hr.measurable hh,
    Measure.map_map (WithLp.measurable_toLp _ _) (hr.measurable.comp hh)]
  have heq : (WithLp.toLp 2 ∘ (restrRow hk ∘ hats S T)) = fun ξ : Fin T → ℝ =>
      WithLp.toLp 2 fun t : Fin k => hatVec S (fun _ => false) (fun _ => 1) ξ t := by
    funext ξ
    dsimp only [Function.comp_apply]
    apply congrArg (WithLp.toLp 2)
    funext i
    simp only [Function.comp_apply,hatVec,ite_eq_left (i.isLt.trans_le hk),
      localScale_one,localTheta_one]
    rfl
  rw [heq,he]

/-- At unit ratios the population covariance is determined by the unweighted gate Grams. -/
private lemma forward_cov (hp : MeasProgram S T) (hf : S.Forward T) (hi : ForwardL2 S T)
    (k : ℕ) (hk : k ≤ T) : CovAgrees S T k := by
  induction k with
  | zero => exact fun _ h => (Nat.not_lt_zero _ h).elim
  | succ k ih =>
    have hprev := ih (Nat.le_of_succ_le hk)
    intro i hi' j hj
    by_cases hold : i < k ∧ j < k
    · rw [S.stage_cov_of_le _ k.le_succ hold.1 hold.2]
      exact hprev i hold.1 j hold.2
    have hnew : (i = k ∧ j ≤ k) ∨ (j = k ∧ i ≤ k) := by omega
    rw [S.stage_succ_cov_new _ k hnew]
    have hiT := hi'.trans_le hk
    have hjT := hj.trans_le hk
    have he : S.sameClass i j ↔ S.mat i = S.mat j := by
      simp [Spec.sameClass,hf i hiT,hf j hjT]
    simp only [he,Spec.hatScale,div_one,one_mul]
    split_ifs
    case neg => rfl
    have hmap := forward_map S hp hi (Nat.le_of_succ_le hk) hprev
    let st := S.stage (fun _ => 1) k
    let F (z : EuclideanSpace ℝ (Fin k)) := st.input S k i (padHats z) * st.input S k j (padHats z)
    have hF : Measurable F := (measurable_stageInput S hp (Nat.le_of_succ_le hk) hiT).mul
      (measurable_stageInput S hp (Nat.le_of_succ_le hk) hjT)
    have hinput (z : Fin k → ℝ) (a : ℕ) (ha : a ≤ k) (haT : a < T) :
        st.input S k a (padHats (WithLp.toLp 2 z)) = inp (fun _ => 1) (rowGate S T) k a z := by
      rw [Stage.input,forward_row S hf (Nat.le_of_succ_le hk),inp,dite_eq_left ha,one_mul,
        rowGate,ite_eq_left haT]
      unfold Spec.rowInput
      congr 2
      funext t
      rw [dite_eq_left (t.isLt.trans_le ha),dite_eq_left t.isLt]
      rfl
    change (∫ z, F z ∂multivariateGaussian 0 (st.hatCov k)) = _
    rw [← hmap, integral_map (WithLp.measurable_toLp _ _).aemeasurable hF.aestronglyMeasurable]
    unfold F
    simp only [hinput _ _ (Nat.le_of_lt_succ hi') hiT,hinput _ _ (Nat.le_of_lt_succ hj) hjT]
    exact popGram_stage (measurable_rowGate S hp) (Nat.le_of_succ_le hk)
      (Nat.le_of_lt_succ hi') (Nat.le_of_lt_succ hj)

lemma forward_integral (hp : MeasProgram S T) (hf : S.Forward T) (hi : ForwardL2 S T)
    (c : C) {f : (Fin T → ℝ) → ℝ} (hm : Measurable f) :
    (∫ u, classTest S c f u ∂forwardLaw S T T) = S.realLimit (fun _ => 1) c f := by
  have hmap := forward_map S hp hi le_rfl (forward_cov S hp hf hi T le_rfl)
  have htest : Measurable fun h => f (S.realRow (fun _ => 1) T c h) :=
    hm.comp (measurable_pi_iff.2 fun t => by
      unfold Spec.realRow
      split_ifs
      exacts [(measurable_pi_apply t).comp
        ((measurable_row S hp _ T le_rfl).comp (measurable_padHats T)),measurable_const])
  rw [Spec.realLimit, ← hmap,integral_map (WithLp.measurable_toLp _ _).aemeasurable
    htest.aestronglyMeasurable]
  unfold Spec.realRow classTest
  simp only [forward_row S hf le_rfl]

end TensorEngine.VardimReal.BorelTails
