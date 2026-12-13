/- Joint measurability and integration against an independent covariate. -/
import TensorEngine.OpsReal
import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.General.X.MMom
import TensorEngine.Proofs.Programs.Resampling.ExtSpec

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

variable {M l : ℕ} (e : ExtSpec M l) {order : ℕ}

section JointMoments

variable {Ω : Type*} [MeasurableSpace Ω]
  {Θ : Ω → Fin l → ℝ} {n k : ℕ} {G : Ω → Fin n → Fin k → ℝ}

/-- The moment recursion is Borel with arbitrary jointly measurable covariates and rows. -/
lemma measurable_ext_moment (he : ExtLocal e) (hΘ : Measurable Θ) (hG : Measurable G) (b : ℕ) :
    Measurable fun ω => momF (e.atParam (Θ ω)).ψ (G ω) b := by
  induction b using Nat.strong_induction_on with
  | h b ih =>
    have eq : (fun ω => momF (e.atParam (Θ ω)).ψ (G ω) b) = fun ω =>
        if h : b ≤ k then (∑ i, e.ψ b ((fun c : Fin b => momF (e.atParam (Θ ω)).ψ (G ω) c), Θ ω)
          (fun j => G ω i (Fin.castLE h j))) / n else 0 :=
      funext fun ω => momF_eq _ _ _
    rw [eq]
    by_cases hb : b ≤ k
    · simp only [dite_eq_left hb]
      have hm : Measurable fun ω => fun c : Fin b => momF (e.atParam (Θ ω)).ψ (G ω) c :=
        measurable_pi_iff.2 fun c => ih c c.isLt
      refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
      have hi : Measurable (fun ω => fun j : Fin b => G ω i (Fin.castLE hb j)) :=
        measurable_pi_iff.2 fun j => (measurable_pi_apply _).comp ((measurable_pi_apply i).comp hG)
      exact (he.measPsi b).comp ((hm.prodMk hΘ).prodMk hi)
    · simp only [dite_eq_right hb]
      exact measurable_const

private lemma measurable_ext_xin (he : ExtLocal e) (hΘ : Measurable Θ) (hG : Measurable G)
    (a : ℕ) (i : Fin n) :
    Measurable fun ω => xin (xM e.σ (e.atParam (Θ ω)).φ (e.atParam (Θ ω)).ψ) (G ω) a i := by
  by_cases ha : a ≤ k
  · simp only [xin_xM _ _ _ _ ha]
    have hm : Measurable fun ω => fun b : Fin a => momF (e.atParam (Θ ω)).ψ (G ω) b :=
      measurable_pi_iff.2 fun b => measurable_ext_moment e he hΘ hG b
    have hi : Measurable (fun ω => fun b : Fin a => G ω i (Fin.castLE ha b)) :=
      measurable_pi_iff.2 fun b => (measurable_pi_apply _).comp ((measurable_pi_apply i).comp hG)
    exact measurable_const.mul ((he.measPhi a).comp ((hm.prodMk hΘ).prodMk hi))
  · simp only [xin, dite_eq_right ha, Pi.zero_apply]
    exact measurable_const

end JointMoments

/-- Borel measurability of the executed array, carrying the covariate alongside the matrix. -/
lemma measurable_ext_rows (he : ExtLocal e) {n : ℕ} (k : ℕ) :
    Measurable (fun x : (Fin l → ℝ) × (Idx M n → ℝ) => (e.atParam x.1).rows k n x.2) := by
  let Ω := (Fin l → ℝ) × (Idx M n → ℝ)
  induction k with
  | zero => exact measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun t => t.elim0
  | succ k ih =>
    have hΘ : Measurable (Prod.fst : Ω → Fin l → ℝ) := measurable_fst
    have hx (j : Fin n) : Measurable fun x : Ω =>
        xin (xM e.σ (e.atParam x.1).φ (e.atParam x.1).ψ) ((e.atParam x.1).rows k n x.2) k j :=
      measurable_ext_xin e he hΘ ih k j
    have hw (i j : Fin n) : Measurable fun x : Ω => blk x.2 (e.mat k) i j :=
      (measurable_pi_apply _).comp measurable_snd
    refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun t => ?_
    refine Fin.lastCases ?_ (fun s => ?_) t
    · simp only [Spec.rows, gvarsT, Fin.snoc_last]
      let Z (x : Ω) := xin (xM e.σ (e.atParam x.1).φ (e.atParam x.1).ψ)
        ((e.atParam x.1).rows k n x.2) k
      change Measurable (fun x : Ω => (if e.tr k = true then
        Ops.linearT (1 / Real.sqrt n) (blk x.2 (e.mat k)) (Z x)
        else Ops.linear (1 / Real.sqrt n) (blk x.2 (e.mat k)) (Z x)) i)
      by_cases ht : e.tr k = true
      · simp only [ite_eq_left ht, Ops.linearT_apply]
        exact (Finset.measurable_sum _ fun j _ => (hx j).mul (hw j i)).mul_const _
      · simp only [ite_eq_right ht, Ops.linear_apply]
        exact (Finset.measurable_sum _ fun j _ => (hw i j).mul (hx j)).mul_const _
    · simp only [Spec.rows, gvarsT, Fin.snoc_castSucc]
      exact (measurable_pi_apply s).comp ((measurable_pi_apply i).comp ih)

/-- The joint law of the external parameter and the matrix sees a Borel rank-failure event. -/
lemma measurable_ext_badRank (he : ExtLocal e) (k n : ℕ) :
    MeasurableSet {x : (Fin l → ℝ) × (Idx M n → ℝ) | x.2 ∈ e.badRank x.1 k n} := by
  let Ω := (Fin l → ℝ) × (Idx M n → ℝ)
  let B (a : Fin k) : Set Ω := {x | usedLater e.mat e.K a ∧ e.limit.pivotStar a = 0 ∧
    (e.atParam x.1).pivot n a x.2 ≠ 0}
  have hset : {x : Ω | x.2 ∈ e.badRank x.1 k n} = ⋃ a, B a := by
    ext x
    simp only [ExtSpec.badRank, B, Set.mem_ofPred_eq, Set.mem_iUnion]
    exact ⟨fun ⟨a,ha,h⟩ => ⟨⟨a,ha⟩,h⟩, fun ⟨a,h⟩ => ⟨a,a.isLt,h⟩⟩
  rw [hset]
  apply MeasurableSet.iUnion
  intro a
  by_cases ha : usedLater e.mat e.K a ∧ e.limit.pivotStar a = 0
  · have hp : Measurable (fun x : Ω => (e.atParam x.1).pivot n a x.2) := by
      unfold Spec.pivot empPivot
      refine measurable_cholRec (cls e.mat e.tr) (Γ := fun x : Ω =>
        empGram (xM e.σ (e.atParam x.1).φ (e.atParam x.1).ψ) ((e.atParam x.1).rows a n x.2))
        (fun b c => ?_) a a
      unfold empGram ip
      exact (Finset.measurable_sum _ fun i _ =>
        (measurable_ext_xin e he measurable_fst (measurable_ext_rows e he a) b i).mul
          (measurable_ext_xin e he measurable_fst (measurable_ext_rows e he a) c i)).div_const _
    have hne : MeasurableSet {x : Ω | (e.atParam x.1).pivot n a x.2 ≠ 0} :=
      (measurableSet_singleton (0 : ℝ)).compl.preimage hp
    simpa only [B, ha.1, ha.2, true_and] using hne
  · convert MeasurableSet.empty using 1
    ext x
    exact ⟨fun hx => (ha ⟨hx.1,hx.2.1⟩).elim, fun hx => hx.elim⟩

/-- The executed test average is jointly measurable. -/
lemma measurable_ext_average (he : ExtLocal e) {f : e.Test} (hf : e.LocalTest f) (n : ℕ) :
    Measurable fun x : (Fin l → ℝ) × (Idx M n → ℝ) => e.average f x.1 n x.2 := by
  unfold ExtSpec.average Spec.average
  refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
  have hG := measurable_ext_rows e he (n := n) e.K
  have hm : Measurable fun x : (Fin l → ℝ) × (Idx M n → ℝ) =>
      fun b : Fin (e.K+1) => (e.atParam x.1).moment e.K b n x.2 :=
    measurable_pi_iff.2 fun b => measurable_ext_moment e he measurable_fst hG b
  exact hf.measurable.comp ((hm.prodMk measurable_fst).prodMk ((measurable_pi_apply i).comp hG))

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

/-- Integrate the bound at fixed θ using the product law at each width. -/
lemma integrate_off_rank_joint (he : ExtLocal e) (hΘ : ∀ n, Measurable (Θ n))
    (hInd : ∀ n, IndepFun (Θ n) (W.weights n) P)
    (f : e.Test) (hf : e.LocalTest f) (ε δ : ℝ) (C : ℝ≥0∞)
    (hb : ∀ θ, ‖θ - e.center‖ < δ → ∀ n ≥ 1,
      matsLaw M n ({W | ε ≤ |e.average f θ n W - e.expect f|} \ e.badRank θ e.K n)
        ≤ C / (n : ℝ≥0∞)^order) :
    ∀ n ≥ 1, P ({ω | ε ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|} \
      ({ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n} ∪ {ω | δ ≤ ‖Θ n ω - e.center‖}))
      ≤ C / (n : ℝ≥0∞)^order := by
  intro n hn
  let S : Set ((Fin l → ℝ) × (Idx M n → ℝ)) :=
    {x | ε ≤ |e.average f x.1 n x.2 - e.expect f|} \
      ({x | x.2 ∈ e.badRank x.1 e.K n} ∪ {x | δ ≤ ‖x.1 - e.center‖})
  have hS : MeasurableSet S :=
    (measurableSet_le measurable_const ((measurable_ext_average e he hf n).sub_const _).abs).diff
      ((measurable_ext_badRank e he e.K n).union
        (measurableSet_le measurable_const (measurable_fst.sub_const _).norm))
  have hm := (hΘ n).prodMk (W.measurable n)
  change P ((fun ω => (Θ n ω, W.weights n ω)) ⁻¹' S) ≤ _
  rw [← Measure.map_apply hm hS, (hInd n).map_prod_eq_prod_map_map
    (hΘ n).aemeasurable (W.measurable n).aemeasurable, W.marginal n, Measure.prod_apply hS]
  have hsection (θ : Fin l → ℝ) :
      matsLaw M n (Prod.mk θ ⁻¹' S) ≤ C / (n : ℝ≥0∞)^order := by
    by_cases ht : ‖θ - e.center‖ < δ
    · refine (measure_mono ?_).trans (hb θ ht n hn)
      intro W hW
      exact ⟨hW.1, fun hR => hW.2 (Or.inl hR)⟩
    · have hempty : Prod.mk θ ⁻¹' S = ∅ :=
        Set.eq_empty_iff_forall_notMem.mpr fun W hW => hW.2 (Or.inr (le_of_not_gt ht))
      rw [hempty, measure_empty]
      exact bot_le
  refine (lintegral_mono hsection).trans_eq ?_
  rw [lintegral_const, Measure.map_apply (hΘ n) MeasurableSet.univ, Set.preimage_univ,
    measure_univ, mul_one]

#print axioms integrate_off_rank_joint
#print axioms measurable_ext_average
#print axioms measurable_ext_badRank

end TensorEngine.Programs.GenX.ParamControlled
