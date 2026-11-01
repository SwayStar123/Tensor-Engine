/- A quantitative pivot floor for each finite training horizon, derived from the
   nondegeneracy theorem for the actual tanh/logistic SGD program. -/
import TensorEngine.Proofs.Programs.General.X.MlpT
import TensorEngine.Proofs.RatesGeneral.Defs

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX RatesGen

/-- Minimum of 1 and the nonzero entries among the first k pivots. -/
def finitePivotFloor (p : ℕ → ℝ) : ℕ → ℝ
  | 0 => 1
  | k + 1 => min (finitePivotFloor p k) (if p k = 0 then 1 else p k)

lemma finitePivotFloor_pos (p : ℕ → ℝ) (k : ℕ) (hp : ∀ u < k, 0 ≤ p u) :
    0 < finitePivotFloor p k := by
  induction k with
  | zero => simp [finitePivotFloor]
  | succ k ih =>
      rw [finitePivotFloor, lt_min_iff]
      refine ⟨ih (fun u hu => hp u (Nat.lt_succ_of_lt hu)), ?_⟩
      split_ifs with h
      · exact zero_lt_one
      · exact lt_of_le_of_ne (hp k (Nat.lt_succ_self k)) (Ne.symm h)

lemma finitePivotFloor_le (p : ℕ → ℝ) {u k : ℕ} (hu : u < k) (hp : p u ≠ 0) :
    finitePivotFloor p k ≤ p u := by
  induction k with
  | zero => omega
  | succ k ih =>
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hu) with h | rfl
      · exact (min_le_left _ _).trans (ih h)
      · simpa only [finitePivotFloor, hp, ↓reduceIte] using
          (min_le_right (finitePivotFloor p u) (if p u = 0 then 1 else p u))

/-- The limit Cholesky pivot of instruction u in the T-step MLP program. -/
def trainingPivot (act dact dl : ℝ → ℝ) (η : ℝ) (T u : ℕ) : ℝ :=
  cholRec (cls (tMat T) (tTr T))
    (gramG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) u
      (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T)
        (tPsi act dact dl η T) (tK T) u)) u u

/-- Explicit finite minimum; its horizon dependence is not claimed to be uniform. -/
def trainingPivotFloor (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) : ℝ :=
  finitePivotFloor (trainingPivot act dact dl η T) (tK T)

lemma trainingPivot_nonneg (act dact dl : ℝ → ℝ) (η : ℝ) (T u : ℕ) :
    0 ≤ trainingPivot act dact dl η T u := by
  unfold trainingPivot
  rw [cholRec_diag]
  exact Real.sqrt_nonneg _

theorem trainingPivotFloor_pos (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) :
    0 < trainingPivotFloor act dact dl η T :=
  finitePivotFloor_pos _ _ fun u _ => trainingPivot_nonneg act dact dl η T u

theorem trainingPivotFloor_ok {act dact dl : ℝ → ℝ} {η : ℝ} {T : ℕ}
    (hND : NonDegenerateG (tMat T) (tTr T) (fun _ => 1)
      (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T)) :
    ∀ u < tK T, PivotOK (trainingPivotFloor act dact dl η T)
      (trainingPivot act dact dl η T u) (usedLater (tMat T) (tK T) u) := by
  intro u hu
  have hle := finitePivotFloor_le (trainingPivot act dact dl η T) hu
  constructor
  · rintro ⟨j, hj, hm⟩
    exact hle (hND u j (Finset.mem_Ioo.mp hj).1 (Finset.mem_Ioo.mp hj).2 hm.symm)
  · by_cases h : trainingPivot act dact dl η T u = 0
    · exact Or.inl h
    · exact Or.inr (hle h)

/-- Every finite tanh/logistic training horizon satisfies the rate theorem's pivot
    hypothesis, for the displayed floor and every nonzero learning rate. -/
theorem tanh_logistic_rate_pivots {η : ℝ} (hη : η ≠ 0) (T : ℕ) :
    0 < trainingPivotFloor Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T ∧
    ∀ u < tK T, PivotOK
      (trainingPivotFloor Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
      (trainingPivot Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u)
      (usedLater (tMat T) (tK T) u) := by
  refine ⟨trainingPivotFloor_pos _ _ _ _ _, trainingPivotFloor_ok ?_⟩
  obtain ⟨hinj, hd, hd2, hdl, hbd⟩ := tanh_logistic_T_hyps
  exact mlpT_nonDegenerate lip_tanh lip_dtanh lip_dlogistic hη hinj hd hd2 hdl hbd

private lemma abs_sub_le_two_of_deriv {g g' : ℝ → ℝ}
    (hg : ∀ x, HasDerivAt g (g' x) x) (hb : ∀ x, |g' x| ≤ 2) (x y : ℝ) :
    |g x - g y| ≤ 2 * |x - y| := by
  have h := lipschitzWith_of_nnnorm_deriv_le (C := (2 : NNReal))
    (fun x => (hg x).differentiableAt) (fun x => NNReal.coe_le_coe.1 (by
      rw [coe_nnnorm, (hg x).deriv, Real.norm_eq_abs]
      exact hb x))
  simpa only [Real.dist_eq, NNReal.coe_ofNat] using h.dist_le_mul x y

/-- The common constant 2 satisfies every regularity premise of the T-step rate. -/
theorem tanh_logistic_regularity :
    (∀ x y, |Real.tanh x - Real.tanh y| ≤ 2 * |x - y|) ∧
    (∀ x y, |(1 - Real.tanh x ^ 2) - (1 - Real.tanh y ^ 2)| ≤ 2 * |x - y|) ∧
    (∀ x y, |dlogistic x - dlogistic y| ≤ 2 * |x - y|) ∧
    |Real.tanh 0| ≤ 2 ∧ (∀ x, |1 - Real.tanh x ^ 2| ≤ 2) ∧ |dlogistic 0| ≤ 2 := by
  have hdt : ∀ x, |1 - Real.tanh x ^ 2| ≤ 1 := by
    intro x
    rw [abs_of_nonneg (by linarith [tanh_sq_le_one x])]
    nlinarith [sq_nonneg (Real.tanh x)]
  refine ⟨abs_sub_le_two_of_deriv hasDerivAt_tanh (fun x => (hdt x).trans (by norm_num)),
    abs_sub_le_two_of_deriv hasDerivAt_dtanh ?_,
    abs_sub_le_two_of_deriv hasDerivAt_dlogistic ?_, by simp, fun x => (hdt x).trans (by norm_num), ?_⟩
  · intro x
    rw [abs_neg, abs_mul, abs_mul, abs_two]
    have ht := (Real.abs_tanh_lt_one x).le
    nlinarith [hdt x, abs_nonneg (Real.tanh x), abs_nonneg (1 - Real.tanh x ^ 2)]
  · intro x
    rw [abs_of_nonneg (by positivity), div_le_iff₀ (by positivity)]
    nlinarith [Real.exp_pos x]
  · norm_num [dlogistic]

#print axioms trainingPivotFloor_pos
#print axioms trainingPivotFloor_ok
#print axioms tanh_logistic_rate_pivots
#print axioms tanh_logistic_regularity

end TensorEngine.LongTraining
