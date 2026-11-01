/- Elementary inversion of a double-exponential quartic-logarithmic width budget. -/
import TensorEngine.Proofs.LongTraining.BudgetGrowthLower
import Mathlib.Analysis.SpecialFunctions.Pow.NthRootLemmas

noncomputable section

namespace TensorEngine.LongTraining

/-- An elementary lower horizon, of order (log log n / log log log n)^(1/4). -/
def quarticLogHorizon (C n : ℕ) : ℕ :=
  let L := Nat.log 2 (Nat.log 2 n)
  Nat.nthRoot 4 (L / (C * (Nat.log 2 (L + 2) + 1))) - 1

lemma nat_nthRoot_four_le_self (a : ℕ) : Nat.nthRoot 4 a ≤ a := by
  exact (Nat.le_self_pow (by decide : 4 ≠ 0) _).trans (Nat.pow_nthRoot_le (Or.inl (by decide : 4 ≠ 0)))

/-- A positive elementary horizon satisfies the budget inequality itself. -/
theorem quarticLogHorizon_budget_le (budget : ℕ → ℕ) {C : ℕ} (hC : 1 ≤ C)
    (hbudget : ∀ T, budget T ≤ 2 ^ (2 ^ (C * (T + 1) ^ 4 * (Nat.log 2 (T + 2) + 1))))
    {n : ℕ} (hh : 1 ≤ quarticLogHorizon C n) : budget (quarticLogHorizon C n) ≤ n := by
  classical
  let L := Nat.log 2 (Nat.log 2 n)
  let D := C * (Nat.log 2 (L + 2) + 1)
  let Q := L / D
  let R := Nat.nthRoot 4 Q
  let H := R - 1
  change budget H ≤ n
  change 1 ≤ H at hh
  have hR : 1 ≤ R := by dsimp [H] at hh; omega
  have hHR : H + 1 = R := Nat.sub_add_cancel hR
  have hRL : R ≤ L := (nat_nthRoot_four_le_self Q).trans (Nat.div_le_self L D)
  have hHL : H ≤ L := (Nat.sub_le R 1).trans hRL
  have hlog : Nat.log 2 (H + 2) + 1 ≤ Nat.log 2 (L + 2) + 1 := by
    exact Nat.add_le_add_right (Nat.log_mono_right (by omega)) 1
  have hD : 0 < D := Nat.mul_pos (by omega) (by omega)
  have hpow : (H + 1) ^ 4 ≤ Q := by
    rw [hHR]
    exact Nat.pow_nthRoot_le (Or.inl (by decide : 4 ≠ 0))
  have hcoeff : C * (H + 1) ^ 4 * (Nat.log 2 (H + 2) + 1) ≤ L := by
    calc
      _ ≤ C * Q * (Nat.log 2 (L + 2) + 1) := by gcongr
      _ = Q * D := by dsimp [D]; ring
      _ ≤ L := Nat.div_mul_le_self L D
  have hn0 : n ≠ 0 := by
    intro hn
    have : L = 0 := by simp [L, hn]
    omega
  have hln0 : Nat.log 2 n ≠ 0 := by
    intro hl
    have : L = 0 := by simp [L, hl]
    omega
  have houter : 2 ^ (2 ^ L) ≤ n := by
    have hinner := Nat.pow_log_le_self 2 hln0
    exact (Nat.pow_le_pow_right (by omega : 0 < 2) hinner).trans (Nat.pow_log_le_self 2 hn0)
  have hcert : budget H ≤ n :=
    (hbudget H).trans ((Nat.pow_le_pow_right (by omega : 0 < 2)
      (Nat.pow_le_pow_right (by omega : 0 < 2) hcoeff)).trans houter)
  exact hcert

lemma quarticLogHorizon_le_loglog (C n : ℕ) : quarticLogHorizon C n ≤ Nat.log 2 (Nat.log 2 n) := by
  dsimp only [quarticLogHorizon]
  exact (Nat.sub_le _ _).trans ((nat_nthRoot_four_le_self _).trans (Nat.div_le_self _ _))

/-- The elementary inverse is certified by any budget with the displayed explicit upper bound. -/
theorem quarticLogHorizon_le_findGreatest (budget : ℕ → ℕ) {C : ℕ} (hC : 1 ≤ C)
    (hbudget : ∀ T, budget T ≤ 2 ^ (2 ^ (C * (T + 1) ^ 4 * (Nat.log 2 (T + 2) + 1))))
    (n : ℕ) : quarticLogHorizon C n ≤ Nat.findGreatest (fun T => budget T ≤ n) n := by
  classical
  by_cases hh : quarticLogHorizon C n = 0
  · simp [hh]
  have hcert := quarticLogHorizon_budget_le budget hC hbudget (show 1 ≤ quarticLogHorizon C n by omega)
  have hHn : quarticLogHorizon C n ≤ n := (quarticLogHorizon_le_loglog C n).trans
    ((Nat.log_le_self 2 (Nat.log 2 n)).trans (Nat.log_le_self 2 n))
  exact Nat.le_findGreatest hHn hcert

lemma nat_square_le_two_pow {r : ℕ} (hr : 4 ≤ r) : r ^ 2 ≤ 2 ^ r := by
  induction r, hr using Nat.le_induction with
  | base => norm_num
  | succ r hr ih =>
      rw [pow_succ (2 : ℕ)]
      nlinarith

/-- A fully explicit eventual lower bound on x/(C(log₂(x+2)+1)). -/
lemma div_log_lower {C m L : ℕ} (hC : 1 ≤ C)
    (hL : 2 ^ (4 * (C * m + 1)) ≤ L) : m ≤ L / (C * (Nat.log 2 (L + 2) + 1)) := by
  let r := Nat.log 2 (L + 2)
  have hr : 4 * (C * m + 1) ≤ r :=
    Nat.le_log_of_pow_le (by decide : 1 < 2) (hL.trans (by omega))
  have hr4 : 4 ≤ r := by omega
  have hsquare := nat_square_le_two_pow hr4
  have hpow : 2 ^ r ≤ L + 2 := Nat.pow_log_le_self 2 (by omega)
  have hmul := Nat.mul_le_mul_right r hr
  have hpoly : C * m * (r + 1) + 2 ≤ r ^ 2 := by nlinarith
  apply (Nat.le_div_iff_mul_le (Nat.mul_pos (by omega : 0 < C) (by omega : 0 < Nat.log 2 (L + 2) + 1))).mpr
  change m * (C * (r + 1)) ≤ L
  nlinarith

/-- The elementary lower horizon diverges independently of any width-budget definition. -/
theorem quarticLogHorizon_tendsto {C : ℕ} (hC : 1 ≤ C) :
    Filter.Tendsto (quarticLogHorizon C) Filter.atTop Filter.atTop := by
  apply Filter.tendsto_atTop.2
  intro m
  let L0 := 2 ^ (4 * (C * (m + 1) ^ 4 + 1))
  refine Filter.eventually_atTop.2 ⟨2 ^ (2 ^ L0), ?_⟩
  intro n hn
  have hlog := Nat.le_log_of_pow_le (by decide : 1 < 2) hn
  have hloglog := Nat.le_log_of_pow_le (by decide : 1 < 2) hlog
  have hdiv := div_log_lower hC hloglog
  have hroot : m + 1 ≤ Nat.nthRoot 4
      (Nat.log 2 (Nat.log 2 n) / (C * (Nat.log 2 (Nat.log 2 (Nat.log 2 n) + 2) + 1))) :=
    (Nat.le_nthRoot_iff (by decide : 4 ≠ 0)).mpr hdiv
  dsimp only [quarticLogHorizon]
  omega

lemma nat_linear_le_two_pow {s : ℕ} (hs : 4 ≤ s) : 2 * s + 2 ≤ 2 ^ s := by
  induction s, hs using Nat.le_induction with
  | base => norm_num
  | succ s hs ih => rw [pow_succ (2 : ℕ)]; omega

/-- A matching explicit fourth-root/logarithm upper inverse, with an absolute factor two. -/
theorem fourth_log_upper_inverse {H L : ℕ} (hH : H ^ 4 * Nat.log 2 (H + 2) ≤ L) :
    H ≤ 2 * (Nat.nthRoot 4 (L / (Nat.log 2 (L + 2) + 1)) + 1) := by
  let r := Nat.log 2 (H + 2)
  let q := Nat.log 2 (L + 2)
  let Q := L / (q + 1)
  let S := Nat.nthRoot 4 Q
  change H ≤ 2 * (S + 1)
  change H ^ 4 * r ≤ L at hH
  have hr : 1 ≤ r := Nat.le_log_of_pow_le (by decide : 1 < 2) (by norm_num)
  have hroot : Q + 1 ≤ (S + 1) ^ 4 := Nat.lt_pow_nthRoot_add_one (by decide : 4 ≠ 0) Q
  by_cases hqr : q ≤ 8 * r
  · have hD : q + 1 ≤ 9 * r := by omega
    have hL : L < (Q + 1) * (q + 1) :=
      (Nat.div_lt_iff_lt_mul (by omega : 0 < q + 1)).mp (Nat.lt_succ_self Q)
    have hprod : H ^ 4 * r < (9 * (Q + 1)) * r := by
      exact hH.trans_lt (hL.trans_le (by nlinarith [Nat.mul_le_mul_left (Q + 1) hD]))
    have hcancel : H ^ 4 < 9 * (Q + 1) := Nat.lt_of_mul_lt_mul_right hprod
    have hfinal : H ^ 4 ≤ (2 * (S + 1)) ^ 4 := by
      rw [mul_pow]
      norm_num
      nlinarith [pow_nonneg (Nat.zero_le (S + 1)) 4]
    exact (Nat.pow_left_strictMono (by decide : 4 ≠ 0)).le_iff_le.mp hfinal
  · let s := q - 4 * r
    have hs : 4 ≤ s := by dsimp [s]; omega
    have heq : q = 4 * r + s := by dsimp [s]; omega
    have hqs : q + 1 ≤ 2 * s := by omega
    have hp := nat_linear_le_two_pow hs
    have hb : 1 ≤ 2 ^ (4 * r) := Nat.one_le_pow _ _ (by omega)
    have hscaled := Nat.mul_le_mul_left (2 ^ (4 * r)) hp
    have hscaledq := Nat.mul_le_mul_left (2 ^ (4 * r)) hqs
    have hqpow : (q + 1) * 2 ^ (4 * r) + 2 ≤ 2 ^ q := by
      rw [heq, pow_add]
      nlinarith
    have hpow : 2 ^ q ≤ L + 2 := Nat.pow_log_le_self 2 (by omega)
    have hQ : 2 ^ (4 * r) ≤ Q := by
      apply (Nat.le_div_iff_mul_le (by omega : 0 < q + 1)).mpr
      nlinarith
    have hS : 2 ^ r ≤ S := by
      apply (Nat.le_nthRoot_iff (by decide : 4 ≠ 0)).mpr
      simpa only [← pow_mul, Nat.mul_comm] using hQ
    have hHpow : H + 2 < 2 ^ (r + 1) := Nat.lt_pow_succ_log_self (by decide : 1 < 2) (H + 2)
    rw [pow_succ] at hHpow
    nlinarith

/-- An explicit upper bound of the same fourth-root/logarithm order as the certified lower horizon. -/
theorem trainingHorizon_explicit_upper (act dact dl : ℝ → ℝ) (η : ℝ) {n : ℕ}
    (hn : trainingWidthBudget act dact dl 2 η 0 ≤ n) :
    trainingHorizon act dact dl 2 (fun _ => η) n ≤
      2 * (Nat.nthRoot 4 (Nat.log 2 (Nat.log 2 n) /
        (Nat.log 2 (Nat.log 2 (Nat.log 2 n) + 2) + 1)) + 1) :=
  fourth_log_upper_inverse (trainingHorizon_fourth_log_bound act dact dl η hn)

/-- The upper inverse differs from the lower inverse by only a constant factor and an offset. -/
theorem fourth_log_upper_compare {C H n : ℕ} (hC : 1 ≤ C)
    (hH : H ^ 4 * Nat.log 2 (H + 2) ≤ Nat.log 2 (Nat.log 2 n)) :
    H ≤ 2 * C * (quarticLogHorizon C n + 2) + 2 := by
  let L := Nat.log 2 (Nat.log 2 n)
  let d := Nat.log 2 (L + 2) + 1
  let Q := L / d
  let QC := L / (C * d)
  let S := Nat.nthRoot 4 Q
  let SC := Nat.nthRoot 4 QC
  have hquot : Q / C = QC := by
    dsimp only [Q, QC]
    rw [Nat.div_div_eq_div_mul, Nat.mul_comm d C]
  have hQ : Q ≤ C * (QC + 1) := by
    have h := (Nat.div_lt_iff_lt_mul (by omega : 0 < C)).mp (Nat.lt_succ_self (Q / C))
    rw [hquot] at h
    nlinarith
  have hroot : QC + 1 ≤ (SC + 1) ^ 4 := Nat.lt_pow_nthRoot_add_one (by decide : 4 ≠ 0) QC
  have hCpow : C ≤ C ^ 4 := Nat.le_self_pow (by decide : 4 ≠ 0) C
  have hQpow : Q ≤ (C * (SC + 1)) ^ 4 := by
    rw [mul_pow]
    exact hQ.trans ((Nat.mul_le_mul_left C hroot).trans (Nat.mul_le_mul_right _ hCpow))
  have hS : S ≤ C * (SC + 1) :=
    (Nat.pow_left_strictMono (by decide : 4 ≠ 0)).le_iff_le.mp
      ((Nat.pow_nthRoot_le (Or.inl (by decide : 4 ≠ 0))).trans hQpow)
  have hupper : H ≤ 2 * (S + 1) := fourth_log_upper_inverse hH
  have hSC : SC + 1 ≤ quarticLogHorizon C n + 2 := by
    dsimp only [SC, QC, d, L, quarticLogHorizon]
    omega
  nlinarith [Nat.mul_le_mul_left C hSC]

/-- Once the elementary lower horizon is positive, the actual horizon is within a constant factor. -/
theorem trainingHorizon_compare_lower (act dact dl : ℝ → ℝ) (η : ℝ) {C n : ℕ}
    (hC : 1 ≤ C) (hn : trainingWidthBudget act dact dl 2 η 0 ≤ n)
    (hh : 1 ≤ quarticLogHorizon C n) :
    trainingHorizon act dact dl 2 (fun _ => η) n ≤ 8 * C * quarticLogHorizon C n := by
  have h := fourth_log_upper_compare hC (trainingHorizon_fourth_log_bound act dact dl η hn)
  nlinarith [Nat.mul_le_mul hC hh]

#print axioms fourth_log_upper_compare
#print axioms trainingHorizon_compare_lower
#print axioms fourth_log_upper_inverse
#print axioms trainingHorizon_explicit_upper
#print axioms quarticLogHorizon_budget_le
#print axioms quarticLogHorizon_le_findGreatest
#print axioms quarticLogHorizon_tendsto

end TensorEngine.LongTraining
