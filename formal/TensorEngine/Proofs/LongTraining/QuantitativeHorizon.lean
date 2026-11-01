/- A numerical, elementary, two-sided horizon bound for the actual Gaussian
   tanh/logistic training certificate at the constant learning rate η = 1. -/
import TensorEngine.Proofs.LongTraining.BudgetElementary
import TensorEngine.Proofs.LongTraining.HorizonInverse
import TensorEngine.Proofs.LongTraining.PivotUnitFloor
import TensorEngine.Proofs.LongTraining.RatePrefix

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.LongTraining

open RatesGen Programs Programs.GenX

/-- The numerical constant obtained by combining the quantitative pivot floor
with the elementary bounds on every stage of the rate certificate. -/
def tanhLogisticHorizonConstant : ℕ := 504096

/-- An elementary horizon for constant-rate Gaussian tanh/logistic training.
Its order is (log log n / log log log n)^(1/4). -/
def tanhLogisticExplicitHorizon (n : ℕ) : ℕ :=
  quarticLogHorizon tanhLogisticHorizonConstant n

/-- A numerical upper bound on the actual width budget: the right side contains
no unknown pivots, rate constants, integrals, or recursively defined budgets. -/
theorem tanh_logistic_unit_width_budget_upper (T : ℕ) :
    trainingWidthBudget Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 1 T ≤
      2 ^ (2 ^ (504096 * (T + 1) ^ 4 * (Nat.log 2 (T + 2) + 1))) := by
  exact trainingWidthBudget_quartic_log_upper Real.tanh (fun x => 1 - Real.tanh x ^ 2)
    dlogistic (c := 500000) T (tanh_unit_inverse_pivot_double_exp T)

/-- The elementary lower horizon diverges by its explicit logarithm/root formula. -/
theorem tanh_logistic_unit_explicit_horizon_tendsto :
    Tendsto tanhLogisticExplicitHorizon atTop atTop :=
  quarticLogHorizon_tendsto (by decide : 1 ≤ tanhLogisticHorizonConstant)

/-- The actual Gaussian certificate reaches at least the displayed elementary horizon. -/
theorem tanh_logistic_unit_horizon_lower (n : ℕ) :
    tanhLogisticExplicitHorizon n ≤
      trainingHorizon Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 (fun _ => 1) n := by
  exact quarticLogHorizon_le_findGreatest
    (trainingWidthBudget Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 1)
    (by decide : 1 ≤ tanhLogisticHorizonConstant) tanh_logistic_unit_width_budget_upper n

/-- A matching upper bound for the same certificate horizon. This concerns the
conservatism of the certificate, and does not assert failure of network convergence later. -/
theorem tanh_logistic_unit_horizon_upper :
    ∀ᶠ n in atTop,
      trainingHorizon Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 (fun _ => 1) n ≤
        4032768 * tanhLogisticExplicitHorizon n := by
  have hh := (tendsto_atTop.1 tanh_logistic_unit_explicit_horizon_tendsto) 1
  filter_upwards [eventually_ge_atTop
    (trainingWidthBudget Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 1 0), hh] with n hn hh
  exact trainingHorizon_compare_lower Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 1
    (by decide : 1 ≤ tanhLogisticHorizonConstant) hn hh

/-- Two-sided elementary bounds for the actual inverse-budget horizon. -/
theorem tanh_logistic_unit_horizon_sandwich :
    Tendsto tanhLogisticExplicitHorizon atTop atTop ∧
      ∀ᶠ n in atTop,
        tanhLogisticExplicitHorizon n ≤
            trainingHorizon Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 (fun _ => 1) n ∧
          trainingHorizon Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 (fun _ => 1) n ≤
            4032768 * tanhLogisticExplicitHorizon n := by
  refine ⟨tanh_logistic_unit_explicit_horizon_tendsto, ?_⟩
  filter_upwards [tanh_logistic_unit_horizon_upper] with n hn
  exact ⟨tanh_logistic_unit_horizon_lower n, hn⟩

/-- The explicit logarithm/root horizon itself satisfies the actual width budget,
once it is positive. -/
theorem tanh_logistic_unit_explicit_budget {n : ℕ}
    (hn : 1 ≤ tanhLogisticExplicitHorizon n) :
    trainingWidthBudget Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 1
      (tanhLogisticExplicitHorizon n) ≤ n := by
  exact quarticLogHorizon_budget_le
    (trainingWidthBudget Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 1)
    (by decide : 1 ≤ tanhLogisticHorizonConstant) tanh_logistic_unit_width_budget_upper hn

/-- A numerical finite-width guarantee for every executed training time through
the elementary horizon, against one canonical infinite limit path at η=1. -/
theorem tanh_logistic_unit_explicit_uniform {n : ℕ}
    (hn : 1 ≤ tanhLogisticExplicitHorizon n) :
    let h := tanhLogisticExplicitHorizon n
    matsLaw (tK h + 1) n {Ws | ∃ t ≤ h, 1 / ((h : ℝ) + 1) ≤
      |executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 1 h n t Ws
        - limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 1 t t|}
      ≤ ENNReal.ofReal (1 / ((h : ℝ) + 1)) := by
  intro h
  refine (measure_mono ?_).trans
    (tanh_logistic_uniform_budget (by norm_num : (1 : ℝ) ≠ 0) h
      (tanh_logistic_unit_explicit_budget hn))
  rintro Ws ⟨t, ht, he⟩
  refine ⟨t, ht, ?_⟩
  rwa [tanh_logistic_limitOutput_prefix (by norm_num : (1 : ℝ) ≠ 0) ht]

/-- Uniform convergence in probability of the actual Gaussian tanh/logistic MLP
at constant learning rate one through an explicit diverging horizon. The same
canonical limit output at time t is used at every width. -/
theorem tanh_logistic_unit_explicit_horizon_path :
    Tendsto tanhLogisticExplicitHorizon atTop atTop ∧ ∀ ε > 0,
      Tendsto (fun n => matsLaw (tK (tanhLogisticExplicitHorizon n) + 1) n
        {Ws | ∃ t ≤ tanhLogisticExplicitHorizon n, ε ≤
          |executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 1
              (tanhLogisticExplicitHorizon n) n t Ws
            - limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 1 t t|}) atTop (𝓝 0) := by
  have hh := tanh_logistic_unit_explicit_horizon_tendsto
  refine ⟨hh, fun ε hε => ?_⟩
  have hR : Tendsto (fun n => 1 / ((tanhLogisticExplicitHorizon n : ℝ) + 1)) atTop (𝓝 0) := by
    simpa only [one_div, Function.comp_def] using tendsto_inv_atTop_zero.comp
      ((tendsto_natCast_atTop_atTop.comp hh).atTop_add tendsto_const_nhds)
  have hR' : Tendsto (fun n => ENNReal.ofReal (1 / ((tanhLogisticExplicitHorizon n : ℝ) + 1)))
      atTop (𝓝 0) := by
    simpa only [ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal hR
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hR'
    (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [(tendsto_atTop.1 hh) 1, hR.eventually_le_const hε] with n hn hεn
  refine (measure_mono ?_).trans (tanh_logistic_unit_explicit_uniform hn)
  rintro Ws ⟨t, ht, he⟩
  exact ⟨t, ht, hεn.trans he⟩

#print axioms tanh_logistic_unit_width_budget_upper
#print axioms tanh_logistic_unit_explicit_horizon_tendsto
#print axioms tanh_logistic_unit_horizon_lower
#print axioms tanh_logistic_unit_horizon_upper
#print axioms tanh_logistic_unit_horizon_sandwich
#print axioms tanh_logistic_unit_explicit_uniform
#print axioms tanh_logistic_unit_explicit_horizon_path

end TensorEngine.LongTraining
