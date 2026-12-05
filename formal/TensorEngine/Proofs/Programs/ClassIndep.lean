/- Linear images of a standard Gaussian row that read only the coordinates of their own class are independent across
   classes (TP3 ZHat [N:124]): Yang's Ẑ in `GenX.zHat_indep` and `Measurable.indepFun_zHat`. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.GaussPi

open Finset MeasureTheory ProbabilityTheory

namespace TensorEngine.Programs

/-- **Class-supported linear images of N(0, I_K) are independent across classes.** -/
theorem indepFun_class_linear {N K : ℕ} (c : ℕ → Fin N) (A : ℕ → ℕ → ℝ) (hA : ∀ j s, c s ≠ c j → A j s = 0)
    (w : Fin N) :
    IndepFun (fun ξ (j : Fin K) => if c j = w then ∑ s : Fin K, A j s * ξ s else 0)
      (fun ξ (j : Fin K) => if c j = w then 0 else ∑ s : Fin K, A j s * ξ s) (stdPi K) := by
  classical
  set S : Finset (Fin K) := univ.filter fun s => c s = w
  set T : Finset (Fin K) := univ.filter fun s => c s ≠ w
  have hST : Disjoint S T := disjoint_filter.2 fun s _ h1 h2 => h2 h1
  have hI : iIndepFun (fun i (ξ : Fin K → ℝ) => ξ i) (stdPi K) := iIndepFun_pi (X := fun _ x => x) fun _ =>
    aemeasurable_id
  -- row j reads only the coordinates of its class
  have hsub (P : Fin K → Prop) [DecidablePred P] (j : Fin K) (ξ : Fin K → ℝ) (hP : ∀ s : Fin K, c s = c j → P s) :
      ∑ s : Fin K, A j s * ξ s = ∑ s : (univ.filter P : Finset (Fin K)), A j s * ξ s := by
    rw [sum_coe_sort (univ.filter P) (fun s => A j s * ξ s), sum_filter]
    refine sum_congr rfl fun s _ => ?_
    by_cases hs : P s
    · rw [ite_eq_left hs]
    · rw [ite_eq_right hs, hA j s (fun h => hs (hP s h)), zero_mul]
  have e1 : (fun (ξ : Fin K → ℝ) (j : Fin K) => if c j = w then ∑ s : Fin K, A j s * ξ s else 0)
      = (fun (y : S → ℝ) (j : Fin K) => if c j = w then ∑ s : S, A j s * y s else 0) ∘
        fun (ξ : Fin K → ℝ) (i : S) => ξ i := by
    funext ξ j
    simp only [Function.comp_apply]
    split_ifs with hj
    · exact hsub _ j ξ fun s hs => hs.trans hj
    · rfl
  have e2 : (fun (ξ : Fin K → ℝ) (j : Fin K) => if c j = w then 0 else ∑ s : Fin K, A j s * ξ s)
      = (fun (y : T → ℝ) (j : Fin K) => if c j = w then 0 else ∑ s : T, A j s * y s) ∘
        fun (ξ : Fin K → ℝ) (i : T) => ξ i := by
    funext ξ j
    simp only [Function.comp_apply]
    split_ifs with hj
    · rfl
    · exact hsub _ j ξ fun s hs => hs.trans_ne hj
  rw [e1, e2]
  exact (hI.indepFun_finset S T hST fun i => measurable_pi_apply i).comp
    (measurable_pi_iff.2 fun j => Measurable.ite (MeasurableSet.const _) (by fun_prop) measurable_const)
    (measurable_pi_iff.2 fun j => Measurable.ite (MeasurableSet.const _) measurable_const (by fun_prop))

end TensorEngine.Programs
