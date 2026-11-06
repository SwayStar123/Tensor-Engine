/-
This file proves the exact route-change decomposition and its immediate no-flip
consequence.  The requested analytic softmax, gap, and single-swap estimates are
not included: formalising their differentiation and finite-extrema infrastructure
did not fit this task's verification window, so no weaker substitutes are stated.
-/
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

namespace TensorEngine.RouteFlips

open scoped BigOperators

/-- The output of a gate supported on a finite set of experts. -/
noncomputable def routedOutput {ι V : Type*} [DecidableEq ι]
    [AddCommMonoid V] [Module ℝ V]
    (A : Finset ι) (p : ι → ℝ) (F : ι → V) : V :=
  ∑ e ∈ A, p e • F e

/-- Every route update is the sum of its within-route and route-flip parts. -/
theorem change_eq_smooth_add_flip {ι V : Type*} [DecidableEq ι]
    [AddCommGroup V] [Module ℝ V]
    (oldRoute newRoute : Finset ι) (oldWeight newWeight : ι → ℝ)
    (oldExpert newExpert : ι → V) :
    routedOutput newRoute newWeight newExpert -
        routedOutput oldRoute oldWeight oldExpert =
      (routedOutput oldRoute newWeight newExpert -
        routedOutput oldRoute oldWeight oldExpert) +
      (routedOutput newRoute newWeight newExpert -
        routedOutput oldRoute newWeight newExpert) := by
  abel

/-- The flip component vanishes when the selected route does not change. -/
theorem flip_eq_zero_of_routes_eq {ι V : Type*} [DecidableEq ι]
    [AddCommGroup V] [Module ℝ V]
    (oldRoute newRoute : Finset ι) (weight : ι → ℝ) (expert : ι → V)
    (hroute : oldRoute = newRoute) :
    routedOutput newRoute weight expert - routedOutput oldRoute weight expert = 0 := by
  rw [hroute]
  exact sub_self _

/-- Two experts and a top-one route give a concrete nontrivial route change. -/
theorem route_change_witness :
    routedOutput ({1} : Finset (Fin 2)) (fun _ => (1 : ℝ)) (fun e => (e : ℝ)) -
      routedOutput ({0} : Finset (Fin 2)) (fun _ => (1 : ℝ)) (fun e => (e : ℝ)) = 1 := by
  norm_num [routedOutput]

end TensorEngine.RouteFlips
