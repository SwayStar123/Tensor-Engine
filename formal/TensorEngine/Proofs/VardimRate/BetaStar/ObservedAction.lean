-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Conditioning

open Finset MeasureTheory
open scoped Matrix InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Queries

variable {M I : Type} [DecidableEq M] [Fintype I] [DecidableEq I] (Q : Queries M)

/-- Columns of Gram–Schmidt orthogonalization depend only on the input prefix. -/
theorem units_congr (h h' : ℕ → Vec I) {k : ℕ} (hh : ∀ s < k, h s = h' s) :
    Q.units h k = Q.units h' k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have he := ih (fun s hs => hh s (hs.trans (Nat.lt_succ_self k)))
    simp only [units, he, hh k (Nat.lt_succ_self k)]

/-- The j-th direction is a function of the inputs through j. -/
theorem unit_congr (h h' : ℕ → Vec I) {j : ℕ} (hh : ∀ s ≤ j, h s = h' s) :
    Q.unit h j = Q.unit h' j :=
  congrArg (fun v : List (Vec I) => v.getLastD 0) (Q.units_congr h h' fun s hs =>
    hh s (Nat.le_of_lt_succ hs))

theorem measurable_project {Ω : Type*} [MeasurableSpace Ω] {S : Finset ℕ}
    {u : Ω → ℕ → Vec I} {v : Ω → Vec I}
    (hu : ∀ j ∈ S, Measurable fun x => u x j) (hv : Measurable v) :
    Measurable fun x => project S (u x) (v x) := by
  unfold project
  refine measurable_sum _ fun j hj => ?_
  have hc : Continuous fun p : Vec I × Vec I => ⟪p.1,p.2⟫_ℝ :=
    continuous_fst.inner continuous_snd
  exact (hc.measurable.comp ((hu j hj).prodMk hv)).smul (hu j hj)

/-- Gram–Schmidt with zero on the singular branch is a Borel operation. -/
theorem measurable_unit {Ω : Type*} [MeasurableSpace Ω] (h : Ω → ℕ → Vec I)
    (hh : ∀ j, Measurable fun x => h x j) (t : ℕ) :
    Measurable fun x => Q.unit (h x) t := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    let v (x : Ω) := h x t - project (Q.prev t false) (Q.unit (h x)) (h x t)
    have hv : Measurable v := (hh t).sub (measurable_project (fun j hj => ih j (Q.mem_prev_same.mp hj).1) (hh t))
    have hvI : Measurable (fun x => ‖v x‖⁻¹) := hv.norm.inv
    have hvS : Measurable (fun x => ‖v x‖⁻¹ • v x) := hvI.smul hv
    simpa only [Q.unit_eq_normalize,v] using hvS

/-- Recover the matrix applied to a normalized direction using only its earlier outputs. -/
def observedUnit (h y : ℕ → Vec I) (t : ℕ) : Vec I :=
  ‖h t - project (Q.prev t false) (Q.unit h) (h t)‖⁻¹ •
    (y t - ∑ s ∈ Q.prev t false,
      ⟪Q.unit h s, h t⟫_ℝ • (if hs : s < t then observedUnit h y s else 0))
termination_by t
decreasing_by assumption

/-- Matrix-vector maps commute with real linear combinations also in Euclidean coordinates. -/
def mvLinear (A : Matrix I I ℝ) : Vec I →ₗ[ℝ] Vec I :=
  (WithLp.linearEquiv 2 ℝ (I → ℝ)).symm.toLinearMap ∘ₗ
    Matrix.toLin' A ∘ₗ (WithLp.linearEquiv 2 ℝ (I → ℝ)).toLinearMap

theorem mvLinear_apply (A : Matrix I I ℝ) (v : Vec I) : mvLinear A v = mv A v := rfl

theorem observedUnit_correct (A : M → Matrix I I ℝ) (h : ℕ → Vec I) (t : ℕ) :
    Q.observedUnit h (fun s => mv (Q.orient A s) (h s)) t =
      mv (Q.orient A t) (Q.unit h t) := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    rw [observedUnit, Q.unit_eq_normalize]
    simp only [← mvLinear_apply, map_smul, map_sub, project, map_sum]
    congr 2
    refine sum_congr rfl fun s hs => ?_
    obtain ⟨hlt,hkey,htr⟩ := Q.mem_prev_same.mp hs
    simp only [dite_eq_left hlt,mvLinear_apply]
    rw [ih s hlt]
    simp only [orient,hkey,htr]

/-- The recovered matrix action is measurable in the input and output histories. -/
theorem measurable_observedUnit {Ω : Type*} [MeasurableSpace Ω] (h y : Ω → ℕ → Vec I)
    (hh : ∀ j, Measurable fun x => h x j) (hy : ∀ j, Measurable fun x => y x j) (t : ℕ) :
    Measurable fun x => Q.observedUnit (h x) (y x) t := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    let v (x : Ω) := h x t-project (Q.prev t false) (Q.unit (h x)) (h x t)
    let b (x : Ω) := y x t - ∑ s ∈ Q.prev t false,
      ⟪Q.unit (h x) s,h x t⟫_ℝ • (if hs : s < t then Q.observedUnit (h x) (y x) s else 0)
    have he : (fun x => Q.observedUnit (h x) (y x) t) = fun x => ‖v x‖⁻¹ • b x := by
      funext x
      conv_lhs => rw [observedUnit]
    have hv : Measurable v := (hh t).sub (measurable_project (fun s _ => Q.measurable_unit h hh s) (hh t))
    have hb : Measurable b := by
      refine (hy t).sub (measurable_sum _ fun s hs => ?_)
      have hst := (Q.mem_prev_same.mp hs).1
      simp only [dite_eq_left hst]
      have hc : Continuous fun p : Vec I × Vec I => ⟪p.1,p.2⟫_ℝ :=
        continuous_fst.inner continuous_snd
      exact (hc.measurable.comp ((Q.measurable_unit h hh s).prodMk (hh t))).smul (ih s hst)
    rw [he]
    exact hv.norm.inv.smul hb

theorem observedUnit_congr (h h' y y' : ℕ → Vec I) (t : ℕ)
    (hh : ∀ s ≤ t, h s = h' s) (hy : ∀ s ≤ t, y s = y' s) :
    Q.observedUnit h y t = Q.observedUnit h' y' t := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    have hu (s : ℕ) (hs : s ≤ t) : Q.unit h s = Q.unit h' s :=
      Q.unit_congr h h' (fun r hr => hh r (hr.trans hs))
    have hproj : project (Q.prev t false) (Q.unit h) (h t) =
        project (Q.prev t false) (Q.unit h') (h' t) := by
      unfold project
      refine sum_congr rfl fun s hs => ?_
      rw [hu s (Q.mem_prev_same.mp hs).1.le, hh t le_rfl]
    rw [observedUnit, observedUnit, hproj, hh t le_rfl, hy t le_rfl]
    congr 2
    refine sum_congr rfl fun s hs => ?_
    have hst := (Q.mem_prev_same.mp hs).1
    rw [hu s hst.le,dite_eq_left hst,dite_eq_left hst,
      ih s hst (fun r hr => hh r (hr.trans hst.le)) (fun r hr => hy r (hr.trans hst.le))]

/-- Reconstruct the innovation from padded execution inputs, outputs, and observed auxiliary rows. -/
def observedInnovation (h y ξ : ℕ → Vec I) (t : ℕ) : Vec I :=
  if Q.unit h t = 0 then ξ t else
    let x := Real.sqrt (Q.width (Q.key t)) • Q.observedUnit h y t
    x - project (Q.prev t true) (Q.unit h) x + project (Q.prev t true) (Q.unit h) (ξ t)

theorem observedInnovation_correct (A : M → Matrix I I ℝ) (h ξ : ℕ → Vec I) (t : ℕ) :
    Q.observedInnovation h (fun s => mv (Q.orient A s) (h s)) ξ t = Q.innovation A h ξ t := by
  simp only [observedInnovation, innovation, Q.observedUnit_correct]

theorem observedInnovation_congr (h h' y y' ξ ξ' : ℕ → Vec I) (t : ℕ)
    (hh : ∀ s ≤ t, h s = h' s) (hy : ∀ s ≤ t, y s = y' s) (hξ : ξ t = ξ' t) :
    Q.observedInnovation h y ξ t = Q.observedInnovation h' y' ξ' t := by
  have hu := Q.unit_congr h h' hh
  have hp (v : Vec I) : project (Q.prev t true) (Q.unit h) v =
      project (Q.prev t true) (Q.unit h') v := by
    unfold project
    refine sum_congr rfl fun s hs => ?_
    have hst := mem_range.mp (mem_filter.mp hs).1
    rw [Q.unit_congr h h' (fun r hr => hh r (hr.trans hst.le))]
  simp only [observedInnovation, hu,hξ,Q.observedUnit_congr h h' y y' t hh hy,hp]

theorem measurable_observedInnovation {Ω : Type*} [MeasurableSpace Ω] (h y ξ : Ω → ℕ → Vec I)
    (hh : ∀ j, Measurable fun x => h x j) (hy : ∀ j, Measurable fun x => y x j)
    (hξ : ∀ j, Measurable fun x => ξ x j) (t : ℕ) :
    Measurable fun x => Q.observedInnovation (h x) (y x) (ξ x) t := by
  let a (x : Ω) := Real.sqrt (Q.width (Q.key t)) • Q.observedUnit (h x) (y x) t
  have ha : Measurable a := by
    have hd : Measurable (fun (_ : Ω) => Real.sqrt (Q.width (Q.key t))) := measurable_const
    exact hd.smul (Q.measurable_observedUnit h y hh hy t)
  have hproj {f : Ω → Vec I} (hf : Measurable f) :
      Measurable fun x => project (Q.prev t true) (Q.unit (h x)) (f x) :=
    measurable_project (fun s _ => Q.measurable_unit h hh s) hf
  exact Measurable.ite (measurableSet_eq_fun (Q.measurable_unit h hh t) measurable_const)
    (hξ t) ((ha.sub (hproj ha)).add (hproj (hξ t)))

end TensorEngine.VardimReal.BetaStar.Queries
