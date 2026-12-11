-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Envelope
import Mathlib.Topology.Algebra.Module.FiniteDimension
import Mathlib.Topology.Algebra.Order.Archimedean

open Finset MeasureTheory
open scoped Topology

noncomputable section

namespace TensorEngine.BorelFeedback

/-- A finite column family viewed as a linear map on its coefficients. -/
def spanSum {I : Type*} [Fintype I] {n : ℕ} (x : I → Row n) : (I → ℝ) →ₗ[ℝ] Row n where
  toFun c := ∑ i, c i • x i
  map_add' a b := by simp [Pi.add_apply, add_smul, Finset.sum_add_distrib]
  map_smul' r a := by simp [Pi.smul_apply, smul_smul, Finset.smul_sum]

/-- Finite-dimensional span membership is equivalent to arbitrary rational accuracy. -/
lemma mem_spanSum_range_iff_rat {I : Type*} [Fintype I] {n : ℕ} {x : I → Row n} {v : Row n} :
    v ∈ LinearMap.range (spanSum x) ↔
      ∀ m : ℕ, ∃ c : I → ℚ, ‖(∑ i, (c i : ℝ) • x i) - v‖ < 1 / ((m : ℝ) + 1) := by
  let L := spanSum x
  let g (c : I → ℚ) : I → ℝ := fun i => c i
  have hd : DenseRange g := DenseRange.piMap (fun _ => Rat.denseRange_cast (𝕜 := ℝ))
  have hClosed : IsClosed ((L.range : Submodule ℝ (Row n)) : Set (Row n)) :=
    L.range.closed_of_finiteDimensional
  change v ∈ L.range ↔ _
  constructor
  · rintro ⟨a, rfl⟩ m
    have hε : (0 : ℝ) < 1 / ((m : ℝ) + 1) := by positivity
    let U : Set (I → ℝ) := L ⁻¹' Metric.ball (L a) (1 / ((m : ℝ) + 1))
    have hOpen : IsOpen U := Metric.isOpen_ball.preimage L.continuous_of_finiteDimensional
    have ha : a ∈ U := Metric.mem_ball_self hε
    obtain ⟨b, hb⟩ := hd.exists_mem_open hOpen ⟨a, ha⟩
    have hb' : dist (L (g b)) (L a) < 1 / ((m : ℝ) + 1) := Metric.mem_ball.1 hb
    refine ⟨b, ?_⟩
    simpa only [dist_eq_norm, L, g, spanSum, LinearMap.coe_mk, AddHom.coe_mk] using hb'
  · intro h
    change v ∈ (L.range : Set (Row n))
    rw [← hClosed.closure_eq]
    refine Metric.mem_closure_iff.2 fun ε hε => ?_
    obtain ⟨m, hm⟩ := exists_nat_one_div_lt hε
    obtain ⟨b, hb⟩ := h m
    refine ⟨L (g b), ⟨_, rfl⟩, ?_⟩
    rw [dist_comm, dist_eq_norm]
    exact hb.trans hm

/-- The event that a measurable vector belongs to the span of a finite measurable family is Borel. -/
lemma measurableSet_mem_spanSum_range {Ω I : Type*} [MeasurableSpace Ω] [Fintype I]
    {n : ℕ} {x : I → Ω → Row n} {v : Ω → Row n}
    (hx : ∀ i, Measurable (x i)) (hv : Measurable v) :
    MeasurableSet {ω | v ω ∈ LinearMap.range (spanSum fun i => x i ω)} := by
  classical
  have he : {ω | v ω ∈ LinearMap.range (spanSum fun i => x i ω)} =
      ⋂ m : ℕ, ⋃ c : I → ℚ, {ω | ‖(∑ i, (c i : ℝ) • x i ω) - v ω‖ < 1 / ((m : ℝ) + 1)} := by
    ext ω
    simp only [Set.mem_ofPred_eq, Set.mem_iInter, Set.mem_iUnion, mem_spanSum_range_iff_rat]
  rw [he]
  refine MeasurableSet.iInter fun m => MeasurableSet.iUnion fun c => ?_
  have hsum : Measurable (fun ω => ∑ i, (c i : ℝ) • x i ω) :=
    Finset.measurable_sum _ fun i _ => (measurable_const (a := (c i : ℝ))).smul (hx i)
  exact measurableSet_lt (hsum.sub hv).norm measurable_const

end TensorEngine.BorelFeedback
