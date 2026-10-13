/- Non-vacuity witness, part 4: the witness network's forward values as formulas, which coordinates they depend on, and
   the independences / integrability the forward claims read. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.WitnessNet2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp Claims TensorEngine.Rules

theorem y1_eq (N : ℝ) (ω : Om N) (j : Fin (n1 N)) : net.y1 N ω j = ∑ k : Fin (d0 N), ω (Sum.inl (j, k)) := by
  simp [Mlp2Net.y1, LinLayer.out, linRV, Ops.linear_apply, net, lay1, LinLayer.W0', Z1]

theorem z1_eq (N : ℝ) (ω : Om N) (j : Fin (n1 N)) : net.z1 N ω j = net.y1 N ω j := by
  simp [Mlp2Net.z1, Mlp2Net.biasOut, Ops.biasAdd, net]

theorem h1_eq (N : ℝ) (ω : Om N) (j : Fin (n1 N)) : net.h1 N ω j = max (net.y1 N ω j) 0 := by
  simp [Mlp2Net.h1, Mlp2Net.reluOut, actFn, Ops.relu, z1_eq]

theorem y2_eq (N : ℝ) (ω : Om N) (j : Fin (n2 N)) :
    net.y2 N ω j = ∑ k : Fin (n1 N), N ^ (-(1 / 2 : ℝ)) * ω (Sum.inr (Sum.inl (j, k))) * net.h1 N ω k := by
  simp [Mlp2Net.y2, LinLayer.out, linRV, Ops.linear_apply, net, lay2, LinLayer.W0', Z2]

theorem z2_eq (N : ℝ) (ω : Om N) (j : Fin (n2 N)) : net.z2 N ω j = net.y2 N ω j := by
  simp [Mlp2Net.z2, Mlp2Net.biasOut, Ops.biasAdd, net]

theorem h2_eq (N : ℝ) (ω : Om N) (j : Fin (n2 N)) : net.h2 N ω j = max (net.y2 N ω j) 0 := by
  simp [Mlp2Net.h2, Mlp2Net.reluOut, actFn, Ops.relu, z2_eq]

theorem y3_eq (N : ℝ) (ω : Om N) (j : Fin (n3 N)) :
    net.y3 N ω j = ∑ k : Fin (n2 N), N ^ (-1 : ℝ) * ω (Sum.inr (Sum.inr (j, k))) * net.h2 N ω k := by
  simp [Mlp2Net.y3, LinLayer.out, linRV, Ops.linear_apply, net, lay3, LinLayer.W0', Z3]

/-! ### which coordinates -/

noncomputable def T1 (N : ℝ) : Finset (Idx N) := Finset.univ.image fun q : Fin (n1 N) × Fin (d0 N) => (Sum.inl q : Idx N)
noncomputable def T2 (N : ℝ) : Finset (Idx N) :=
  T1 N ∪ Finset.univ.image fun q : Fin (n2 N) × Fin (n1 N) => (Sum.inr (Sum.inl q) : Idx N)
noncomputable def S2 (N : ℝ) (i : Fin (n2 N)) : Finset (Idx N) :=
  Finset.univ.image fun j : Fin (n1 N) => (Sum.inr (Sum.inl (i, j)) : Idx N)
noncomputable def S3 (N : ℝ) (i : Fin (n3 N)) : Finset (Idx N) :=
  Finset.univ.image fun j : Fin (n2 N) => (Sum.inr (Sum.inr (i, j)) : Idx N)

theorem disjoint_S2_T1 (N : ℝ) (i : Fin (n2 N)) : Disjoint (S2 N i) (T1 N) := by
  rw [Finset.disjoint_left]
  intro x hx hx'
  simp only [S2, T1, Finset.mem_image, Finset.mem_univ, true_and] at hx hx'
  obtain ⟨j, rfl⟩ := hx
  obtain ⟨q, hq⟩ := hx'
  cases hq

theorem disjoint_S3_T2 (N : ℝ) (i : Fin (n3 N)) : Disjoint (S3 N i) (T2 N) := by
  rw [Finset.disjoint_left]
  intro x hx hx'
  simp only [S3, T2, T1, Finset.mem_union, Finset.mem_image, Finset.mem_univ, true_and] at hx hx'
  obtain ⟨j, rfl⟩ := hx
  rcases hx' with ⟨q, hq⟩ | ⟨q, hq⟩ <;> cases hq

theorem dep_h1 (N : ℝ) (a a' : Om N) (h : ∀ s ∈ T1 N, a s = a' s) : net.h1 N a = net.h1 N a' := by
  funext j
  rw [h1_eq, h1_eq, y1_eq, y1_eq]
  have : ∑ k : Fin (d0 N), a (Sum.inl (j, k)) = ∑ k : Fin (d0 N), a' (Sum.inl (j, k)) :=
    Finset.sum_congr rfl fun k _ => h _ (by simp [T1])
  rw [this]

theorem dep_h2 (N : ℝ) (a a' : Om N) (h : ∀ s ∈ T2 N, a s = a' s) : net.h2 N a = net.h2 N a' := by
  have h1 : net.h1 N a = net.h1 N a' := dep_h1 N a a' fun s hs => h s (by simp [T2, hs])
  funext j
  rw [h2_eq, h2_eq, y2_eq, y2_eq, h1]
  have : ∑ k : Fin (n1 N), N ^ (-(1 / 2 : ℝ)) * a (Sum.inr (Sum.inl (j, k))) * net.h1 N a' k
      = ∑ k : Fin (n1 N), N ^ (-(1 / 2 : ℝ)) * a' (Sum.inr (Sum.inl (j, k))) * net.h1 N a' k :=
    Finset.sum_congr rfl fun k _ => by rw [h _ (by simp [T2])]
  rw [this]

theorem measurable_h1 (N : ℝ) : Measurable fun ω : Om N => net.h1 N ω := by
  have : (fun ω : Om N => net.h1 N ω) = fun ω j => max (∑ k : Fin (d0 N), ω (Sum.inl (j, k))) 0 := by
    funext ω j; rw [h1_eq, y1_eq]
  rw [this]
  refine measurable_pi_iff.2 fun j => ?_
  exact (Finset.measurable_sum _ fun k _ =>
    (show Measurable fun ω : Om N => ω (Sum.inl (j, k)) from measurable_pi_apply _)).max measurable_const

theorem measurable_h2 (N : ℝ) : Measurable fun ω : Om N => net.h2 N ω := by
  have : (fun ω : Om N => net.h2 N ω) = fun ω j =>
      max (∑ k : Fin (n1 N), N ^ (-(1 / 2 : ℝ)) * ω (Sum.inr (Sum.inl (j, k))) * net.h1 N ω k) 0 := by
    funext ω j; rw [h2_eq, y2_eq]
  rw [this]
  refine measurable_pi_iff.2 fun j => ?_
  refine (Finset.measurable_sum _ fun k _ => ?_).max measurable_const
  have hc : Measurable fun ω : Om N => ω (Sum.inr (Sum.inl (j, k))) := measurable_pi_apply _
  have hk : Measurable fun ω : Om N => net.h1 N ω k := measurable_pi_iff.1 (measurable_h1 N) k
  exact (measurable_const.mul hc).mul hk

theorem hind2 (N : ℝ) (i : Fin (n2 N)) :
    IndepFun (fun ω j => lay2.W0 N i j ω) (fun ω j => net.h1 N ω j) (volume : Measure (Om N)) := by
  refine indep_of_depends_on (ι := Idx N) (S2 N i) (T1 N) (disjoint_S2_T1 N i) _ _ ?_ (measurable_h1 N) ?_
    (fun a a' h => dep_h1 N a a' h)
  · refine measurable_pi_iff.2 fun j => ?_
    exact measurable_const.mul (measurable_pi_apply _)
  · intro a a' h
    funext j
    show N ^ (-(1 / 2 : ℝ)) * a (Sum.inr (Sum.inl (i, j))) = N ^ (-(1 / 2 : ℝ)) * a' (Sum.inr (Sum.inl (i, j)))
    rw [h _ (by simp [S2])]

theorem hind3 (N : ℝ) (i : Fin (n3 N)) :
    IndepFun (fun ω j => lay3.W0 N i j ω) (fun ω j => net.h2 N ω j) (volume : Measure (Om N)) := by
  refine indep_of_depends_on (ι := Idx N) (S3 N i) (T2 N) (disjoint_S3_T2 N i) _ _ ?_ (measurable_h2 N) ?_
    (fun a a' h => dep_h2 N a a' h)
  · refine measurable_pi_iff.2 fun j => ?_
    exact measurable_const.mul (measurable_pi_apply _)
  · intro a a' h
    funext j
    show N ^ (-1 : ℝ) * a (Sum.inr (Sum.inr (i, j))) = N ^ (-1 : ℝ) * a' (Sum.inr (Sum.inr (i, j)))
    rw [h _ (by simp [S3])]

end TensorEngine.Rules.Trained.Witness
