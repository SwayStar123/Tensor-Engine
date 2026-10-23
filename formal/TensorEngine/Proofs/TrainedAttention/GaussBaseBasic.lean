/- The part of `Proofs/TrainedAttention/GaussBase.lean` with the lemmas that use neither the proven claims nor the
   rule model. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Proofs.TrainedAttention.GaussMeas
import TensorEngine.Proofs.TrainedAttention.NaturalBasic
import TensorEngine.Proofs.TrainedRules.Natural

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

/-- The scores of the query row are at most 1 in modulus (every head, every key). -/
def ScEv (N : ℝ) : Set (Om N) := {ω | ∀ hd s, |(net N ω).S hd s| ≤ 1}

/-- The event: width at least T (so that d_model ≥ V = T), the operator-norm event of the six arrays, the lower-bound
    event of the two norms' inputs and the event that every score is at most 1 in modulus. -/
def Ev (N : ℝ) : Set (Om N) :=
  {ω | (Cfg.Tn : ℝ) ≤ N ∧ ω ∈ GaussAll Ze Zq Zk Zv Zo Zu N ∩ LowEv net p N ∧ ω ∈ ScEv N}

theorem Tn_ge_two : (2 : ℝ) ≤ Cfg.Tn := by have := Cfg.hT; exact_mod_cast this

theorem one_le_of_Tn_le {N : ℝ} (h : (Cfg.Tn : ℝ) ≤ N) : 1 ≤ N := by linarith [Tn_ge_two]

theorem measurableSet_scEv (N : ℝ) : MeasurableSet (ScEv N) := by
  unfold ScEv
  rw [Set.setOf_forall]
  refine MeasurableSet.iInter fun hd => ?_
  rw [Set.setOf_forall]
  refine MeasurableSet.iInter fun s => ?_
  exact measurableSet_le (measurable_abs.comp (meas_S N hd s)) measurable_const

theorem measurableSet_gaussAll (N : ℝ) : MeasurableSet (GaussAll Ze Zq Zk Zv Zo Zu N) := by
  unfold GaussAll
  have e := Trained.measurableSet_gaussEv Ze (fun N i j => meas_Ze N i j) N
  have q := Trained.measurableSet_gaussEv Zq (fun N i j => meas_Zq N i j) N
  have k := Trained.measurableSet_gaussEv Zk (fun N i j => meas_Zk N i j) N
  have v := Trained.measurableSet_gaussEv Zv (fun N i j => meas_Zv N i j) N
  have o := Trained.measurableSet_gaussEv Zo (fun N i j => meas_Zo N i j) N
  have u := Trained.measurableSet_gaussEv Zu (fun N i j => meas_Zu N i j) N
  exact (((((e.inter q).inter k).inter v).inter o).inter u)

theorem measurableSet_lowEv (N : ℝ) : MeasurableSet (LowEv net p N) := by
  unfold LowEv
  rw [Set.setOf_and, Set.setOf_forall]
  refine (MeasurableSet.iInter fun s => ?_).inter ?_
  · exact measurableSet_le measurable_const (meas_ms _ (fun i => meas_h N s i))
  · exact measurableSet_le measurable_const (meas_ms _ (fun i => meas_res N i))

theorem measurableSet_Ev (N : ℝ) : MeasurableSet (Ev N) := by
  by_cases h : (Cfg.Tn : ℝ) ≤ N
  · have : Ev N = (GaussAll Ze Zq Zk Zv Zo Zu N ∩ LowEv net p N) ∩ ScEv N := by
      ext ω; simp only [Ev, Set.mem_setOf_eq, Set.mem_inter_iff, h, true_and]
    rw [this]
    exact ((measurableSet_gaussAll N).inter (measurableSet_lowEv N)).inter (measurableSet_scEv N)
  · have : Ev N = ∅ := by ext ω; simp [Ev, h]
    rw [this]; exact MeasurableSet.empty

theorem ev_gaussAll (N : ℝ) (ω : Om N) (hω : ω ∈ Ev N) : ω ∈ GaussAll Ze Zq Zk Zv Zo Zu N := hω.2.1.1

theorem ev_scEv (N : ℝ) (ω : Om N) (hω : ω ∈ Ev N) : ∀ hd s, |(net N ω).S hd s| ≤ 1 := hω.2.2

theorem ev_tn (N : ℝ) (ω : Om N) (hω : ω ∈ Ev N) : (Cfg.Tn : ℝ) ≤ N := hω.1

theorem hH_le : ∀ N : ℝ, 1 ≤ N → (H N : ℝ) ≤ Cfg.Hn := fun N _ => le_refl _

end TensorEngine.Rules.TrainedAttn.Gw
