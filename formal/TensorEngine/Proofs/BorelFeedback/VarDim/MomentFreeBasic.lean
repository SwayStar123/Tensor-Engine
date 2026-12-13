import TensorEngine.Proofs.BorelFeedback.ExactReduction
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarEvaluation

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}

/-- Positive Convention I ratios provide common nonzero scales in each orientation. -/
lemma balanced_class_scales (P₀ : Program C M L) {r : C → ℝ} (hr : ∀ b, 0 < r b) :
    ClassScales P₀ (P₀.balanced r) := by
  refine ⟨localScale (layoutSpec P₀) r, fun w => (localScale_pos (S := layoutSpec P₀) hr w).ne', ?_⟩
  rw [balanced_eq_local] <;> rfl

lemma moment_free_gate (P : Program C M 0) (k : ℕ) :
    (fun x : Row k × Row 0 => P.gate k x.1 x.2) = fun x => P.gate k x.1 0 :=
  funext fun x => by rw [Subsingleton.elim x.2 0]

lemma moment_free_freeze (P : Program C M 0) (p : Scales) (k : ℕ) :
    P.freeze p k = fun u => P.gate k u 0 := by
  funext u
  rw [Program.freeze, Subsingleton.elim (P.pop p k).θ 0]

lemma moment_free_borel {P : Program C M 0}
    (hm : ∀ k < K, Measurable (fun u => P.gate k u 0)) : P.jointBorel K := by
  refine ⟨⟨fun k hk => ?_,fun j => Fin.elim0 j⟩,fun j => Fin.elim0 j⟩
  rw [moment_free_gate]
  exact (hm k hk).comp measurable_fst

/-- The population regression residual vanishes a.e. at zero pivots, with no free parameters. -/
lemma moment_free_relations {P : Program C M 0} {p : Scales} (hs : ClassScales P p)
    (hL : ∀ k < K, ∀ a, MemLp (inp p.σ (P.freeze p) k a) 2 (P.pop p k).law) :
    P.constantRelations p K := by
  intro k hk hq
  let μ := (P.pop p k).law
  let N := {u | resStar P.mat P.tr p.σ (P.freeze p) μ u ≠ 0}
  have hN : μ N = 0 :=
    ae_iff.1 (resStar_ae_zero (population_resStar_integrable_of_memLp (hL k hk)) hq)
  refine ⟨1,one_pos,toMeasurable μ N,measurableSet_toMeasurable _ _,(measure_toMeasurable _).trans hN,?_⟩
  intro u hu t _
  have hr : resStar P.mat P.tr p.σ (P.freeze p) μ u = 0 :=
    not_ne_iff.mp (fun h => hu (subset_toMeasurable μ N h))
  have hz (a : ℕ) (ha : a ≤ k) :
      inp p.σ (P.freeze p) k a u = p.σ a * P.gate a (GenX.restrRow ha u) t := by
    rw [frozen_window_inputAt p ha, Subsingleton.elim (P.pop p k).θ t]
  obtain ⟨σc, hn, he⟩ := hs
  apply mul_left_cancel₀ (show p.σ k ≠ 0 by rw [he]; exact hn _)
  rw [resStar, sub_eq_zero, hz k le_rfl] at hr
  refine hr.trans ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun a ha => ?_
  obtain ⟨hlt,hcls,_⟩ := mem_retained_iff.1 ha
  have hsc : p.σ a = p.σ k := by rw [congrFun he a, congrFun he k, hcls]
  rw [hz a hlt.le, dite_eq_left hlt.le, hsc]
  exact mul_left_comm _ _ _

/-- Moment-free gates give the constant-c* exactness hypothesis, including Borel gates. -/
lemma moment_free_constant (P₀ : Program C M 0) (p : Scales)
    (hm : ∀ k < K, Measurable (fun u => P₀.gate k u 0))
    (hg : ∀ k < K, PolyBounded (fun u => P₀.gate k u 0)) (hs : ClassScales P₀ p) :
    ConstantHyp P₀ p K := by
  have hB := moment_free_borel hm
  have hG (a : ℕ) (ha : a < K) : PolyBounded (P₀.freeze p a) := by
    rw [moment_free_freeze]
    exact hg a ha
  refine ⟨hs.prefix K, ⟨fun j => Fin.elim0 j, fun j => Fin.elim0 j⟩, ⟨?_, fun j => Fin.elim0 j⟩,
    moment_free_relations hs (fun _ hk => population_inp_memLp hB hG hk)⟩
  intro k hk
  rw [moment_free_gate]
  exact h1_parameterFree (hm k hk) (hg k hk) _ _

end TensorEngine.BorelFeedback.VarDim
