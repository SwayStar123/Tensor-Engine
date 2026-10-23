/- The part of `Proofs/RuleCheck/Bridge.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.ConcatBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-- The values' common part, read through a quantity relation: qm · N^eff ≤ K qv gives the scale v - eff/2. -/
theorem upper_common {qm qv : ℝ → ℝ} {v eff : Exp} (hv : Upper A r qv v) (K : ℝ)
    (h : ∀ N : ℝ, 1 ≤ N → qm N * N ^ val A r eff ≤ K * qv N) (n0 : Nonneg qv) :
    Upper A r qm (v.add ((eff.neg).smul (1 / 2))) := by
  obtain ⟨C, hC0, hC⟩ := upper_nonneg_const hv
  refine ⟨max K 0 * C, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hp : 0 < N ^ val A r eff := Real.rpow_pos_of_pos hN0 _
  have hv' : 2 * val A r (v.add ((eff.neg).smul (1 / 2))) = 2 * val A r v - val A r eff := by simp; push_cast; ring
  rw [hv', Real.rpow_sub hN0, mul_div_assoc', le_div_iff₀ hp]
  calc qm N * N ^ val A r eff ≤ K * qv N := h N hN
    _ ≤ max K 0 * qv N := mul_le_mul_of_nonneg_right (le_max_left _ _) (n0 N hN)
    _ ≤ max K 0 * (C * N ^ (2 * val A r v)) := mul_le_mul_of_nonneg_left (hC N hN) (le_max_right _ _)
    _ = _ := by ring

theorem forall₂_zip_concat {es : List Exp} {qIn : List (ℝ → ℝ)} {sizes : List Exp} {ns : List (ℝ → ℝ)}
    (hes : List.Forall₂ (fun q e => Upper A r q e) qIn es)
    (hns : List.Forall₂ (fun n sz => ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r sz) ns sizes) (h0 : ∀ q ∈ qIn, Nonneg q) :
    List.Forall₂ (ConcatPart A r) ((es.map some).zip sizes) (qIn.zip ns) := by
  induction hes generalizing sizes ns with
  | nil => simp
  | @cons q e qs es' hqe _ ih =>
    cases hns with
    | nil => simp
    | @cons n sz ns' sizes' hn hrest =>
      simp only [List.map_cons, List.zip_cons_cons]
      exact List.Forall₂.cons ⟨hqe, h0 q List.mem_cons_self, hn⟩
        (ih hrest (fun q' hq' => h0 q' (List.mem_cons_of_mem _ hq')))

/-- Two bounds at scales below `e`, and a quantity at most a constant times their sum: the quantity has scale `e`. -/
theorem upper_of_le_add {q q1 q2 : ℝ → ℝ} {e : Exp} (h1 : Upper A r q1 e) (h2 : Upper A r q2 e) (n1 : Nonneg q1)
    (n2 : Nonneg q2) (K : ℝ) (h : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (q1 N + q2 N)) : Upper A r q e := by
  obtain ⟨C1, hC10, hC1⟩ := upper_nonneg_const h1
  obtain ⟨C2, hC20, hC2⟩ := upper_nonneg_const h2
  refine ⟨max K 0 * (C1 + C2), fun N hN => ?_⟩
  have hp := Real.rpow_nonneg (show (0 : ℝ) ≤ N by linarith) (2 * val A r e)
  calc q N ≤ K * (q1 N + q2 N) := h N hN
    _ ≤ max K 0 * (q1 N + q2 N) := mul_le_mul_of_nonneg_right (le_max_left _ _) (add_nonneg (n1 N hN) (n2 N hN))
    _ ≤ max K 0 * ((C1 * N ^ (2 * val A r e)) + (C2 * N ^ (2 * val A r e))) :=
        mul_le_mul_of_nonneg_left (add_le_add (hC1 N hN) (hC2 N hN)) (le_max_right _ _)
    _ = _ := by ring

end TensorEngine.Rules
