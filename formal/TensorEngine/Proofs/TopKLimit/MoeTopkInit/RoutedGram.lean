/- Deterministic Gram identities for the executed normalized route. -/
import TensorEngine.Proofs.TopKLimit.Defs
import TensorEngine.OpsReal
import Mathlib.Algebra.BigOperators.Ring.Finset

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.TopKLimit

variable {B N n : ℕ}

/-- Cross-expert Gram entry before applying the gates. -/
def expertGram (act : ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (b b' : Fin B)
    (θ : MoeW N n) (e f : Fin N) : ℝ :=
  (1 / (n : ℝ)) * ∑ i, moeU act θ (xs b) e i * moeU act θ (xs b') f i

lemma measurable_expertGram {act : ℝ → ℝ} (hc : Continuous act) (xs : Fin B → Fin 2 → ℝ)
    (b b' : Fin B) : Measurable (fun θ : MoeW N n => expertGram act xs b b' θ) := by
  unfold expertGram moeU moeH2 moeH moeH1 Ops.linear wU wW wW2
  simp only [Ops.dot_eq]
  fun_prop

/-- The routed Gram is the gate-weighted sum of all cross-expert Gram entries. -/
lemma moeRouteExec_gram_eq (act φ : ℝ → ℝ) (k : ℕ) (c : ℝ) (θ : MoeW N n)
    (x x' : Fin 2 → ℝ) :
    let S := moeSel act φ k c none θ x
    let T := moeSel act φ k c none θ x'
    (1 / (n : ℝ)) * ∑ i, moeRouteExec act φ k c none θ x i * moeRouteExec act φ k c none θ x' i =
      ∑ e ∈ S, ∑ f ∈ T, moeGate act φ c S θ x e * moeGate act φ c T θ x' f *
        ((1 / (n : ℝ)) * ∑ i, moeU act θ x e i * moeU act θ x' f i) := by
  classical
  intro S T
  have he (z : Fin 2 → ℝ) (i : Fin n) :
      moeRouteExec act φ k c none θ z i = moeY act φ c (moeSel act φ k c none θ z) θ z i := by
    unfold moeRouteExec
    rw [Ops.route_apply, one_mul]
    unfold moeY
    apply Finset.sum_congr rfl
    intro e he
    congr 1
    have hm : e ∈ moeSel act φ k c none θ z := he
    unfold Ops.routeWeight moeGate
    rw [if_pos hm, if_pos rfl, Ops.route_foldl_sum _ _ (Ops.routeIndices_nodup _ _ _)]
    rfl
  simp_rw [he, moeY, Finset.sum_mul_sum, Finset.mul_sum]
  rw [Finset.sum_comm (s := Finset.univ) (t := S)]
  apply Finset.sum_congr rfl
  intro e _
  rw [Finset.sum_comm (s := Finset.univ) (t := T)]
  apply Finset.sum_congr rfl
  intro f _
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- A diagonal expert-Gram limit collapses the cross sum to the intersection of selections. -/
lemma diagonal_expert_gram (S T : Finset (Fin N)) (w v : Fin N → ℝ) (V : ℝ) :
    (∑ e ∈ S, ∑ f ∈ T, w e * v f * (if e = f then V else 0)) =
      V * ∑ e ∈ S ∩ T, w e * v e := by
  classical
  simp_rw [mul_ite, mul_zero]
  have h (e : Fin N) : (∑ f ∈ T, if e = f then w e * v f * V else 0) =
      if e ∈ T then w e * v e * V else 0 := by
    simp [eq_comm (a := e)]
  simp_rw [h]
  rw [← Finset.sum_filter, Finset.filter_mem_eq_inter, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro e _
  ring

/-- Equal logits give uniform weights and deterministic routed energy, including the empty route. -/
lemma routedGram_zero_self {φ : ℝ → ℝ} (hφ : 0 < φ 0) {k : ℕ} (hk : k ≤ N)
    (V : Fin B → Fin B → ℝ) (G : Fin N → Fin B → ℝ) (b : Fin B) :
    routedGram φ k 0 V G b b = V b b / k := by
  classical
  let S := Ops.routeSel (fun e => G e b) k none
  have hS : S.card = k := (Ops.routeSel_card _ _ _).trans (min_eq_left hk)
  unfold routedGram
  change V b b * (∑ e ∈ S ∩ S,
      φ (0 * G e b) / (∑ j ∈ S, φ (0 * G j b)) *
        (φ (0 * G e b) / (∑ j ∈ S, φ (0 * G j b)))) = V b b / k
  simp only [inter_self, zero_mul, sum_const, nsmul_eq_mul, hS]
  by_cases hz : k = 0
  · simp [hz]
  · have hk' : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hz
    field_simp [hk', hφ.ne']

end TensorEngine.TopKLimit
