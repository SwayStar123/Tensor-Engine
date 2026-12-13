import TensorEngine.Proofs.ZeroPivot.ExecEmbed
import TensorEngine.Proofs.ZeroPivot.ExecFresh

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.GenX

variable {M L K : ℕ} {P : Program M L}

/-- The limit-coefficient combination of the earlier coordinates of a row. -/
def Program.regressed (P : Program M L) (k : ℕ) {d : ℕ} (u : Row d) : ℝ :=
  ∑ a ∈ P.same k, P.coef k a * eg u a

/-- A nonzero fresh scale leaves at most k executed rows on the limit regression of earlier coordinates. -/
lemma run_count_ae (h : Standing P K) {k : ℕ} (hk : k < K) (n : ℕ) :
    ∀ᵐ W ∂matsLaw M n, gsNrm (cls P.mat P.tr) (xin P.X (P.run n K W)) k ≠ 0 →
      n ≤ k + (univ.filter fun i : Fin n => eg (P.run n K W i) k ≠ P.regressed k (P.run n K W i)).card := by
  classical
  have hmeas := measurable_clippedInput h
  let β : (Fin n → Fin k → ℝ) → Fin n → ℝ := fun G i => P.regressed k (G i)
  have hβ : ∀ i, Measurable fun G : Fin n → Fin k → ℝ => β G i := by
    intro i
    refine Finset.measurable_sum _ fun a _ => Measurable.const_mul ?_ _
    unfold eg
    split_ifs with ha
    · exact (measurable_pi_apply _).comp (measurable_pi_apply i)
    · exact measurable_const
  filter_upwards [gvarsT_count_ae P.mat P.tr (clippedInput P K) hmeas k β hβ] with W hW hne
  have hkk : k + 1 ≤ K := hk
  have e1 : gvarsT P.mat P.tr (clippedInput P K) n k W = P.run n k W :=
    congrFun (run_clippedInput P K n k hk.le) W
  have e2 : gvarsT P.mat P.tr (clippedInput P K) n (k + 1) W = P.run n (k + 1) W :=
    congrFun (run_clippedInput P K n (k + 1) hkk) W
  have hx : ∀ a ≤ k, xin (clippedInput P K) (gvarsT P.mat P.tr (clippedInput P K) n k W) a =
      xin P.X (P.run n K W) a := by
    intro a ha
    have e3 : xin P.X (P.run n K W) a = xin P.X (P.run n k W) a :=
      xin_gvarsT_stage P.mat P.tr P.X ha hk.le W
    rw [e1, e3]
    unfold xin
    rw [dif_pos ha, dif_pos ha]
    simp [clippedInput, lt_of_le_of_lt ha hk]
  have hnrm : gsNrm (cls P.mat P.tr) (xin P.X (P.run n K W)) k =
      gsNrm (cls P.mat P.tr) (xin (clippedInput P K) (gvarsT P.mat P.tr (clippedInput P K) n k W)) k :=
    (gs_congr (cls P.mat P.tr) _ k fun a ha => (hx a ha).symm).2.2.1
  have hcard := hW (hnrm ▸ hne)
  have hlast (i : Fin n) : P.run n K W i ⟨k, hk⟩ = P.run n (k + 1) W i (Fin.last k) :=
    congrFun (congrFun (gvarsT_restrictD P.mat P.tr P.X hkk W) i) (Fin.last k)
  have hearly (i : Fin n) {a : ℕ} (ha : a < k) : eg (P.run n K W i) a = eg (P.run n k W i) a := by
    rw [eg_of_lt _ ⟨a, ha.trans hk⟩, eg_of_lt _ ⟨a, ha⟩]
    exact congrFun (congrFun (gvarsT_restrictD P.mat P.tr P.X hk.le W) i) ⟨a, ha⟩
  have hreg (i : Fin n) : P.regressed k (P.run n K W i) = P.regressed k (P.run n k W i) := by
    unfold Program.regressed
    refine Finset.sum_congr rfl fun a ha => ?_
    rw [hearly i ((mem_same_iff h hk).1 ha).1]
  have hk' (i : Fin n) : eg (P.run n K W i) k = P.run n (k + 1) W i (Fin.last k) := by
    rw [eg_of_lt _ ⟨k, hk⟩, hlast]
  rw [e1, e2] at hcard
  have hset : (univ.filter fun i : Fin n => P.run n (k + 1) W i (Fin.last k) = β (P.run n k W) i) =
      univ.filter fun i : Fin n => eg (P.run n K W i) k = P.regressed k (P.run n K W i) := by
    ext i
    simp only [mem_filter, mem_univ, true_and, β, hk' i, hreg i]
  rw [hset] at hcard
  have := Finset.card_filter_add_card_filter_not (s := (univ : Finset (Fin n)))
    (fun i : Fin n => eg (P.run n K W i) k = P.regressed k (P.run n K W i))
  simp only [card_univ, Fintype.card_fin] at this
  simp only [ne_eq]
  omega

end TensorEngine.BorelFeedback
