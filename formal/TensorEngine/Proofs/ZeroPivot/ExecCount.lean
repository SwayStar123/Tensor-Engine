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
  have hx : ∀ a ≤ k, xin (clippedInput P K) (gvarsT P.mat P.tr (clippedInput P K) n k W) a =
      xin P.X (P.run n K W) a := by
    intro a ha
    have h1 := xin_gvarsT_stage P.mat P.tr (clippedInput P K) ha hk.le W
    sorry
  sorry

end TensorEngine.BorelFeedback
