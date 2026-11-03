/- The norm's scale function `sN` (`ScaleFn.lean`) at the program's moments (the moments μ_t = ms(act(h1_t)) are
   nonnegative, so s(μ_t) = 1/sqrt(μ_t + ε)), and two facts about convergence in probability used for the limit
   values: limits are unique and nonnegative limits of nonnegative variables are nonnegative. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormLimit.Exec
import TensorEngine.Proofs.NormLimit.ScaleFn

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Scale

variable (act dact dl : ℝ → ℝ) (ε η γ : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ)

lemma MoN_mu_nonneg {t : ℕ} (htT : t ≤ T) :
    0 ≤ MoN act dact dl (sN ε) η γ T Ws (muI T t) := by
  rw [MoN_mu act dact dl (sN ε) η γ T Ws htT]
  exact div_nonneg (Finset.sum_nonneg fun i _ => mul_self_nonneg _) (Nat.cast_nonneg n)

/-- The scale hypothesis of the executed identity holds for s = sN ε, at every width and weight. -/
lemma scaleOK_sN : ScaleOK act dact dl (sN ε) ε η γ T Ws := fun t htT =>
  sN_of_nonneg ε (MoN_mu_nonneg act dact dl ε η γ T Ws htT)

end Scale

/-! ### Convergence in probability -/

section CvPLemmas

variable {M : ℕ}

/-- Limits in probability are unique (probability measures). -/
lemma cvp_unique {X : (n : ℕ) → (Idx M n → ℝ) → ℝ} {a b : ℝ}
    (ha : CvP (fun n => matsLaw M n) X a) (hb : CvP (fun n => matsLaw M n) X b) : a = b := by
  by_contra hab
  have hε : 0 < |a - b| / 2 := by
    have : a - b ≠ 0 := sub_ne_zero.2 hab
    positivity
  have h1 := ha _ hε
  have h2 := hb _ hε
  have hsum := h1.add h2
  rw [add_zero] at hsum
  have hone : ∀ n, 1 ≤ matsLaw M n {Ws | |a - b| / 2 ≤ |X n Ws - a|} + matsLaw M n {Ws | |a - b| / 2 ≤ |X n Ws - b|} := by
    intro n
    calc (1 : ENNReal) = matsLaw M n Set.univ := (measure_univ).symm
      _ ≤ matsLaw M n ({Ws | |a - b| / 2 ≤ |X n Ws - a|} ∪ {Ws | |a - b| / 2 ≤ |X n Ws - b|}) := by
          refine measure_mono fun Ws _ => ?_
          simp only [Set.mem_union, Set.mem_setOf_eq]
          by_contra hc
          push_neg at hc
          have : |a - b| ≤ |X n Ws - a| + |X n Ws - b| := by
            calc |a - b| = |(X n Ws - b) - (X n Ws - a)| := by ring_nf
              _ ≤ |X n Ws - b| + |X n Ws - a| := by
                  have := abs_sub (X n Ws - b) (X n Ws - a)
                  exact this
              _ = _ := by ring
          linarith [hc.1, hc.2]
      _ ≤ _ := measure_union_le _ _
  have := ge_of_tendsto hsum (Eventually.of_forall hone)
  simp at this

/-- A limit in probability of nonnegative variables is nonnegative. -/
lemma cvp_nonneg {X : (n : ℕ) → (Idx M n → ℝ) → ℝ} {a : ℝ} (hX : CvP (fun n => matsLaw M n) X a)
    (h0 : ∀ n Ws, 0 ≤ X n Ws) : 0 ≤ a := by
  by_contra ha
  push_neg at ha
  have hε : 0 < -a := by linarith
  have h1 := hX (-a) hε
  have hone : ∀ n, 1 ≤ matsLaw M n {Ws | -a ≤ |X n Ws - a|} := by
    intro n
    calc (1 : ENNReal) = matsLaw M n Set.univ := (measure_univ).symm
      _ ≤ _ := measure_mono fun Ws _ => by
          simp only [Set.mem_setOf_eq]
          have := h0 n Ws
          rw [abs_of_nonneg (by linarith)]
          linarith
  have := ge_of_tendsto h1 (Eventually.of_forall hone)
  simp at this

end CvPLemmas

end TensorEngine.Programs.NormNet
